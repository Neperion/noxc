"""`noxc stack FILE`: the most stack a program can use, for small targets
(docs/reference/safety.md, U9).

The C compiler knows each function's frame once it has optimized the code,
so the numbers come from gcc: `-fcallgraph-info=su` writes every function
of the generated C with its frame size and its direct calls (gcc 10 and
later; clang has no such output). What gcc can't know is where a call
through a procedure pointer goes. The compiler records that while it
generates the C (`StackInfo`): which procedures are used as pointers of
each C type, and a marker comment in front of each call through a pointer
saying the type. Such a call can reach every procedure taken as a pointer
of that type (a Format's procedure, an `Allocator`'s, a `*proc` value).

Recursion makes the stack unbounded: the report names the cycle and what
each round of it costs. Calls into C libraries aren't counted (their code
isn't compiled here), and neither are procedures that only C code calls
(a thread's entry, a callback), which are listed with their own worst case
by `--all`."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

FORMAT_KEY = 'nox_format'         # the procedure of a Format: void (*)(const void *, void *)
INDIRECT = '__indirect_call'       # gcc's node for a call through a pointer
MARKER = re.compile(r'/\*nox-call (\d+)\*/')


class StackInfo:
    """What `noxc stack` needs from the compiler: the procedures used as
    pointers, by the C type of the pointer, and a number for each type,
    written in a comment in front of each call through a pointer."""

    def __init__(self):
        self.keys: dict[str, int] = {}             # C pointer type -> its number
        self.taken: dict[int, set] = {}            # number -> C names of the procedures
        self.aliases: dict[int, set] = {}          # number -> numbers whose procedures it can also hold
        self.names: dict[str, tuple] = {}          # C name -> (Nox name, position)
        self.creators: dict[str, set] = {}         # Format procedure -> C functions that make such Formats
        self.format_aliases: list[tuple] = []      # (number, C function): `Format.from(p, f)` with a pointer f
        self.to_c: set[str] = set()                # pointer types given to C functions

    def key(self, ctype: str) -> int:
        return self.keys.setdefault(ctype, len(self.keys))

    def take(self, cname: str, ctype: str, name: str | None = None, pos=None, creator: str | None = None):
        self.taken.setdefault(self.key(ctype), set()).add(cname)
        if name is not None and cname not in self.names:
            self.names[cname] = (name, pos)
        if ctype == FORMAT_KEY:
            self.creators.setdefault(cname, set()).add(creator)

    def alias(self, ctype: str, source: str, creator: str | None = None):
        """A pointer of type `source` converted to `ctype`: a call through
        `ctype` can reach what `source` holds."""
        k, s = self.key(ctype), self.key(source)
        if ctype == FORMAT_KEY:
            self.format_aliases.append((s, creator))
        elif k != s:
            self.aliases.setdefault(k, set()).add(s)

    def marker(self, ctype: str) -> str:
        return f'/*nox-call {self.key(ctype)}*/'

    def targets(self, k: int) -> set:
        """The C names of what a call through pointer type number `k` can reach."""
        out, seen, todo = set(), set(), [k]
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            out |= self.taken.get(n, set())
            todo.extend(self.aliases.get(n, ()))
        return out

    def format_procs(self) -> list[tuple[str, set]]:
        """Every procedure a Format can run, with the C functions that make
        such Formats."""
        out = [(cname, creators) for cname, creators in self.creators.items()]
        for k, creator in self.format_aliases:
            out.extend((cname, {creator}) for cname in self.targets(k))
        return out

    def given_to_c(self) -> set:
        return {cname for ctype in self.to_c for cname in self.targets(self.key(ctype))}


class Node:
    def __init__(self, title: str, name: str, frame: int | None, dynamic: bool):
        self.title, self.name, self.frame, self.dynamic = title, name, frame, dynamic
        self.calls: list[str] = []             # titles: direct calls
        self.pcalls: list[str] = []            # titles: calls through pointers, by their type
        self.inlined = False                   # in its callers' frames (an optimized build)


def parse_ci(text: str):
    """Nodes (title -> Node) and edges (source, target, location) of a
    gcc `.ci` file (VCG)."""
    nodes, edges = {}, []
    for line in text.splitlines():
        m = re.match(r'node: \{ title: "([^"]*)" label: "([^"]*)"', line)
        if m:
            title, label = m.groups()
            parts = label.split('\\n')
            frame, dynamic = None, False
            if len(parts) >= 3:
                b = re.match(r'(\d+) bytes \(([^)]*)\)', parts[2])
                if b:
                    frame = int(b.group(1))
                    dynamic = 'dynamic' in b.group(2) and 'bounded' not in b.group(2)
            nodes[title] = Node(title, parts[0], frame, dynamic)
            continue
        m = re.match(r'edge: \{ sourcename: "([^"]*)" targetname: "([^"]*)"(?: label: "([^"]*)")?', line)
        if m:
            edges.append(m.groups())
    return nodes, edges


def base_cname(name: str) -> str:
    """`f_walk.constprop.0` (a copy gcc made of `f_walk`) -> `f_walk`."""
    return name.split('.', 1)[0]


def marker_at(c_lines: list[str], loc: str | None) -> set[int]:
    """The pointer type numbers of the call at `loc` (`file:line:col` in the
    C file): the marker right before the column, else (gcc gives a call
    inside another expression the outer one's place) every marker of the line."""
    if not loc:
        return set()
    m = re.match(r'(.*):(\d+):(\d+)$', loc)
    if m is None:
        return set()
    line, col = int(m.group(2)), int(m.group(3))
    if not 0 < line <= len(c_lines):
        return set()
    text = c_lines[line - 1]
    found = list(MARKER.finditer(text))
    for mk in found:
        if mk.end() == col - 1 or text[mk.end():col - 1].strip() == '':
            return {int(mk.group(1))}
    return {int(mk.group(1)) for mk in found}


class Graph:
    """The call graph from some roots, with each function's worst case (its
    frame plus its deepest call) and its cycles (strongly connected
    components). A state is (title, panicking): what a panic calls runs
    while it panics, and a panic then stops at once (std.panic's guard), so
    there it costs its own frame only.

    Calls that run a Format are added here, by state: a Format can't be
    kept (stored or returned), it only goes down the stack, as an argument,
    from the function that made it. So the Formats a function can run are
    those in its frame: the ones it makes, and the ones its callers have
    when it takes a Format parameter. An f-string's procedure runs the
    Formats it holds, which were in the frame of the function that made it
    (but not itself). Each new call can bring Formats to more functions, so
    this repeats until nothing changes."""

    def __init__(self, nodes: dict, panics: set, roots, formats=None):
        self.nodes, self.panics, self.roots = nodes, panics, list(roots)
        extra: dict[tuple, set] = {}       # state -> titles of the Format procedures it runs
        while True:
            self.build(extra)
            if formats is None or not self.add_formats(formats, extra):
                break
        self.scc_of, self.sccs, self.cyclic = self.find_sccs(self.calls)
        # recursion: a cycle of direct calls (a cycle that needs a call through
        # a pointer may well not happen: an arena on an arena)
        direct_of, _, direct_cyclic = self.find_sccs(self.direct)
        self.recursive_states = {s for s, c in direct_of.items() if direct_cyclic[c]}
        self.recursive = [any(s in self.recursive_states for s in comp) for comp in self.sccs]
        self.worst: list[int] = []          # component -> bytes (a cycle: each member once)
        self.unbounded: list[bool] = []
        self.next: list = []                # component -> the call on its deepest path
        self.measure()

    def build(self, extra: dict):
        self.calls: dict[tuple, list] = {}
        self.direct: dict[tuple, list] = {}
        todo = list(self.roots)
        while todo:
            s = todo.pop()
            if s in self.calls:
                continue
            t, panicking, _made = s
            if panicking and t in self.panics:
                nxt = direct = []
            else:
                inner = panicking or t in self.panics
                direct = [(w, inner, None) for w in self.nodes[t].calls]
                nxt = direct + [(w, inner, None) for w in self.nodes[t].pcalls if w not in self.nodes[t].calls]
                nxt += [(w, inner, m) for w, m in sorted(extra.get(s, ()), key=str)]
            self.calls[s] = nxt
            self.direct[s] = direct
            todo.extend(nxt)

    def add_formats(self, formats, extra: dict) -> bool:
        """One round of the Formats each state can run; whether calls were
        added. What a state has is (Format procedure, whether it was made
        while panicking): an f-string's procedure runs what its maker had
        where it made it."""
        made, anywhere, makers, takes_format, runs, titles = formats
        callers: dict[tuple, list] = {}
        for s, calls in self.calls.items():
            for w in calls:
                callers.setdefault(w, []).append(s)
        avail = {s: {(c, s[1]) for c in made.get(s[0], ())} | {(c, s[1]) for c in anywhere} for s in self.calls}
        changed = True
        while changed:
            changed = False
            for s in self.calls:
                have = avail[s]
                n = len(have)
                t, panicking, at = s
                if t in takes_format:
                    for a in callers.get(s, ()):
                        have |= avail[a]
                if at is not None:
                    own = base_cname(t.rsplit(':', 1)[-1])
                    for m in makers.get(t, ()):
                        ms = (m, at, None)
                        if ms in avail:
                            have |= {x for x in avail[ms] if x[0] != own}
                if len(have) != n:
                    changed = True
        added = False
        for s in self.calls:
            t = s[0]
            if t not in runs or (s[1] and t in self.panics):
                continue
            own = base_cname(t.rsplit(':', 1)[-1])
            have = extra.setdefault(s, set())
            for cname, at in avail[s]:
                if cname == own:
                    continue
                for w in titles.get(cname, ()):
                    e = (w, at if w in makers else None)
                    if e not in have:
                        have.add(e)
                        added = True
        return added

    def frame(self, s) -> int:
        return self.nodes[s[0]].frame or 0

    @staticmethod
    def find_sccs(succ: dict):
        """Tarjan's algorithm, without recursion (call chains are long):
        each state's component, the components (callees first), and
        whether each is a cycle."""
        index, low, on, stack = {}, {}, set(), []
        scc_of, sccs, cyclic = {}, [], []
        counter = 0
        for root in succ:
            if root in index:
                continue
            work = [(root, 0)]
            while work:
                v, i = work.pop()
                if i == 0:
                    index[v] = low[v] = counter
                    counter += 1
                    stack.append(v)
                    on.add(v)
                calls = succ[v]
                done = True
                while i < len(calls):
                    w = calls[i]
                    i += 1
                    if w not in index:
                        work.append((v, i))
                        work.append((w, 0))
                        done = False
                        break
                    if w in on:
                        low[v] = min(low[v], index[w])
                if not done:
                    continue
                if low[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on.discard(w)
                        scc_of[w] = len(sccs)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)
                    cyclic.append(len(comp) > 1 or v in succ[v])
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])
        return scc_of, sccs, cyclic

    def measure(self):
        # Tarjan numbers the components callees first
        for c, comp in enumerate(self.sccs):
            own = sum(self.frame(s) for s in comp)
            best, best_s, unbounded = 0, None, self.recursive[c]
            for s in comp:
                for w in self.calls[s]:
                    d = self.scc_of[w]
                    if d == c:
                        continue
                    unbounded = unbounded or self.unbounded[d]
                    if best_s is None or self.worst[d] > best:
                        best, best_s = self.worst[d], w
            self.worst.append(own + best)
            self.next.append(best_s)
            self.unbounded.append(unbounded)

    def of(self, s) -> tuple[int, bool]:
        c = self.scc_of[s]
        return self.worst[c], self.unbounded[c]

    def deepest(self, s) -> list:
        """The states on the deepest path from `s` (one round of a cycle)."""
        path, seen = [], set()
        while s is not None and s not in seen:
            c = self.scc_of[s]
            if self.cyclic[c]:
                cycle = self.cycle(s)
                path.extend(cycle)
                seen.update(cycle)
            else:
                path.append(s)
                seen.add(s)
            s = self.next[c]
        return path

    def cycle(self, start, direct: bool = False) -> list:
        """A shortest round from `start` back to itself (through direct calls only)."""
        c = self.scc_of[start]
        prev = {start: None}
        todo = [start]
        succ = self.direct if direct else self.calls
        while todo:
            nxt = []
            for v in todo:
                for w in succ[v]:
                    if self.scc_of.get(w) != c:
                        continue
                    if w == start:
                        path = [v]
                        while prev[path[-1]] is not None:
                            path.append(prev[path[-1]])
                        return path[::-1]
                    if w not in prev:
                        prev[w] = v
                        nxt.append(w)
            todo = nxt
        return [start]

    def first_cycle(self, s):
        """The first state of a recursion met going down from `s` along the deepest unbounded calls."""
        seen = set()
        while s is not None and s not in seen:
            seen.add(s)
            if s in self.recursive_states:
                return s
            best = None
            for w in self.calls[s]:
                if self.unbounded[self.scc_of[w]] and (best is None or self.of(w)[0] > self.of(best)[0]):
                    best = w
            s = best
        return None


def shown_path(path: str, lib_dirs) -> str:
    full = os.path.abspath(path)
    for d in lib_dirs:
        d = os.path.abspath(d) + os.sep
        if full.startswith(d):
            return full[len(d):].replace('\\', '/')
    cwd = os.getcwd()
    shown = os.path.relpath(full, cwd) if full.startswith(cwd + os.sep) else path
    return shown.replace('\\', '/')


def base_title(title: str) -> str:
    head, _, name = title.rpartition(':')
    return (head + ':' if head else '') + base_cname(name)


def real_frames(nodes: dict, built: dict):
    """Puts the frames of the optimized build (`built`) on the functions as
    written (`nodes`, from an unoptimized build): a function gcc inlined
    everywhere has none (its locals are in its callers' frames); a copy
    (`f.constprop.0`, `f.isra.0`) may be called in its place, so the larger
    counts; a part split off (`f.part.0`) is called by it, so it adds."""
    whole: dict[str, list] = {}
    parts: dict[str, list] = {}
    dynamic = set()
    for title, n in built.items():
        if n.frame is None:
            continue
        head, _, name = title.rpartition(':')
        base = (head + ':' if head else '') + base_cname(name)
        (parts if '.part.' in name else whole).setdefault(base, []).append(n.frame)
        if n.dynamic:
            dynamic.add(base)
    for title, n in nodes.items():
        if n.frame is None:
            continue
        n.frame = max(whole.get(title, [0])) + max(parts.get(title, [0]))
        n.dynamic = title in dynamic
        n.inlined = title not in whole and title not in parts


def run(path: str, target, mode: str, show_all: bool, limit: int | None) -> int:
    """`noxc stack`: prints the report; 1 on errors, or when `limit` is
    exceeded (or the stack has no limit)."""
    from . import grammar as G
    from .codegen import Compiler
    from .codegen.program import name_c_file
    from .errors import CompileError
    from .sema import types as T
    from .__main__ import LIB_DIR
    compiler = target.cc
    if compiler is None:
        print('error: no C compiler found: noxc stack needs gcc (10 or later)', file=sys.stderr)
        return 1
    comp = Compiler([LIB_DIR], target, mode)
    comp.stack_info = info = StackInfo()
    comp.line_directives = False        # gcc's locations are then lines of the C file
    try:
        code = comp.compile_program(path, 'exe')
    except CompileError as e:
        for w in comp.warnings:
            print(w.render(comp.sources), file=sys.stderr)
        print(e.render(comp.sources), file=sys.stderr)
        return 1
    except RecursionError:
        print('error: compiler recursion limit reached (deeply nested or self-referential code)', file=sys.stderr)
        return 1
    for w in comp.warnings:
        print(w.render(comp.sources), file=sys.stderr)
    for inst in comp.instances:
        pv = inst.procval
        node = getattr(pv, 'node', None)
        name = pv.name
        if pv.self_type is not None and not name.startswith(f'{pv.self_type}.'):
            name = f'{pv.self_type}.{name}'
        info.names.setdefault(inst.cname, (name, getattr(node, 'pos', None)))
        thunk = getattr(inst, 'thunk', None)
        if thunk:
            info.names.setdefault(thunk, (name, getattr(node, 'pos', None)))
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, 'out.c')
        code = name_c_file(code, src)
        with open(src, 'w', encoding='utf-8') as f:
            f.write(code)
        # the calls as written (no inlining), then the frames of the real build
        flags = [f for f in G.CC['mode_flags'][mode] if f not in ('-s', '-g')]
        builds = [['-O0']] + ([flags] if flags != ['-O0'] else [])
        found = []
        for i, opt in enumerate(builds):
            obj = os.path.join(tmp, f'out{i}.o')
            cmd = [*compiler, *G.CC['flags'], *opt, '-fcallgraph-info=su', '-c', src, '-o', obj]
            res = subprocess.run(cmd, capture_output=True, text=True)
            ci = os.path.join(tmp, f'out{i}.ci')
            if res.returncode != 0 or not os.path.exists(ci):
                if re.search(r'callgraph-info', res.stderr):
                    print(f"error: noxc stack needs gcc 10 or later (its -fcallgraph-info): "
                          f"'{' '.join(compiler)}' doesn't have it", file=sys.stderr)
                    print('note: name one with --cc (a cross gcc for other targets, e.g. arm-none-eabi-gcc)',
                          file=sys.stderr)
                else:
                    print('error: the C compiler failed on the generated code:', file=sys.stderr)
                    print(res.stderr[-4000:], file=sys.stderr)
                return 1
            with open(ci, encoding='utf-8', errors='replace') as f:
                found.append(parse_ci(f.read()))
    nodes, edges = found[0]
    loops = set()                        # functions whose call to themselves gcc made a loop
    if len(found) > 1:
        built, built_edges = found[1]
        real_frames(nodes, built)
        calls_itself = {base_title(a) for a, b, _ in built_edges if base_title(a) == base_title(b)}
        loops = {t for t, n in nodes.items() if n.frame is not None} - calls_itself
    c_lines = code.split('\n')

    # C names -> gcc's nodes (static functions are "file:name", copies "name.isra.0")
    by_cname: dict[str, list[str]] = {}
    for title, n in nodes.items():
        if n.frame is not None:
            by_cname.setdefault(title.rsplit(':', 1)[-1], []).append(title)
    unknown = []                         # calls through pointers with no marker: (function, location)
    c_targets: dict[str, set] = {}       # function -> C procedures it calls through pointers
    format_calls = set()                 # functions that run a Format
    format_key = info.keys.get(FORMAT_KEY)
    for src_t, dst_t, loc in edges:
        node = nodes.get(src_t)
        if node is None or node.frame is None:
            continue
        if dst_t == INDIRECT:
            keys = marker_at(c_lines, loc)
            if not keys:
                unknown.append((src_t, loc))
                continue
            if format_key in keys:
                format_calls.add(src_t)
            for cname in sorted(set().union(*(info.targets(k) for k in keys if k != format_key))):
                titles = by_cname.get(cname)
                if titles:
                    node.pcalls.extend(t for t in titles if t not in node.pcalls)
                else:
                    c_targets.setdefault(src_t, set()).add(cname)
            continue
        dst = nodes.get(dst_t)
        if dst is not None and dst.frame is None:     # declared for Nox with another C name
            same = by_cname.get(dst.name.lstrip('*'))
            if same:
                dst_t, dst = same[0], nodes[same[0]]
        if dst_t == src_t and src_t in loops:
            continue
        if dst is not None and dst.frame is not None and dst_t not in node.calls:
            node.calls.append(dst_t)
    format_params = set()                # functions that take a Format
    for inst in comp.instances:
        if any(pt is T.FORMAT for _n, pt, _p in inst.params):
            format_params.add(inst.cname)
            if getattr(inst, 'thunk', None):
                format_params.add(inst.thunk)
    made: dict[str, set] = {}            # title -> Format procedures made there
    anywhere = set()                     # made in a function gcc inlined everywhere: anywhere
    proc_titles: dict[str, list] = {}
    makers: dict[str, list] = {}         # f-string procedure title -> titles of its makers
    for cname, creators in info.format_procs():
        titles = by_cname.get(cname)
        if not titles:
            continue
        proc_titles[cname] = titles
        for c in creators:
            for t in (by_cname.get(c) or () if c is not None else ()):
                made.setdefault(t, set()).add(cname)
            if c is None or not by_cname.get(c):
                anywhere.add(cname)
        if cname.startswith('nox_fs'):
            for t in titles:
                makers[t] = [m for c in creators if c is not None for m in by_cname.get(c, ())]
    takes_format = {t for t in nodes if base_cname(t.rsplit(':', 1)[-1]) in format_params}
    formats = (made, anywhere, makers, takes_format, format_calls, proc_titles)
    # calls into C have no frame we know: they stay out of the graph
    nodes = {t: n for t, n in nodes.items() if n.frame is not None}
    for n in nodes.values():
        n.calls = [t for t in n.calls if t in nodes]
        n.pcalls = [t for t in n.pcalls if t in nodes]

    def label(title: str) -> tuple[str, str]:
        cname = base_cname(title.rsplit(':', 1)[-1])
        if title == 'main':
            return 'main (C entry)', ''
        named = info.names.get(cname)
        if named is None:
            return f'{cname} (runtime)', ''
        name, pos = named
        where = f'{shown_path(pos.file, comp.lib_dirs)}:{pos.line}' if pos is not None else ''
        return name, where

    std_file = os.path.join(os.path.abspath(LIB_DIR), 'std.nox')
    panics = {t for t in nodes if info.names.get(base_cname(t.rsplit(':', 1)[-1]), ('', None))[0] == 'panic'
              and info.names[base_cname(t.rsplit(':', 1)[-1])][1] is not None
              and os.path.abspath(info.names[base_cname(t.rsplit(':', 1)[-1])][1].file) == std_file}
    shown = shown_path(path, [])
    root = ('main', False, None)
    if root[0] not in nodes:
        print(f'error: no main in the C of {shown}', file=sys.stderr)
        return 1
    # what only C code calls: thread entries, atexit procedures, callbacks
    to_c = info.given_to_c()
    entries = [t for t in nodes if t != 'main' and base_cname(t.rsplit(':', 1)[-1]) in to_c]
    roots = [root] + [(t, False, None) for t in entries] + ([(t, False, None) for t in nodes] if show_all else [])
    graph = Graph(nodes, panics, roots, formats)

    callees: dict[str, set] = {}
    for s_t, d_t, _loc in edges:
        callees.setdefault(s_t, set()).add(d_t)

    def c_name(cname: str) -> str:
        return info.names.get(cname, (cname,))[0].lstrip('*')

    def c_calls_from(states) -> list[str]:
        out = set()
        for t, *_ in states:
            out |= {c_name(c) for c in c_targets.get(t, ())}
            for d in callees.get(t, ()):
                name = d.rsplit(':', 1)[-1].lstrip('*')
                if d != INDIRECT and d not in nodes and name not in by_cname:
                    out.add(name)
        return sorted(out)

    def table(path: list) -> list[str]:
        rows = [label(t) for t, *_ in path]
        width = min(max(len(r[0]) for r in rows), 32)
        out = []
        for (t, *_), (name, where) in zip(path, rows):
            more = '+' if nodes[t].dynamic else ''
            frame = 'inlined' if nodes[t].inlined else nodes[t].frame
            out.append(f'{frame:>8}{more:1} {name:{width}}  {where}'.rstrip())
        return out

    worst, unbounded = graph.of(root)
    out = []
    if unbounded:
        out.append(f'{shown}, {mode} build: no limit: it recurses')
        cyc = graph.cycle(graph.first_cycle(root), direct=True)
        names = [label(t)[0] for t, *_ in cyc]
        where = label(cyc[0][0])[1]
        out.append(f'  {" -> ".join(names + [names[0]])}: {sum(graph.frame(s) for s in cyc)} bytes a round'
                   + (f' ({where})' if where else ''))
        out.append(f'with each recursive procedure active once: at most {worst} bytes from main')
        over = limit is not None
    else:
        out.append(f'{shown}, {mode} build: at most {worst} bytes of stack from main')
        over = limit is not None and worst > limit
    out.append('deepest calls (bytes, procedure):')
    out.extend(table(graph.deepest(root)))
    reached = set()
    todo = [root]
    while todo:
        s = todo.pop()
        if s not in reached:
            reached.add(s)
            todo.extend(graph.calls[s])
    rounds = sorted({graph.scc_of[s] for s in reached if graph.cyclic[graph.scc_of[s]]
                     and not graph.recursive[graph.scc_of[s]]})
    if rounds:
        out.append('counted once: calls through pointers that could go round again (an arena on an arena), '
                   'each round adding:')
        rows = []
        for c in rounds:
            start = min(graph.sccs[c], key=lambda s: (label(s[0])[1] == '', label(s[0])))
            cyc = graph.cycle(start)
            names = [label(t)[0] for t, *_ in cyc]
            rows.append((sum(graph.frame(x) for x in cyc), ' -> '.join(names + [names[0]]), label(cyc[0][0])[1]))
        for b, text, where in sorted(set(rows), key=lambda r: (-r[0], r[1]))[:8]:
            out.append(f'{b:8}  {text}' + (f'  ({where})' if where else ''))
        if len(set(rows)) > 8:
            out.append(f'          and {len(set(rows)) - 8} more')
    if any(nodes[t].dynamic for t, *_ in reached):
        out.append('+: the frame also grows at run time (alloca or a variable-length array): not counted')
    calls = c_calls_from(reached)
    if calls:
        listed = ', '.join(calls[:12]) + (f' and {len(calls) - 12} more' if len(calls) > 12 else '')
        out.append(f'not counted: calls into C ({listed}): their own stack use comes on top')
    reached_titles = {s[0] for s in reached}
    lost = sum(1 for t, _loc in unknown if t in reached_titles)
    if lost:
        out.append(f'not counted: {lost} call{"s" if lost > 1 else ""} through procedure pointers that come from C')
    if entries:
        rows = []
        for t in entries:
            w, ub = graph.of((t, False, None))
            name, where = label(t)
            rows.append((ub, w, name, where))
        rows.sort(key=lambda r: (not r[0], -r[1], r[2]))
        out.append('given to C code (thread entries, atexit procedures, callbacks), not counted above, at most:')
        width = min(max(len(r[2]) for r in rows), 32)
        out.extend(f'  {"no limit" if ub else w:>8}  {name:{width}}  {where}'.rstrip() for ub, w, name, where in rows)
    if show_all:
        out.append('every procedure (most stack from it, its own frame):')
        rows = []
        for t in nodes:
            w, ub = graph.of((t, False, None))
            name, where = label(t)
            rows.append((ub, w, nodes[t].frame, name, where))
        rows.sort(key=lambda r: (not r[0], -r[1], r[3]))
        width = min(max(len(r[3]) for r in rows), 32)
        out.extend(f'  {"no limit" if ub else w:>8} {frame:7}  {name:{width}}  {where}'.rstrip()
                   for ub, w, frame, name, where in rows)
    if limit is not None:
        out.append(f'over the limit of {limit} bytes' if over else f'within the limit of {limit} bytes')
    for line in out:
        print(line)
    return 1 if over else 0
