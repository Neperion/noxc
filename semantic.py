"""Name resolution for editors: what each name in a source file refers to.

`Analysis(src, path)` resolves every identifier of a file to an `Entity`: a
declaration with a kind (a VS Code semantic token type), a position, and
members (fields, variants, methods, namespace contents). It is the base of
`noxc highlight` (semantic tokens) and of the editor queries in `ide.py`
(go to definition, references, hover, outline, completion, rename).

It works from the syntax tree, not from compilation, so it also works on
code that doesn't type-check yet, and inside generic code:

* declarations are classified by their value (`struct`, `union`, `proc`,
  `proc(...) -> type`, `namespace`, `import(...)`, a type expression, or an
  alias of another declaration); `import`ed files are read the same way;
* bodies are walked with their scopes (parameters, locals, captures), so a
  local variable that shadows a type is a variable;
* `a.b.c` is resolved member by member when `a` names a declaration;
  `.name` without anything before the dot is a union variant (or a field in
  `.{ .x = 1 }`), resolved when only one union has that variant.

A file that doesn't parse (while it is being edited) is retried with the
offending lines blanked out, so most of it can still be analyzed.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re

from . import grammar as G
from .errors import CompileError
from .syntax import ast as A
from .syntax.lexer import LineLexer
from .syntax.parser import parse

LIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'lib')
BUILTIN_TYPES = {t['name'] for t in G.TYPES['integers'] + G.TYPES['floats']} | set(G.HIGHLIGHT['extra_types']) \
    | {'namespace'}       # a keyword too: `namespace { ... }`
TYPE_KINDS = ('type', 'struct', 'enum', 'typeParameter')
OPERAND_END = {')', ']', '}', '*', '&', '?'}      # symbols after which `.` is member access
VALUE_KINDS = ('variable', 'parameter', 'property')


@dataclasses.dataclass(eq=False)
class Entity:
    kind: str                       # VS Code semantic token type: struct, function, variable, ...
    name: str = ''
    file: str | None = None         # where it is declared (None: builtin)
    line: int = 0                   # 1-based position of the declared name
    col: int = 0
    members: dict = dataclasses.field(default_factory=dict)
    local: bool = False             # a local variable or parameter (no semantic color)
    static: bool = False            # `static x: T = v` (a global that changes)
    node: object = None             # alias target, resolved lazily
    scope: dict | None = None
    aliased: 'Entity | None' = None  # what an alias resolved to
    type_node: object = None        # values: their declared type (resolved lazily in type_scope)
    type_scope: dict | None = None
    vtype: 'Entity | None' = None   # values: the type entity, once known
    self_type: 'Entity | None' = None
    receiver: bool = False          # the first parameter of a method, of type Self, *Self, ?Self, ...

    @property
    def is_value(self) -> bool:
        return self.kind in VALUE_KINDS

    @property
    def is_constant(self) -> bool:
        """A top-level or namespace value that isn't `static`: it never changes."""
        return self.kind == 'variable' and not self.local and not self.static


def is_import(node) -> bool:
    """`import("...")` with a literal path."""
    return (isinstance(node, A.Call) and isinstance(node.func, A.Name) and node.func.name == 'import'
            and bool(node.args) and isinstance(node.args[0], A.StrLit))


def name_pos(lines: list[str], line: int, col: int, name: str) -> int:
    """The column of `name` at or after `col` (`using x`, `Type.x`)."""
    text = lines[line - 1] if 0 < line <= len(lines) else ''
    k = text.find(name, col - 1)
    return k + 1 if k >= 0 else col


class Analysis:
    def __init__(self, src: str, path: str):
        self.path = os.path.abspath(path)
        self.sources: dict[str, list[str]] = {self.path: src.split('\n')}
        self.modules: dict[str, dict] = {}
        self.exports: dict[str, set] = {}       # file -> the names its `export { ... }` lists
        self.loading: dict[str, list] = {}      # file being read -> imports of it to fill in when done
        self.variants: dict[str, list[Entity]] = {}   # union variants and fields by name
        self.fields: dict[str, list[Entity]] = {}
        self.table: dict = {}
        self.parents: dict[int, dict] = {}            # id(namespace table) -> enclosing table
        self.type_members: dict[str, Entity] = {}     # what every type has: `T.size`, `with T: type { T.f := }`
        self.modules[self.path] = self.table
        self.module = parse_leniently(src, self.path)
        self.declare_all(self.module.body, self.table, self.path)
        self.occ: dict[tuple[int, int], Entity | None] = {}   # (line, col) -> entity (None: unknown)
        self.decl_sites: set[tuple[int, int]] = set()
        self.walker = Scopes(self)
        self.walker.module(self.module.body)
        self.tokens = []
        for row, line in enumerate(self.sources[self.path], 1):
            try:
                self.tokens += flatten(LineLexer(line, self.path, row).tokenize())
            except CompileError:
                continue
        self.resolve_tokens()

    # ------------------------------------------------------------ declarations
    def entity(self, kind, name, path, pos, **kw) -> Entity:
        if pos is None:
            return Entity(kind, name, **kw)
        col = name_pos(self.sources.get(path, []), pos.line, pos.col, name)
        return Entity(kind, name, path, pos.line, col, **kw)

    def load_module(self, path: str) -> dict:
        path = os.path.abspath(path)
        if path in self.modules:
            return self.modules[path]
        table: dict = {}
        self.modules[path] = table               # before parsing: import cycles
        try:
            with open(path, encoding='utf-8') as f:
                src = f.read()
        except OSError:
            return table
        self.sources[path] = src.split('\n')
        body = parse_leniently(src, path).body
        self.exports[path] = {n.name for s in body if isinstance(s, A.Export) for n in s.names if isinstance(n, A.Name)}
        self.loading[path] = []
        self.declare_all(body, table, path)
        # imports made while this file was loading (an import cycle, as std
        # and its prelude): they get its names now that they are all known
        for waiting in self.loading.pop(path):
            waiting.update(self.exported(path))
        return table

    def exported(self, path: str) -> dict:
        """What `import` of a file gives: only the names its `export { ... }` lists."""
        table = self.load_module(path)
        names = self.exports.get(os.path.abspath(path), set())
        result = {n: e for n, e in table.items() if n in names}
        if os.path.abspath(path) in self.loading:
            self.loading[os.path.abspath(path)].append(result)
        return result

    def declare_all(self, stmts, table: dict, path: str, params=frozenset()):
        attached = []
        for s in stmts:
            if isinstance(s, A.With):
                names = {it.target.name for it in s.items if isinstance(it, A.Decl) and isinstance(it.target, A.Name)}
                self.declare_all(s.body.stmts if isinstance(s.body, A.Block) else [s.body], table, path,
                                 params | names)
            elif isinstance(s, A.Decl) and isinstance(s.target, A.Name):
                table[s.target.name] = self.classify(s, table, path)
            elif isinstance(s, A.Decl) and isinstance(s.target, A.Member):
                attached.append(s)
        for s in attached:                         # Type.name := ... / List(T).name := ...
            owner = s.target.target
            if isinstance(owner, A.Name) and owner.name in params:
                # `with T: type { T.name := ... }` (or, in lib/builtin.nox, `T.size: int;`): every type's
                m = self.classify(s, table, path)
                m.kind = 'method' if m.kind == 'function' else 'property' if s.value is None else m.kind
                m.name = s.target.name
                m.col = name_pos(self.sources.get(path, []), s.target.pos.line, s.target.pos.col + 1, m.name)
                m.line = s.target.pos.line
                self.type_members.setdefault(m.name, m)
                continue
            if isinstance(owner, A.Call):
                owner = owner.func
            e = self.resolve(owner, table)
            if e is not None:
                m = self.classify(s, table, path)
                if m.kind == 'function':
                    m.kind = 'method'
                m.name = s.target.name
                m.col = name_pos(self.sources.get(path, []), s.target.pos.line, s.target.pos.col + 1, m.name)
                m.line = s.target.pos.line
                e.members[s.target.name] = m
        for s in stmts:                            # `using std.prelude;`: its names, here
            if isinstance(s, A.Using):
                ns = self.resolve(s.value, table, path=path)
                if ns is not None:
                    for name, member in ns.members.items():
                        table.setdefault(name, member)

    def classify(self, d: A.Decl, table: dict, path: str) -> Entity:
        name = d.target.name if isinstance(d.target, (A.Name, A.Member)) else ''
        pos = d.target.pos
        v = d.value
        new = lambda kind, **kw: self.entity(kind, name, path, pos, **kw)
        if v is None:
            if isinstance(d.type, A.ProcLit):
                return new('function')                  # extern f: proc(...) -> R; (and the compiler's)
            if isinstance(d.type, A.Name) and d.type.name == 'type':
                return new('type')
            return new('variable', type_node=d.type, type_scope=table, static=d.is_static)
        if isinstance(v, A.StructType):
            return new('struct', members=self.member_entities(v.fields, 'property', path, self.fields, table))
        if isinstance(v, A.UnionType):
            return new('enum', members=self.member_entities(v.variants, 'enumMember', path, self.variants, table))
        if isinstance(v, A.ProcLit):
            if ret_name(v) != 'type':
                return new('function')
            # a type function: its members are those of the struct or union it returns
            members: dict = {}
            for r in walk(v.body):
                if isinstance(r, A.Return) and isinstance(r.value, (A.StructType, A.UnionType)):
                    items = r.value.fields if isinstance(r.value, A.StructType) else r.value.variants
                    kind = 'property' if isinstance(r.value, A.StructType) else 'enumMember'
                    members.update(self.member_entities(items, kind, path,
                                                        self.fields if kind == 'property' else self.variants, table))
            return new('type', members=members)
        if isinstance(v, A.NamespaceLit):
            members: dict = {}
            self.parents[id(members)] = table
            self.declare_all(v.body, members, path)
            return new('namespace', members=members)
        if is_import(v):
            return new('namespace', members=self.import_table(v.args[0].value, path))
        if isinstance(v, (A.PtrType, A.ManyPtrType, A.SliceType, A.ArrayType, A.OptType)):
            return new('type')
        if isinstance(v, (A.Name, A.Member, A.Call)):
            return new('alias', node=v, scope=table, type_node=d.type, type_scope=table)
        return new('variable', type_node=d.type or literal_type(v), type_scope=table, static=d.is_static)

    def member_entities(self, items, kind, path, index, table) -> dict:
        out = {}
        for x in items:
            e = self.entity(kind, x.name, path, x.pos, type_node=getattr(x, 'type', None), type_scope=table)
            out[x.name] = e
            index.setdefault(x.name, []).append(e)
        return out

    # ------------------------------------------------------------ types of values
    def value_type(self, e: Entity) -> Entity | None:
        """The type of a variable, parameter or field, when its declaration says it."""
        if e.vtype is not None:
            return e.vtype
        if e.aliased is not None and e.aliased.is_value:
            e.vtype = self.value_type(e.aliased)
        elif e.type_node is not None and e.type_scope is not None:
            e.vtype = self.type_of_node(e.type_node, lambda n: self.resolve(n, e.type_scope), e.self_type)
        return e.vtype

    @staticmethod
    def type_of_node(node, resolve, self_type) -> Entity | None:
        while isinstance(node, (A.PtrType, A.OptType)):
            node = node.elem
        if isinstance(node, A.Name) and node.name == 'Self':
            return self_type
        t = resolve(node) if isinstance(node, (A.Name, A.Member, A.Call)) else None
        return t if t is not None and t.kind in ('struct', 'enum', 'type') else None

    def members_of(self, e: Entity | None) -> dict:
        """What `e.` can be followed by. A type also has what every type
        has (`T.size`, the methods of `with T: type` blocks), and so has a
        type parameter (`T: type`), whose type is known only per use."""
        if e is None:
            return {}
        if e.kind == 'typeParameter' or e.is_value and isinstance(e.type_node, A.Name) and e.type_node.name == 'type':
            return self.every_type()
        if e.kind in ('struct', 'enum', 'type'):
            return {**self.every_type(), **e.members}
        if e.is_value:
            t = self.value_type(e)
            return t.members if t is not None else {}
        return e.members

    def every_type(self) -> dict:
        self.load_module(os.path.join(LIB_DIR, 'builtin.nox'))     # the builtin properties
        return self.type_members

    def import_table(self, name, path: str) -> dict:
        name = name.decode() if isinstance(name, bytes) else name
        if name in ('builtin', 'builtin.nox'):        # the compiler's procedures and lib/builtin.nox
            return dict(self.exported(os.path.join(LIB_DIR, 'builtin.nox')))
        if name in ('c', 'c.nox'):                    # C's types (grammar/backend.json)
            return {n: Entity('type', n) for n in G.C_TYPES}
        if name.endswith('.h'):                       # a C header: its Nox translation
            return self.c_header_table(name, path)
        if not name.endswith('.nox'):
            name += '.nox'
        for d in (os.path.dirname(path), LIB_DIR):
            p = os.path.join(d, name)
            if os.path.exists(p):
                return self.exported(p)
        return {}

    def c_header_table(self, name: str, path: str) -> dict:
        """The names of a C header (bootstrap/noxc/cheader.py), for completion and hover;
        nothing if no C compiler can read it."""
        from . import cheader, target
        try:
            tgt = target.resolve()
            local = os.path.join(os.path.dirname(os.path.abspath(path)), name)
            local = local if os.path.isfile(local) else None
            include = '"' + local.replace('\\', '/') + '"' if local else f'<{name}>'
            if tgt.cc is None:
                return {}
            src, _ = cheader.import_header(tgt.cc, include, local, tgt)
        except Exception:                             # an editor query must not fail on a header
            return {}
        import hashlib
        import tempfile
        cache = os.path.join(tempfile.gettempdir(), 'noxc-headers',
                             hashlib.sha1(src.encode()).hexdigest() + '.nox')
        try:
            if not os.path.exists(cache):
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                with open(cache, 'w', encoding='utf-8') as f:
                    f.write(src)
        except OSError:
            return {}
        return self.exported(cache)

    def resolve(self, node, table: dict, depth: int = 0, path: str | None = None) -> Entity | None:
        """The entity an expression names (`std.mem.Allocator`, `List(i32)`,
        `import("std").math`); `path` is the file it is written in."""
        if depth > 20:
            return None
        if is_import(node):
            return self.module_entity(node, path or self.path)
        if isinstance(node, A.Name):
            if node.name in BUILTIN_TYPES:
                return Entity('type', node.name)
            while table is not None and node.name not in table:
                table = self.parents.get(id(table))     # a namespace sees its enclosing declarations
            return self.settle(table.get(node.name), depth) if table is not None else None
        if isinstance(node, A.Member):
            base = self.resolve(node.target, table, depth + 1, path)
            return self.settle(base.members.get(node.name), depth) if base is not None else None
        if isinstance(node, A.Call):
            f = self.resolve(node.func, table, depth + 1, path)
            return f if f is not None and f.kind == 'type' else None     # List(i32): List's members
        return None

    def module_entity(self, node: A.Call, path: str) -> Entity:
        """The namespace `import("...")` gives, wherever it is written."""
        return Entity('namespace', members=self.import_table(node.args[0].value, path))

    def settle(self, e: Entity | None, depth: int = 0) -> Entity | None:
        """Resolves an alias (`Result := std.Result`) to the kind of its target."""
        if e is not None and e.kind == 'alias':
            target = self.resolve(e.node, e.scope, depth + 1, e.file)
            e.kind = target.kind if target else 'variable'
            e.members = target.members if target else {}
            e.aliased = target
            e.node = e.scope = None
        return e

    # ------------------------------------------------------------ tokens
    def resolve_tokens(self):
        """Resolves the names the scoped walk can't see: members (`a.b`) and
        `.variant` literals."""
        toks = self.tokens
        for i, t in enumerate(toks):
            if t.kind != 'IDENT' or (t.pos.line, t.pos.col) in self.occ:
                continue
            prev = toks[i - 1] if i > 0 else None
            if prev is None or not prev.is_('SYMBOL', '.') or prev.pos.line != t.pos.line:
                continue
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            before = toks[i - 2] if i > 1 else None
            if before is not None and before.kind == 'KEYWORD' and t.value in G.MODIFIERS.get(before.value, ()):
                self.occ[(t.pos.line, t.pos.col)] = Entity('modifier', t.value)     # struct.packed
                continue
            if before is not None and before.pos.line == t.pos.line and (
                    before.kind in ('IDENT', 'STRING', 'CHAR') or
                    before.kind == 'SYMBOL' and before.value in OPERAND_END):
                self.occ[(t.pos.line, t.pos.col)] = self.member_entity(i)
            else:
                index = self.fields if nxt is not None and nxt.is_('SYMBOL', '=') else self.variants
                found = index.get(t.value, [])
                self.occ[(t.pos.line, t.pos.col)] = found[0] if len(found) == 1 else \
                    Entity('property' if index is self.fields else 'enumMember', t.value)

    def member_entity(self, i) -> Entity:
        """`a.b.c`: the entity of the name at token i, through the names before it."""
        toks = self.tokens
        chain = [toks[i]]
        k = i - 1
        while k >= 1 and toks[k].is_('SYMBOL', '.') and toks[k - 1].kind == 'IDENT':
            chain.insert(0, toks[k - 1])
            k -= 2
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        name = toks[i].value
        if self.declares_proc(i):
            fallback = 'method'                    # Type.name := proc / List(T).name := proc
        else:
            fallback = 'method' if nxt is not None and nxt.is_('SYMBOL', '(') else 'property'
        e = None
        if len(chain) == 1 and k >= 1 and toks[k].is_('SYMBOL', '.'):
            k -= 1                                 # the token before the dot: `)`, `&`, `*`, `?`
        if len(chain) > 1 and not (k >= 1 and toks[k].is_('SYMBOL', '.') and not toks[k - 1].is_('SYMBOL', ')')):
            # `a.b.c`, or `f(x).b.c` whose `b` is already resolved
            e = self.occ.get((chain[0].pos.line, chain[0].pos.col))
        elif len(chain) == 1 and k >= 0 and (toks[k].is_('SYMBOL', '&') or toks[k].is_('SYMBOL', '*')
                                             or toks[k].is_('SYMBOL', '?')):
            # `x mut&.f`, `p*.f`, `o?.f`: the members of x's type
            j = k
            while j >= 0 and (toks[j].kind == 'SYMBOL' and toks[j].value in ('&', '*', '?')
                              or toks[j].is_('KEYWORD', 'mut')):
                j -= 1
            if j >= 0 and toks[j].kind == 'IDENT' and toks[j].pos.line == toks[i].pos.line:
                chain = [toks[j], toks[i]]
                e = self.occ.get((toks[j].pos.line, toks[j].pos.col))
        elif len(chain) == 1 and k >= 0 and toks[k].is_('SYMBOL', ')'):
            # `List(T).name`: the members of what is called
            depth, j = 0, k
            while j >= 0:
                if toks[j].is_('SYMBOL', ')'):
                    depth += 1
                elif toks[j].is_('SYMBOL', '('):
                    depth -= 1
                    if depth == 0:
                        break
                j -= 1
            if j >= 1 and toks[j - 1].is_('IDENT', 'import') and k == j + 2 and toks[j + 1].kind == 'STRING':
                # `import("std").math`: the members of the module
                chain = [toks[j - 1], toks[i]]
                e = Entity('namespace', members=self.import_table(toks[j + 1].value, self.path))
            elif j >= 1 and toks[j - 1].kind == 'IDENT':
                f = self.occ.get((toks[j - 1].pos.line, toks[j - 1].pos.col))
                if f is not None and f.kind == 'type':
                    chain = [toks[j - 1], toks[i]]
                    e = f
        if e is not None:
            e = self.settle(e)                     # `is := std.is`: the namespace it names
            for tok in chain[1:-1]:
                if e is None:
                    break
                e = self.settle(self.members_of(e).get(tok.value))
            m = self.settle(self.members_of(e).get(name))
            if m is not None:
                return m
        return Entity(fallback, name)

    def declares_proc(self, i) -> bool:
        """Is token i the name in `name := proc` (`:=` is two tokens)?"""
        t = self.tokens[i + 1:i + 4]
        return len(t) == 3 and t[0].is_('SYMBOL', ':') and t[1].is_('SYMBOL', '=') and t[2].is_('KEYWORD', 'proc')

    def entity_at(self, line: int, col: int) -> tuple[Entity | None, object]:
        """The entity of the identifier covering a 1-based (line, col), and its token."""
        for t in self.tokens:
            if t.kind == 'IDENT' and t.pos.line == line and t.pos.col <= col <= t.pos.col + len(t.value):
                return self.occ.get((t.pos.line, t.pos.col)), t
        return None, None

    def occurrences(self, target: Entity) -> list:
        """Identifier tokens of this file that refer to `target`."""
        return [t for t in self.tokens if t.kind == 'IDENT' and self.same(self.occ.get((t.pos.line, t.pos.col)), target)]

    @staticmethod
    def same(a: Entity | None, b: Entity | None) -> bool:
        return a is not None and b is not None and (a is b or (a.file is not None and a.file == b.file and
                                                               (a.line, a.col) == (b.line, b.col)))

    # ------------------------------------------------------------ semantic tokens
    def semantic_tokens(self) -> list:
        """[line (0-based), column, length (UTF-16), kind, modifiers] per name."""
        lines = self.sources[self.path]
        out = []
        for t in self.tokens:
            if t.kind != 'IDENT':
                continue
            key = (t.pos.line, t.pos.col)
            e = self.occ.get(key)
            if e is None:
                if t.value not in BUILTIN_TYPES:
                    continue
                kind, mods = 'type', ['defaultLibrary']
            else:
                kind, mods = e.kind, []
                if e.local and kind == 'variable':
                    if key not in self.decl_sites:
                        continue                   # plain local variables keep the grammar's color
                if key in self.decl_sites:
                    mods.append('declaration')
                if e.is_constant:
                    mods.append('readonly')        # constants (top level and in namespaces)
                if e.file is None and kind in ('type', 'function'):     # `u8`, `import`
                    mods.append('defaultLibrary')
                if kind == 'alias':
                    kind = 'variable'
                if e.receiver:
                    kind = 'selfParameter'         # a parameter themes color like Python's `self`
            line = lines[t.pos.line - 1]
            out.append([t.pos.line - 1, utf16_len(line[:t.pos.col - 1]), utf16_len(t.value), kind, sorted(mods)])
        return out


class Scopes:
    """Walks a module with its scopes, recording in `analysis.occ` what each
    name refers to."""

    def __init__(self, an: Analysis):
        self.an = an
        self.stack: list[dict] = [an.table]
        self.self_type: Entity | None = None     # the type of `Self` (in Type.method := ...)
        self.method = None                # the procedure of `Type.method := proc(...)` being walked
        self.locals: list[tuple[Entity, int, int]] = []   # (local, first line, last line of its scope)
        self.extent = (0, 0)              # lines of the top-level declaration being walked

    def lookup(self, name):
        for sc in reversed(self.stack):
            if name in sc:
                return self.an.settle(sc[name])
        if name in BUILTIN_TYPES:
            return Entity('type', name)
        if name == 'import':
            return Entity('function', name)
        return None

    def push(self, sc=None):
        self.stack.append({} if sc is None else sc)

    def pop(self):
        self.stack.pop()

    def use(self, pos, name, decl=False):
        """A use (or the declaration) of `name` at `pos`."""
        if pos is None:
            return
        key = (pos.line, pos.col)
        self.an.occ[key] = self.lookup(name)
        if decl:
            self.an.decl_sites.add(key)

    def define(self, name, kind, pos, local=True, type_node=None, **kw) -> Entity:
        e = self.an.entity(kind, name, self.an.path, pos, local=local, **kw)
        e.vtype = self.type_of(type_node)
        self.stack[-1][name] = e
        self.locals.append((e, *self.extent))
        if pos is not None:
            self.an.occ[(e.line, e.col)] = e
            self.an.decl_sites.add((e.line, e.col))
        return e

    def is_receiver_type(self, node) -> bool:
        """`Self`, `*Self`, `*mut Self`, `?Self`, ... or the same through the
        type's own name (`T` in `with T: type { T.f := proc(x: *T) }`)."""
        while isinstance(node, (A.PtrType, A.OptType)):
            node = node.elem
        if isinstance(node, A.Name) and node.name == 'Self':
            return True
        if isinstance(node, A.Call):
            node = node.func
        return isinstance(node, A.Name) and self.self_type is not None and self.resolve(node) is self.self_type

    def type_of(self, node) -> Entity | None:
        return Analysis.type_of_node(node, self.resolve, self.self_type) if node is not None else None

    # ---- declarations and statements
    def module(self, body):
        starts = [s.pos.line for s in body] + [len(self.an.sources[self.an.path]) + 1]
        for s, nxt in zip(body, starts[1:]):
            self.extent = (s.pos.line, nxt - 1)
            if isinstance(s, A.With):
                self.generic_block(s)
            else:
                self.stmt(s, top=True)

    def generic_block(self, w: A.With):
        self.push()
        for it in w.items:
            if isinstance(it, A.Decl) and isinstance(it.target, A.Name):
                self.define(it.target.name, 'typeParameter', it.target.pos, local=False)
                self.expr(it.type)
        for s in (w.body.stmts if isinstance(w.body, A.Block) else [w.body]):
            if isinstance(s, A.With):
                self.generic_block(s)
            else:
                self.stmt(s, top=True)
        self.pop()

    def declare_local(self, d: A.Decl):
        e = self.an.classify(d, self.stack[-1], self.an.path)
        if e.kind == 'alias':                      # `a := std.heap.c_allocator`: resolve it now
            target = self.resolve(e.node)
            # a copy of a value (`x := n` with `n` a parameter or a field) is a variable
            e.kind = target.kind if target is not None and target.kind not in VALUE_KINDS else 'variable'
            e.members = target.members if target is not None else {}
            e.aliased, e.node, e.scope = target, None, None
        e.local = e.kind == 'variable'
        self.locals.append((e, *self.extent))
        if e.local:
            e.vtype = self.type_of(d.type or literal_type(d.value)) or \
                (self.an.value_type(e.aliased) if e.aliased is not None and e.aliased.is_value else None)
        self.stack[-1][d.target.name] = e

    def resolve(self, node):
        """Like Analysis.resolve, but through the current scopes."""
        if is_import(node):
            return self.an.module_entity(node, self.an.path)
        if isinstance(node, A.Name):
            return self.lookup(node.name)
        if isinstance(node, A.Member):
            base = self.resolve(node.target)
            return self.an.settle(base.members.get(node.name)) if base is not None else None
        if isinstance(node, A.Call):
            f = self.resolve(node.func)
            return f if f is not None and f.kind == 'type' else None
        return None

    def stmt(self, s, top=False):
        if s is None:
            return
        if isinstance(s, A.Decl):
            self.expr(s.type)
            if isinstance(s.target, A.Name):
                if top:
                    self.use(s.target.pos, s.target.name, decl=True)
                    if isinstance(s.value, A.NamespaceLit):
                        e = self.lookup(s.target.name)
                        self.namespace(s.value, e.members if e is not None else None)
                    else:
                        self.expr(s.value)
                else:
                    # the value first: in `x := x + 1` the `x` on the right is the outer one;
                    # types and procedures may refer to themselves
                    recursive = isinstance(s.value, (A.ProcLit, A.StructType, A.UnionType))
                    if recursive:
                        self.declare_local(s)
                    self.expr(s.value)
                    if not recursive:
                        self.declare_local(s)
                    self.use(s.target.pos, s.target.name, decl=True)
            else:
                self.expr(s.target)
                saved = self.self_type
                if isinstance(s.target, A.Member):     # Type.method := proc(self: Self)
                    owner = s.target.target
                    self.self_type = self.resolve(owner.func if isinstance(owner, A.Call) else owner)
                    self.an.decl_sites.add((s.target.pos.line, s.target.pos.col + 1))
                saved_method, self.method = self.method, s.value if isinstance(s.target, A.Member) else None
                self.expr(s.value)
                self.self_type, self.method = saved, saved_method
        elif isinstance(s, A.Assign) and isinstance(s.target, A.TupleLit):
            self.expr(s.value)
            for el in s.target.elems:
                if isinstance(el, A.Decl) and isinstance(el.target, A.Name):
                    self.expr(el.type)
                    self.define(el.target.name, 'variable', el.target.pos, type_node=el.type)
                else:
                    self.expr(el)
        elif isinstance(s, A.Block):
            self.push()
            for x in s.stmts:
                self.stmt(x)
            self.pop()
        elif isinstance(s, (A.If, A.While)):
            self.push()
            self.condition(s.cond)
            self.stmt(s.then if isinstance(s, A.If) else s.body)
            self.pop()
            if isinstance(s, A.If):
                self.stmt(s.else_)
        elif isinstance(s, A.For):
            self.push()
            for it in s.items:
                self.expr(it.iterable)
                self.expr(it.step)
                self.expr(it.capture_type)
                for name in (it.capture if isinstance(it.capture, list) else [it.capture]):
                    if isinstance(name, str):
                        self.define(name, 'variable', it.pos)
                    elif isinstance(name, A.Name):     # `for n in`: assigns an existing `n`
                        self.expr(name)
            self.stmt(s.body)
            self.pop()
        elif isinstance(s, A.Switch):
            self.expr(s.subject)
            for arm in s.arms:
                self.push()
                for p in arm.patterns:
                    self.expr(p)
                self.capture(arm.capture)
                self.stmt(arm.body)
                self.pop()
        elif isinstance(s, A.With):
            self.push()
            for it in s.items:
                self.stmt(it)
            self.stmt(s.body)
            self.pop()
        elif isinstance(s, A.ExprStmt):
            self.expr(s.expr)
        else:
            for c in children(s):
                if isinstance(c, A.Block) or type(c).__name__ in STATEMENTS:
                    self.stmt(c)
                else:
                    self.expr(c)

    def condition(self, cond):
        if isinstance(cond, A.Bind):
            self.expr(cond.value)
            self.capture(cond.capture)
        else:
            self.expr(cond)

    def capture(self, cap):
        if isinstance(cap, A.Decl) and isinstance(cap.target, A.Name):
            self.expr(cap.type)
            self.define(cap.target.name, 'variable', cap.target.pos, type_node=cap.type)
        elif cap is not None:
            self.expr(cap)

    def namespace(self, ns: A.NamespaceLit, members: dict | None):
        self.push(members if members is not None else {})
        for s in ns.body:
            if isinstance(s, A.With):
                self.generic_block(s)
            else:
                self.stmt(s, top=True)
        self.pop()

    # ---- expressions
    def expr(self, e):
        if e is None:
            return
        if isinstance(e, A.Name):
            self.use(e.pos, e.name)
        elif isinstance(e, A.ProcLit):
            self.push()
            for i, p in enumerate(e.params):
                self.expr(p.type)
                self.expr(p.default)
                if p.name is not None:
                    is_type = isinstance(p.type, A.ComplType) or isinstance(p.type, A.Name) and p.type.name == 'type'
                    pos = p.pos
                    if getattr(p, 'noalias', False):      # `noalias name: T`: the param's position is `noalias`'s
                        line = self.an.sources.get(pos.file, [''] * pos.line)[pos.line - 1]
                        m = re.compile(r'noalias\s+').match(line, pos.col - 1)
                        if m:
                            pos = dataclasses.replace(pos, col=m.end() + 1)
                    d = self.define(p.name, 'typeParameter' if is_type else 'parameter', pos, local=not is_type,
                                    type_node=None if is_type else p.type)
                    d.receiver = i == 0 and e is self.method and self.is_receiver_type(p.type)
            self.expr(e.ret)
            if e.body is not None:
                for s in e.body.stmts:
                    self.stmt(s)
            self.pop()
        elif isinstance(e, (A.StructType, A.UnionType)):
            items = e.fields if isinstance(e, A.StructType) else e.variants
            index = self.an.fields if isinstance(e, A.StructType) else self.an.variants
            for x in items:
                col = name_pos(self.an.sources[self.an.path], x.pos.line, x.pos.col, x.name)
                found = [m for m in index.get(x.name, []) if (m.file, m.line, m.col) == (self.an.path, x.pos.line, col)]
                kind = 'property' if isinstance(e, A.StructType) else 'enumMember'
                self.an.occ[(x.pos.line, col)] = found[0] if found else Entity(kind, x.name, self.an.path, x.pos.line, col)
                self.an.decl_sites.add((x.pos.line, col))
                self.expr(getattr(x, 'type', None))
                self.expr(getattr(x, 'default', None) or getattr(x, 'value', None))
        elif isinstance(e, A.NamespaceLit):
            self.namespace(e, None)
        elif isinstance(e, A.Bind):
            self.expr(e.value)
            self.capture(e.capture)
        else:
            for c in children(e):
                self.expr(c)


STATEMENTS = {'Decl', 'Assign', 'Block', 'If', 'While', 'For', 'Switch', 'With', 'ExprStmt',
              'Return', 'Break', 'Continue', 'Defer', 'Using', 'Export'}


def literal_type(value):
    """The type named by a literal value: `Point{ ... }` is a Point."""
    return value.type if isinstance(value, A.TypedLit) else None


def walk(node):
    """Every node below `node`."""
    for c in children(node):
        yield c
        yield from walk(c)


def ret_name(proc: A.ProcLit):
    return proc.ret.name if isinstance(proc.ret, A.Name) else None


def children(node):
    """The child nodes of an AST node (statements, expressions, blocks)."""
    if not dataclasses.is_dataclass(node):
        return
    for f in dataclasses.fields(node):
        if f.metadata.get('skip'):
            continue
        v = getattr(node, f.name)
        if isinstance(v, list):
            for x in v:
                if is_node(x):
                    yield x
        elif is_node(v):
            yield v


def is_node(x) -> bool:
    return dataclasses.is_dataclass(x) and not isinstance(x, type)


def flatten(toks):
    """Tokens, with those inside f-string interpolations spliced in."""
    out = []
    for t in toks:
        if t.kind == 'FSTRING':
            for part in t.value:
                if not isinstance(part, (bytes, str)):
                    out += flatten([x for x in part.tokens if x.kind != 'EOF'])
        else:
            out.append(t)
    return out


def utf16_len(s: str) -> int:
    return len(s.encode('utf-16-le')) // 2


def parse_leniently(src: str, path: str) -> A.Module:
    """Parses `src`; while it has a syntax error, blanks out the line (among
    the error's line and the two before it) whose removal gets the parse
    furthest, so a half-typed line costs only that line."""
    return repair(src, path)[0] or A.Module(path, [])


def repair(src: str, path: str) -> tuple[A.Module | None, list[CompileError], list[int]]:
    """Line by line recovery from syntax errors: the module parsed once the
    lines that don't parse are blanked out (None if that never works), the
    syntax errors met on the way (one per blanked line), and the 1-based
    numbers of the blanked lines."""
    lines = src.split('\n')
    errors: list[CompileError] = []
    blanked: list[int] = []

    def attempt(ls):
        try:
            return parse('\n'.join(ls), path), None
        except CompileError as e:
            return None, e

    def line_of(e):
        return e.pos.line if e is not None and e.pos is not None else 0

    module, err = attempt(lines)
    for _ in range(50):
        if module is not None:
            break
        if not any(line_of(x) == line_of(err) for x in errors):
            errors.append(err)
        best = None
        at = line_of(err)
        for row in range(at - 1, at - 4, -1):
            if 0 <= row < len(lines) and lines[row].strip():
                trial = lines[:row] + [''] + lines[row + 1:]
                m, e = attempt(trial)
                reach = len(lines) + 1 if m is not None else line_of(e)
                if best is None or reach > best[3]:
                    best = (trial, m, e, reach, row + 1)
                if m is not None:
                    break
        if best is None:
            break
        lines, module, err = best[0], best[1], best[2]
        blanked.append(best[4])
    return module, errors, blanked


def highlight_json(src: str, path: str) -> str:
    return json.dumps(Analysis(src, path).semantic_tokens())
