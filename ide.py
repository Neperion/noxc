"""Editor queries on top of `semantic.Analysis`, for the VS Code extension.

    python -m noxc ide ACTION -o FILE [--line L --col C] [--name NEW] < source

reads the (possibly unsaved) source from stdin and prints JSON. Positions
are 0-based lines and UTF-16 columns, as in VS Code. Actions:

    definition   where the name under the cursor is declared
    references   every use of it in the file (and its declaration)
    hover        its kind, its type (from a check compile: variables,
                 parameters and fields, inferred types included), its
                 declaration line and the `//` comments above it
    symbols      the outline of the file
    complete     names that fit at the cursor (members after `a.`)
    rename       the edits renaming it, or why it can't be renamed
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

from . import grammar as G
from .syntax import ast as A
from .sema import types as T
from .semantic import BUILTIN_TYPES, Analysis, Entity, is_import, utf16_len

KIND_NAMES = {
    'namespace': 'namespace', 'type': 'type', 'struct': 'struct', 'enum': 'union',
    'typeParameter': 'type parameter', 'function': 'procedure', 'method': 'method',
    'property': 'field', 'enumMember': 'variant', 'variable': 'variable', 'parameter': 'parameter',
    'constant': 'constant',
}


def icon(e: Entity | None) -> str:
    """The kind an editor draws an icon for: constants apart from variables."""
    if e is None:
        return 'variable'
    return 'constant' if e.is_constant else e.kind


def type_text(t) -> str:
    return str(t)


class Ide:
    def __init__(self, src: str, path: str):
        self.src = src
        self.an = Analysis(src, path)
        self.lines = self.an.sources[self.an.path]
        self._compiled = None
        self._builtins = None
        self.errors: list = []

    def compiled(self) -> tuple[dict, object]:
        """What the compiler knows about the names of the program: a check
        compile (going on after errors, lines that don't parse set aside)
        that records, at each name, what it resolved to
        (`Compiler.note_hover`). Computed once; its errors are `self.errors`."""
        if self._compiled is None:
            from .__main__ import check_errors
            self.errors, comp = check_errors(self.src, self.an.path, setup=self.prepare)
            self._compiled = comp.hover, comp
        return self._compiled

    def prepare(self, comp, src):
        """Makes `comp` record what each name of this file is (`comp.hover`),
        declarations of locals included; returns what undoes it."""
        from .sema.values import Scope
        comp.hover = {}
        comp.lint_only = os.path.abspath(self.an.path)
        here = os.path.abspath(self.an.path)
        lines = src.split('\n')

        def on_define(sym):                    # declarations: parameters, locals, captures
            if sym.kind == 'var' and sym.pos is not None and os.path.abspath(sym.pos.file) == here:
                text = lines[sym.pos.line - 1] if 0 < sym.pos.line <= len(lines) else ''
                col = text.find(sym.name, sym.pos.col - 1)
                if col >= 0:
                    comp.hover.setdefault((sym.pos.file, sym.pos.line, col + 1), (sym.name, 'sym', sym, None))
        Scope.on_define = on_define

        def done():
            Scope.on_define = None
        return done

    def diagnostics(self) -> list[dict]:
        """The errors and warnings of the file, as `noxc diagnostics` gives them."""
        from .__main__ import diagnostics_json
        _, comp = self.compiled()
        return diagnostics_json(self.errors, comp, self.src, self.an.path)

    def compiled_at(self, line0, col0):
        """The compiler's record of the name under the cursor: (name, kind,
        what, value), or None where the compiler didn't go (a generic never
        used, code after a syntax error)."""
        col = self.to_col(line0, col0)
        info, _ = self.compiled()
        here = os.path.abspath(self.an.path)
        for (f, ln, c), entry in info.items():
            if ln == line0 + 1 and c <= col < c + len(entry[0]) and os.path.abspath(f) == here:
                return entry
        return None

    # ---- what the compiler found: where it is declared, what it is
    def origin(self, entry, depth=0):
        """Where what a recorded name stands for is declared, as (file, line,
        col, name): the declaration itself, past any alias (`List :=
        std.List` leads to `List` in std/list.nox)."""
        from .codegen.context import ModuleVal
        name, kind, what, _ = entry
        if kind in ('field', 'variant'):
            p = what.pos
            return (p.file, p.line, p.col, what.name) if p is not None else None
        if kind == 'generic':
            return self.decl_name(what.decl)
        if kind == 'property':
            return self.builtin_property(name)
        sym = what
        val = sym.value if sym.kind == 'const' else None
        if isinstance(val, ModuleVal) and val.scope.module:
            return (val.scope.module, 1, 1, '')
        node = sym.node
        if isinstance(node, A.Decl) and node.value is not None and depth < 20:
            tail = self.alias_tail(node.value)
            if tail is not None:
                info, _ = self.compiled()
                nxt = info.get((tail.file, tail.line, tail.col))
                if nxt is not None and nxt[2] is not sym:
                    found = self.origin(nxt, depth + 1)
                    if found is not None:
                        return found
        if isinstance(node, A.Decl):
            return self.decl_name(node)
        if sym.pos is not None:
            p = sym.pos
            lines = self.source_lines(p.file)       # a position at the `:=` after the name: the name's
            text = lines[p.line - 1] if 0 < p.line <= len(lines) else ''
            m = re.search(rf'\b{re.escape(sym.name)}\s*:?$', text[:p.col - 1])
            col = m.start() + 1 if m else p.col
            return (p.file, p.line, col, sym.name)
        return self.builtin_decl(sym.name)

    @staticmethod
    def alias_tail(node):
        """The position of the last name of `a.b.c` or `import("x").y`, when
        that is the whole value (an alias), else None."""
        if isinstance(node, A.Name):
            return node.pos
        if isinstance(node, A.Member) and isinstance(node.name, str):
            t = node.target
            while isinstance(t, A.Member):
                t = t.target
            if isinstance(t, A.Name) or (isinstance(t, A.Call) and is_import(t)):
                p = node.pos
                return type(p)(p.file, p.line, p.col + 1)
        return None

    @staticmethod
    def decl_name(d: A.Decl):
        t = d.target
        if isinstance(t, A.Name):
            return (t.pos.file, t.pos.line, t.pos.col, t.name)
        if isinstance(t, A.Member):
            p = t.pos
            return (p.file, p.line, p.col + 1, t.name)
        return (d.pos.file, d.pos.line, d.pos.col, '')

    def builtin_decl(self, name):
        """A name the compiler provides, where lib/builtin.nox declares it."""
        decls = self.builtin_decls()
        return decls['names'].get(name)

    def builtin_property(self, name):
        return self.builtin_decls()['properties'].get(name)

    def builtin_decls(self) -> dict:
        """The declarations of lib/builtin.nox without a value: what the
        compiler provides, by name ('names': procedures and types,
        'properties': `with T: type { T.size: usize; }`)."""
        if self._builtins is not None:
            return self._builtins
        from .syntax.parser import parse
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'lib', 'builtin.nox')
        out = {'names': {}, 'properties': {}}
        try:
            with open(path, encoding='utf-8') as f:
                src = f.read()
            self.an.sources.setdefault(path, src.split('\n'))
            mod = parse(src, path)
        except Exception:
            self._builtins = out
            return out

        def scan(stmts):
            for st in stmts:
                if isinstance(st, A.With):
                    scan(st.body.stmts if hasattr(st.body, 'stmts') else st.body)
                elif isinstance(st, A.Decl) and st.value is None:
                    where = self.decl_name(st)
                    key = 'properties' if isinstance(st.target, A.Member) else 'names'
                    out[key].setdefault(where[3], where)
        scan(mod.body)
        self._builtins = out
        return out

    def describe(self, entry):
        """(kind, `name: type = value` text) of a recorded name."""
        from .codegen.context import ModuleVal
        from .sema.values import Intrinsic, NamespaceVal, ProcVal
        name, kind, what, v = entry
        _, comp = self.compiled()
        if kind == 'field':
            return 'field', f'{name}: {type_text(what.type)}'
        if kind == 'variant':
            payload = what.type is not None and what.type is not T.VOID
            return 'variant', f'.{name}' + (f': {type_text(what.type)}' if payload else '')
        if kind == 'generic':
            return 'method', None
        if kind == 'property':
            return 'property', f'{name}{self.value_text(v, comp, name)}'
        sym = what
        if sym.kind == 'var':
            t = comp.settle(sym.type) if sym.type is not None else None
            return ('parameter' if getattr(sym, 'is_param', False) else 'variable'), \
                f'{name}: {type_text(t)}' if t is not None else None
        val = sym.value if sym.kind == 'const' else None
        if isinstance(val, ModuleVal):
            return 'namespace', None
        if isinstance(val, NamespaceVal):
            return 'namespace', None
        if isinstance(val, ProcVal) or sym.kind == 'generic':
            return 'procedure', None
        if isinstance(val, Intrinsic):
            return 'builtin procedure', None
        if isinstance(val, T.Type):
            k = 'struct' if isinstance(val, T.StructT) else 'union' if isinstance(val, T.UnionT) else 'type'
            shown = str(val)
            return k, (f'{name} = {shown}' if shown != name else None)
        if v is None and sym.kind == 'const' and sym.value is not None:
            try:
                v = comp.ct_to_v(sym.value, sym.type, None)
            except Exception:
                v = None
        if v is not None and v.type is not None:
            return 'constant', f'{name}{self.value_text(v, comp, name)}'
        if sym.kind == 'const' and sym.type is not None:
            return 'constant', f'{name}: {type_text(sym.type)}'
        return 'constant', None

    @staticmethod
    def value_text(v, comp, name) -> str:
        """` = value` for a value known at compile time that reads well."""
        from .sema.values import EnumVal, UnionVal
        if v is None or not v.is_ct:
            return f': {type_text(v.type)}' if v is not None and v.type is not None else ''
        c = v.ct
        if isinstance(c, (bool, int, float, bytes, UnionVal, EnumVal)) and not (isinstance(c, bytes) and len(c) > 60):
            text = comp.ct_repr(c) if not isinstance(c, EnumVal) else f'.{c.name}'
            t = f': {type_text(v.type)}' if v.type is not None and not isinstance(c, (UnionVal,)) else ''
            return f'{t} = {text}'
        if isinstance(c, T.Type):
            return f' = {c}'
        return f': {type_text(v.type)}' if v.type is not None else ''

    def hover_of(self, entry):
        kind, text = self.describe(entry)
        loc = self.origin(entry)
        md = f'*{kind}*' + (f' `{text}`' if text else '')
        if loc is not None:
            file, line, _, _ = loc
            lines = self.source_lines(file)
            if file != self.an.path and os.path.abspath(file) != os.path.abspath(self.an.path):
                md += f' — {os.path.basename(file)}:{line}'
            if 0 < line <= len(lines):
                decl = lines[line - 1].strip()
                if decl:
                    md += f'\n```nox\n{decl}\n```'
                docs = self.docs_above(lines, line, decl)
                if docs:
                    md += '\n' + '\n'.join(docs)
        return {'markdown': md}

    def source_lines(self, file) -> list[str]:
        lines = self.an.sources.get(file)
        if lines is None:
            _, comp = self.compiled()
            text = comp.sources.get(file)
            if text is None:
                try:
                    with open(file, encoding='utf-8') as f:
                        text = f.read()
                except OSError:
                    text = ''
            lines = text.split('\n')
            self.an.sources[file] = lines
        return lines

    @staticmethod
    def docs_above(lines, line, decl) -> list[str]:
        docs = []
        k = line - 2
        while k >= 0 and lines[k].strip().startswith('//'):
            docs.insert(0, lines[k].strip()[2:].strip())
            k -= 1
        inline = re.search(r'//\s*(.*)$', decl)
        if inline and not docs:
            docs.append(inline.group(1))
        return docs

    # ---- positions
    def to_col(self, line0: int, utf16_col: int) -> int:
        """0-based UTF-16 column -> 1-based code point column."""
        text = self.lines[line0] if 0 <= line0 < len(self.lines) else ''
        n = 0
        for i, ch in enumerate(text):
            if n >= utf16_col:
                return i + 1
            n += 2 if ord(ch) > 0xFFFF else 1
        return len(text) + 1

    def location(self, file, line, col, name) -> dict:
        lines = self.an.sources.get(file)
        if lines is None:
            try:
                with open(file, encoding='utf-8') as f:
                    lines = f.read().split('\n')
            except OSError:
                lines = []
        text = lines[line - 1] if 0 < line <= len(lines) else ''
        return {'file': file, 'line': line - 1, 'col': utf16_len(text[:col - 1]), 'len': utf16_len(name)}

    def token_loc(self, t) -> dict:
        return self.location(self.an.path, t.pos.line, t.pos.col, t.value)

    def at(self, line0, col0) -> tuple[Entity | None, object]:
        return self.an.entity_at(line0 + 1, self.to_col(line0, col0))

    # ---- queries
    def definition(self, line, col):
        """Where the name under the cursor is declared, as the compiler
        resolved it (past aliases); the analyzer's answer where the compiler
        didn't go."""
        entry = self.compiled_at(line, col)
        if entry is not None:
            loc = self.origin(entry)
            if loc is not None:
                return self.location(*loc)
        e, _ = self.at(line, col)
        if e is None or e.file is None:
            if e is not None:
                loc = self.builtin_decl(e.name)
                return self.location(*loc) if loc else None
            return None
        return self.location(e.file, e.line, e.col, e.name)

    def references(self, line, col):
        e, _ = self.at(line, col)
        if e is None:
            return []
        out = [self.token_loc(t) for t in self.an.occurrences(e)]
        if e.file is not None and e.file != self.an.path:
            out.insert(0, self.location(e.file, e.line, e.col, e.name))
        return out

    def hover(self, line, col):
        entry = self.compiled_at(line, col)
        if entry is not None:
            return self.hover_of(entry)
        e, t = self.at(line, col)
        if t is None:
            return None
        if e is None:
            if t.value in BUILTIN_TYPES:
                return {'markdown': f'builtin type `{t.value}`'}
            return None
        kind = KIND_NAMES.get(icon(e), e.kind)
        if any(e is m for m in self.an.type_members.values()) and e.kind == 'property':
            kind = 'property'                    # what every type has: `T.size`
        if e.file is None:
            if e.kind == 'type':
                return {'markdown': f'builtin type `{e.name or t.value}`'}
            return {'markdown': f'{kind} `{t.value}` (not resolved)'}
        lines = self.an.sources.get(e.file, [])
        decl = lines[e.line - 1].strip() if 0 < e.line <= len(lines) else ''
        docs = []
        k = e.line - 2
        while k >= 0 and lines[k].strip().startswith('//'):
            docs.insert(0, lines[k].strip()[2:].strip())
            k -= 1
        inline = re.search(r'//\s*(.*)$', decl)
        if inline and not docs:
            docs.append(inline.group(1))
        detail = f'*{kind}*'     # the type goes in code: `*u8` mustn't read as emphasis
        t_ = self.an.value_type(e) if e.is_value else None
        if t_ is not None and t_.name and not isinstance(e.type_node, (A.PtrType, A.OptType)):
            # (the analyzer looks through pointers to find members; the type itself is the compiler's to say)
            detail += f' `{t.value}: {t_.name}`'
        where = '' if e.file == self.an.path else f' — {e.file.replace(chr(92), "/").split("/")[-1]}:{e.line}'
        md = f'{detail}{where}\n```nox\n{decl}\n```'
        if docs:
            md += '\n' + '\n'.join(docs)
        return {'markdown': md}

    def symbols(self):
        """Outline: top-level declarations, namespace members, fields, variants and methods."""
        an = self.an

        def sym(name, e, end_line=None, children=()):
            line = e.line
            return {'name': name, 'kind': icon(e), 'line': line - 1,
                    'col': utf16_len(self.lines[line - 1][:e.col - 1]) if 0 < line <= len(self.lines) else 0,
                    'len': utf16_len(name), 'end': (end_line or line) - 1, 'children': list(children)}

        def members(e, depth=0):
            out = []
            for name, m in e.members.items():
                if m.file != an.path or depth > 4:
                    continue
                out.append(sym(name, m, children=members(m, depth + 1) if m.kind == 'namespace' else ()))
            return out

        entries = [(n, e) for n, e in an.table.items() if e.file == an.path]
        entries.sort(key=lambda x: x[1].line)
        out = []
        for i, (name, e) in enumerate(entries):
            end = entries[i + 1][1].line - 1 if i + 1 < len(entries) else len(self.lines)
            while end > e.line and not self.lines[end - 1].strip():
                end -= 1
            out.append(sym(name, an.settle(e), end, members(e)))
        return out

    def complete(self, line, col):
        """Completion items: members after `a.b.`, else the names in scope,
        keywords and builtin types."""
        text = self.lines[line][:self.to_col(line, col) - 1] if line < len(self.lines) else ''
        m = re.search(r'([A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)*)\.\w*$', text)
        items = []
        if m:
            names = m.group(1).split('.')
            e = self.scope_entity(names[0], line + 1)
            for n in names[1:]:
                e = self.an.settle(self.an.members_of(e).get(n)) if e is not None else None
            for name, x in self.an.members_of(e).items():
                items.append(self.item(name, self.an.settle(x)))
            return items
        if re.search(r'(?<![\w)\]])\.\w*$', text):    # `.variant`
            return [{'label': n, 'kind': 'enumMember'} for n in sorted(self.an.variants)]
        seen = set()
        for e, first, last in reversed(self.an.walker.locals):
            if first <= line + 1 <= last and e.line <= line + 1 and e.name not in seen:
                seen.add(e.name)
                items.append(self.item(e.name, e))
        for name, e in self.an.table.items():
            if name not in seen:
                items.append(self.item(name, self.an.settle(e)))
        items += [{'label': k, 'kind': 'keyword'} for k in sorted(G.KEYWORDS)]
        items += [{'label': t, 'kind': 'type'} for t in sorted(BUILTIN_TYPES)]
        return items

    def scope_entity(self, name, line):
        for e, first, last in reversed(self.an.walker.locals):
            if e.name == name and first <= line <= last and e.line <= line:
                return e
        return self.an.settle(self.an.table.get(name))

    def item(self, name, e: Entity | None):
        kind = icon(e)
        detail = KIND_NAMES.get(kind, kind)
        if e is not None and e.file is not None:
            lines = self.an.sources.get(e.file, [])
            if 0 < e.line <= len(lines):
                detail = lines[e.line - 1].strip()
        return {'label': name, 'kind': kind, 'detail': detail}

    def rename(self, line, col, new):
        e, t = self.at(line, col)
        if e is None or t is None:
            return {'error': 'nothing to rename here'}
        if e.file is None:
            return {'error': f"'{t.value}' is builtin"}
        if e.file != self.an.path:
            return {'error': f"'{t.value}' is declared in another file ({e.file})"}
        if not re.fullmatch(r'[A-Za-z_]\w*', new) or new in G.KEYWORDS:
            return {'error': f"'{new}' is not a valid name"}
        if e.kind in ('property', 'method', 'enumMember'):
            # uses through values of unknown type can't be told apart from other fields
            unknown = [tok for tok in self.an.tokens if tok.kind == 'IDENT' and tok.value == e.name
                       and (lambda o: o is not None and o.file is None)(self.an.occ.get((tok.pos.line, tok.pos.col)))]
            if unknown:
                lines = ', '.join(str(tok.pos.line) for tok in unknown[:5])
                return {'error': f"can't rename '{e.name}' safely: {len(unknown)} use(s) through values "
                                 f"of unknown type (line {lines})"}
        return {'edits': [self.token_loc(tok) for tok in self.an.occurrences(e)]}


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog='noxc ide')
    ap.add_argument('action', choices=['definition', 'references', 'hover', 'symbols', 'complete', 'rename'])
    ap.add_argument('-o', '--file', required=True, help='path of the file whose source is on stdin')
    ap.add_argument('--line', type=int, default=0)
    ap.add_argument('--col', type=int, default=0)
    ap.add_argument('--name', default='')
    args = ap.parse_args(argv)
    ide = Ide(sys.stdin.buffer.read().decode('utf-8'), args.file)
    a = args.action
    if a == 'symbols':
        result = ide.symbols()
    elif a == 'rename':
        result = ide.rename(args.line, args.col, args.name)
    else:
        result = getattr(ide, a)(args.line, args.col)
    print(json.dumps(result))
    return 0
