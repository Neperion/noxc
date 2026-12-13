"""Warnings found on the syntax tree: unused local variables (also one
declared again before its value is used), unused imports, and a type's
name written inside its own method instead of `Self`.

They are decided on the source, like Zig's, not on the generated code: a
generic procedure is compiled once per instance and only the branch of a
compile-time condition that is taken is compiled, so a name used in any of
them counts as used. Unreachable code is found while generating code (see
`StmtMixin.block_body`), since it needs to know which calls never return.
"""
from __future__ import annotations

import dataclasses

from .syntax import ast as A


def walk(node, prune=None):
    """Every syntax node under `node` (itself included); the children of a
    node for which `prune(node)` is true are skipped."""
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, list):
            stack.extend(n)
            continue
        if not dataclasses.is_dataclass(n) or isinstance(n, type):
            continue
        yield n
        if prune is not None and prune(n):
            continue
        for f in dataclasses.fields(n):
            if f.name != 'pos':
                v = getattr(n, f.name)
                if isinstance(v, (list, A.Node)) or dataclasses.is_dataclass(v):
                    stack.append(v)


def used_names(node) -> set[str]:
    """Names read anywhere under `node`: every `Name` except the one a
    declaration declares."""
    declared = {id(n.target) for n in walk(node) if isinstance(n, A.Decl)}
    return {n.name for n in walk(node) if isinstance(n, A.Name) and id(n) not in declared}


def member_calls(node) -> set[str]:
    """The names called as methods under `node` (`x.name(...)`)."""
    return {n.func.name for n in walk(node) if isinstance(n, A.Call) and isinstance(n.func, A.Member)}


def is_import(value) -> bool:
    return isinstance(value, A.Call) and (
        isinstance(value.func, A.Name) and value.func.name == 'import' or
        isinstance(value.func, A.Member) and value.func.name == 'import')


def lint_module(module: A.Module, warn) -> None:
    """Calls `warn(message, pos, notes)` for each problem in a file."""
    used = used_names(module.body)
    for s in module.body:
        if isinstance(s, A.Decl) and isinstance(s.target, A.Name) and is_import(s.value) \
                and s.target.name not in used and not s.target.name.startswith('_'):
            warn(f"unused import '{s.target.name}'", s.pos, ['remove it'])
    own_type_names(module, warn)
    for n in walk(module.body):
        if isinstance(n, A.ProcLit) and n.body is not None:
            lint_proc(n, warn)


def own_type_names(module: A.Module, warn) -> None:
    """A type declared in the file (`Point := struct { ... }`) named inside
    one of its methods (`Point.m := proc ...`), where `Self` says the same.
    Inside a nested `struct`/`union` literal, `Self` is that type: skipped."""
    types = {s.target.name for s in module.body
             if isinstance(s, A.Decl) and isinstance(s.target, A.Name)
             and isinstance(s.value, (A.StructType, A.UnionType))}
    for s in module.body:
        if not (isinstance(s, A.Decl) and isinstance(s.target, A.Member)
                and isinstance(s.target.target, A.Name) and s.target.target.name in types
                and isinstance(s.value, A.ProcLit)):
            continue
        name = s.target.target.name
        for n in walk(s.value, prune=lambda x: isinstance(x, (A.StructType, A.UnionType))):
            if isinstance(n, A.Name) and n.name == name:
                warn(f"'{name}' named inside its own method", n.pos, ['write `Self` instead'])


def lint_proc(proc: A.ProcLit, warn) -> None:
    """Local declarations of a procedure body that nothing reads."""
    used = used_names(proc.body)
    # nested procedures are linted on their own (and can't see these locals)
    for n in walk(proc.body, prune=lambda x: isinstance(x, A.ProcLit)):
        stmts = n.stmts if isinstance(n, A.Block) else n.items if isinstance(n, A.With) else ()
        if not stmts:
            continue
        # the names declared by each statement and by every one after it: one
        # walk per statement, so a long body stays linear
        later: list[set] = [set() for _ in range(len(stmts) + 1)]
        for i in range(len(stmts) - 1, -1, -1):
            later[i] = later[i + 1] | declared_names(stmts[i])
        for i, s in enumerate(stmts):
            if isinstance(s, A.Decl) and isinstance(s.target, A.Name) and not s.is_extern \
                    and not s.target.name.startswith('_') and s.target.name not in used:
                warn(f"'{s.target.name}' is declared but never used", s.pos,
                     ['remove it, assign the value to `_` (`_ = ...;`), or start its name with `_`'])
                continue
            if isinstance(s, A.Decl) and isinstance(s.target, A.Name) and not s.is_extern \
                    and not s.target.name.startswith('_'):
                rest = stmts[i + 1:]
                name = s.target.name
                if name in later[i + 1] and not list_reads(rest, name):
                    warn(f"'{name}' is declared again before its value is used", s.pos,
                         ['the value given here is never read: remove this declaration, '
                          'or assign to the existing variable instead (`x = ...;`)'])


def declared_names(node) -> set:
    """The names declared anywhere under `node` (not inside nested procedures)."""
    return {n.target.name for n in walk(node, prune=lambda x: isinstance(x, A.ProcLit))
            if isinstance(n, A.Decl) and isinstance(n.target, A.Name)}


def list_reads(stmts, name) -> bool:
    """Whether statements, in order, read `name` before declaring it again
    (a declaration's own value still reads the old one: `x := x + 1`)."""
    for s in stmts:
        if isinstance(s, A.Decl) and isinstance(s.target, A.Name) and s.target.name == name:
            return s.value is not None and node_reads(s.value, name)
        if node_reads(s, name):
            return True
    return False


def node_reads(node, name) -> bool:
    """Whether `node` reads `name` (a block counts only up to where it
    declares the name again; a procedure literal may be a closure using it)."""
    if isinstance(node, list):
        return any(node_reads(n, name) for n in node)
    if isinstance(node, A.Block):
        return list_reads(node.stmts, name)
    if isinstance(node, A.ProcLit):
        return node.body is not None and node_reads(node.body, name)   # a closure reads its locals
    if isinstance(node, A.Name):
        return node.name == name
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return False
    for f in dataclasses.fields(node):
        if f.name == 'pos' or (isinstance(node, A.Decl) and f.name == 'target'):
            continue
        v = getattr(node, f.name)
        if isinstance(v, (list, A.Node)) or dataclasses.is_dataclass(v):
            if node_reads(v, name):
                return True
    return False
