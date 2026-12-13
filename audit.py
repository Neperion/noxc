"""`noxc audit FILE`: every place in a program that uses a feature whose
mistakes Nox doesn't check (docs/reference/safety.md, section 3), so they
can be reviewed. Nox has no `unsafe` blocks: this list is how the risky
code is found instead.

The compiler records the sites while it checks the program (`Compiler.audit`),
so they come with what only types tell: an index into a many-item pointer,
a `T.from` that changes what a pointer points to. Only code that is compiled
is seen: every procedure of the program's own files, and generic procedures
where something instantiates them. The standard library is left out unless
`--std` is given."""
from __future__ import annotations

import os

# kind -> the row of docs/reference/safety.md it belongs to
KINDS = {
    'many-item pointer': 'U1',
    'unconst': 'U5',
    'pointer cast': 'U6, U7',
    'union.raw': 'U6',
    'extern call': 'U10',
    'assembly': 'U10',
    'safety off': 'U12',
}


def report(sites: dict, lib_dirs, include_std: bool) -> list[str]:
    """The lines `noxc audit` prints for the recorded `sites`: one per site,
    sorted by file and position, then a summary."""
    lib = [os.path.abspath(d) + os.sep for d in lib_dirs]
    cwd = os.getcwd()
    rows = []
    for (file, line, col, kind), detail in sites.items():
        full = os.path.abspath(file)
        if not include_std and any(full.startswith(d) for d in lib):
            continue
        shown = os.path.relpath(full, cwd) if full.startswith(cwd + os.sep) else file
        rows.append((shown.replace('\\', '/'), line, col, kind, detail))
    rows.sort()
    out = [f'{f}:{line}:{col}: {kind}: {detail}' for f, line, col, kind, detail in rows]
    if not rows:
        out.append('no unsafe sites')
        return out
    counts: dict = {}
    for r in rows:
        counts[r[3]] = counts.get(r[3], 0) + 1
    files = len({r[0] for r in rows})
    parts = [f'{n} {k} ({KINDS.get(k, "?")})' for k, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    out.append(f'{len(rows)} site{"s" if len(rows) > 1 else ""} in {files} file{"s" if files > 1 else ""}: '
               + ', '.join(parts) + ' (rows of docs/reference/safety.md)')
    return out
