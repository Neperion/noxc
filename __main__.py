"""noxc -- the Nox compiler command line.

    python -m noxc run    FILE.nox [-- ARGS...]   compile and run
    python -m noxc build  FILE.nox [-o OUT]       produce an executable (--lib, --shared: a library)
    python -m noxc fmt    FILE.nox...             format in the standard layout
    python -m noxc test   FILE.nox                run every `test...` procedure
    python -m noxc check  FILE.nox                type-check every declaration
    python -m noxc audit  FILE.nox [--std]        list the unsafe sites (docs/reference/safety.md)
    python -m noxc stack  FILE.nox [--limit N]    the most stack the program can use (needs gcc)
    python -m noxc c      FILE.nox [-o OUT.c]     emit C only
    python -m noxc tokens FILE.nox                show the tokens
    python -m noxc ast    FILE.nox                show the syntax tree
    python -m noxc highlight FILE.nox             semantic tokens as JSON (editors)
    python -m noxc diagnostics FILE.nox           errors and warnings as JSON (editors)
    python -m noxc ide ACTION -o FILE ...         editor queries (see bootstrap/noxc/ide.py)
    python -m noxc lsp                            the language server, over stdin/stdout

Options: -O MODE (debug, safe, fast, small: Zig's build modes),
--target ARCH-OS (e.g. x86_64-windows), --cc NAME (C compiler), --keep-c.
The C compiler and its flags are configured in grammar/backend.json ("cc"),
the known targets in "targets" (bootstrap/noxc/target.py).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import pprint
import subprocess
import sys
import tempfile

from . import grammar as G
from . import target as target_mod
from .errors import CompileError

LIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'lib')
EXE_SUFFIX = '.exe' if os.name == 'nt' else ''
WARNINGS_AS_ERRORS = False        # `--warnings-as-errors`: any warning stops the build


def parse_mode(text: str) -> str:
    """A build mode: debug, safe, fast or small (any case)."""
    if text.lower() in G.MODES:
        return text.lower()
    raise argparse.ArgumentTypeError(f"unknown build mode '{text}' (debug, safe, fast, small)")


def compile_to_c(path: str, kind: str = 'exe', target=None, mode: str = 'debug', test_filter: str = ''):
    """Returns (C source or None on error, compiler). Errors go to stderr."""
    from .codegen import Compiler
    comp = Compiler([LIB_DIR], target, mode)
    comp.test_filter = test_filter
    try:
        code = comp.compile_program(path, kind)
        for w in comp.warnings:
            print(w.render(comp.sources), file=sys.stderr)
        if WARNINGS_AS_ERRORS and comp.warnings:
            n = len(comp.warnings)
            print(f'error: {n} warning{"s" if n > 1 else ""}, treated as errors (--warnings-as-errors)',
                  file=sys.stderr)
            return None, comp
        return code, comp
    except CompileError as e:
        for w in comp.warnings:
            print(w.render(comp.sources), file=sys.stderr)
        print(e.render(comp.sources), file=sys.stderr)
    except RecursionError:
        print('error: compiler recursion limit reached (deeply nested or self-referential code)', file=sys.stderr)
    return None, comp


def check_errors(src: str, path: str, target=None, setup=None):
    """Every error of a file, as `noxc check` finds them: the syntax errors
    (each line that doesn't parse is set aside, line by line), then what
    the compiler finds in the rest. Returns (errors, compiler). `setup(comp,
    src)` (editors) prepares the compiler and returns what to call once it
    is done: what else the compilation records, as positions of names."""
    from .codegen import Compiler
    from .semantic import repair
    lines = src.split('\n')
    _, syntax, blanked = repair(src, path)
    if syntax:
        dropped = [lines[n - 1] for n in blanked if 0 < n <= len(lines)]
        src = '\n'.join('' if i + 1 in blanked else l for i, l in enumerate(lines))
    comp = Compiler([LIB_DIR], target)
    done = setup(comp, src) if setup is not None else None
    try:
        comp.compile_program(path, 'check', source=src)
    except CompileError as e:
        comp.record_error(e)
    except RecursionError:
        comp.record_error(CompileError('compiler recursion limit reached (deeply nested or self-referential code)'))
    finally:
        if done is not None:
            done()
    found = list(comp.errors)
    if syntax:
        here = os.path.abspath(path)

        def follows_from_syntax(e):
            # a name declared on a line set aside, now unknown
            m = re.match(r"use of undeclared identifier '(\w+)'", e.msg)
            return m is not None and any(re.search(rf'\b{m.group(1)}\b', d) for d in dropped)
        found = [e for e in found if not (e.pos is not None and os.path.abspath(e.pos.file) == here
                                          and follows_from_syntax(e))]
        found = syntax + found
    found.sort(key=lambda e: (e.pos is not None, e.pos.file if e.pos else '', e.pos.line if e.pos else 0,
                              e.pos.col if e.pos else 0))
    return found, comp


def diagnostics(src: str, path: str) -> list[dict]:
    """`noxc diagnostics`: the errors and the warnings of a file (as
    `check` finds them) as JSON objects with a 0-based line, a UTF-16 column
    and a severity ("error" or "warning")."""
    return diagnostics_json(*check_errors(src, path), src, path)


def diagnostics_json(found, comp, src: str, path: str) -> list[dict]:
    """The errors `check_errors` found, and the compiler's warnings, as
    `noxc diagnostics` shows them."""
    here = os.path.abspath(path)
    lines = src.split('\n')
    out = []
    for d in comp.warnings + found:
        pos = d.pos
        if pos is not None and os.path.abspath(pos.file) == here:
            text = lines[pos.line - 1] if 0 < pos.line <= len(lines) else ''
            line, col = pos.line - 1, len(text[:pos.col - 1].encode('utf-16-le')) // 2
            msg = d.msg
        elif d.severity == 'warning':
            continue          # a warning in an imported file belongs to that file
        else:                 # no position, or in an imported file: report it at the top
            line, col = 0, 0
            msg = f'{pos}: {d.msg}' if pos is not None else d.msg
        out.append({'line': line, 'col': col, 'message': msg, 'notes': d.notes, 'severity': d.severity})
    return out


LINK_SUFFIXES = ('.s', '.S', '.c', '.o', '.a', '.obj', '.lib')   # `.S` goes through the C preprocessor first


def sanitize_flags(sanitize: str | None) -> list[str]:
    """The C compiler's flags for `--sanitize` (backend.json "sanitize")."""
    if not sanitize:
        return []
    return [f'-fsanitize={sanitize}', *G.CC['sanitize_flags']]


def compile_extra(compiler: list[str], files: list[str], mode: str, tmp: str,
                  sanitize: str | None = None) -> list[str] | None:
    """Compiles the C and assembly files given on the command line into
    objects in `tmp` (objects and archives are linked as they are). Their
    errors are the user's, reported with the file's name."""
    objs = []
    for i, f in enumerate(files):
        if f.endswith(('.o', '.a', '.obj', '.lib')):
            objs.append(f)
            continue
        obj = os.path.join(tmp, f'extra{i}.o')
        flags = ['-std=gnu11', *G.CC['mode_flags'][mode], *sanitize_flags(sanitize)] if f.endswith('.c') else []
        res = subprocess.run([*compiler, *flags, '-c', f, '-o', obj], capture_output=True, text=True)
        if res.returncode != 0:
            print(f'error: cannot compile {f}:', file=sys.stderr)
            print(res.stderr[-4000:], file=sys.stderr)
            return None
        objs.append(obj)
    return objs


def build(path: str, out: str | None, target, keep_c: bool, mode: str = 'debug',
          kind: str = 'exe', asm: list[str] = (), lib: str | None = None, link: list[str] = (), test_filter: str = '',
          sanitize: str | None = None) -> str | None:
    """Compiles a Nox file (plus assembly files, linked in) to an executable.
    Returns its path, or None."""
    for f in asm:
        if not f.endswith(LINK_SUFFIXES):
            print(f'error: {f}: only C, assembly and object files (.c, .s, .S, .o, .a) can be added '
                  f'to a Nox program', file=sys.stderr)
            return None
        if not os.path.isfile(f):
            print(f'error: {f}: no such file', file=sys.stderr)
            return None
    compiler = target.cc
    if compiler is None:
        if target.source == 'table' and target.name != target_mod.host_name():
            print(f'error: no C compiler for {target.name}: install one '
                  f'({", ".join(G.TARGETS[target.name].get("cc", [])) or "clang"}) or name it with --cc',
                  file=sys.stderr)
        else:
            print('error: no C compiler found: looked for gcc, cc and clang on the PATH', file=sys.stderr)
            if sys.platform.startswith(('win', 'cygwin', 'msys')):
                print('note: with MSYS2, install gcc for your environment (UCRT64: '
                      '`pacman -S mingw-w64-ucrt-x86_64-gcc`) and put its bin folder on the PATH '
                      '(C:\\msys64\\ucrt64\\bin), then open a new terminal; or name it with --cc',
                      file=sys.stderr)
            else:
                print('note: install gcc or clang, or name a compiler with --cc', file=sys.stderr)
        return None
    code, comp = compile_to_c(path, kind, target, mode, test_filter)
    if code is None:
        return None
    base = os.path.splitext(path)[0]
    if kind == 'lib':
        lib_dir, name = os.path.split(base)
        out = out or os.path.join(lib_dir, ('' if target.os == 'windows' else 'lib') + name +
                                  {'static': '.lib' if target.os == 'windows' else '.a',
                                   'shared': {'windows': '.dll', 'macos': '.dylib'}.get(target.os, '.so')}[lib])
    else:
        out = out or base + ('.test' if kind == 'test' else '') + ('.exe' if target.os == 'windows' else '')
    c_path = os.path.splitext(out)[0] + '.c'
    with tempfile.TemporaryDirectory() as tmp:
        src = c_path if keep_c else os.path.join(tmp, 'out.c')
        from .codegen.program import name_c_file
        with open(src, 'w', encoding='utf-8') as f:
            f.write(name_c_file(code, os.path.abspath(src)))
        objs = compile_extra(compiler, list(asm), mode, tmp, sanitize)
        if objs is None:
            return None
        used = {lib for cname, lib in comp.extern_libs.items() if len(re.findall(rf'\b{cname}\b', code)) > 1}   # past its prototype
        libs = [*G.CC['libs'], *('-l' + name for name in sorted(comp.link_libs | used | set(link)))]
        flags = [*compiler, *G.CC['flags'], *G.CC['mode_flags'][mode], *sanitize_flags(sanitize)]
        if lib == 'static':          # objects in an archive; linking the C libraries is left to its user
            obj = os.path.join(tmp, 'out.o')
            cmd = [*flags, '-c', src, '-o', obj]
        elif lib == 'shared':
            cmd = [*flags, '-shared', '-fPIC', src, *objs, '-o', out, *libs]
        else:
            cmd = [*flags, src, *objs, '-o', out, *libs]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and lib == 'static':
            if os.path.exists(out):
                os.remove(out)
            ar = subprocess.run(['ar', 'rcs', out, obj, *objs], capture_output=True, text=True)
            if ar.returncode != 0:
                print(f'error: ar failed: {ar.stderr}', file=sys.stderr)
                return None
        missing = sorted(set(re.findall(r"undefined reference to [`']([^'`]+)'", res.stderr)))
        if res.returncode != 0 and missing:
            # an `extern` nobody defines: not a noxc bug
            names = ', '.join(missing)
            print(f'error: no definition of {names} to link with', file=sys.stderr)
            print('note: an `extern` procedure comes from C libraries (`extern "lib" name: ...` links '
                  '-llib), `builtin.assemble`, or an assembly file on the command line '
                  f'(`noxc build {path} file.s`)', file=sys.stderr)
            return None
        header = re.search(r"[`'\"]?([\w./]+\.h)[`'\"]?:? (?:file not found|No such file)", res.stderr)
        if res.returncode != 0 and header:
            # the C compiler can't build for this target here (no C library for it)
            print(f"error: the C compiler '{' '.join(compiler)}' has no C library for {target.name} "
                  f"(it can't find {header.group(1)})", file=sys.stderr)
            print('note: install a toolchain for that target (for Windows: MinGW-w64), or name one with --cc',
                  file=sys.stderr)
            return None
        if res.returncode != 0 and sanitize and re.search(r'asan|ubsan|tsan|sanitize', res.stderr, re.I):
            print(f"error: the C compiler '{' '.join(compiler)}' can't build with --sanitize={sanitize} here",
                  file=sys.stderr)
            print(res.stderr[-1500:], file=sys.stderr)
            print('note: the sanitizers need their runtime libraries: gcc and clang have them on Linux and '
                  'macOS; MinGW (Windows) gcc has none, clang for MSVC has AddressSanitizer', file=sys.stderr)
            return None
        if res.returncode != 0:
            print('error: the C compiler failed on the generated code (this is a noxc bug):', file=sys.stderr)
            print(res.stderr[-4000:], file=sys.stderr)
            if not keep_c:
                with open(c_path, 'w', encoding='utf-8') as f:
                    f.write(code)
            print(f'note: generated C kept at {c_path}', file=sys.stderr)
            return None
    return out


def read_source(path: str) -> str:
    from .errors import read_source as read
    return read(path)


def fmt_main(argv) -> int:
    """`noxc fmt FILE...`: rewrites files in the standard layout (`--check`
    only reports the files that would change; `-` formats stdin to stdout)."""
    from .format import format_source
    ap = argparse.ArgumentParser(prog='noxc fmt', description='Format Nox files in the standard layout')
    ap.add_argument('files', nargs='+')
    ap.add_argument('--check', action='store_true', help="don't write; exit with 1 if a file would change")
    args = ap.parse_args(argv)
    sys.setrecursionlimit(20000)
    status = 0
    for path in args.files:
        src = ''
        try:
            src = sys.stdin.buffer.read().decode('utf-8') if path == '-' else read_source(path)
            out, warnings = format_source(src, path)
        except CompileError as e:
            print(e.render({path: src}), file=sys.stderr)
            status = 1
            continue
        for w in warnings:
            print(f'{path}:{w}', file=sys.stderr)
        if path == '-':
            sys.stdout.write(out)
        elif out != src:
            if args.check:
                print(f'{path}: not formatted')
                status = 1
            else:
                with open(path, 'w', encoding='utf-8', newline='\n') as f:
                    f.write(out)
    return status


def main(argv=None) -> int:
    """Command line entry point."""
    argv = list(sys.argv[1:] if argv is None else argv)
    run_args = []
    if argv[:1] == ['ide']:                        # editor queries (see ide.py)
        from .ide import main as ide_main
        return ide_main(argv[1:])
    if argv[:1] == ['lsp']:                        # the language server (see lsp.py)
        from .lsp import main as lsp_main
        return lsp_main(argv[1:])
    if argv and argv[0] == 'fmt':
        return fmt_main(argv[1:])
    if '--' in argv:
        i = argv.index('--')
        argv, run_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog='noxc', description='The Nox compiler')
    ap.add_argument('command', choices=['run', 'build', 'test', 'check', 'audit', 'stack', 'c', 'tokens', 'ast', 'highlight', 'diagnostics'])
    ap.add_argument('file')
    ap.add_argument('asm', nargs='*', metavar='files', help='C, assembly or object files to build and link in (build, run, test)')
    ap.add_argument('-l', dest='link', action='append', default=[], metavar='LIB',
                    help='link with a C library (-lm, -lSDL2, ...)')
    ap.add_argument('-o', '--output')
    ap.add_argument('--cc', help='C compiler to use')
    ap.add_argument('--keep-c', action='store_true', help='keep the generated C next to the output')
    ap.add_argument('-O', '--mode', type=parse_mode, default='debug',
                    help='build mode: debug (default), safe, fast, small')
    ap.add_argument('--lib', action='store_true',
                    help='build a static library of the `extern f := proc ...` procedures instead of a program')
    ap.add_argument('--shared', action='store_true', help='build a shared library (.so, .dll, .dylib) instead')
    ap.add_argument('--filter', default='', metavar='TEXT', help='test: run only the tests whose name contains TEXT')
    ap.add_argument('--test', action='store_true', help='c: the C of the test program (`noxc test` builds)')
    ap.add_argument('--target', help='ARCH-OS to build for (e.g. x86_64-windows); default: what the C compiler builds for')
    # a bare `--sanitize` is the default list (so it never takes the file as its value)
    argv = ['--sanitize=address,undefined' if a == '--sanitize' else a for a in argv]
    ap.add_argument('--sanitize', metavar='LIST',
                    help="build with the C compiler's sanitizers (build, run, test): AddressSanitizer and "
                         "UBSan by default, or a list for -fsanitize= (e.g. thread)")
    ap.add_argument('--std', action='store_true',
                    help='audit: also list the sites in the standard library (lib/)')
    ap.add_argument('--all', action='store_true',
                    help='stack: also list every procedure with the most stack used from it')
    ap.add_argument('--limit', type=int, metavar='BYTES',
                    help='stack: exit with 1 if the program can use more than BYTES of stack (or recurses)')
    ap.add_argument('--warnings-as-errors', '-Werror', action='store_true',
                    help='any warning is an error: nothing is built (check: exit with 1)')
    args = ap.parse_args(argv)
    global WARNINGS_AS_ERRORS
    WARNINGS_AS_ERRORS = args.warnings_as_errors
    sys.setrecursionlimit(20000)
    cmd = args.command
    if args.asm and cmd not in ('build', 'run', 'test'):
        ap.error(f'{cmd} takes one file; C and assembly files go with build, run and test')
    lib = 'shared' if args.shared else 'static' if args.lib else None
    if lib and cmd != 'build':
        ap.error('--lib and --shared go with build')
    if args.sanitize and cmd not in ('build', 'run', 'test'):
        ap.error('--sanitize goes with build, run and test')
    if args.sanitize and not re.fullmatch(r'[a-z,-]+', args.sanitize):
        ap.error(f'--sanitize: expected a list like address,undefined, found {args.sanitize!r}')

    if cmd in ('highlight', 'diagnostics'):
        # for editors: `-` as the file reads the source from stdin, and -o gives
        # its path (for imports and messages); the result is JSON on stdout
        if args.file == '-':
            src, path = sys.stdin.buffer.read().decode('utf-8'), args.output or '<stdin>'
        else:
            src, path = read_source(args.file), args.file
        if cmd == 'highlight':
            from .semantic import highlight_json
            print(highlight_json(src, path))
        else:
            print(json.dumps(diagnostics(src, path)))
        return 0
    if cmd in ('tokens', 'ast'):
        from .syntax import parse, tokenize
        try:
            if cmd == 'tokens':
                for t in tokenize(read_source(args.file), args.file):
                    print(f'{t.pos.line:4}:{t.pos.col:<4} {t.kind:8} {t.value!r}')
            else:
                for s in parse(read_source(args.file), args.file).body:
                    pprint.pprint(s, width=120)
        except CompileError as e:
            print(e.render(), file=sys.stderr)
            return 1
        return 0
    try:
        target = target_mod.resolve(args.target, args.cc)
    except target_mod.TargetError as e:
        print(f'error: {e}', file=sys.stderr)
        return 1
    if args.std and cmd != 'audit':
        ap.error('--std goes with audit')
    if (args.all or args.limit is not None) and cmd != 'stack':
        ap.error('--all and --limit go with stack')
    if cmd == 'stack':
        from .stack import run as stack_run
        return stack_run(args.file, target, args.mode, args.all, args.limit)
    if cmd in ('check', 'audit'):
        try:
            src = read_source(args.file)
        except OSError as e:
            print(f'error: {e}', file=sys.stderr)
            return 1
        except CompileError as e:
            print(e.render(), file=sys.stderr)
            return 1
        def start_audit(comp, _src):
            comp.audit_sites = {}
        found, comp = check_errors(src, args.file, target, start_audit if cmd == 'audit' else None)
        sources = dict(comp.sources)
        sources[os.path.abspath(args.file)] = src
        sources[args.file] = src
        for d in comp.warnings + found:
            print(d.render(sources), file=sys.stderr)
        if found:
            n = len(found)
            print(f'{n} error{"s" if n > 1 else ""}', file=sys.stderr)
            return 1
        if WARNINGS_AS_ERRORS and comp.warnings:
            n = len(comp.warnings)
            print(f'error: {n} warning{"s" if n > 1 else ""}, treated as errors (--warnings-as-errors)',
                  file=sys.stderr)
            return 1
        if cmd == 'audit':
            from .audit import report
            for line in report(comp.audit_sites, comp.lib_dirs, args.std):
                print(line)
            return 0
        print(f'{args.file}: ok')
        return 0
    if cmd == 'c':
        code, _ = compile_to_c(args.file, 'test' if args.test else 'exe', target, args.mode)
        if code is None:
            return 1
        if cmd == 'check':
            print(f'{args.file}: ok')
        elif args.output:
            from .codegen.program import name_c_file
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(name_c_file(code, os.path.abspath(args.output)))
        else:
            sys.stdout.write(code)
        return 0
    if cmd == 'build':
        return 0 if build(args.file, args.output, target, args.keep_c, args.mode, 'lib' if lib else 'exe',
                          args.asm, lib, args.link, sanitize=args.sanitize) else 1
    # run / test: build into a temporary directory, then execute
    prefix = target_mod.runner(target)
    if prefix is None:
        progs = G.TARGETS.get(target.name, {}).get('run', [])
        print(f'error: a program built for {target.name} can\'t run on this machine'
              + (f' without {" or ".join(progs)}' if progs else '') + '; use `noxc build`', file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        out = args.output or os.path.join(tmp, 'prog' + EXE_SUFFIX)
        built = build(args.file, out, target, args.keep_c, args.mode, 'test' if cmd == 'test' else 'exe',
                      args.asm, None, args.link, args.filter, args.sanitize)
        if not built:
            return 1
        sys.stdout.flush()
        return subprocess.call(prefix + [os.path.abspath(built)] + run_args)


if __name__ == '__main__':
    sys.exit(main())
