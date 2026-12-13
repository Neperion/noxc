"""The target: what the compiler knows about the machine a program is built for.

The C compiler is the authority. Its predefined macros (`cc -dM -E`) give
the OS, the CPU, the byte order and the sizes of C's types, so `import("c")`
and `usize` always agree with the C code noxc generates. When there is no C
compiler for the target (`noxc check --target x86_64-windows` on Linux), the
facts come from the table of known targets in grammar/backend.json.

    --target ARCH-OS     x86_64-linux, x86_64-windows, aarch64-macos, ...
                         (Zig's spelling); without it, whatever the C
                         compiler builds for (the machine running noxc).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

from . import grammar as G

# data models: the sizes in bytes of short, int, long, long long and pointers
MODELS = {
    'LP64': {'short': 2, 'int': 4, 'long': 8, 'long long': 8, 'pointer': 8},
    'LLP64': {'short': 2, 'int': 4, 'long': 4, 'long long': 8, 'pointer': 8},
    'ILP32': {'short': 2, 'int': 4, 'long': 4, 'long long': 8, 'pointer': 4},
}


class TargetError(Exception):
    pass


@dataclass
class Target:
    os: str                          # linux, windows, macos, freebsd, wasi, freestanding, other
    arch: str                        # x86_64, x86, aarch64, arm, riscv64, riscv32, wasm32, other
    endian: str = 'little'
    sizes: dict = field(default_factory=lambda: dict(MODELS['LP64']))
    char_signed: bool = True
    long_double: int = 64            # the format of C's long double: 64, 80 or 128 bits
    int128: bool = True              # C has __int128 (64-bit targets)
    float128: bool = False           # C has __float128 (x86_64), besides a quad long double
    float16: bool = True             # C has _Float16
    cc: list | None = None           # the command running the C compiler for it (None: there is none)
    source: str = 'table'            # where the facts come from: 'cc' or 'table'

    @property
    def name(self) -> str:
        return f'{self.arch}-{self.os}'

    @property
    def pointer_bits(self) -> int:
        return self.sizes['pointer'] * 8

    @property
    def align8(self) -> int:
        """Alignment of 8-byte integers and doubles: 4 in the 32-bit x86 System V ABI."""
        return 4 if self.arch == 'x86' and self.os != 'windows' else 8


# ------------------------------------------------------------ from the C compiler
def from_macros(text: str) -> Target:
    """Reads a target from the output of `cc -dM -E` (GCC and Clang agree on these)."""
    m = {}
    for line in text.splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2 and parts[0] == '#define':
            m[parts[1]] = parts[2].strip() if len(parts) > 2 else ''

    def has(*names):
        return any(n in m for n in names)

    if has('_WIN32'):
        os_ = 'windows'
    elif has('__APPLE__'):
        os_ = 'macos'
    elif has('__linux__'):
        os_ = 'linux'
    elif has('__FreeBSD__'):
        os_ = 'freebsd'
    elif has('__wasi__'):
        os_ = 'wasi'
    elif not has('__STDC_HOSTED__') or m.get('__STDC_HOSTED__') == '0':
        os_ = 'freestanding'
    else:
        os_ = 'other'
    if has('__x86_64__'):
        arch = 'x86_64'
    elif has('__i386__'):
        arch = 'x86'
    elif has('__aarch64__'):
        arch = 'aarch64'
    elif has('__arm__'):
        arch = 'arm'
    elif has('__riscv'):
        arch = 'riscv64' if m.get('__riscv_xlen') == '64' else 'riscv32'
    elif has('__wasm32__'):
        arch = 'wasm32'
    else:
        arch = 'other'

    def size(name, default):
        try:
            return int(m.get(name, default))
        except ValueError:
            return default
    sizes = {'short': size('__SIZEOF_SHORT__', 2), 'int': size('__SIZEOF_INT__', 4),
             'long': size('__SIZEOF_LONG__', 8), 'long long': size('__SIZEOF_LONG_LONG__', 8),
             'pointer': size('__SIZEOF_POINTER__', 8)}
    mant = m.get('__LDBL_MANT_DIG__', '53')
    long_double = {'53': 64, '64': 80, '113': 128}.get(mant, 64)
    big = m.get('__BYTE_ORDER__') == '__ORDER_BIG_ENDIAN__'
    return Target(os_, arch, 'big' if big else 'little', sizes,
                  '__CHAR_UNSIGNED__' not in m, long_double,
                  int128='__SIZEOF_INT128__' in m, float128='__SIZEOF_FLOAT128__' in m,
                  float16='__FLT16_MAX__' in m, source='cc')


def _cache_path() -> str:
    return os.path.join(tempfile.gettempdir(), 'noxc-targets.json')


def query(cc: list) -> Target | None:
    """Asks a C compiler what it builds for (cached per compiler binary)."""
    exe = shutil.which(cc[0])
    if exe is None:
        return None
    try:
        st = os.stat(exe)
        key = hashlib.sha1(json.dumps([exe, st.st_mtime_ns, st.st_size, cc[1:]]).encode()).hexdigest()
    except OSError:
        key = None
    cache = {}
    if key:
        try:
            with open(_cache_path(), encoding='utf-8') as f:
                cache = json.load(f)
            if key in cache:
                return from_macros(cache[key])
        except (OSError, ValueError):
            cache = {}
    try:
        res = subprocess.run([*cc, '-dM', '-E', '-x', 'c', '-'], input='', capture_output=True,
                             text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    if key:
        cache[key] = res.stdout
        try:
            with open(_cache_path(), 'w', encoding='utf-8') as f:
                json.dump(cache, f)
        except OSError:
            pass
    return from_macros(res.stdout)


# ------------------------------------------------------------ the known targets
def known(name: str) -> Target:
    """A target from grammar/backend.json ("targets"), without a C compiler."""
    d = G.TARGETS.get(name)
    if d is None:
        raise TargetError(f"unknown target '{name}' (known: {', '.join(sorted(G.TARGETS))})")
    arch, os_ = name.split('-', 1)
    sizes = dict(MODELS[d['model']])
    return Target(os_, arch, d.get('endian', 'little'), sizes, d.get('char_signed', True),
                  d.get('long_double', 64), int128=sizes['pointer'] == 8,
                  float128=d.get('float128', arch == 'x86_64'), float16=d.get('float16', arch != 'x86'))


def host_name() -> str:
    """The machine running noxc, as a target name (when no C compiler can tell)."""
    machine = platform.machine().lower()
    arch = {'amd64': 'x86_64', 'x86_64': 'x86_64', 'arm64': 'aarch64', 'aarch64': 'aarch64',
            'i386': 'x86', 'i686': 'x86', 'x86': 'x86'}.get(machine, machine)
    if sys.platform.startswith(('win', 'cygwin', 'msys')):
        os_ = 'windows'
    elif sys.platform == 'darwin':
        os_ = 'macos'
    elif sys.platform.startswith('freebsd'):
        os_ = 'freebsd'
    else:
        os_ = 'linux'
    if arch == 'x86_64' and sys.maxsize <= 2 ** 32:
        arch = 'x86'
    return f'{arch}-{os_}'


# what a host runs directly besides its own target (32-bit x86 on x86_64
# Linux and Windows; Intel macOS programs on Apple silicon, through Rosetta)
RUNS_DIRECTLY = {'x86_64-linux': {'x86-linux'}, 'x86_64-windows': {'x86-windows'},
                 'aarch64-macos': {'x86_64-macos'}, 'aarch64-windows': {'x86_64-windows', 'x86-windows'}}


def runner(target: Target) -> list | None:
    """The command prefix that runs a program built for `target` here: []
    when the machine runs it directly, an emulator from backend.json
    (`wine`, `qemu-aarch64`, `wasmtime`, ...) found on the PATH, or None."""
    host = host_name()
    if target.name == host or target.name in RUNS_DIRECTLY.get(host, ()):
        return []
    for prog in G.TARGETS.get(target.name, {}).get('run', []):
        exe = shutil.which(prog)
        if exe is None:
            continue
        cmd = [exe]
        if prog.startswith('qemu-'):
            # a dynamically linked program needs the target's C library: the
            # cross toolchain's sysroot (QEMU_LD_PREFIX overrides it)
            cc = (target.cc or G.TARGETS[target.name].get('cc', [''])[:1] or [''])[0]
            triple = os.path.basename(cc)[:-len('-gcc')] if cc.endswith('-gcc') else ''
            if triple and os.path.isdir(f'/usr/{triple}') and 'QEMU_LD_PREFIX' not in os.environ:
                cmd += ['-L', f'/usr/{triple}']
        return cmd
    return None


# MSYS2's environments, most preferred first, and where MSYS2 is usually installed
MSYS2_ENVS = ('ucrt64', 'clang64', 'mingw64', 'clangarm64', 'mingw32', 'clang32')


def msys2_compilers() -> list:
    """On Windows, the C compilers of the MSYS2 environments installed in the
    usual places (`MSYS2_ROOT`, `C:\\msys64`, ...), as absolute paths: found
    even when their `bin` folder isn't on the PATH."""
    if not sys.platform.startswith(('win', 'cygwin', 'msys')):
        return []
    roots = [os.environ.get('MSYS2_ROOT', ''), r'C:\msys64', r'C:\msys2', r'C:\tools\msys64',
             os.path.join(os.environ.get('LOCALAPPDATA', ''), 'msys64')]
    found = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for env in MSYS2_ENVS:
            for exe in ('gcc.exe', 'clang.exe'):
                path = os.path.join(root, env, 'bin', exe)
                if os.path.isfile(path):
                    found.append(path)
    return found


def use_compiler_dir(exe: str):
    """Puts the folder of a compiler found outside the PATH on the PATH of
    this process: the compiler needs its DLLs, and so do the programs it
    builds (libwinpthread, libgcc) when `noxc run` and `noxc test` start them."""
    d = os.path.dirname(os.path.abspath(exe))
    parts = os.environ.get('PATH', '').split(os.pathsep)
    if d not in parts:
        os.environ['PATH'] = d + os.pathsep + os.environ.get('PATH', '')


def resolve(name: str | None = None, cc: str | None = None) -> Target:
    """The target of a build: `name` (`--target`) or the C compiler's own, and
    the C compiler to use for it (`cc`, `--cc`, else one found on the PATH).
    Without a C compiler the facts come from the table, and `cc` is None."""
    if name in (None, '', 'native'):
        cands = [cc] if cc else G.CC['candidates']
        for c in cands:
            if c and shutil.which(c):
                t = query([c])
                if t is not None:
                    t.cc = [c]
                    return t
        if not cc:
            for exe in msys2_compilers():          # MSYS2 installed, but not on the PATH
                use_compiler_dir(exe)
                t = query([exe])
                if t is not None:
                    t.cc = [exe]
                    return t
        if cc:
            raise TargetError(f"cannot run the C compiler '{cc}'")
        host = host_name()
        if host in G.TARGETS:
            return known(host)
        arch, os_ = host.split('-', 1)
        return Target(os_, arch)
    if name not in G.TARGETS:
        raise TargetError(f"unknown target '{name}' (known: {', '.join(sorted(G.TARGETS))})")
    d = G.TARGETS[name]
    cmds = [[cc]] if cc else [[c] for c in d.get('cc', [])]
    if not cc and d.get('clang') and shutil.which('clang'):
        cmds.append(['clang', f"--target={d['clang']}"])
    for cmd in cmds:
        t = query(cmd)
        if t is None:
            continue
        if t.name != name:
            if cc:
                raise TargetError(f"the C compiler '{cc}' builds for {t.name}, not {name}")
            continue
        t.cc = cmd
        return t
    return known(name)          # facts from the table; building needs a C compiler for it
