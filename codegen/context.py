"""Small state objects shared by the code generator."""
from __future__ import annotations

from ..sema import types as T
from ..sema.values import NamespaceVal, ProcVal, Scope


class Closure:
    """The locals of enclosing procedures that a procedure literal uses. The
    procedure making the literal fills a struct of their addresses (`env`);
    every instance that calls the literal, or passes it on, receives that
    struct's address as a hidden parameter. The literal can't outlive the
    call it is passed to: nothing can take its address."""

    def __init__(self, cname: str, syms: list):
        self.cname = cname                      # the C struct of the addresses
        self.syms = syms
        self.index = {id(s): i for i, s in enumerate(syms)}


class CTReturn(Exception):
    """Unwinds a compile-time procedure call (`return` while interpreting)."""

    def __init__(self, value):
        self.value = value


class CTJump(Exception):
    """`break` / `continue` while interpreting a loop at compile time."""

    def __init__(self, kind: str, label: str | None):
        self.kind = kind
        self.label = label


class Inst:
    """A concrete (monomorphized) procedure: one C function."""

    def __init__(self, procval: ProcVal, ct_args: tuple, cname: str):
        self.procval = procval
        self.ct_args = ct_args            # values of the compile-time parameters
        self.cname = cname
        self.params: list = []            # (name, type, Param node) of runtime params
        self.ret: T.Type = T.VOID
        self.ptype: T.ProcT | None = None
        self.scope: Scope | None = None   # binds the compile-time params, Self
        self.compiled = False
        self.extern = False
        self.used_at = None               # the call that first needed it
        self.used_in: 'Inst | None' = None   # the instance that call is in
        self.byref = None                 # indexes of the parameters taken by pointer (byref.py)
        self.envs: list = []              # closures whose environments come as hidden parameters


class FuncCtx:
    """The C function currently being generated: its lines and counters."""

    def __init__(self, name: str, ret: T.Type, inst: Inst | None = None):
        self.name = name
        self.ret = ret
        self.inst = inst
        self.closure_envs: dict = {}      # id(Closure) -> C pointer to its environment here
        self.closure_made: dict = {}      # (literal, its locals) -> the Closure made here
        self.lines: list[str] = []
        self.addressed = None             # names whose address the body takes (byref.py)
        self.indent = 1
        self.counter = 0
        self.in_defer = 0                 # > 0 while emitting a defer body
        self.root_scope: Scope | None = None
        # definite initialization: locals declared without a value and not yet
        # written on every path, and whether the current point is unreachable
        self.uninit: set = set()
        self.touched: set = set()         # partly written (field, element, `mut&`): initialized from then on
        self.undefined_at: dict = {}      # variables made undefined (`x = undefined;`, a `drop`): where
        # lifetimes (only what is certain)
        self.assigned_names: set = set()  # names assigned anywhere in the body (after their declaration)
        self.holds_local: dict = {}       # q -> the local whose address it holds (`q := x&;`, never reassigned)
        self.borrows: dict = {}           # p -> (container, scope): `p := c.get_ptr(k)` points into c
        self.stale: dict = {}             # p -> (message, notes): reading p may read freed memory
        self.need_join: dict = {}         # t -> (position, local): `t := try Thread.spawn(a, f, (x&,))`
        self.current_stmt = None          # the statement being compiled (block_body)
        self.inner_address: dict = {}     # p -> (x, x's scope, position): `p = x&;` with x in a block p outlives
        self.dead = False
        self.safety: bool | None = None   # runtime checks here (None: the build mode decides)
        self.first_stmt = None            # (statement, scope): the first statement of the latest block

    def emit(self, line: str):
        self.lines.append('    ' * self.indent + line)

    def tmp(self, prefix='t') -> str:
        """A fresh C identifier, unique within the function."""
        self.counter += 1
        return f'{prefix}_{self.counter}'


class ModuleVal(NamespaceVal):
    """A loaded source file. `exports` limits what importers see."""

    def __repr__(self):
        return f'<module {self.name}>'
