"""AST node definitions for Nox.

Every node carries its source position. Statements and expressions share
one hierarchy because Nox lets some statements appear in expression
position (`x orelse return y`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..errors import Pos


@dataclass(eq=False)
class Node:
    pos: Pos


# ---------------------------------------------------------------- expressions

@dataclass(eq=False)
class Name(Node):
    name: str


@dataclass(eq=False)
class IntLit(Node):
    value: int


@dataclass(eq=False)
class FloatLit(Node):
    value: float = field(metadata={'skip': True})
    text: str = ''            # as written (tools compare it rather than the value)
    negative: bool = False    # a `-` before it was folded into `value`


@dataclass(eq=False)
class StrLit(Node):
    value: bytes


@dataclass(eq=False)
class CharLit(Node):
    value: int


@dataclass(eq=False)
class BoolLit(Node):
    value: bool


@dataclass(eq=False)
class NullLit(Node):
    pass


@dataclass(eq=False)
class Undefined(Node):
    """`undefined`: no value (only as what a declaration or an assignment gives)."""


@dataclass(eq=False)
class FPartExpr:
    expr: Node
    spec: str
    debug: str | None


@dataclass(eq=False)
class FString(Node):
    parts: list  # bytes | FPartExpr


@dataclass(eq=False)
class EnumLit(Node):
    name: str


@dataclass(eq=False)
class FieldInit:
    name: str | None
    value: Node


@dataclass(eq=False)
class AnonLit(Node):
    """.{ ... }"""
    items: list[FieldInit]


@dataclass(eq=False)
class TypedLit(Node):
    """T{ ... }"""
    type: Node
    items: list[FieldInit]


@dataclass(eq=False)
class ArrayLit(Node):
    elems: list[Node]


@dataclass(eq=False)
class TupleLit(Node):
    elems: list[Node]


@dataclass(eq=False)
class Unary(Node):
    op: str  # - ~ !
    operand: Node


@dataclass(eq=False)
class PtrType(Node):
    elem: Node
    mut: bool
    volatile: bool = False


@dataclass(eq=False)
class ManyPtrType(Node):
    elem: Node
    mut: bool
    volatile: bool = False


@dataclass(eq=False)
class SliceType(Node):
    """[]T  (an unsized array; *[]T is a slice)"""
    elem: Node


@dataclass(eq=False)
class ArrayType(Node):
    length: Node | None  # None means [.] (inferred)
    elem: Node


@dataclass(eq=False)
class OptType(Node):
    elem: Node


@dataclass(eq=False)
class ComplType(Node):
    elem: Node | None


@dataclass(eq=False)
class AlignType(Node):
    align: Node
    elem: Node


@dataclass(eq=False)
class Binary(Node):
    op: str
    left: Node
    right: Node


@dataclass(eq=False)
class Range(Node):
    lo: Node | None
    hi: Node | None
    inclusive: bool


@dataclass(eq=False)
class Decl(Node):
    """`target: type = value` in all of its forms."""
    target: Node  # Name | Member
    type: Node | None
    value: Node | None
    is_static: bool = False
    is_thread: bool = False    # `static.thread`: one per thread
    extern: str | None = None  # library name for extern declarations
    is_extern: bool = False


@dataclass(eq=False)
class Assign(Node):
    op: str  # = += -= ...
    target: Node
    value: Node


@dataclass(eq=False)
class Call(Node):
    func: Node
    args: list[Node]


@dataclass(eq=False)
class Index(Node):
    target: Node
    index: Node


@dataclass(eq=False)
class ManyPtrOf(Node):
    """x[&] / x[mut&]"""
    target: Node
    mut: bool


@dataclass(eq=False)
class Member(Node):
    target: Node
    name: str | int
    quoted: bool = False     # written `x.@"name"`: never the builtin `x.type`


@dataclass(eq=False)
class Deref(Node):
    target: Node


@dataclass(eq=False)
class Probe(Node):
    """The left operand shared by both readings of a `Choice`; generated once."""
    inner: Node


@dataclass(eq=False)
class Choice(Node):
    """`x*(...)` and `x*-y` read two ways: a dereference (`f*(1)`, `p* - 1`)
    when `x` is a pointer, a multiplication (`a*(b + c)`, `a*-b`) otherwise.
    The parser builds both readings; the type of `x` picks one. Tools that
    walk the tree only see `deref` (the other fields are marked `skip`)."""
    deref: Node
    mul: Node = field(metadata={'skip': True})
    probe: Probe = field(metadata={'skip': True})


@dataclass(eq=False)
class AddrOf(Node):
    target: Node
    mut: bool


@dataclass(eq=False)
class Unwrap(Node):
    target: Node


@dataclass(eq=False)
class Bind(Node):
    """`x => capture` (capture is a Decl, a Name or `_`)."""
    value: Node
    capture: Node


@dataclass(eq=False)
class OrElse(Node):
    value: Node
    default: Node


@dataclass(eq=False)
class IfExpr(Node):
    then: Node
    cond: Node
    else_: Node


@dataclass(eq=False)
class Try(Node):
    value: Node


@dataclass(eq=False)
class Param:
    pos: Pos
    name: str | None
    type: Node | None
    default: Node | None
    noalias: bool = False     # `noalias p: *mut T`: C's `restrict`


@dataclass(eq=False)
class ProcLit(Node):
    params: list[Param]
    ret: Node | None          # None: no return value
    ret_inferred: bool        # `->` with nothing after it
    body: Block | None        # None: procedure type
    callconv: Node | None = None
    variadic: bool = False    # `proc(fmt: [*]u8, ..)`: C's variadic functions (extern only)
    inline: bool = False      # `proc.inline(...)`: always inlined
    noinline: bool = False    # `proc.noinline(...)`: never inlined


@dataclass(eq=False)
class StructField:
    pos: Pos
    name: str
    type: Node
    default: Node | None
    using: bool = False


@dataclass(eq=False)
class StructType(Node):
    fields: list[StructField]
    modifier: str | None = None   # packed
    modifier_args: list[Node] = field(default_factory=list)


@dataclass(eq=False)
class UnionVariant:
    pos: Pos
    name: str
    type: Node | None
    value: Node | None


@dataclass(eq=False)
class UnionType(Node):
    variants: list[UnionVariant]
    modifier: str | None = None   # raw | tag
    modifier_args: list[Node] = field(default_factory=list)


@dataclass(eq=False)
class NamespaceLit(Node):
    body: list[Node]


# ---------------------------------------------------------------- statements

@dataclass(eq=False)
class Block(Node):
    stmts: list[Node]
    label: str | None = None
    end: Any = None          # position of the closing `}`


@dataclass(eq=False)
class If(Node):
    cond: Node
    then: Block
    else_: Node | None
    label: str | None = None


@dataclass(eq=False)
class While(Node):
    cond: Node
    body: Block
    label: str | None = None


@dataclass(eq=False)
class ForItem:
    pos: Pos
    capture: Any   # None (_), str (`x:` declares), Name (`x` assigns an existing
                   # variable), or a list of captures (destructuring)
    capture_type: Node | None
    iterable: Node
    step: Node | None


@dataclass(eq=False)
class For(Node):
    items: list[ForItem]
    body: Block
    label: str | None = None


@dataclass(eq=False)
class SwitchArm:
    pos: Pos
    patterns: list[Node]       # empty for else
    capture: Node | None       # Decl/Name/None
    by_ref: bool
    body: Block


@dataclass(eq=False)
class Switch(Node):
    subject: Node
    arms: list[SwitchArm]
    label: str | None = None


@dataclass(eq=False)
class With(Node):
    items: list[Node]
    body: Node


@dataclass(eq=False)
class Defer(Node):
    body: Node
    label: str | None = None


@dataclass(eq=False)
class Return(Node):
    value: Node | None


@dataclass(eq=False)
class Break(Node):
    label: str | None


@dataclass(eq=False)
class Continue(Node):
    label: str | None
    value: Node | None


@dataclass(eq=False)
class Using(Node):
    value: Node


@dataclass(eq=False)
class Export(Node):
    names: list[Node]


@dataclass(eq=False)
class ExprStmt(Node):
    expr: Node


@dataclass(eq=False)
class Module:
    filename: str
    body: list[Node]
