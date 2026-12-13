"""Pratt parser for Nox.

Binding powers come from grammar/operators.json (`levels`, `binary`,
`assign`, `range`); the shape of each construct (calls, literals, blocks,
statements) is code. Two context flags resolve the classic ambiguities:

* ``no_struct``  -- in `if`/`while`/`switch`/`for` heads `x {` starts the
  body, not a struct literal (parenthesize to get one);
* ``no_arrow``   -- in switch prongs `=>` introduces the capture.
* ``no_ternary`` -- in `with` items `if` starts the statement.

Postfix `*` and `&` versus binary `*` and `&` are told apart by what follows
and by spacing: `x* = 1`, `p*.x`, `f*(a)` and `x& - y` are postfix,
`a * b` and `a & b` are binary.
"""
from __future__ import annotations

from .. import grammar as G
from ..errors import CompileError
from . import ast as A
from .lexer import Token, tokenize

P_ASSIGN = G.PREC['assign']
P_CONTROL = G.PREC['control']
P_RANGE = G.PREC['range']
P_OR = G.PREC['or']
P_AND = G.PREC['and']
P_BIND = G.PREC['bind']
P_DECL = G.PREC['decl']
P_PREFIX = G.PREC['prefix']

#: tokens that can begin an expression operand
OPERAND_KINDS = frozenset({'IDENT', 'INT', 'FLOAT', 'STRING', 'CHAR', 'FSTRING'})
OPERAND_KEYWORDS = frozenset({'true', 'false', 'null', 'undefined', 'proc', 'struct', 'union',
                              'namespace', 'compl', 'try', 'align', 'linksection'})
OPERAND_SYMBOLS = frozenset({'(', '[', '.', '*', '?'}) | G.PREFIX_OPS | G.RANGE_OPS
#: statements that may be labeled with @name
LABELABLE = (A.Block, A.If, A.While, A.For, A.Switch, A.Defer)
#: expression nodes that are statements on their own
STATEMENT_NODES = (A.Decl, A.Assign, A.Block, A.If, A.While, A.For, A.Switch,
                   A.With, A.Defer, A.Return, A.Break, A.Continue, A.Using)


BIND_CAPTURE = "after '=>' comes the name it binds: `v`, `v:` or `v: T`"


def is_capture(n) -> bool:
    """What `=>` binds: `v`, `v:`, `v: T`, or a tuple of those (`(x:, _)`)."""
    if isinstance(n, A.TupleLit):
        return all(is_capture(e) for e in n.elems)
    if isinstance(n, A.Decl):
        return isinstance(n.target, A.Name) and n.value is None
    return isinstance(n, A.Name)


class Parser:
    def __init__(self, tokens: list[Token], filename: str):
        self.toks = tokens
        self.i = 0
        self.filename = filename
        self.no_struct = False   # disallow `x{...}` (conditions)
        self.no_arrow = False    # disallow `x => y` (switch patterns)
        self.no_ternary = False  # disallow `a if c else b` (with-items)

    # ------------------------------------------------------------- helpers
    @property
    def tok(self) -> Token:
        return self.toks[self.i]

    def peek(self, n: int = 1) -> Token:
        j = min(self.i + n, len(self.toks) - 1)
        return self.toks[j]

    def next(self) -> Token:
        t = self.toks[self.i]
        if t.kind != 'EOF':
            self.i += 1
        return t

    @property
    def prev(self) -> Token:
        return self.toks[self.i - 1]

    def error(self, msg: str, tok: Token | None = None):
        tok = tok or self.tok
        raise CompileError(msg, tok.pos)

    def at(self, kind: str, value=None) -> bool:
        return self.tok.is_(kind, value)

    def at_sym(self, *syms: str) -> bool:
        return self.tok.kind == 'SYMBOL' and self.tok.value in syms

    def at_kw(self, *kws: str) -> bool:
        return self.tok.kind == 'KEYWORD' and self.tok.value in kws

    def accept_sym(self, sym: str) -> bool:
        if self.at_sym(sym):
            self.next()
            return True
        return False

    def accept_kw(self, kw: str) -> bool:
        if self.at_kw(kw):
            self.next()
            return True
        return False

    def expect_sym(self, sym: str) -> Token:
        if not self.at_sym(sym):
            self.error(f"expected '{sym}', found {self.describe(self.tok)}")
        return self.next()

    def expect_kw(self, kw: str) -> Token:
        if not self.at_kw(kw):
            self.error(f"expected '{kw}', found {self.describe(self.tok)}")
        return self.next()

    def expect_ident(self) -> Token:
        if self.tok.kind != 'IDENT':
            self.error(f'expected identifier, found {self.describe(self.tok)}')
        return self.next()

    @staticmethod
    def describe(t: Token) -> str:
        """How a token is named in error messages."""
        if t.kind == 'EOF':
            return 'end of file'
        if t.kind in ('SYMBOL', 'KEYWORD'):
            return f"'{t.value}'"
        if t.kind == 'IDENT':
            return f"identifier '{t.value}'"
        return t.kind.lower()

    @staticmethod
    def starts_operand(t: Token) -> bool:
        """Can token `t` begin an expression operand?"""
        if t.kind in OPERAND_KINDS:
            return True
        if t.kind == 'KEYWORD':
            return t.value in OPERAND_KEYWORDS
        return t.kind == 'SYMBOL' and t.value in OPERAND_SYMBOLS

    def with_flags(self, fn, no_struct=None, no_arrow=None):
        """Runs `fn` with the context flags changed, restoring them afterwards."""
        saved = self.no_struct, self.no_arrow, self.no_ternary
        if no_struct is not None:
            self.no_struct = no_struct
            if no_struct is False:
                self.no_ternary = False
        if no_arrow is not None:
            self.no_arrow = no_arrow
        try:
            return fn()
        finally:
            self.no_struct, self.no_arrow, self.no_ternary = saved

    def parse_list(self, close: str, item, seps=(',',)) -> list:
        """Items separated by `seps` (a trailing separator is allowed) up to
        the symbol `close`, which is consumed. Brackets reset the context flags."""
        def run():
            items = []
            while not self.at_sym(close):
                items.append(item())
                if not any(self.accept_sym(sep) for sep in seps):
                    break
            self.expect_sym(close)
            return items
        return self.with_flags(run, no_struct=False, no_arrow=False)

    # --------------------------------------------------------- expressions
    def parse_expr(self, min_prec: int = 0) -> A.Node:
        left = self.parse_prefix()
        while True:
            nxt = self.parse_infix(left, min_prec)
            if nxt is None:
                return left
            left = nxt

    def parse_prefix(self) -> A.Node:
        """An operand or prefix construct (literals, names, type constructors, keywords)."""
        t = self.tok
        pos = t.pos
        k, v = t.kind, t.value
        if k == 'IDENT':
            self.next()
            return A.Name(pos, v)
        if k == 'INT':
            self.next()
            return A.IntLit(pos, v)
        if k == 'FLOAT':
            self.next()
            return A.FloatLit(pos, v, t.text)
        if k == 'STRING':
            self.next()
            return A.StrLit(pos, v)
        if k == 'CHAR':
            self.next()
            return A.CharLit(pos, v)
        if k == 'FSTRING':
            self.next()
            return self.parse_fstring(t)
        if k == 'KEYWORD':
            if v in ('true', 'false'):
                self.next()
                return A.BoolLit(pos, v == 'true')
            if v == 'null':
                self.next()
                return A.NullLit(pos)
            if v == 'undefined':
                self.next()
                return A.Undefined(pos)
            if v == 'proc':
                return self.parse_proc()
            if v == 'struct':
                return self.parse_struct()
            if v == 'union':
                return self.parse_union()
            if v == 'namespace':
                self.next()
                if not self.at_sym('{'):
                    return A.Name(pos, 'namespace')     # the type of modules and namespaces
                return A.NamespaceLit(pos, self.parse_braced_stmts())
            if v == 'compl':
                self.next()
                if not self.starts_operand(self.tok):
                    return A.ComplType(pos, None)
                return A.ComplType(pos, self.parse_expr(P_PREFIX))
            if v == 'align':
                self.next()
                self.expect_sym('(')
                n = self.with_flags(lambda: self.parse_expr(), no_struct=False)
                self.expect_sym(')')
                return A.AlignType(pos, n, self.parse_type_operand())
            if v == 'linksection':
                # `linksection(".dma") T`: the frozen compiler places nothing in
                # linker sections (the compiler it builds has none); just T
                self.next()
                self.expect_sym('(')
                self.with_flags(lambda: self.parse_expr(), no_struct=False)
                self.expect_sym(')')
                return self.parse_type_operand()
            if v == 'try':
                self.next()
                return A.Try(pos, self.parse_expr(P_PREFIX))      # as in Zig: `try a orelse b` is `(try a) orelse b`
            if v in ('return', 'break', 'continue', 'defer'):
                return self.parse_jump()
            if v == 'if':
                return self.parse_if()
            if v in ('while', 'for', 'switch', 'with'):
                return self.parse_statement()
            self.error(f"unexpected keyword '{v}'")
        if k == 'SYMBOL':
            if v == '(':
                return self.parse_paren()
            if v == '[':
                return self.parse_bracket_prefix()
            if v == '.':
                self.next()
                if self.at_sym('{'):
                    return A.AnonLit(pos, self.parse_field_inits())
                name = self.tok
                if name.kind not in ('IDENT', 'KEYWORD'):
                    self.error('expected name after \'.\'')
                self.next()
                return A.EnumLit(pos, name.value)
            if v in G.PREFIX_OPS:
                self.next()
                operand = self.parse_expr(P_PREFIX)
                if v == '-' and isinstance(operand, (A.IntLit, A.FloatLit)):
                    operand.value = -operand.value
                    operand.pos = pos
                    if isinstance(operand, A.FloatLit):
                        operand.negative = not operand.negative
                    return operand
                return A.Unary(pos, v, operand)
            if v == '*':
                self.next()
                mut = self.accept_kw('mut')
                volatile = self.accept_kw('volatile')
                return A.PtrType(pos, self.parse_type_operand(), mut, volatile)
            if v == '?':
                self.next()
                return A.OptType(pos, self.parse_type_operand())
            if v in G.RANGE_OPS:
                self.next()
                if self.starts_operand(self.tok):
                    hi = self.parse_expr(P_RANGE + 1)
                    return A.Range(pos, None, hi, v == '..=')
                if v == '..=':
                    self.error("'..=' requires an upper bound")
                return A.Range(pos, None, None, False)
        if k in ('LABEL', 'SLABEL'):
            return self.parse_statement()
        self.error(f'expected expression, found {self.describe(t)}')

    def parse_type_operand(self) -> A.Node:
        """Operand of a prefix type constructor: `T{...}` binds to the whole type."""
        return self.with_flags(lambda: self.parse_expr(P_PREFIX), no_struct=True)

    def parse_fstring(self, t: Token) -> A.FString:
        parts = []
        for p in t.value:
            if isinstance(p, bytes):
                parts.append(p)
                continue
            end = Token('EOF', None, p.tokens[-1].pos)
            sub = Parser(p.tokens + [end], self.filename)
            expr = sub.parse_expr()
            if not sub.at('EOF'):
                sub.error('unexpected token in format string interpolation')
            parts.append(A.FPartExpr(expr, p.spec, p.debug))
        return A.FString(t.pos, parts)

    def parse_paren(self) -> A.Node:
        """`(x)`, tuples `(a, b)` / `(a,)` and the unit `()`."""
        pos = self.next().pos

        def run():
            if self.accept_sym(')'):
                return A.TupleLit(pos, [])
            first = self.parse_expr()
            if self.accept_sym(')'):
                return first
            self.expect_sym(',')
            return A.TupleLit(pos, [first] + self.parse_list(')', self.parse_expr))
        return self.with_flags(run, no_struct=False, no_arrow=False)

    def parse_bracket_prefix(self) -> A.Node:
        """After `[`: array literal, or the types `[]T`, `[N]T`, `[.]T`, `[*]T`, `[*mut]T`."""
        pos = self.next().pos   # [
        # []T
        if self.at_sym(']'):
            self.next()
            if self.starts_type_after_bracket():
                return A.SliceType(pos, self.parse_type_operand())
            return A.ArrayLit(pos, [])
        # [*]T  [*mut]T
        if self.at_sym('*') and (self.peek().is_('SYMBOL', ']') or self.peek().is_('KEYWORD', 'mut')):
            self.next()
            mut = self.accept_kw('mut')
            self.expect_sym(']')
            volatile = self.accept_kw('volatile')
            return A.ManyPtrType(pos, self.parse_type_operand(), mut, volatile)
        # [.]T
        if self.at_sym('.') and self.peek().is_('SYMBOL', ']'):
            self.next()
            self.next()
            return A.ArrayType(pos, None, self.parse_type_operand())

        elems = self.parse_list(']', self.parse_expr)
        if len(elems) == 1 and self.starts_type_after_bracket():
            return A.ArrayType(pos, elems[0], self.parse_type_operand())
        return A.ArrayLit(pos, elems)

    def starts_type_after_bracket(self) -> bool:
        """Whether `[x]` is followed by an element type (so it is `[N]T`, not a literal)."""
        t = self.tok
        if t.kind == 'IDENT':
            return True
        if t.kind == 'KEYWORD':
            return t.value in ('struct', 'union', 'proc', 'align', 'compl')
        if t.kind == 'SYMBOL':
            return t.value in ('[', '*', '?', '(')
        return False

    def parse_field_inits(self) -> list[A.FieldInit]:
        """`{ a, b }` or `{ .x = a, .y = b }` (after a type or `.`)."""
        self.expect_sym('{')

        def item():
            if self.at_sym('.') and self.peek().kind in ('IDENT', 'KEYWORD') and self.peek(2).is_('SYMBOL', '='):
                self.next()
                tok = self.next()
                self.check_member_name(tok.value, tok.pos, 'field', tok.text.startswith('@'))
                self.next()
                return A.FieldInit(tok.value, self.parse_expr(P_ASSIGN + 1))
            return A.FieldInit(None, self.parse_expr(P_ASSIGN + 1))
        return self.parse_list('}', item)

    def parse_proc(self) -> A.ProcLit:
        """`proc[.inline|.noinline][.callconv(..)](params) [-> ret] [{ body }]`."""
        pos = self.next().pos
        callconv = None
        inline = noinline = False
        while self.accept_sym('.'):
            name = self.expect_ident()
            if name.value not in G.MODIFIERS['proc']:
                self.error(f"unknown procedure modifier '{name.value}'", name)
            if name.value in ('inline', 'noinline'):    # no arguments: the `(` that follows opens the parameters
                inline = inline or name.value == 'inline'          # both: an error (gen_ProcLit)
                noinline = noinline or name.value == 'noinline'
                continue
            self.expect_sym('(')
            callconv = self.parse_expr()
            self.expect_sym(')')
        self.expect_sym('(')
        params = self.parse_list(')', self.parse_param_or_rest)
        variadic = bool(params) and params[-1].name == '..'
        if variadic:
            params.pop()
        if any(p.name == '..' for p in params):
            self.error('`..` (variadic arguments) must be the last parameter')
        ret = None
        ret_inferred = False
        if self.accept_sym('->'):
            if self.at_sym('{') or not self.starts_operand(self.tok):
                ret_inferred = True
            else:
                ret = self.with_flags(lambda: self.parse_expr(P_DECL + 1), no_struct=True)
        body = None
        if self.at_sym('{') and not self.no_struct:
            body = self.parse_block()
        elif self.at_sym('{') and self.no_struct and self.peek().is_('SYMBOL', '}'):
            body = self.parse_block()
        return A.ProcLit(pos, params, ret, ret_inferred, body, callconv, variadic, inline, noinline)

    def parse_param_or_rest(self) -> A.Param:
        """A parameter, or `..` (the variadic arguments of a C function)."""
        if self.at_sym('..') and (self.peek().is_('SYMBOL', ')') or self.peek().is_('SYMBOL', ',')):
            return A.Param(self.next().pos, '..', None, None)
        return self.parse_param()

    def parse_member(self, what: str):
        """`name: T [= default]` (also `name:` without a type).
        Returns (pos, name, type node, default node)."""
        first = self.tok
        pos = first.pos
        e = self.parse_expr(P_ASSIGN + 1)
        default = self.parse_expr(P_ASSIGN + 1) if self.accept_sym('=') else None
        if not (isinstance(e, A.Decl) and isinstance(e.target, A.Name)):
            raise CompileError(f'expected {what} `name: Type`', pos)
        self.check_member_name(e.target.name, e.target.pos, what, first.text.startswith('@'))
        return pos, e.target.name, e.type, default

    @staticmethod
    def check_member_name(name, pos, what, quoted=False):
        """`x.type` is always the type of x, so nothing can be named `type` after a
        dot, unless it is written `@"type"` (`x.@"type"` is the member)."""
        if name == 'type' and not quoted:
            raise CompileError(f"a {what} can't be named 'type': `x.type` is the type of x", pos)

    def parse_param(self) -> A.Param:
        """A procedure parameter: `[noalias] name: T = default`, `name:` or a bare type."""
        pos = self.tok.pos
        noalias = self.accept_kw('noalias')
        e = self.parse_expr(P_ASSIGN + 1)
        default = self.parse_expr(P_ASSIGN + 1) if self.accept_sym('=') else None
        if isinstance(e, A.Decl) and isinstance(e.target, A.Name):
            return A.Param(pos, e.target.name, e.type, default, noalias)
        if noalias:
            raise CompileError('`noalias` needs a named parameter: `noalias name: *mut T`', pos)
        if default is not None:
            self.error('a default value requires a named parameter')
        return A.Param(pos, None, e, None)

    def parse_struct(self) -> A.StructType:
        """`struct[.packed] { [using] name: T [= default], ... }`."""
        pos = self.next().pos
        modifier, margs = self.parse_type_modifier('struct')
        self.expect_sym('{')

        def field():
            fpos = self.tok.pos
            using = self.accept_kw('using')
            _, name, typ, default = self.parse_member('struct field')
            if typ is None:
                raise CompileError(f"struct field '{name}' needs a type", fpos)
            return A.StructField(fpos, name, typ, default, using)
        return A.StructType(pos, self.parse_list('}', field, (',', ';')), modifier, margs)

    def parse_union(self) -> A.UnionType:
        """`union[.raw|.tag(T)] { name[: T] [= tag], ... }`."""
        pos = self.next().pos
        modifier, margs = self.parse_type_modifier('union')
        self.expect_sym('{')
        variants = self.parse_list('}', lambda: A.UnionVariant(*self.parse_member('union variant')), (',', ';'))
        return A.UnionType(pos, variants, modifier, margs)

    def parse_type_modifier(self, kind: str):
        """`.packed`, `.ordered`, `.raw`, `.tag(T)` after `struct` / `union` (grammar/lexicon.json)."""
        modifier, margs = None, []
        if self.at_sym('.') and self.peek().kind in ('IDENT', 'KEYWORD'):
            self.next()
            tok = self.next()
            modifier = tok.value
            if modifier not in G.MODIFIERS[kind]:
                self.error(f"unknown {kind} modifier '{modifier}' (expected "
                           f"{', '.join(G.MODIFIERS[kind])})", tok)
            if self.accept_sym('('):
                margs = self.parse_list(')', self.parse_expr)
        return modifier, margs

    def parse_infix(self, left: A.Node, min_prec: int) -> A.Node | None:
        """One postfix or infix step after `left`, or None if the next token ends the expression."""
        t = self.tok
        k, v = t.kind, t.value
        pos = t.pos

        if k == 'SYMBOL':
            # ---------------------------------------------- postfix
            if v == '(':
                if isinstance(left, A.TupleLit):
                    return None                  # a tuple is never called: `(a, b) (c)` are two things
                self.next()
                args = self.parse_list(')', self.parse_expr)
                return A.Call(pos, left, args)
            if v == '[':
                return self.parse_index(left)
            if v == '{':
                if self.no_struct:
                    return None
                return A.TypedLit(pos, left, self.parse_field_inits())
            if v == '.':
                self.next()
                n = self.tok
                if n.kind in ('IDENT', 'KEYWORD'):
                    self.next()
                    return A.Member(pos, left, n.value, n.text.startswith('@'))
                if n.kind == 'INT':
                    self.next()
                    return A.Member(pos, left, n.value)
                if n.kind == 'SYMBOL' and n.value == '{' and not self.no_struct:
                    return A.TypedLit(pos, left, self.parse_field_inits())
                self.error("expected member name after '.'")
            if v == '?':
                self.next()
                return A.Unwrap(pos, left)
            if v in ('*', '&'):
                reading = self.star_amp_reading(t)
                if reading == 'either':
                    return self.parse_choice(left, min_prec)
                if reading == 'postfix':
                    self.next()
                    if v == '*':
                        return A.Deref(pos, left)
                    return A.AddrOf(pos, left, False)
            if v == ':':
                n = self.peek()
                if self.starts_operand(n):
                    if P_DECL < min_prec:
                        return None
                    self.next()
                    if isinstance(left, A.Member):
                        self.check_member_name(left.name, left.pos, 'declaration attached to a type', left.quoted)
                    typ = self.parse_expr(P_DECL + 1)
                    return A.Decl(pos, left, typ, None)
                self.next()
                if isinstance(left, A.Member):
                    self.check_member_name(left.name, left.pos, 'declaration attached to a type', left.quoted)
                return A.Decl(pos, left, None, None)
            if v in G.RANGE_OPS:
                if P_RANGE < min_prec:
                    return None
                self.next()
                if self.starts_operand(self.tok):
                    hi = self.parse_expr(P_RANGE + 1)
                    return A.Range(pos, left, hi, v == '..=')
                if v == '..=':
                    self.error("'..=' requires an upper bound")
                return A.Range(pos, left, None, False)
            # ---------------------------------------------- binary
            if v in G.BINARY:
                prec = G.BINARY[v]
                if prec < min_prec:
                    return None
                self.next()
                right = self.parse_expr(prec + 1)
                return A.Binary(pos, v, left, right)
            if v == '=>':
                if self.no_arrow or P_BIND < min_prec:
                    return None
                self.next()
                cap = self.parse_expr(P_BIND + 1)
                if not is_capture(cap):
                    raise CompileError(BIND_CAPTURE, cap.pos)
                return A.Bind(pos, left, cap)
            if v in G.ASSIGN_OPS:
                if P_ASSIGN < min_prec:
                    return None
                self.next()
                right = self.parse_expr(P_ASSIGN)
                if v == '=' and isinstance(left, A.Decl) and left.value is None:
                    left.value = right
                    return left
                return A.Assign(pos, v, left, right)
            return None

        if k == 'KEYWORD':
            if v == 'mut' and self.peek().is_('SYMBOL', '&'):
                self.next()
                self.next()
                return A.AddrOf(pos, left, True)
            if v in ('and', 'or'):
                prec = G.BINARY[v]
                if prec < min_prec:
                    return None
                self.next()
                return A.Binary(pos, v, left, self.parse_expr(prec + 1))
            if v == 'orelse':
                prec = G.BINARY[v]
                if prec < min_prec:
                    return None
                self.next()
                return A.OrElse(pos, left, self.parse_expr(prec + 1))
            if v == 'if':
                if P_CONTROL < min_prec or self.no_ternary:
                    return None
                self.next()
                cond = self.with_flags(lambda: self.parse_expr(P_CONTROL + 1), no_struct=False)
                self.expect_kw('else')
                other = self.parse_expr(P_CONTROL)
                return A.IfExpr(pos, left, cond, other)
        return None

    def star_amp_reading(self, t: Token) -> str:
        """Whether `*`/`&` after an operand is postfix (dereference / address
        of), binary (multiply / bit and), or 'either'. Spacing never matters:
        the next token decides, and where both readings make sense
        (`x*(...)`, `x*-y`) the type of `x` does (see `A.Choice`)."""
        n = self.peek()
        if not self.starts_operand(n):
            return 'postfix'                 # x* = 1, x& ), x*?
        if n.kind == 'SYMBOL':
            if n.value in ('.', '[', '*', '&', '?') or n.value in G.RANGE_OPS:
                return 'postfix'             # p*.x, a&[..], p**, x&*, p*..q, p*? (`?T` is a type, never a factor)
            if t.value == '*' and n.value in ('(', '-'):
                return 'either'              # f*(1) or a*(b), p*-1 or a*-b
        return 'binary'                      # a*b, a&(b | c), a&-b

    def parse_choice(self, left: A.Node, min_prec: int) -> A.Node:
        """Parses the rest of the expression both ways after an ambiguous `*`."""
        pos = self.tok.pos
        probe = A.Probe(left.pos, left)
        start = self.i

        def rest(first):
            node = first()
            while True:
                nxt = self.parse_infix(node, min_prec)
                if nxt is None:
                    return node, self.i
                node = nxt

        def deref():
            self.next()
            return A.Deref(pos, probe)

        def mul():
            if G.BINARY['*'] < min_prec:
                raise CompileError('no multiplication here', pos)
            self.next()
            return A.Binary(pos, '*', probe, self.parse_expr(G.BINARY['*'] + 1))

        readings = []
        error = None
        for first in (deref, mul):
            self.i = start
            try:
                readings.append(rest(first))
            except CompileError as e:
                readings.append(None)
                error = error or e
        d, m = readings
        if d is None and m is None:
            raise error
        if d is None or m is None:           # only one reading parses
            node, self.i = d or m
            return node
        if d[1] != m[1]:
            self.i = start
            self.error("ambiguous '*': put the dereference or the multiplication in parentheses")
        self.i = d[1]
        return A.Choice(pos, d[0], m[0], probe)

    def parse_index(self, left: A.Node) -> A.Node:
        """`x[i]`, `x[a..b]`, `x[&]`, `x[mut&]`."""
        pos = self.next().pos  # [
        if self.at_sym(']'):
            self.error('empty index: write the whole range, `x&[..]`')
        if self.at_sym('&') and self.peek().is_('SYMBOL', ']'):
            self.next()
            self.next()
            return A.ManyPtrOf(pos, left, False)
        if self.at_kw('mut') and self.peek().is_('SYMBOL', '&') and self.peek(2).is_('SYMBOL', ']'):
            self.next()
            self.next()
            self.next()
            return A.ManyPtrOf(pos, left, True)
        idx = self.with_flags(lambda: self.parse_expr(), no_struct=False, no_arrow=False)
        self.expect_sym(']')
        return A.Index(pos, left, idx)

    # ---------------------------------------------------------- statements
    def parse_braced_stmts(self) -> list[A.Node]:
        """`{ statements }`."""
        self.expect_sym('{')
        stmts = self.with_flags(lambda: self.parse_stmt_list('}'), no_struct=False, no_arrow=False)
        self.expect_sym('}')
        return stmts

    def parse_block(self, label: str | None = None) -> A.Block:
        pos = self.tok.pos
        stmts = self.parse_braced_stmts()
        block = A.Block(pos, stmts, label)
        block.end = self.prev.pos                  # the closing `}`
        return block

    def parse_stmt_list(self, end: str | None) -> list[A.Node]:
        stmts = []
        while True:
            if end is None and self.at('EOF'):
                break
            if end is not None and self.at_sym(end):
                break
            if self.at_sym(';'):
                self.error('empty statement: a `;` ends a statement, it is not one')
            stmt = self.parse_statement()
            stmts.append(stmt)
            if self.ends_with_block(stmt) and self.at_sym(';'):
                self.error("no `;` after a statement that ends with its block (`if`, `while`, `for`, "
                           "`switch`, `with`, `{ }`, `defer { }`, `export { }`): it would be an empty statement")
            if self.accept_sym(';'):
                continue
            if end is not None and self.at_sym(end):
                continue          # the last statement of a block: `{ x = 2 }`
            if self.ends_with_block(stmt):
                continue          # `if`, `while`, `for`, `switch`, `with`, `{ }`, `defer { }`
            self.error(f"expected ';' after statement, found {self.describe(self.tok)}")
        return stmts

    @staticmethod
    def ends_with_block(stmt) -> bool:
        """Statements that are blocks or end with their own block need no `;`
        (declarations always do, even `f := proc() { ... };`)."""
        if isinstance(stmt, A.Defer):
            return isinstance(stmt.body, A.Block)
        return isinstance(stmt, (A.Block, A.If, A.While, A.For, A.Switch, A.With, A.Export))

    def parse_statement(self) -> A.Node:
        """One statement (labels, blocks, control flow, declarations or an expression)."""
        t = self.tok
        pos = t.pos
        if t.kind in ('LABEL', 'SLABEL'):
            self.next()
            stmt = self.parse_statement()
            if isinstance(stmt, LABELABLE):
                if stmt.label is not None:
                    self.error('statement already has a label', t)
                stmt.label = t.value
                return stmt
            if isinstance(stmt, A.With):
                inner = stmt.body
                if hasattr(inner, 'label') and inner.label is None:
                    inner.label = t.value
                    return stmt
            raise CompileError('only blocks, loops, if, switch and defer can be labeled', pos)
        if t.kind == 'SYMBOL' and t.value == '{':
            return self.parse_block()
        if t.kind == 'KEYWORD':
            v = t.value
            if v == 'if':
                return self.parse_if()
            if v == 'while':
                self.next()
                cond = self.with_flags(lambda: self.parse_expr(), no_struct=True)
                return A.While(pos, cond, self.parse_block())
            if v == 'for':
                return self.parse_for()
            if v == 'switch':
                return self.parse_switch()
            if v == 'with':
                return self.parse_with()
            if v in ('return', 'break', 'continue', 'defer'):
                return self.parse_jump()
            if v == 'using':
                self.next()
                return A.Using(pos, self.parse_expr())
            if v == 'export':
                self.next()
                self.expect_sym('{')
                return A.Export(pos, self.parse_list('}', lambda: self.parse_expr(P_ASSIGN + 1)))
            if v == 'static':
                self.next()
                thread = False
                if self.at_sym('.') and self.peek().kind == 'IDENT':
                    self.next()
                    word = self.next()
                    if word.value != 'thread':
                        self.error(f"unknown modifier 'static.{word.value}' (there is `static.thread`)", word)
                    thread = True
                d = self.parse_statement()
                if not isinstance(d, A.Decl):
                    raise CompileError("'static' must be followed by a declaration", pos)
                d.is_static, d.is_thread = True, thread
                return d
            if v == 'extern':
                self.next()
                lib = None
                if self.at('STRING'):
                    lib = self.next().value.decode()
                d = self.parse_statement()
                if not isinstance(d, A.Decl):
                    raise CompileError("'extern' must be followed by a declaration", pos)
                d.is_extern = True
                d.extern = lib
                return d
        e = self.parse_expr()
        if isinstance(e, STATEMENT_NODES):
            return e
        return A.ExprStmt(e.pos, e)

    def parse_jump(self) -> A.Node:
        """`return`, `break`, `continue`, `defer`."""
        t = self.next()
        pos = t.pos
        v = t.value
        if v == 'defer':
            body = self.parse_statement()
            return A.Defer(pos, body)
        if v == 'return':
            if self.starts_operand(self.tok) or self.at_kw('if', 'try'):
                return A.Return(pos, self.parse_expr(P_ASSIGN))
            return A.Return(pos, None)
        label = None
        if self.at('LABEL') or self.at('SLABEL'):
            label = self.next().value
        if v == 'break':
            return A.Break(pos, label)
        value = None
        if self.starts_operand(self.tok):
            value = self.parse_expr(P_ASSIGN)
        return A.Continue(pos, label, value)

    def parse_if(self) -> A.If:
        """`if cond { } else if ... else { }`."""
        pos = self.next().pos
        cond = self.with_flags(lambda: self.parse_expr(), no_struct=True)
        then = self.parse_block()
        else_ = None
        if self.accept_kw('else'):
            if self.at_kw('if'):
                else_ = self.parse_if()
            else:
                else_ = self.parse_block()
        return A.If(pos, cond, then, else_)

    def parse_for(self) -> A.For:
        """`for capture[: T] in iterable [by step], ... { }`."""
        pos = self.next().pos
        items = []

        def item():
            ipos = self.tok.pos
            ctype = None
            tuple_ = self.at_sym('(')
            capture = self.parse_capture()
            if not tuple_ and self.prev_was_colon and not self.at_kw('in'):
                ctype = self.parse_expr(P_DECL + 1)
            self.expect_kw('in')
            it = self.parse_expr(P_RANGE)
            step = None
            if self.accept_kw('by'):
                step = self.parse_expr(P_RANGE + 1)
            return A.ForItem(ipos, capture, ctype, it, step)

        def inner():
            while True:
                items.append(item())
                if not self.accept_sym(','):
                    break
                if self.at_sym('{'):
                    break
        self.with_flags(inner, no_struct=True)
        return A.For(pos, items, self.parse_block())

    def parse_capture(self):
        if self.at_sym('('):
            self.next()
            caps = []
            while not self.at_sym(')'):
                caps.append(self.parse_capture())     # each part declares (`x:`) or assigns
                if not self.accept_sym(','):
                    break
            self.expect_sym(')')
            self.prev_was_colon = False
            return caps
        # `x:` declares a new variable; `x` alone assigns one that exists
        # (`:` always means a declaration)
        t = self.expect_ident()
        self.prev_was_colon = self.accept_sym(':')
        if t.value == '_':
            if self.prev_was_colon:
                raise CompileError('`_` is never declared: it is a sink you assign to', t.pos,
                                   ['write `for _ in ...` (without `:`)'])
            return None
        return t.value if self.prev_was_colon else A.Name(t.pos, t.value)

    def parse_switch(self) -> A.Switch:
        """`switch x { pattern, ... [mut&] [=> capture] do { } ... else { } }`: prongs
        follow each other with nothing in between, like `if { } else { }`."""
        pos = self.next().pos
        subject = self.with_flags(lambda: self.parse_expr(), no_struct=True)
        self.expect_sym('{')
        arms = []

        def inner():
            while not self.at_sym('}'):
                apos = self.tok.pos
                if self.accept_kw('else'):
                    body = self.parse_block()
                    arms.append(A.SwitchArm(apos, [], None, False, body))
                else:
                    patterns = []
                    capture = None
                    by_ref = False
                    while True:
                        p = self.parse_expr(P_RANGE)
                        if isinstance(p, A.AddrOf) and p.mut:
                            by_ref = True
                            p = p.target
                        patterns.append(p)
                        if self.at_sym('=>'):
                            self.next()
                            if self.at_sym('_') or (self.tok.kind == 'IDENT' and self.tok.value == '_'):
                                self.next()
                                capture = None
                            else:
                                capture = self.with_flags(lambda: self.parse_expr(P_BIND + 1), no_arrow=False)
                        if not self.accept_sym(','):
                            break
                        if self.at_kw('do'):
                            break
                    if not self.at_kw('do'):
                        self.error(f"expected 'do' before the body of a switch prong, found {self.describe(self.tok)}")
                    self.next()
                    body = self.parse_block()
                    arms.append(A.SwitchArm(apos, patterns, capture, by_ref, body))
                if self.at_sym(','):        # prongs follow each other, like `if { } else { }`
                    self.error("switch prongs aren't separated by ',': start the next prong after the `}`")
        self.with_flags(inner, no_struct=True, no_arrow=True)
        self.expect_sym('}')
        return A.Switch(pos, subject, arms)

    def parse_with(self) -> A.With:
        """`with item, ... stmt`: items are declarations (`x := v`) or `using ns`
        (also `with T: type { }` blocks at declaration level)."""
        pos = self.next().pos
        items = []

        def inner():
            saved = self.no_ternary
            self.no_ternary = True
            try:
                while True:
                    upos = self.tok.pos
                    if self.accept_kw('using'):
                        items.append(A.Using(upos, self.parse_expr()))
                    else:
                        items.append(self.parse_expr())
                    if not self.accept_sym(','):
                        break
            finally:
                self.no_ternary = saved
        self.with_flags(inner, no_struct=True)
        if self.at_sym('{'):
            body = self.parse_block()
        else:
            body = self.parse_statement()
        return A.With(pos, items, body)


# The language server (bootstrap/noxc/lsp.py) keeps the trees of the files it has
# parsed, by file: {filename: (src, module)}. None (the command line): no cache.
CACHE: dict | None = None


def parse(src: str, filename: str = '<input>') -> A.Module:
    """Parses a whole source file."""
    if CACHE is not None:
        hit = CACHE.get(filename)
        if hit is not None and hit[0] == src:
            return hit[1]
        module = parse_uncached(src, filename)
        CACHE[filename] = (src, module)
        return module
    return parse_uncached(src, filename)


def parse_uncached(src: str, filename: str) -> A.Module:
    toks = tokenize(src, filename)
    p = Parser(toks, filename)
    body = p.parse_stmt_list(None)
    return A.Module(filename, body)
