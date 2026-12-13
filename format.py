"""`noxc fmt`: the standard layout of Nox code.

The layout follows one rule, as Zig's formatter does with trailing commas:
a `{ }`, `( )` or `[ ]` group whose last item ends with its separator (`,`
or `;`) is written one item per line; without it, the group is written on
one line. A statement that ends with a block (`if c { ... }`) counts as
ended. So

    if cond { x = 2 }          stays on one line, and
    if cond {
        x = 2;                 stays expanded.
    }

Everything else is canonical: indentation (4 spaces), spaces around binary
operators and none around postfix ones, one space after `,` and `;`, at most
one blank line in a row. Comments are kept; a comment after code keeps its
column when the code before it didn't change. The result must parse to the
same syntax tree as the input, or nothing is written.
"""
from __future__ import annotations

import dataclasses
import re

from . import grammar as G
from .errors import CompileError
from .syntax import ast as A
from .syntax.lexer import SPACE, LineLexer, Token
from .syntax.parser import parse

INDENT = '    '
OPEN, CLOSE = '([{', ')]}'
#: tokens after which an operand ends (so a following `*`, `-`, `(` ... is postfix or binary)
OPERAND_END_KINDS = ('IDENT', 'INT', 'FLOAT', 'STRING', 'CHAR', 'FSTRING', 'LABEL', 'SLABEL')
OPERAND_END_KEYWORDS = {'true', 'false', 'null', 'Self'}
SPACED_KEYWORDS = {'and', 'or', 'orelse', 'in', 'by', 'do', 'else', 'if'}


class Comment:
    def __init__(self, text: str, line: int, col: int, own_line: bool):
        self.text, self.line, self.col, self.own_line = text, line, col, own_line


class Group:
    """A bracketed group: its tokens and subgroups, by line."""
    def __init__(self, open_tok: Token | None):
        self.open = open_tok
        self.close: Token | None = None
        self.children: list = []       # Token | Group | Comment | 'blank'
        self.block = False             # a `{ }` of statements (separator `;`)
        self.typed_lit = False         # `P{ ... }`: no space before the brace


# ------------------------------------------------------------ reading
def read(src: str, path: str) -> Group:
    """The file as a tree of groups, with its comments and blank lines."""
    tree = parse(src, path)
    blocks, typed = set(), set()

    def walk(n):
        if dataclasses.is_dataclass(n) and not isinstance(n, type):
            if isinstance(n, A.Block):
                blocks.add((n.pos.line, n.pos.col))
            if type(n).__name__ == 'TypedLit':
                typed.add((n.pos.line, n.pos.col))
            for f in dataclasses.fields(n):
                if not f.metadata.get('skip'):
                    walk(getattr(n, f.name))
        elif isinstance(n, (list, tuple)):
            for x in n:
                walk(x)
    walk(tree.body)

    root = Group(None)
    root.block = True
    stack = [root]
    for row, line in enumerate(src.split('\n'), 1):
        lexer = LineLexer(line, path, row)
        toks = lexer.tokenize()
        if not toks and not line.strip():
            stack[-1].children.append('blank')
            continue
        for t in toks:
            if t.kind == 'SYMBOL' and t.value in OPEN:
                g = Group(t)
                g.block = (t.pos.line, t.pos.col) in blocks
                g.typed_lit = (t.pos.line, t.pos.col) in typed
                stack[-1].children.append(g)
                stack.append(g)
                prev = next((x for x in reversed(stack[-2].children[:-1]) if isinstance(x, (Token, Group))), None)
                if t.value == '{' and isinstance(prev, Token) and prev.value == 'namespace':
                    g.block = True                       # `namespace { decls }`
            elif t.kind == 'SYMBOL' and t.value in CLOSE and len(stack) > 1:
                stack[-1].close = t
                stack.pop()
            else:
                stack[-1].children.append(t)
        end = toks[-1].pos.col - 1 + len(toks[-1].text) if toks else 0
        j = SPACE.match(line, end).end()
        if line.startswith(G.LINE_COMMENT, j):
            stack[-1].children.append(Comment(line[j:].rstrip(), row, j, own_line=not toks))
    return root


# ------------------------------------------------------------ items
def items_of(g: Group) -> tuple[list[list], bool]:
    """Splits a group into items (separated by `,` / `;`, or ended by a block
    in a statement group, or by a new line after a `}`). Returns the items
    (each a list of Token | Group | Comment | 'blank') and whether the group
    ends with a separator (so it is written one item per line)."""
    if g.block or g.open is None:
        seps = (';',)               # statements (a `,` there belongs to a statement)
    elif g.open.value == '{':
        seps = (',', ';')           # fields, prongs, list items
    else:
        seps = (',',)
    # a switch body: a prong ends with its `do { }` or `else { }` block, and
    # prongs are always written one per line (`1, 2 do { } else { }`)
    prongs = any(isinstance(c, Token) and c.kind == 'KEYWORD' and c.value == 'do' for c in g.children)
    if prongs:
        return switch_prongs(g), True
    items, cur, trailing = [], [], False
    last_line = None
    for c in g.children:
        if isinstance(c, Token) and c.kind == 'SYMBOL' and c.value in seps:
            cur.append(c)
            items.append(cur)
            cur, trailing = [], True
            continue
        if isinstance(c, Comment) and not c.own_line and not cur and items:
            items[-1].append(c)                   # `a: T,   // about a`
            continue
        if (c == 'blank' or isinstance(c, Comment) and c.own_line) and cur and _ends_block(cur):
            items.append(cur)                     # after `while x { }`: starts the next item
            cur = []
        if isinstance(c, (Token, Group)):
            line = (c.pos.line if isinstance(c, Token) else c.open.pos.line)
            if cur and _ends_block(cur) and last_line is not None and line > last_line:
                items.append(cur)                 # `while x { }` then a new line
                cur = []
            last_line = (c.close.pos.line if isinstance(c, Group) and c.close else
                         c.pos.line if isinstance(c, Token) else last_line)
            trailing = False
        cur.append(c)
    if cur:
        items.append(cur)
        if any(isinstance(x, (Token, Group)) for x in cur):
            trailing = seps == (';',) and _ends_block(cur)
    return items, trailing


def switch_prongs(g: Group) -> list[list]:
    """The prongs of a switch body: each ends with the block after `do` or `else`."""
    items, cur = [], []
    prev = None
    for c in g.children:
        if c == 'blank' and not cur:
            if items:
                items.append(['blank'])
            continue
        cur.append(c)
        if isinstance(c, Group) and c.open.value == '{' and isinstance(prev, Token) and \
                prev.kind == 'KEYWORD' and prev.value in ('do', 'else'):
            items.append(cur)
            cur = []
        if isinstance(c, (Token, Group)):
            prev = c
    if cur:
        if items and all(isinstance(x, Comment) and not x.own_line for x in cur):
            items[-1] += cur                       # `else { }   // why`
        else:
            items.append(cur)
    # a comment on the same line as a prong's `}` stays with that prong
    out = []
    for it in items:
        if out and it and isinstance(it[0], Comment) and not it[0].own_line:
            out[-1] += [it[0]]
            it = it[1:]
            if not it:
                continue
        out.append(it)
    return out


def _ends_block(item) -> bool:
    """Whether a statement ends with a block (`if c { }`), not with a
    literal in braces (`return .{ }`, `return P{ .x = 1 }`)."""
    toks = [x for x in item if isinstance(x, (Token, Group))]
    if not toks or not isinstance(toks[-1], Group) or toks[-1].open.value != '{':
        return False
    before = toks[-2] if len(toks) > 1 else None
    literal = toks[-1].typed_lit or isinstance(before, Token) and before.kind == 'SYMBOL' and before.value == '.'
    return not literal


# ------------------------------------------------------------ writing
class Writer:
    def __init__(self, src: str):
        self.src_lines = src.split('\n')
        self.warnings: list[str] = []

    def file(self, root: Group) -> str:
        items, _ = items_of(root)
        lines = self.expanded(items, '', root)
        out = '\n'.join(lines).rstrip('\n')
        return re.sub(r'\n{3,}', '\n\n', out).strip('\n') + '\n'

    # one item per line
    def expanded(self, items, indent: str, g: Group) -> list[str]:
        lines: list[str] = []
        for item in items:
            parts = list(item)
            while parts and (parts[0] == 'blank' or isinstance(parts[0], Comment)):
                head = parts.pop(0)                  # comments and blank lines before the code, in order
                if head == 'blank':
                    if lines and lines[-1] != '':
                        lines.append('')
                else:
                    lines.append(indent + head.text)
            parts = [x for x in parts if x != 'blank']
            if not parts:
                continue
            code, tail = self.item(parts, indent)
            first, *rest = code.split('\n')
            lines.append(indent + first)
            lines += rest
            for cm in tail:
                lines[-1] = self.attach(lines[-1], cm)
        return lines

    def attach(self, line: str, cm: Comment) -> str:
        orig = self.src_lines[cm.line - 1]
        if orig[:cm.col].rstrip() == line.rstrip() and len(line) < cm.col:
            return line + ' ' * (cm.col - len(line)) + cm.text      # unchanged code: keep the column
        return line + ' ' + cm.text

    def item(self, parts, indent: str) -> tuple[str, list[Comment]]:
        """One item on a line (nested expanded groups add lines)."""
        toks = [p for p in parts if not isinstance(p, Comment)]
        tail = [p for p in parts if isinstance(p, Comment)]
        return self.inline(toks, indent), tail

    def inline(self, toks: list, indent: str) -> str:
        # `x*(...)` and `x*-y` mean a dereference or a multiplication depending
        # on the type of x: around them, the source's spacing is kept
        keep = set()
        for i, t in enumerate(toks):
            if isinstance(t, Token) and t.kind == 'SYMBOL' and t.value == '*' and i and \
                    self.operand_end(toks[i - 1], toks[i - 2] if i > 1 else None) and \
                    self.star_amp(t, toks[i + 1] if i + 1 < len(toks) else None) == 'either':
                keep |= {i, i + 1}
                if i + 1 < len(toks) and isinstance(toks[i + 1], Token) and toks[i + 1].value == '-':
                    keep.add(i + 2)
        out = ''
        for i, t in enumerate(toks):
            prev = toks[i - 1] if i else None
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            piece = self.group(t, indent) if isinstance(t, Group) else t.text
            if prev is None:
                pass
            elif i in keep:
                if self.start_col(t) > self.end_col(prev) + 1:
                    out += ' '
            elif self.space_between(prev, t, nxt, toks[i - 2] if i > 1 else None,
                                    toks[i - 3] if i > 2 else None):
                out += ' '
            out += piece
        return out

    def group(self, g: Group, indent: str) -> str:
        o, c = g.open.value, (g.close.value if g.close else '')
        items, trailing = items_of(g)
        content = [x for x in g.children if x != 'blank']
        if not content:
            return '{ }' if o == '{' else o + c     # an empty block or literal: `{ }`, `.{ }`
        comments = any(isinstance(x, Comment) for x in g.children)
        if trailing or comments:
            head = o
            first = next((x for x in g.children if x != 'blank'), None)
            if isinstance(first, Comment) and not first.own_line:
                head = self.attach(o, first)         # `{   // about the block`
                items = [[x for x in it if x is not first] for it in items]
            inner = self.expanded(items, indent + INDENT, g)
            return head + '\n' + '\n'.join(inner) + '\n' + indent + c
        parts = []
        for k, item in enumerate(items):
            text, _ = self.item([x for x in item if x != 'blank'], indent)
            parts.append(text)
        body = ' '.join(parts)
        if g.block and sum(1 for it in items if self.is_statement(it)) > 1:
            self.warnings.append(f'{g.open.pos.line}: several statements on one line; '
                                 f'end the last one with `;` to put each on its own line')
        return f'{{ {body} }}' if o == '{' else o + body + c

    @staticmethod
    def is_statement(item) -> bool:
        return any(isinstance(x, (Token, Group)) for x in item)

    # spacing between two neighbors on a line
    def space_between(self, p, t, nxt, pp, ppp=None) -> bool:
        pv = p.open.value if isinstance(p, Group) else p.value
        if isinstance(t, Group):
            o = t.open.value
            if o == '(':
                if self.is_prefix(p, pp, ppp):
                    return False                             # ~(x), -(a + b)
                return not self.operand_end(p, pp, t, ppp) and not (
                    isinstance(p, Token) and (p.value in ('proc', '.', 'align') or p.kind == 'SYMBOL' and p.value in G.RANGE_OPS))   # 0..(n + 1)
            if o == '[':
                return not self.operand_end(p, pp, t, ppp) and not self.is_prefix(p, pp, ppp) and \
                    not (isinstance(p, Token) and p.value in ('(', '['))
            if o == '{':
                if isinstance(p, Token) and p.value == '.':
                    return False
                return not t.typed_lit
        if isinstance(p, Group):
            if p.open.value == '(' and isinstance(pp, Token) and pp.value == 'align':
                return True                                  # align(16) u32
            if p.open.value == '[' and self.type_follows(t) and (
                    not [c for c in p.children if c != 'blank'] or   # `[]T` is always a slice type
                    not self.operand_end(pp, ppp, p) or
                    isinstance(pp, Group) and pp.open.value == '[' and not self.operand_end(ppp, None, pp)):
                return False                                 # [4]u8, []T, [*mut]u8, [2][4]u8
            return self.space_after_operand(t, nxt, p, True)
        tv = t.value if t.kind != 'FSTRING' else None
        # punctuation
        if t.kind == 'SYMBOL' and tv in (',', ';'):
            return False
        if p.kind == 'SYMBOL' and pv in (',', ';'):
            return True
        if p.kind == 'SYMBOL' and pv == '.' or t.kind == 'SYMBOL' and tv == '.' and self.operand_end(p, pp, t, ppp):
            return False
        if t.kind == 'SYMBOL' and tv in G.RANGE_OPS and p.kind == 'KEYWORD' and \
                pv not in OPERAND_END_KEYWORDS:
            return True                                      # `in ..10`, `return ..`
        if t.kind == 'SYMBOL' and tv in G.RANGE_OPS or p.kind == 'SYMBOL' and pv in G.RANGE_OPS:
            return False
        if t.kind == 'SYMBOL' and tv == ':':
            return nxt is not None and isinstance(nxt, Token) and nxt.value == '=' and \
                nxt.pos.col == t.pos.col + 1                   # `x := v`
        if p.kind == 'SYMBOL' and pv == ':':
            if isinstance(t, Token) and t.value == '=' and t.pos.col == p.pos.col + 1:
                return False
            return True
        if p.kind == 'KEYWORD' and pv == 'mut' and t.kind == 'SYMBOL' and tv == '&':
            return False
        if t.kind == 'KEYWORD' and tv == 'mut':
            return not (p.kind == 'SYMBOL' and pv == '*' and not self.operand_end(pp, ppp, p))   # *mut T
        if p.kind == 'KEYWORD' and pv == 'mut' and isinstance(pp, Token) and pp.value == '*' \
                and isinstance(t, Token) and t.kind == 'SYMBOL' and t.value == ']':
            return False                                     # [*mut]
        if p.kind == 'KEYWORD' and pv in G.MODIFIERS and t.kind == 'SYMBOL' and tv == '.':
            return False                                     # struct.packed
        # operators
        if self.operand_end(p, pp, t, ppp):
            return self.space_after_operand(t, nxt, p, False)
        if p.kind == 'SYMBOL' and (pv in G.PREFIX_OPS or pv in ('?', '*', '&')) and self.is_prefix(p, pp, ppp):
            return False                                     # -x, !x, ?T, *T
        if p.kind == 'KEYWORD':
            return True
        return True

    def space_after_operand(self, t, nxt, p, group_before) -> bool:
        if isinstance(t, Group):
            return True
        tv = t.value
        if t.kind == 'SYMBOL':
            if tv in (',', ';', '.'):
                return False
            if tv in G.RANGE_OPS:
                return False
            if tv == '?':
                return False                                 # x?
            if tv in ('*', '&'):
                reading = self.star_amp(t, nxt)
                if reading == 'postfix':
                    return False
                if reading == 'either':                       # decided by types: keep the source's spacing
                    return t.pos.col > self.end_col(p) + 1
                return True
            if tv == ':':
                return False
            return True
        return True

    def star_amp(self, t: Token, nxt) -> str:
        if nxt is None:
            return 'postfix'
        if isinstance(nxt, Group):
            o = nxt.open.value
            if o == '[':
                return 'postfix'
            if o == '(' and t.value == '*':
                return 'either'
            if o == '{':
                return 'postfix'
            return 'binary'
        if nxt.kind in ('SYMBOL',):
            v = nxt.value
            if v in ('.', '*', '&') or v in G.RANGE_OPS:
                return 'postfix'
            if t.value == '*' and v == '-':
                return 'either'
            if v in G.PREFIX_OPS or v in ('?',):
                return 'binary' if v in ('-', '~', '!') else 'postfix'
            return 'postfix'
        if nxt.kind == 'KEYWORD' and nxt.value not in OPERAND_END_KEYWORDS and nxt.value not in ('proc', 'struct', 'union', 'try', 'compl'):
            return 'postfix'
        return 'binary'

    @staticmethod
    def end_col(p) -> int:
        if isinstance(p, Group):
            return p.close.pos.col if p.close else 0
        return p.pos.col + len(p.text) - 1

    def operand_end(self, p, pp, after=None, ppp=None) -> bool:
        """Does an operand end with `p` (`after` being the token that follows)?"""
        if p is None:
            return False
        if isinstance(p, Group):
            if p.open.value == '[' and isinstance(after, Token) and after.value in ('*', '?'):
                if not [c for c in p.children if c != 'blank']:
                    return False                       # `*[]*T`: an empty `[]` starts a type
                ambiguous = isinstance(pp, Token) and pp.value in ('*', '?', '&')   # (without what precedes it)
                if pp is not None and not ambiguous and not self.operand_end(pp, ppp):
                    return False                       # `== [2]*u8`: so does `[N]` after an operator
            # `align(16)` starts a type: what follows is that type, not an index or a call
            return not (p.open.value == '(' and isinstance(pp, Token) and pp.value == 'align')
        if p.kind in OPERAND_END_KINDS:
            return True
        if p.kind == 'KEYWORD':
            return p.value in OPERAND_END_KEYWORDS
        if p.kind == 'SYMBOL' and p.value == '?':
            return self.operand_end(pp, ppp)          # x? (postfix) vs ?T (prefix)
        if p.kind == 'SYMBOL' and p.value == '&' and isinstance(pp, Token) and pp.value == 'mut':
            return True                                # x mut&
        if p.kind == 'SYMBOL' and p.value in ('*', '&'):
            if not self.operand_end(pp, ppp, p):
                return False                           # prefix *T
            reading = self.star_amp(p, after)
            if reading == 'either':                    # keep the source's reading
                return after is not None and self.start_col(after) == p.pos.col + 1 and \
                    p.pos.col == self.end_col(pp) + 1
            return reading == 'postfix'
        return False

    @staticmethod
    def type_follows(t) -> bool:
        """After `[N]`: does a type start here (an array type), not an operator?"""
        if isinstance(t, Group):
            return t.open.value in '(['
        if t.kind == 'IDENT':
            return True
        if t.kind == 'KEYWORD':
            return t.value in ('proc', 'struct', 'union', 'mut', 'Self', 'align')
        return t.kind == 'SYMBOL' and t.value in ('*', '?')

    @staticmethod
    def start_col(t) -> int:
        return t.open.pos.col if isinstance(t, Group) else t.pos.col

    def is_prefix(self, p, pp, ppp=None) -> bool:
        if isinstance(p, Token) and p.value == '&' and isinstance(pp, Token) and pp.value == 'mut':
            return False
        return isinstance(p, Token) and p.kind == 'SYMBOL' and p.value in ('-', '~', '!', '?', '*', '&') \
            and not self.operand_end(pp, ppp, p)


# ------------------------------------------------------------ checking
def shape(node):
    """A syntax tree without positions, to compare two parses."""
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return (type(node).__name__,) + tuple(
            (f.name, shape(getattr(node, f.name))) for f in dataclasses.fields(node)
            if f.name not in ('pos', 'end') and not f.metadata.get('skip'))
    if isinstance(node, (list, tuple)):
        return tuple(shape(x) for x in node)
    return node


def format_source(src: str, path: str = '<input>') -> tuple[str, list[str]]:
    """The formatted source and style warnings. Raises CompileError if the
    source doesn't parse, or if formatting would change its meaning."""
    w = Writer(src)
    out = w.file(read(src, path))
    if shape(parse(out, path).body) != shape(parse(src, path).body):
        raise CompileError('internal formatter error: the result would mean something else; nothing written')
    return out, w.warnings
