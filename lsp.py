"""`python -m noxc lsp`: the Nox language server.

Speaks the Language Server Protocol over stdin and stdout, so any editor
with an LSP client can use it (VS Code through editors/vscode, Kate, Neovim,
Helix, Zed, ...). One process lives as long as the editor: it keeps the
open documents, the parsed library files (`parser.CACHE`) and, per version
of a document, one check compile that answers every query about it (`Ide`).

What it offers: errors as you type (after a pause), semantic tokens, go to
definition, references, highlights, hover, outline, completion, rename,
formatting, signature help, quick fixes (the explicit `&`, `mut&` and `*`
Nox asks for, `_` for unused names), workspace symbols (Ctrl+T), call
hierarchy and Run/Test code lenses.

Requests are answered one at a time, in order; edits that arrive while a
request is being answered are applied before the next one.
"""
from __future__ import annotations

import json
import os
import queue
import re
import sys
import threading
import time
import traceback
from urllib.parse import quote, unquote, urlparse

from .syntax import ast as A
from .syntax import parser as P

DIAGNOSTICS_DELAY = 0.4        # seconds of quiet typing before a document is checked

TOKEN_TYPES = ['namespace', 'type', 'struct', 'enum', 'typeParameter', 'function', 'method',
               'property', 'enumMember', 'variable', 'parameter', 'selfParameter', 'modifier']
TOKEN_MODIFIERS = ['declaration', 'defaultLibrary', 'readonly']

# LSP SymbolKind / CompletionItemKind numbers, by the kinds bootstrap/noxc/ide.py uses
SYMBOL_KINDS = {'namespace': 3, 'type': 5, 'struct': 23, 'enum': 10, 'typeParameter': 26, 'function': 12,
                'method': 6, 'property': 8, 'enumMember': 22, 'variable': 13, 'constant': 14, 'parameter': 13}
COMPLETION_KINDS = {'namespace': 9, 'type': 7, 'struct': 22, 'enum': 13, 'typeParameter': 25, 'function': 3,
                    'method': 2, 'property': 5, 'enumMember': 20, 'variable': 6, 'constant': 21,
                    'parameter': 6, 'keyword': 14}


# ------------------------------------------------------------------ paths
def uri_to_path(uri: str) -> str:
    p = urlparse(uri)
    path = unquote(p.path)
    if os.name == 'nt' and re.match(r'^/[A-Za-z]:', path):
        path = path[1:]
    return os.path.normpath(path)


def path_to_uri(path: str) -> str:
    path = os.path.abspath(path).replace('\\', '/')
    if not path.startswith('/'):
        path = '/' + path
    return 'file://' + quote(path, safe='/:')


def same_file(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def rng(line, col, end_line, end_col) -> dict:
    return {'start': {'line': line, 'character': col}, 'end': {'line': end_line, 'character': end_col}}


def utf16(s: str) -> int:
    return len(s.encode('utf-16-le')) // 2


def offset_of(text: str, line: int, col16: int) -> int:
    """The index in `text` of a 0-based line and UTF-16 column."""
    start = 0
    for _ in range(line):
        nl = text.find('\n', start)
        if nl < 0:
            return len(text)
        start = nl + 1
    i, n = start, 0
    while i < len(text) and text[i] != '\n' and n < col16:
        n += 2 if ord(text[i]) > 0xFFFF else 1
        i += 1
    return i


def position_of(text: str, index: int) -> tuple[int, int]:
    """(0-based line, UTF-16 column) of an index in `text`."""
    line = text.count('\n', 0, index)
    start = text.rfind('\n', 0, index) + 1
    return line, utf16(text[start:index])


# ------------------------------------------------------------------ text scanning
def scan_brackets(text: str, start: int, end: int):
    """Scans text[start:end] as code, skipping strings, characters and
    comments; returns the brackets left open at `end` as [(char, index,
    commas at its level)]."""
    stack: list[list] = []
    i = start
    while i < end:
        c = text[i]
        if c == '/' and text.startswith('//', i):
            nl = text.find('\n', i)
            i = end if nl < 0 else nl
            continue
        if c in '"\'':
            i += 1
            while i < end and text[i] != c and text[i] != '\n':
                i += 2 if text[i] == '\\' else 1
            i += 1
            continue
        if c == '`':
            close = text.find('`', i + 1)
            i = end if close < 0 else close + 1
            continue
        if c in '([{':
            stack.append([c, i, 0])
        elif c in ')]}':
            if stack:
                stack.pop()
        elif c == ',' and stack:
            stack[-1][2] += 1
        i += 1
    return stack


def matching_close(text: str, open_index: int) -> int:
    """The index of the bracket closing the one at `open_index` (-1 if none)."""
    pairs = {'(': ')', '[': ']', '{': '}'}
    depth, i, n = 0, open_index, len(text)
    while i < n:
        c = text[i]
        if c == '/' and text.startswith('//', i):
            nl = text.find('\n', i)
            i = n if nl < 0 else nl
            continue
        if c in '"\'':
            i += 1
            while i < n and text[i] != c and text[i] != '\n':
                i += 2 if text[i] == '\\' else 1
            i += 1
            continue
        if c == '`':
            close = text.find('`', i + 1)
            i = n if close < 0 else close + 1
            continue
        if c in pairs:
            depth += 1
        elif c in ')]}':
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def split_top(text: str) -> list[str]:
    """`a, b(c, d), e` -> ['a', 'b(c, d)', 'e'] (commas at the top level)."""
    parts, depth, cur, i = [], 0, '', 0
    while i < len(text):
        c = text[i]
        if c in '"\'':
            j = i + 1
            while j < len(text) and text[j] != c:
                j += 2 if text[j] == '\\' else 1
            cur += text[i:j + 1]
            i = j + 1
            continue
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        if c == ',' and depth == 0:
            parts.append(cur.strip())
            cur = ''
        else:
            cur += c
        i += 1
    if cur.strip():
        parts.append(cur.strip())
    return parts


def postfix_end(text: str, i: int) -> int:
    """The end of the postfix expression starting at index i (`a.b[c](d)*`,
    `x&`, `f(y)?`), or -1 when what follows isn't one."""
    m = re.compile(r'[A-Za-z_]\w*|\d[\w.]*|"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'').match(text, i)
    if m is None:
        if i < len(text) and text[i] in '([':
            close = matching_close(text, i)
            if close < 0:
                return -1
            i = close + 1
        else:
            return -1
    else:
        i = m.end()
    while i < len(text):
        c = text[i]
        if c == '.' and i + 1 < len(text) and (text[i + 1].isalpha() or text[i + 1] == '_'):
            m = re.compile(r'[A-Za-z_]\w*').match(text, i + 1)
            i = m.end()
        elif c in '([':
            close = matching_close(text, i)
            if close < 0:
                return -1
            i = close + 1
        elif c in '*?&' and not text.startswith('&&', i) and not re.match(r'[*&]\s*[\w(]', text[i:i + 3]) \
                and not text.startswith('*=', i):
            i += 1
        elif text.startswith(' mut&', i) or text.startswith('mut&', i):
            i = text.index('&', i) + 1
        else:
            break
    return i


# ------------------------------------------------------------------ AST helpers
def walk(node, depth=0):
    """Every node under `node` (dataclass fields and lists, depth first)."""
    if depth > 400:
        return
    if isinstance(node, list):
        for x in node:
            yield from walk(x, depth + 1)
        return
    if not hasattr(node, '__dataclass_fields__'):
        return
    yield node
    for name in node.__dataclass_fields__:
        v = getattr(node, name, None)
        if isinstance(v, (list,)) or hasattr(v, '__dataclass_fields__'):
            yield from walk(v, depth + 1)


def decl_proc(d: A.Decl):
    """The procedure a declaration declares (its value, or its type for a
    declaration without one, as in lib/builtin.nox), else None."""
    for x in (d.value, d.type):
        if isinstance(x, A.ProcLit):
            return x
    return None


def decl_name_pos(d: A.Decl):
    """(line, col, name) of the declared name, 1-based."""
    t = d.target
    if isinstance(t, A.Name):
        return t.pos.line, t.pos.col, t.name
    if isinstance(t, A.Member) and isinstance(t.name, str):
        return t.pos.line, t.pos.col + 1, t.name
    return d.pos.line, d.pos.col, ''


def decl_title(d: A.Decl) -> str:
    """`Type.method` or `name` as written."""
    parts = []
    t = d.target
    while isinstance(t, A.Member):
        parts.insert(0, str(t.name))
        t = t.target
    if isinstance(t, A.Name):
        parts.insert(0, t.name)
    return '.'.join(parts)


def proc_signature(lines: list[str], line: int, col: int):
    """(label, [parameter texts], [their (start, end) in the label]) of the
    procedure declared at 1-based (line, col), read from its source text."""
    text = '\n'.join(lines)
    start = offset_of(text, line - 1, utf16(lines[line - 1][:col - 1]) if 0 < line <= len(lines) else 0)
    m = re.compile(r'([A-Za-z_][\w.]*)\s*(?::\s*|:=\s*)(?:extern\s+(?:"[^"]*"\s+)?)?proc\b').match(text, start)
    if m is None:
        m2 = re.compile(r'proc\b').search(text, start, start + 300)
        if m2 is None:
            return None
        name, i = lines[line - 1][col - 1:].split(':')[0].strip(), m2.end()
    else:
        name, i = m.group(1).split('.')[-1], m.end()
    while i < len(text) and text[i] == '.':                       # proc.inline, proc.callconv(.C)
        m3 = re.compile(r'\.\w+').match(text, i)
        i = m3.end()
        if i < len(text) and text[i] == '(' and re.match(r'\(\s*\.', text[i:i + 4]):
            i = matching_close(text, i) + 1
    while i < len(text) and text[i] in ' \t':
        i += 1
    if i >= len(text) or text[i] != '(':
        return None
    close = matching_close(text, i)
    if close < 0:
        return None
    params = split_top(re.sub(r'\s+', ' ', text[i + 1:close]))
    m4 = re.compile(r'\s*->\s*([^{;=]*)').match(text, close + 1)
    ret = m4.group(1).strip() if m4 else ''
    label, spans = name + '(', []
    for k, p in enumerate(params):
        if k:
            label += ', '
        spans.append((utf16(label), utf16(label) + utf16(p)))
        label += p
    label += ')' + (f' -> {ret}' if ret else '')
    return label, params, spans


# ------------------------------------------------------------------ quick fixes
def quick_fixes(text: str, diag: dict) -> list[tuple[str, int, int, str]]:
    """Edits fixing an error `noxc` reported: [(title, start, end, new
    text)] as indices in `text`. Nox asks for addresses and dereferences
    to be written (`x&`, `x mut&`, `p*`); these write them."""
    msg = diag.get('message', '').split('\n')[0]
    start = diag['range']['start']
    at = offset_of(text, start['line'], start['character'])
    out = []
    # 'x' is reached through a pointer ('*P'): dereference it first, `p*.x`
    m = re.match(r"'(\w+)' is reached through a pointer", msg)
    if m:
        dot = text.rfind('.' + m.group(1), 0, at + len(m.group(1)) + 2)
        if dot >= 0 and dot >= at - 2:
            out.append((f'Dereference: `*.{m.group(1)}`', dot, dot, '*'))
        return out
    # 'bump' takes a mutable pointer receiver; call it as `x mut&.bump(...)`
    m = re.match(r"'(\w+)' takes a (mutable )?pointer receiver", msg)
    if m:
        dot = text.rfind('.' + m.group(1), 0, at + len(m.group(1)) + 2)
        if dot >= 0:
            amp = ' mut&' if m.group(2) else '&'
            prev = text[dot - 1] if dot else ''
            if prev == '&' and m.group(2):            # `x&.bump()` -> `x mut&.bump()`
                out.append(('Take a mutable address: `mut&`', dot - 1, dot - 1, ' mut'))
            else:
                out.append((f'Take {"a mutable" if m.group(2) else "the"} address: `{amp.strip()}`', dot, dot, amp))
        return out
    # cannot convert value of type 'P' to '*P' (and '*mut P', '*P' to 'P', '*P' to '*mut P')
    m = re.match(r"cannot convert value of type '(.*)' to '(.*)'$", msg)
    if m:
        have, want = m.group(1), m.group(2)
        if text.startswith('&', at) or text.startswith('mut&', at):     # an address: reported at its `&`
            end = text.index('&', at) + 1
            at = end - 5 if text[at] == 'm' else end - 1
        else:
            end = postfix_end(text, at)
        if end < 0:
            return out
        after = text[end:end + 40].lstrip(' \t')
        if after and after[0] not in ',);]}' and not after.startswith(('=>', '..', '//')):
            return out                                # part of a larger expression: unclear where it goes
        expr = text[at:end]
        if want in (f'*{have}', f'*mut {have}'):
            amp = '&' if want == f'*{have}' else ' mut&'
            out.append((f'Take {"the" if amp == "&" else "a mutable"} address: `{expr}{amp}`', end, end, amp))
        elif have == f'*{want}' or have == f'*mut {want}':
            if expr.endswith(' mut&'):
                out.append(('Remove the `mut&`', end - 5, end, ''))
            elif expr.endswith('&'):
                out.append(('Remove the `&`', end - 1, end, ''))
            else:
                out.append((f'Dereference: `{expr}*`', end, end, '*'))
        elif have.startswith('*') and want.startswith('*mut ') and have[1:] == want[5:]:
            if expr.endswith('&') and not expr.endswith('mut&'):
                out.append(('Take a mutable address: `mut&`', end - 1, end - 1, ' mut'))
        return out
    # 'n' is declared but never used
    m = re.match(r"'(\w+)' is declared but never used", msg)
    if m:
        name = m.group(1)
        line_start = text.rfind('\n', 0, at) + 1
        found = re.search(rf'\b{name}\b(?=\s*:?$)', text[line_start:at + 1])
        if text.startswith(name, at):
            out.append((f'Rename to `_{name}`', at, at, '_'))
        elif found:
            out.append((f'Rename to `_{name}`', line_start + found.start(), line_start + found.start(), '_'))
    return out


# ------------------------------------------------------------------ the server
class Document:
    def __init__(self, uri: str, text: str, version: int):
        self.uri, self.text, self.version = uri, text, version
        self.path = uri_to_path(uri)
        self._ide = None
        self.diag_version = None              # the version whose diagnostics were published

    def ide(self):
        """The queries on this version of the text (one compile per version)."""
        if self._ide is None:
            from .ide import Ide
            self._ide = Ide(self.text, self.path)
        return self._ide


class Server:
    def __init__(self, inp=None, out=None):
        self.inp = inp or sys.stdin.buffer
        self.out = out or sys.stdout.buffer
        self.docs: dict[str, Document] = {}
        self.roots: list[str] = []
        self.queue: queue.Queue = queue.Queue()
        self.cancelled: set = set()
        self.due: dict[str, float] = {}        # uri -> when to check it
        self.running = True
        self.write_lock = threading.Lock()
        self.files_cache: dict[str, tuple] = {}  # path -> (mtime, size, text)
        self.ide_cache: dict[str, tuple] = {}    # path of a closed file -> (text, Ide)
        P.CACHE = {}

    # ---- transport
    def read_message(self):
        headers = {}
        while True:
            line = self.inp.readline()
            if not line:
                return None
            line = line.decode('ascii', 'replace').strip()
            if not line:
                break
            k, _, v = line.partition(':')
            headers[k.strip().lower()] = v.strip()
        n = int(headers.get('content-length', 0))
        body = self.inp.read(n)
        return json.loads(body.decode('utf-8'))

    def send(self, msg: dict):
        msg['jsonrpc'] = '2.0'
        data = json.dumps(msg, ensure_ascii=False).encode('utf-8')
        with self.write_lock:
            self.out.write(b'Content-Length: %d\r\n\r\n' % len(data) + data)
            self.out.flush()

    def notify(self, method, params):
        self.send({'method': method, 'params': params})

    def log(self, text):
        self.notify('window/logMessage', {'type': 3, 'message': text})

    def reader(self):
        while True:
            try:
                msg = self.read_message()
            except Exception:
                msg = None
            self.queue.put(msg)
            if msg is None:
                return

    # ---- main loop
    def serve(self) -> int:
        sys.setrecursionlimit(20000)
        threading.Thread(target=self.reader, daemon=True).start()
        while self.running:
            timeout = None
            if self.due:
                timeout = max(0.0, min(self.due.values()) - time.monotonic())
            try:
                msg = self.queue.get(timeout=timeout)
            except queue.Empty:
                self.check_due()
                continue
            if msg is None:
                return 0
            batch = [msg]
            while True:                               # what else arrived: edits and cancels first
                try:
                    batch.append(self.queue.get_nowait())
                except queue.Empty:
                    break
            for m in batch:
                if m is None:
                    return 0
                if m.get('method') == '$/cancelRequest':
                    self.cancelled.add(m['params']['id'])
            for m in batch:
                if m.get('method') == '$/cancelRequest':
                    continue
                if 'id' in m and m['id'] in self.cancelled:
                    self.cancelled.discard(m['id'])
                    self.send({'id': m['id'], 'error': {'code': -32800, 'message': 'cancelled'}})
                    continue
                self.dispatch(m)
                if not self.running:
                    return 0
        return 0

    def dispatch(self, msg):
        method, params, mid = msg.get('method'), msg.get('params') or {}, msg.get('id')
        if method is None:
            return                                    # a response to us: nothing asked for one
        handler = getattr(self, 'on_' + method.replace('/', '_').replace('$', '_'), None)
        if handler is None:
            if mid is not None:
                self.send({'id': mid, 'error': {'code': -32601, 'message': f'unsupported: {method}'}})
            return
        try:
            result = handler(params)
        except LspError as e:
            if mid is not None:
                self.send({'id': mid, 'error': {'code': -32803, 'message': str(e)}})
            return
        except Exception as e:
            self.log(f'noxc lsp: {method} failed:\n{traceback.format_exc()}')
            if mid is not None:
                self.send({'id': mid, 'error': {'code': -32603, 'message': f'{type(e).__name__}: {e}'}})
            return
        if mid is not None:
            self.send({'id': mid, 'result': result})

    # ---- lifecycle
    def on_initialize(self, params):
        for f in params.get('workspaceFolders') or []:
            self.roots.append(uri_to_path(f['uri']))
        if not self.roots and params.get('rootUri'):
            self.roots.append(uri_to_path(params['rootUri']))
        return {
            'capabilities': {
                'textDocumentSync': {'openClose': True, 'change': 1, 'save': {'includeText': False}},
                'semanticTokensProvider': {'legend': {'tokenTypes': TOKEN_TYPES, 'tokenModifiers': TOKEN_MODIFIERS},
                                           'full': True},
                'definitionProvider': True,
                'referencesProvider': True,
                'documentHighlightProvider': True,
                'hoverProvider': True,
                'documentSymbolProvider': True,
                'completionProvider': {'triggerCharacters': ['.']},
                'renameProvider': {'prepareProvider': True},
                'documentFormattingProvider': True,
                'signatureHelpProvider': {'triggerCharacters': ['(', ','], 'retriggerCharacters': [',']},
                'codeActionProvider': {'codeActionKinds': ['quickfix']},
                'workspaceSymbolProvider': True,
                'callHierarchyProvider': True,
                'codeLensProvider': {'resolveProvider': False},
            },
            'serverInfo': {'name': 'noxc lsp'},
        }

    def on_initialized(self, params):
        pass

    def on_shutdown(self, params):
        return None

    def on_exit(self, params):
        self.running = False

    # ---- documents
    def on_textDocument_didOpen(self, params):
        td = params['textDocument']
        self.docs[td['uri']] = Document(td['uri'], td['text'], td.get('version', 0))
        self.due[td['uri']] = time.monotonic()

    def on_textDocument_didChange(self, params):
        td = params['textDocument']
        doc = self.docs.get(td['uri'])
        changes = params.get('contentChanges') or []
        if doc is None or not changes:
            return
        text = doc.text
        for ch in changes:                           # full sync; ranges handled all the same
            if 'range' in ch:
                r = ch['range']
                a = offset_of(text, r['start']['line'], r['start']['character'])
                b = offset_of(text, r['end']['line'], r['end']['character'])
                text = text[:a] + ch['text'] + text[b:]
            else:
                text = ch['text']
        self.docs[td['uri']] = Document(td['uri'], text, td.get('version', doc.version + 1))
        self.due[td['uri']] = time.monotonic() + DIAGNOSTICS_DELAY

    def on_textDocument_didSave(self, params):
        uri = params['textDocument']['uri']
        if uri in self.docs:
            self.due[uri] = time.monotonic()

    def on_textDocument_didClose(self, params):
        uri = params['textDocument']['uri']
        self.docs.pop(uri, None)
        self.due.pop(uri, None)
        self.notify('textDocument/publishDiagnostics', {'uri': uri, 'diagnostics': []})

    def on_workspace_didChangeConfiguration(self, params):
        pass

    def on_workspace_didChangeWatchedFiles(self, params):
        pass

    def check_due(self):
        now = time.monotonic()
        for uri, when in list(self.due.items()):
            if when > now:
                continue
            del self.due[uri]
            doc = self.docs.get(uri)
            if doc is None or doc.diag_version == doc.version:
                continue
            try:
                found = doc.ide().diagnostics()
            except Exception:
                self.log(f'noxc lsp: checking {doc.path} failed:\n{traceback.format_exc()}')
                continue
            if self.docs.get(uri) is not doc:
                continue                              # edited meanwhile: its own check is due
            doc.diag_version = doc.version
            lines = doc.text.split('\n')
            out = []
            for e in found:
                ln = min(e['line'], max(len(lines) - 1, 0))
                text = lines[ln] if lines else ''
                c = e['col']
                idx = offset_of(text, 0, c)
                back = re.search(r'(\w+)\s*$', text[:idx])
                if text[idx:idx + 1] == ':' and back and f"'{back.group(1)}'" in e['message']:
                    idx = back.start(1)                # a declaration reported at its `:`: its name
                    c = utf16(text[:idx])
                m = re.compile(r'\w+').match(text, idx)
                if m and m.end() > idx:
                    end = c + utf16(m.group(0))
                elif idx < len(text):
                    end = c + 1
                else:
                    c, end = 0, utf16(text)              # at the end of a line: the whole line
                message = '\n'.join([e['message']] + [f'note: {n}' for n in e['notes']])
                out.append({'range': rng(ln, c, ln, end), 'message': message, 'source': 'noxc',
                            'severity': 2 if e['severity'] == 'warning' else 1})
            self.notify('textDocument/publishDiagnostics', {'uri': uri, 'version': doc.version, 'diagnostics': out})

    def doc(self, params) -> Document:
        uri = params['textDocument']['uri']
        d = self.docs.get(uri)
        if d is None:
            path = uri_to_path(uri)
            d = Document(uri, self.read_file(path), 0)
        return d

    def read_file(self, path: str) -> str:
        """A file's text: the open document's when it is open, else the disk's."""
        for d in self.docs.values():
            if same_file(d.path, path):
                return d.text
        try:
            st = os.stat(path)
        except OSError:
            return ''
        hit = self.files_cache.get(path)
        if hit is not None and hit[:2] == (st.st_mtime, st.st_size):
            return hit[2]
        try:
            with open(path, encoding='utf-8') as f:
                text = f.read()
        except (OSError, UnicodeDecodeError):
            text = ''
        self.files_cache[path] = (st.st_mtime, st.st_size, text)
        return text

    def ide_for(self, path: str):
        """The queries on a file, open or not (closed files: cached by text)."""
        for d in self.docs.values():
            if same_file(d.path, path):
                return d.ide()
        text = self.read_file(path)
        hit = self.ide_cache.get(path)
        if hit is not None and hit[0] == text:
            return hit[1]
        from .ide import Ide
        ide = Ide(text, path)
        if len(self.ide_cache) > 20:
            self.ide_cache.clear()
        self.ide_cache[path] = (text, ide)
        return ide

    @staticmethod
    def pos(params):
        p = params['position']
        return p['line'], p['character']

    @staticmethod
    def location(l: dict) -> dict:
        return {'uri': path_to_uri(l['file']), 'range': rng(l['line'], l['col'], l['line'], l['col'] + l['len'])}

    # ---- the queries of bootstrap/noxc/ide.py
    def on_textDocument_semanticTokens_full(self, params):
        doc = self.doc(params)
        toks = doc.ide().an.semantic_tokens()
        data, pl, pc = [], 0, 0
        for line, col, length, kind, mods in sorted(toks, key=lambda t: (t[0], t[1])):
            if kind not in TOKEN_TYPES:
                continue
            bits = 0
            for m in mods:
                if m in TOKEN_MODIFIERS:
                    bits |= 1 << TOKEN_MODIFIERS.index(m)
            data += [line - pl, col - pc if line == pl else col, length, TOKEN_TYPES.index(kind), bits]
            pl, pc = line, col
        return {'data': data}

    def on_textDocument_definition(self, params):
        loc = self.doc(params).ide().definition(*self.pos(params))
        return self.location(loc) if loc else None

    def on_textDocument_references(self, params):
        return [self.location(l) for l in self.doc(params).ide().references(*self.pos(params))]

    def on_textDocument_documentHighlight(self, params):
        doc = self.doc(params)
        return [{'range': self.location(l)['range']} for l in doc.ide().references(*self.pos(params))
                if same_file(l['file'], doc.path)]

    def on_textDocument_hover(self, params):
        h = self.doc(params).ide().hover(*self.pos(params))
        return {'contents': {'kind': 'markdown', 'value': h['markdown']}} if h else None

    def on_textDocument_documentSymbol(self, params):
        doc = self.doc(params)
        lines = doc.text.split('\n')

        def make(s):
            end = min(s['end'], len(lines) - 1)
            return {'name': s['name'], 'kind': SYMBOL_KINDS.get(s['kind'], 13),
                    'range': rng(s['line'], 0, end, utf16(lines[end]) if lines else 0),
                    'selectionRange': rng(s['line'], s['col'], s['line'], s['col'] + s['len']),
                    'children': [make(c) for c in s['children']]}
        return [make(s) for s in doc.ide().symbols()]

    def on_textDocument_completion(self, params):
        items = self.doc(params).ide().complete(*self.pos(params))
        return [dict({'label': i['label'], 'kind': COMPLETION_KINDS.get(i['kind'], 1)},
                     **({'detail': i['detail']} if i.get('detail') else {})) for i in items]

    def on_textDocument_prepareRename(self, params):
        doc = self.doc(params)
        line, col = self.pos(params)
        r = doc.ide().rename(line, col, 'x')
        if 'error' in r:
            raise LspError(r['error'])
        for l in r['edits']:
            if same_file(l['file'], doc.path) and l['line'] == line and l['col'] <= col <= l['col'] + l['len']:
                return rng(line, l['col'], line, l['col'] + l['len'])
        return None

    def on_textDocument_rename(self, params):
        r = self.doc(params).ide().rename(*self.pos(params), params['newName'])
        if 'error' in r:
            raise LspError(r['error'])
        changes: dict = {}
        for l in r['edits']:
            changes.setdefault(path_to_uri(l['file']), []).append(
                {'range': self.location(l)['range'], 'newText': params['newName']})
        return {'changes': changes}

    def on_textDocument_formatting(self, params):
        from .errors import CompileError
        from .format import format_source
        doc = self.doc(params)
        try:
            out, _ = format_source(doc.text, doc.path)
        except CompileError:
            return []                                 # a syntax error: left as it is
        if out == doc.text:
            return []
        end = position_of(doc.text, len(doc.text))
        return [{'range': rng(0, 0, end[0], end[1]), 'newText': out}]

    # ---- signature help
    def on_textDocument_signatureHelp(self, params):
        doc = self.doc(params)
        text = doc.text
        here = offset_of(text, *self.pos(params))
        start = here                                  # from the top-level declaration the cursor is in
        while start > 0:
            start = text.rfind('\n', 0, start - 1) + 1
            if start < len(text) and (text[start].isalpha() or text[start] == '_'):
                break
            if start == 0:
                break
        stack = scan_brackets(text, start, here)
        if not stack or stack[-1][0] != '(':
            return None
        _, paren, commas = stack[-1]
        before = text[:paren].rstrip()
        m = re.search(r'([A-Za-z_]\w*)$', before)
        if m is None or m.group(1) in ('if', 'while', 'for', 'switch', 'return', 'proc', 'callconv', 'and', 'or'):
            return None
        ide = doc.ide()
        name_at = position_of(text, m.start())
        entry = ide.compiled_at(*name_at)
        loc = ide.origin(entry) if entry is not None else None
        if loc is None:
            d = ide.definition(*name_at)
            loc = (d['file'], d['line'] + 1, None, None) if d else None
        if loc is None:
            return None
        file, line, col = loc[0], loc[1], loc[2]
        lines = ide.source_lines(file)
        if col is None:
            col = 1
        sig = proc_signature(lines, line, col)
        if sig is None:
            return None
        label, params_, spans = sig
        skip = 0
        dot = m.start() - 1
        if dot >= 0 and text[dot] == '.' and params_:
            skip = 1 if self.is_value_receiver(ide, text, dot, params_[0]) else 0
        shown = params_[skip:]
        if skip:                                      # drop the receiver from the label
            label = label[:label.index('(') + 1] + ', '.join(shown) + label[label.rindex(')'):]
            spans = []
            pos = utf16(label[:label.index('(') + 1])
            for p in shown:
                spans.append((pos, pos + utf16(p)))
                pos += utf16(p) + 2
        docs = ide.docs_above(lines, line, lines[line - 1].strip() if 0 < line <= len(lines) else '')
        sig_info = {'label': label, 'parameters': [{'label': list(s)} for s in spans]}
        if docs:
            sig_info['documentation'] = {'kind': 'markdown', 'value': '\n'.join(docs)}
        active = min(commas, max(len(shown) - 1, 0))
        return {'signatures': [sig_info], 'activeSignature': 0, 'activeParameter': active}

    @staticmethod
    def is_value_receiver(ide, text, dot, first_param) -> bool:
        """Is what comes before `.name(` a value (so the first parameter is
        the receiver: `p.get()`), rather than a type or a namespace
        (`Point.get(p)`, `std.mem.copy(...)`)?"""
        prev = text[:dot].rstrip()
        if not prev:
            return False
        if prev[-1] in '&*?]':
            return True
        m = re.search(r'([A-Za-z_]\w*)$', prev)
        if m is not None:
            entry = ide.compiled_at(*position_of(text, m.start()))
            if entry is not None:
                kind, _ = ide.describe(entry)
                return kind in ('variable', 'parameter', 'field', 'constant')
            return m.group(1)[:1].islower() and not m.group(1).isupper() and \
                re.search(r'\bSelf\b', first_param) is not None
        return re.search(r'\bSelf\b', first_param) is not None     # `f(x).g(`, `List(i32).init(`

    # ---- quick fixes
    def on_textDocument_codeAction(self, params):
        doc = self.doc(params)
        uri = params['textDocument']['uri']
        actions = []
        for d in params.get('context', {}).get('diagnostics', []):
            if d.get('source') not in (None, 'noxc'):
                continue
            for title, a, b, new in quick_fixes(doc.text, d):
                s, e = position_of(doc.text, a), position_of(doc.text, b)
                actions.append({'title': title, 'kind': 'quickfix', 'diagnostics': [d], 'isPreferred': True,
                                'edit': {'changes': {uri: [{'range': rng(*s, *e), 'newText': new}]}}})
        return actions

    # ---- workspace symbols
    def workspace_files(self) -> list[str]:
        """The .nox files of the workspace folders, and the open ones."""
        out = [d.path for d in self.docs.values()]
        roots = self.roots or sorted({os.path.dirname(d.path) for d in self.docs.values()})
        for root in roots:
            for dirpath, dirs, files in os.walk(root):
                dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('node_modules', '__pycache__')]
                out += [os.path.join(dirpath, f) for f in files if f.endswith('.nox')]
                if len(out) > 5000:
                    break
        seen, unique = set(), []
        for f in out:
            key = os.path.normcase(os.path.abspath(f))
            if key not in seen:
                seen.add(key)
                unique.append(f)
        return unique

    def file_tree(self, path: str):
        """The syntax tree of a file (None if it doesn't parse)."""
        text = self.read_file(path)
        try:
            return P.parse(text, path)
        except Exception:
            from .semantic import parse_leniently
            try:
                return parse_leniently(text, path)
            except Exception:
                return None

    @staticmethod
    def declarations(body, container=''):
        """(decl, container, kind) of the declarations of a module body:
        top level, namespace members, `with` blocks."""
        for st in body:
            if isinstance(st, A.With):
                inner = st.body.stmts if hasattr(st.body, 'stmts') else st.body
                if isinstance(inner, list):
                    yield from Server.declarations(inner, container)
                continue
            if not isinstance(st, A.Decl):
                continue
            v = st.value
            title = decl_title(st)
            if isinstance(v, A.ProcLit) or isinstance(st.type, A.ProcLit):
                kind = 6 if isinstance(st.target, A.Member) else 12
            elif isinstance(v, A.StructType):
                kind = 23
            elif isinstance(v, A.UnionType):
                kind = 10
            elif isinstance(v, A.NamespaceLit):
                kind = 3
            elif isinstance(v, A.Call) and isinstance(v.func, A.Name) and v.func.name == 'import':
                continue
            else:
                kind = 14 if title[:1].isupper() else 13
            yield st, container, kind
            if isinstance(v, A.NamespaceLit):
                yield from Server.declarations(v.body, f'{container}.{title}' if container else title)

    def on_workspace_symbol(self, params):
        query = params.get('query', '').lower()
        out = []
        for path in self.workspace_files():
            mod = self.file_tree(path)
            if mod is None:
                continue
            lines = None
            for d, container, kind in self.declarations(mod.body):
                title = decl_title(d)
                if not fuzzy(query, title.lower()):
                    continue
                if lines is None:
                    lines = self.read_file(path).split('\n')
                line, col, name = decl_name_pos(d)
                text = lines[line - 1] if 0 < line <= len(lines) else ''
                c = utf16(text[:col - 1])
                out.append({'name': title, 'kind': kind, 'containerName': container or os.path.basename(path),
                            'location': {'uri': path_to_uri(path), 'range': rng(line - 1, c, line - 1, c + utf16(name))}})
                if len(out) >= 500:
                    return out
        return out

    # ---- call hierarchy
    def proc_at(self, path: str, line: int, name: str | None = None):
        """The procedure declaration whose name is on 1-based `line` of `path`."""
        mod = self.file_tree(path)
        if mod is None:
            return None
        for n in walk(mod.body):
            if isinstance(n, A.Decl) and decl_proc(n) is not None:
                ln, _, nm = decl_name_pos(n)
                if ln == line and (name is None or nm == name):
                    return n
        return None

    def hierarchy_item(self, path: str, d: A.Decl) -> dict:
        lines = self.read_file(path).split('\n')
        line, col, name = decl_name_pos(d)
        text = lines[line - 1] if 0 < line <= len(lines) else ''
        c = utf16(text[:col - 1])
        end = self.proc_end(path, d)
        return {'name': decl_title(d), 'kind': 6 if isinstance(d.target, A.Member) else 12,
                'detail': os.path.basename(path), 'uri': path_to_uri(path),
                'range': rng(d.pos.line - 1, 0, end[0], end[1]),
                'selectionRange': rng(line - 1, c, line - 1, c + utf16(name)),
                'data': {'path': path, 'line': line, 'name': name}}

    def proc_end(self, path: str, d: A.Decl) -> tuple[int, int]:
        """(0-based line, UTF-16 column) after the procedure's closing `}`."""
        proc = decl_proc(d)
        body = getattr(proc, 'body', None)
        end = getattr(body, 'end', None)
        if end is not None:
            lines = self.read_file(path).split('\n')
            text = lines[end.line - 1] if 0 < end.line <= len(lines) else ''
            return end.line - 1, utf16(text[:end.col])
        return d.pos.line - 1, 0

    def on_textDocument_prepareCallHierarchy(self, params):
        doc = self.doc(params)
        loc = doc.ide().definition(*self.pos(params))
        if loc is None:
            return None
        path = loc['file']
        d = self.proc_at(path, loc['line'] + 1)
        return [self.hierarchy_item(path, d)] if d is not None else None

    def calls_in(self, path: str, d: A.Decl):
        """[(callee Decl's file, its Decl, range of the call's name)] for the
        calls in the body of `d`, as the compiler resolved them."""
        ide = self.ide_for(path)
        proc = decl_proc(d)
        out = []
        for n in walk(proc.body if proc is not None else []):
            if not isinstance(n, A.Call):
                continue
            f = n.func
            if isinstance(f, A.Name):
                line, col, name = f.pos.line, f.pos.col, f.name
            elif isinstance(f, A.Member) and isinstance(f.name, str):
                line, col, name = f.pos.line, f.pos.col + 1, f.name
            else:
                continue
            lines = ide.lines
            text = lines[line - 1] if 0 < line <= len(lines) else ''
            c16 = utf16(text[:col - 1])
            loc = ide.definition(line - 1, c16)
            if loc is None:
                continue
            out.append((loc, rng(line - 1, c16, line - 1, c16 + utf16(name))))
        return out

    def on_callHierarchy_outgoingCalls(self, params):
        data = params['item'].get('data') or {}
        d = self.proc_at(data.get('path', ''), data.get('line', 0), data.get('name'))
        if d is None:
            return []
        grouped: dict = {}
        for loc, r in self.calls_in(data['path'], d):
            target = self.proc_at(loc['file'], loc['line'] + 1)
            if target is None:
                continue
            key = (os.path.normcase(loc['file']), loc['line'])
            if key not in grouped:
                grouped[key] = {'to': self.hierarchy_item(loc['file'], target), 'fromRanges': []}
            grouped[key]['fromRanges'].append(r)
        return list(grouped.values())

    def on_callHierarchy_incomingCalls(self, params):
        data = params['item'].get('data') or {}
        path, line, name = data.get('path', ''), data.get('line', 0), data.get('name', '')
        if not name:
            return []
        word = re.compile(rf'\b{re.escape(name)}\s*\(')
        grouped: dict = {}
        files = [f for f in self.workspace_files() if word.search(self.read_file(f))]
        files.sort(key=lambda f: (not same_file(f, path), f))
        deadline = time.monotonic() + 20
        for f in files[:60]:
            if time.monotonic() > deadline:
                break
            mod = self.file_tree(f)
            if mod is None:
                continue
            for d in walk(mod.body):
                if not isinstance(d, A.Decl) or decl_proc(d) is None or decl_proc(d).body is None:
                    continue
                if not any(word.search(ln) for ln in self.decl_lines(f, d)):
                    continue
                for loc, r in self.calls_in(f, d):
                    if loc['line'] + 1 == line and same_file(loc['file'], path):
                        key = (os.path.normcase(f), d.pos.line)
                        if key not in grouped:
                            grouped[key] = {'from': self.hierarchy_item(f, d), 'fromRanges': []}
                        grouped[key]['fromRanges'].append(r)
        return list(grouped.values())

    def decl_lines(self, path, d):
        lines = self.read_file(path).split('\n')
        end = self.proc_end(path, d)[0]
        return lines[d.pos.line - 1:end + 1]

    # ---- Run / Test code lenses
    def on_textDocument_codeLens(self, params):
        doc = self.doc(params)
        try:
            mod = P.parse(doc.text, doc.path)
        except Exception:
            from .semantic import parse_leniently
            mod = parse_leniently(doc.text, doc.path)
        lenses = []
        for st in mod.body:
            if not isinstance(st, A.Decl) or not isinstance(st.target, A.Name) or not isinstance(st.value, A.ProcLit):
                continue
            name = st.target.name
            r = rng(st.pos.line - 1, 0, st.pos.line - 1, 0)
            if name == 'main':
                lenses.append({'range': r, 'command': {'title': '▶ Run', 'command': 'nox.run',
                                                       'arguments': [doc.uri]}})
                lenses.append({'range': r, 'command': {'title': 'Debug', 'command': 'nox.debug',
                                                       'arguments': [doc.uri]}})
            elif name.startswith('test') and not st.value.params:
                lenses.append({'range': r, 'command': {'title': '▶ Run test', 'command': 'nox.test',
                                                       'arguments': [doc.uri, name]}})
        if any(l['command']['command'] == 'nox.test' for l in lenses):
            first = next(l for l in lenses if l['command']['command'] == 'nox.test')
            lenses.insert(lenses.index(first), {'range': first['range'], 'command': {
                'title': '▶ Run all tests', 'command': 'nox.test', 'arguments': [doc.uri, '']}})
        return lenses


class LspError(Exception):
    pass


def fuzzy(query: str, name: str) -> bool:
    """Are the characters of `query` in `name`, in order?"""
    i = 0
    for c in name:
        if i < len(query) and c == query[i]:
            i += 1
    return i == len(query)


def main(argv) -> int:
    if argv and argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    code = Server().serve()
    sys.stdout.flush()
    os._exit(code)              # (the thread reading stdin may still be blocked in a read)
