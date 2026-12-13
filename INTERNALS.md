# noxc internals

> The first compiler, in Python, frozen since the compiler builds itself
> (bootstrap/README.md). The compiler is `compiler/*.nox`, described in
> docs/reference/internals.md; its files name the part of `noxc` each
> one ports. This page is kept for work on `bootstrap/noxc/` itself.

`noxc` compiles Nox to a single C file and hands it to gcc. This document
explains how the compiler is organized and how to extend it. The language
itself is described in `language.md`.

## Pipeline

```
source ──lexer──▶ tokens ──parser──▶ AST ──Compiler──▶ C ──gcc──▶ executable
        syntax/lexer.py   syntax/parser.py   codegen/       (__main__.py)
```

Type checking, compile-time evaluation and C generation happen in **one
pass** (`codegen`). Lowering an expression returns a `V` (C code plus type,
and the compile-time value when known), so constant folding, generics and
type checking all use the same code path.

## Package layout

| Path | Contents |
|---|---|
| `bootstrap/noxc/grammar/` | **Language data** (JSON) and its loader `__init__.py` |
| `bootstrap/noxc/syntax/` | `lexer.py` (line by line, one regex from `lexicon.json`), `parser.py` (Pratt), `ast.py` |
| `bootstrap/noxc/sema/` | `types.py` (interned types), `values.py` (`V`, compile-time values, `Sym`, `Scope`, `ArithOp`), `floats.py` (exact compile-time floats: parsing, rounding to a type's precision, C literals) |
| `bootstrap/noxc/codegen/` | the compiler, split into mixins (below) |
| `bootstrap/noxc/runtime/prelude.c` | C runtime pasted at the top of every program |
| `bootstrap/noxc/__main__.py` | command line (`run`, `build`, `test` with assembly files to link, `check`, `c`, `fmt`, `tokens`, `ast`, and for editors `highlight` and `diagnostics`, which read the source from stdin with `-`) |
| `bootstrap/noxc/target.py` | the target: `Target` (OS, CPU, byte order, C type sizes, `char` signedness, `long double`), read from the C compiler's predefined macros (`cc -dM -E`, cached in the temp directory) or from `backend.json` `targets`; `resolve()` picks the C compiler for `--target` |
| `bootstrap/noxc/cheader.py` | `import("x.h")`: preprocesses a C header with the target's C compiler (`-E -dD`), parses its declarations and object-like macros, and writes Nox source (cached in the temp directory); what can't be expressed becomes a `compile_error` constant |
| `bootstrap/noxc/lint.py` | warnings decided on the syntax tree: unused locals and imports, a local declared again before its value is read, a type named inside its own method instead of `Self` |
| `bootstrap/noxc/audit.py` | `noxc audit`: prints the unsafe sites the compiler recorded while checking (`Compiler.audit`, called where code generation meets a many-item pointer index, a pointer cast, `unconst`, a `union.raw` read, an `extern` call, `assemble`, `set_runtime_safety(false)`) |
| `bootstrap/noxc/stack.py` | `noxc stack`: the worst-case stack from `main`. gcc's `-fcallgraph-info` gives the frames (of the real build) and the calls (of an unoptimized one); the compiler records the procedures taken as pointers by C type and marks each call through a pointer with a `/*nox-call N*/` comment (`Compiler.stack_taken`, `stack_call`), and Formats by the procedure that made them |
| `bootstrap/noxc/format.py` | `noxc fmt`: reads tokens into a tree of `{ } ( ) [ ]` groups (block braces come from the parser's `Block` positions), lays each group out by its trailing separator, keeps comments, and refuses any output that doesn't parse to the same syntax tree |
| `bootstrap/noxc/semantic.py` | name resolution for editors (`Analysis`): what each name refers to, and `noxc highlight`. It walks the syntax tree with its scopes (not the compiler), so it works on code that doesn't compile yet and inside generic code |
| `bootstrap/noxc/ide.py` | `noxc ide ACTION`: definition, references, hover, outline, completion and rename. Definition and hover first ask a check compile with `Compiler.hover` set, in which the compiler records what each name resolved to (`note_hover`: a symbol, field, variant, `with` method or type property, with its value); `Ide.origin` follows aliases to the real declaration. `Analysis` answers where the compiler didn't go |
| `lib/std.nox`, `lib/std/` | the standard library, written in Nox: `std.nox` gathers the namespaces, one file each in `lib/std/` (`mem`, `heap`, `io`, `fs`, `os`, ...; `io` keeps its readers and writers in `lib/std/io/`); `std/libc.nox` is the only file declaring C functions |
| `lib/builtin.nox` | the Nox part of `import("builtin")`, loaded into every program (`Never`, `Order`, the operators' methods on numbers) |

### `codegen` mixins

`codegen.Compiler` is assembled from mixins, one concern per file:

| File | Mixin | Responsibility |
|---|---|---|
| `compiler.py` | `Compiler` | modules, declaration registration, name lookup, globals, `extern` |
| `comptime.py` | `ComptimeMixin` | compile-time evaluation, type functions, generics (`unify`), instances |
| `expr.py` | `ExprMixin` | literals, names, operators, type expressions, f-strings |
| `access.py` | `AccessMixin` | members, indexing, slicing, pointers, optionals, `orelse`, `try` |
| `calls.py` | `CallMixin` | calls, methods, generic calls, `T.from(x)`, `T.bitcast(x)`, `.repeat` / `.cat` |
| `intrinsics.py` | `IntrinsicMixin` | the compiler's builtin procedures (`import`, `read_file`, `assemble`, `compile_error`, ...), one `intrinsic_<name>` method each, with their types from their declarations in `lib/builtin.nox` (`bind_provided`) |
| `coerce.py` | `CoerceMixin` | implicit conversions; literals get their final type here |
| `infer.py` | `InferMixin` | integer widening rules and inference of untyped locals (and arrays of them) |
| `arith.py` | `ArithMixin` | checked integer arithmetic, shifts and conversions; the `T.wrapping` / `T.saturating` namespaces (`ArithOp` values, from `operators.json` `modes`) |
| `stmt.py` | `StmtMixin` | procedure bodies, statements, control flow, `defer`, definite initialization |
| `ctypes.py` | `CTypesMixin` | C type mapping, layout (`T.size`), generated format/equality helpers |
| `byref.py` | `ByRefMixin` | large parameters passed by pointer when the callee never writes them; thunks for procedure pointers |
| `simd.py` | `SimdMixin` | `Vec(N, T)`: GCC vector types, operators item by item (checked per item), conversions, loads and stores |
| `noalias.py` | `NoAliasMixin` | `noalias` parameters: `restrict` in C, `restrict` slice structs, overlap checks at calls |
| `niche.py` | `NicheMixin` | niches (bit patterns a type never uses) and the C of optionals and unions stored in them |
| `program.py` | `ProgramMixin` | entry points, compile queue, final C assembly |
| `context.py` | — | `Inst` (a monomorphized procedure), `FuncCtx` (function being generated) |

## Key mechanisms

- **Line-by-line lexing.** No token spans two lines (no block comments, no
  multi-line strings), so `syntax/lexer.py` tokenizes each line on its own
  with one combined regex built from `lexicon.json`. Only f-strings get
  special treatment: their interpolations are tokenized recursively.

- **Lazy declarations.** Top-level declarations are registered as `lazy`
  symbols and evaluated on first use (`Compiler.resolve_sym`). This makes
  declaration order irrelevant, and only code reachable from `main` (or the
  tests) is compiled. `noxc check` forces everything. The exception is a
  top-level statement (`check(...);`): those are collected (`top_level_runs`) and always
  evaluated at compile time (`run_top_level`, also for files imported later).
- **Modules.** Each file is a `ModuleVal` whose scope holds its top-level
  symbols; `ns_lookup` only lets importers reach the names of its single
  `export` list, and importing a file without one is an error. `builtin` is
  the compiler's procedures plus `lib/builtin.nox`; `c` is made from
  `grammar/backend.json` (`make_c_module`), for the target described by
  `Compiler.target()`, the one place that knows about the target.
- **Ambiguous `*`.** The parser decides postfix or binary `*`/`&` from the
  next token (`star_amp_reading`). For `x*(...)` and `x*-y` it parses both
  readings into an `A.Choice`; `gen_Choice` generates the left operand once
  (an `A.Probe`) and keeps the dereference if it is a pointer, the
  multiplication otherwise. Editor tools only see the dereference reading.
- **Builtin type extensions.** Declarations attached to a struct or union
  live in its `ns`. Those attached to a builtin type (`i32.m := ...`) live in
  a `TypeExt` on the scope's own `i32` symbol (`ext_sym`), chained to the
  `i32` it extends (`ext_base`); `attached(t, name, scope)` finds them from
  where the code is. `Scope.define` refuses other declarations of builtin
  type names.
- **Methods written once for every type.** `with T: type { T.add := ...;
  T.supports(.add); }` declares a method on a bare parameter: a type has it
  only if the constraints hold for it (`find_generic_method`,
  `constraints_hold`, cached per type).
- **Compile-time values.** A `V` with `ct` set is known at compile time.
  `gen_ct_value` lowers an expression with no current function, so anything
  that would need runtime code raises `NotComptime`. That is how
  "is this constant?" is decided.
- **Compile-time calls.** A procedure returning `type`, or any procedure
  called while evaluating at compile time (a top-level constant, an array
  length, a `with` constraint), is interpreted (`ct_call` / `ct_exec`).
  Results are memoized per argument tuple, so `List(i32) == List(i32)`.
  Statements the interpreter doesn't handle raise `NotComptime`.
- **Constraints.** Expression statements of a `with` block are stored on its
  `GenericVal`s and evaluated with the bindings before each instantiation
  (`check_constraints`).
- **Recovery** (`check`, and so the editor): `Compiler.recover` keeps
  going after an error, one statement (`recovering_stmt`), top-level
  declaration (`checking`), procedure instance (`drain`) or top-level run
  at a time, and collects the errors in `errors`. The names a failed
  statement declares, and a top-level declaration that failed, become
  `poison` symbols: their uses raise `Cascade`, which is never reported.
  Syntax errors are recovered line by line (`semantic.repair`), and
  `__main__.check_errors` puts the two together.
- **Generics.** Declarations inside `with T: type { }` become `GenericVal`s.
  A call unifies parameter type patterns with argument types (`unify`), then
  instantiates the declaration with the bindings. `List(T).m` methods
  are found by unifying `List(T)` with the receiver's type.
- **Instances.** Every distinct set of compile-time arguments of a procedure
  becomes one C function (`instance`). Bodies are compiled from a queue
  (`drain`).
- **Inference.** `x := 0` gives `x` a placeholder type (`FlexT`) that is
  bound by the first concrete type it meets (`coerce`, `binary_type`).
  Each procedure is compiled twice (`infer_passes`): the first pass discovers
  the bindings, the second generates code with the settled types; unbound
  placeholders default to `i32`/`f64`.
- **Definite initialization.** `FuncCtx.uninit` holds the locals declared
  without a value that are not yet written on every path; `fn.dead` marks
  unreachable code after `return`/`break`/`continue`. Branches save and join
  these states (`flow_state` / `flow_join`); loops restore their entry
  state. Partial writes (`mark_written`) go to `fn.touched` and count from
  then on.
- **Checked arithmetic.** Integer `+ - * / %`, shifts and negation go
  through `ArithMixin.int_arith`, which emits `__builtin_*_overflow` plus
  a range check for odd widths (`u3`).
- **Defers.** Each `Scope` stores its defers. `return`, `break`,
  `continue` and `try` emit the defers of every scope they leave, then jump
  (`goto`) or return. Labeled defers carry a run flag that `break @label`
  clears.
- **Expressions that need statements** (`try`, `orelse`, `?`, f-strings,
  checked indexing) use GNU statement expressions `({ ... })`, which is why
  the generated C targets gcc/clang (`-std=gnu11`).
- **F-strings** (`gen_FString`) known at compile time fold into a string
  constant. Otherwise each one becomes a `static` C formatting procedure
  (`nox_fsN(env, buf)`: its literal bytes, the compile-time parts already
  formatted, one formatter call per runtime value) and a struct of its
  values (`struct nox_fenvN`), declared in the current block; the
  expression is a `nox_format` of the two. The formatting itself is Nox,
  `lib/builtin/format.nox`: each value is a call of its `write(T, b,
  value, spec)`, an instance per type, which walks structs, unions and
  the rest by reflection, and the text goes into its `Buffer` (256 bytes
  on the stack, flushed into a `write(ctx, bytes)` procedure). The C side
  only parses the specifier into a `Spec` literal (`fmt_spec`) and calls
  it (`fmt_stmt`). An `f32` or `f64` without a precision is written by
  Ryu in Nox (`lib/builtin/ryu.nox`, its powers of 5 generated into
  `ryu_tables.nox` by `tools/gen_ryu.py`, checked up to date by the
  tests); other floats and precisions go through the C library's
  `snprintf`.
  `builtin.write_format` sets up a `Buffer` and runs the format into it.
  The env lives as long as the block, which is why a `Format` can't be
  kept (`no_kept_format`).
- **C types** are declared on demand. Forward typedefs are emitted for
  everything, then definitions in dependency order (`complete`). Plain
  structs are laid out by `memory_order` (fields sorted by alignment);
  `struct.ordered` and `struct.packed` keep the declaration order. Literals and
  reflection always use the declaration order (C designated initializers).
- **The bottom type.** `union { }` evaluates to `T.NORETURN` (`builtin.Never`):
  `return`, `break`, `panic` have it, and `coerce` turns it into any type
  (with `__builtin_unreachable()` where C needs a value).
- **Globals** are C statics. `is_c_constant` decides whether a value's C
  code is a C constant expression (no call, no statement expression, no
  global read by value); if so the static gets it as its initializer
  (`static const` for constants, read through `(*(T*)&k_name)` and
  addressed as `((T*)&k_name)`, kept in `Sym.addr_code`), else it is
  assigned in `nox_init_globals`. `drop_zeros` leaves trailing zeros out of
  array initializers.
- **Global assembly** (`builtin.assemble`) is collected in `global_asm` and
  emitted as file-scope `__asm__("...")` by `emit_program`.
- **Compile-time floats** are `Fraction`s (infinities and NaN stay Python
  floats). Every folded result is rounded to its type with `floats.round_to`
  (precision and exponent range from `types.json`; untyped constants use
  `f128`'s), so `f32` folding matches run time, and an overflow to infinity
  is reported by `ct_convert_number`.
- **C types** (`import("c")`) are distinct `IntT`/`FloatT`s built from
  `backend.json` `c_types`. An `IntT` has `range`, the bits C guarantees
  on any target (`c.int`: 16 to 32), and `widens` compares ranges, not
  today's sizes.
- **`with` items** are declarations or `using`; both go into a block scope
  that ends with the statement.
- **Runtime safety.** Every check is generated through `fail()` /
  `check_index()` (expr.py), which give a panic or, where safety is off,
  `__builtin_unreachable()`. Safety is the build mode's (`runtime_safety`)
  unless `builtin.set_runtime_safety` set `FuncCtx.safety`; `block_body`
  restores it when the block ends.
- **Error return traces** (`debug` and `safe` builds): `try` and `return` of an
  error push their location (`nox_trace_push`); a call whose error union is
  not the operand of `try` saves and restores the trace's length around
  the call (`emit_call`), so handled errors leave nothing.
- **Layout checks.** Every struct and union definition in the generated C
  is followed by a `_Static_assert` of noxc's size and alignment
  (`ctypes.layout`), so a layout mistake (for a target, or in a translated
  C header) stops the C compilation instead of corrupting memory. The
  flags that change a layout (`packed`, `ordered`, `raw`) are set when the
  type is created, not when its members are resolved.
- **Target-dependent types**: `usize`/`isize` bits, `f16`/`f80`/`f128`'s C
  spelling (or None, an error when used), `i128` availability and the
  alignment of 8-byte scalars come from the `Target` when the `Compiler`
  is created.
- **Warnings** go through `warn()`, kept per position (a body can be
  generated more than once), and are printed by the CLI and returned by
  `noxc diagnostics` with `"severity": "warning"`.
- **Exports**: `extern f := proc ...` is registered in `exports` and
  compiled by `compile_exports`; its instance's C name is `f`, declared
  `NOX_EXPORT`. A `lib` build has no `main` and runs `nox_init_globals` as a
  constructor.

## Extending the language

| To add... | Edit |
|---|---|
| a keyword or symbol | `grammar/lexicon.json` (plus a `highlight` group), then handle it in `syntax/parser.py` and the same in `compiler/parser.nox` (the tests compare both parsers on every file) |
| a layout rule of the formatter or a lint warning | `bootstrap/noxc/format.py` or `bootstrap/noxc/lint.py`, then the same in `compiler/fmt.nox` or `compiler/lint.nox` (the tests compare both on every file) |
| a `struct.x` / `union.x` / `proc.x` modifier | `grammar/lexicon.json` `modifiers`, then its meaning in `codegen/expr.py` (the editors pick it up) |
| a binary operator | `grammar/operators.json` (`binary` plus a `classes` entry), then its semantics in `codegen/expr.py` (`gen_Binary`) |
| a precedence level | `grammar/operators.json` `levels` (the order is the binding power) |
| a token or literal format | `grammar/lexicon.json` (`tokens`, `escapes`) and `syntax/lexer.py`, then the same in `compiler/lexer.nox` (the tests compare both lexers on every file) |
| a builtin numeric type | `grammar/types.json` (floats also give their `precision`) |
| a builtin procedure | a declaration without a value in `lib/builtin.nox` (its type and documentation), plus `intrinsic_<name>` in `codegen/intrinsics.py` |
| a method on numbers, or anything else Nox can express | `lib/builtin.nox` (every program) or `lib/std/` |
| a C type in `import("c")` | `grammar/backend.json` `c_types` |
| a calling convention | `grammar/backend.json` `callconv` |
| C compiler flags | `grammar/backend.json` `cc` |
| anything in `grammar/*.json` | then `python tools/gen_grammar.py`, which writes the same tables as Nox constants into `compiler/grammar.nox` for stage 1 (the tests check it's up to date; the lexer's regular expressions are left out) |
| an AST node | `syntax/ast.py`, the parser, and `gen_<Node>` (expressions) or `stmt_<Node>` (statements) |
| runtime support code | `runtime/prelude.c` (keep everything `static`) |
| library code | the file of its namespace in `lib/std/` (prefer Nox plus `extern` over compiler changes; C functions are declared in `std/libc.nox`) |

## Testing

`python tests/run.py [filter]` runs everything:

- every `nox` block of `docs/learn/*.md` and `docs/blog/**/*.md` (except
  one right after a `<!-- fragment -->` line); an `output` block right
  after a program must match what it prints;
- `examples/`, `playground/starters/` and `tests/lang/`: `test...` procedures must pass, an `X.out`
  file next to `X.nox` must match its output, and files without `main` or
  tests must type-check;
- `tests/errors/`: must fail to compile, with the message given on the
  first line `// error: ...` found in the first line of the first error
  (so the rest of the wording can change), and each `// note: ...`;
- `tests/panics/`: must panic at runtime with `// panic: ...`;
- the editor files in `editors/` must be in sync with the grammar
  (`python tools/editors.py` regenerates them);
- `tests/warnings/`: must compile with the warning given by `// warning: ...`
  (any other program that warns fails);
- `tests/std/`: the standard library's own tests (`test...` procedures);
- `lib/`, `examples/`, `tests/std/`, `tests/lang/`, `tests/panics/` and
  `tests/warnings/` must be in the standard format (`noxc fmt`).

`--compiler CMD` runs the same cases through another compiler that takes
noxc's commands (`check`, `c`, `run`, `test`, `fmt --check`): that's how
the Nox compiler will be measured against the Python one. Only the editor
queries (`tests/ide/`), which belong to the Python compiler, are skipped.
`--timeout SECONDS` (default 300) fails a case whose build or run is
still going after that long, instead of hanging the suite. Names and the
filter use `/` on every system.

A test file's first comment lines can set `// mode: fast`,
`// link: x.c y.s`, and for a `main` ending in an error, `// exit: 1` and
`// stderr: ...` lines.
