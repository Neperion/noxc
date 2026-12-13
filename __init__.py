"""noxc -- the Nox compiler.

Pipeline::

    source --syntax.lexer--> tokens --syntax.parser--> AST
           --codegen.Compiler (type check + compile-time eval)--> C --gcc--> executable

Packages:
    grammar/   language definition data (JSON) and its loader
    syntax/    lexer, parser, AST
    sema/      types and compile-time values / scopes
    codegen/   the compiler proper (one pass to C)
    runtime/   the C prelude pasted into every program
"""
__version__ = '0.1.0'
