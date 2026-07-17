"""FieldFactory expression parser/evaluator -- a mechanical port of
BOUT-dev's ``ExpressionParser`` (``external/BOUT-dev/src/sys/
expressionparser.cxx``) plus the built-in generator registry
(``external/BOUT-dev/src/field/field_factory.cxx``, ``fieldgenerators.cxx``).

This is what evaluates BOUT.inp's ``function = 1 + 0.06*sin(0.9*x)``-style
spatial expressions -- the piece ``config/parser.py``'s structural parser
explicitly does not attempt (see its own docstring). Ported *mechanically*
(token-by-token, matching the C++ algorithm's exact control flow) rather
than re-derived from a precedence table, since a "cleaner" reimplementation
can silently diverge on real edge cases -- confirmed by hand-tracing
``2*-3``: BOUT-dev's own algorithm (unary minus implemented as an
unconsumed ``-`` token plus an implicit zero primary, expressionparser.cxx
:519-523) parses this as ``(2*0) - 3 = -3``, not the "obvious" ``2*(-3) =
-6`` a fresh precedence-climbing implementation would likely produce. This
port reproduces that exact algorithm, so it reproduces that exact quirk
too -- full fidelity means matching BOUT.inp's actual behaviour, not a
tidier approximation of it.

Grammar (confirmed from source, not guessed):
  - Binary operators, with precedence (expressionparser.cxx:245-253):
    ``|`` (3), ``&`` (5), ``<``/``>`` (7), ``+``/``-`` (10), ``*``/``/``
    (20), ``^`` (30). All left-associative (equal precedence never
    triggers right-recursion in the source algorithm) -- including ``^``,
    unlike the usual math convention.
  - Reserved (non-identifier) characters: ``+-*/^[](){},=!|&<>`` --
    default ``"+-*/^[](){},=!"`` (expressionparser.hxx:160) plus ``|&<>``
    appended by their own ``addBinaryOp`` calls.
  - Numbers: ``[0-9.]+`` with an optional single ``.`` and an optional
    single ``e``/``E`` exponent (with optional sign).
  - Identifiers: any run of non-reserved, non-whitespace characters
    (*not* the usual alpha/digit/underscore restriction) -- so ``h+`` is
    a valid identifier chunk on its own, but ``+`` inside a larger
    expression is the binary operator, which is exactly why cross-
    references to a section named ``h+`` need backtick-quoting elsewhere.
    Backtick-quoted chunks (`` `...` ``) are read verbatim (including
    otherwise-reserved characters) as part of an identifier.
  - Implicit multiplication: if the previous token was a number and the
    next character starts an identifier or ``(``, a ``*`` token is
    inserted (expressionparser.cxx:672-676, 715-721) -- so ``2x`` means
    ``2*x`` and ``2(x+1)`` means ``2*(x+1)``.
  - Built-in 0-arg generators: ``x``, ``y``, ``z``, ``t`` (bound via
    ``EvalContext``, see ``config/coordinates.py`` for how their actual
    values are derived -- stage 2), ``pi``/``π``, ``true``/``True``,
    ``false``/``False``.
  - Built-in functions (registered names, field_factory.cxx:138-178):
    ``sin cos tan acos asin atan sinh cosh tanh exp log sqrt abs erf
    gauss H fmod min max clamp power round where``. ``atan`` takes 1 or 2
    args (2-arg form is ``atan2(y, x)``); ``gauss`` takes 1 or 2 args
    (default width 1.0); ``min``/``max`` are variadic (>=1 arg).
  - Any other bare or ``section:key``/backtick-quoted identifier falls
    through to a caller-supplied ``resolve`` callback (BOUT.inp option-
    tree lookup, mesh-quantity lookup, or ``[units]`` lookup -- see
    ``config/loader.py``, stage 3). This mirrors
    ``ExpressionParser::parseIdentifierExpr``'s own fallback exactly:
    check the built-in generator table first, ``resolve()`` second.

Deliberately NOT ported (not used by any real FCI/stellarator example):
``sum(symbol, count, expr)``, ``[context=value]`` scope blocks, ``{param}``
``FieldParam`` syntax, ``ballooning()``/``mixmode()`` (tokamak topology and
a seeded PRNG respectively) and ``tanhhat()`` (4-arg profile shape). All
raise a clear ``ExpressionError`` if encountered rather than silently
mis-parsing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jax.numpy as jnp
import jax.scipy.special as jsp

Value = Any  # float | jnp.ndarray
EvalFn = Callable[["EvalContext"], Value]
ResolveFn = Callable[[str], EvalFn]


class ExpressionError(Exception):
    pass


@dataclass(frozen=True)
class EvalContext:
    """Bound values for a single evaluation. ``x``/``y``/``z``/``t`` are
    ``jnp.ndarray`` (or float) fields -- see ``config/coordinates.py``
    (stage 2) for how the real ``x``/``y``/``z`` arrays are derived from a
    grid's mesh geometry. ``resolve`` looks up any identifier not in the
    built-in table (stage 3); a context with no cross-reference needs
    (e.g. unit tests) can pass a ``resolve`` that always raises.
    """

    x: Value
    y: Value
    z: Value
    t: Value
    resolve: ResolveFn


# ---------------------------------------------------------------------
# Tokenizer -- mirrors ExpressionParser::LexInfo::nextToken() exactly.
# ---------------------------------------------------------------------

_RESERVED = set("+-*/^[](){},=!|&<>")

_TOK_NUM = "num"
_TOK_IDENT = "ident"
_TOK_END = "end"


class _Lexer:
    def __init__(self, text: str):
        self.text = text
        self.pos = 0
        self.last_char = self._get_char()
        self.cur_tok: str = _TOK_END  # kind, or the literal 1-char op/punct
        self.cur_val: float = 0.0
        self.cur_ident: str = ""
        self.next_token()

    def _get_char(self) -> str:
        if self.pos >= len(self.text):
            self.pos += 1
            return ""
        c = self.text[self.pos]
        self.pos += 1
        return c

    def next_token(self) -> str:
        while self.last_char.isspace():
            self.last_char = self._get_char()

        if self.last_char == "":
            self.cur_tok = _TOK_END
            return self.cur_tok

        c = self.last_char

        # Numbers: [0-9.]+ with an optional single '.' and 'e'/'E' exponent
        if c.isdigit() or c == ".":
            got_decimal = False
            got_exponent = False
            num_str = ""
            while True:
                if self.last_char == ".":
                    if got_decimal or got_exponent:
                        raise ExpressionError("Unexpected '.' in number expression")
                    got_decimal = True
                elif self.last_char in ("E", "e"):
                    if got_exponent:
                        raise ExpressionError("Unexpected extra 'e' in number expression")
                    got_exponent = True
                    num_str += "e"
                    self.last_char = self._get_char()
                    if self.last_char not in ("+", "-") and not self.last_char.isdigit():
                        raise ExpressionError("Expecting '+', '-' or number after 'e'")
                    # Falls through to the common append below (matches
                    # expressionparser.cxx:641-654 exactly -- no early
                    # `continue` here): appends the sign/digit that follows
                    # 'e' as part of THIS iteration, not a separate one. A
                    # `continue` here (this port's original bug, found
                    # 2026-07-16 via a real MMS BOUT.inp's `2.2847e-5*cos(y)`
                    # source= expression) skips that append entirely,
                    # leaving `num_str` as e.g. "2.2847e" with the sign and
                    # exponent digits silently dropped.
                elif not self.last_char.isdigit():
                    break
                num_str += self.last_char
                self.last_char = self._get_char()
            self.cur_val = float(num_str)
            self.cur_tok = _TOK_NUM
            return self.cur_tok

        # Symbols: anything not reserved (or backtick-escaped), not whitespace
        if c == "`" or c not in _RESERVED:
            if self.cur_tok == _TOK_NUM:
                # Implicit multiplication: number immediately followed by an
                # identifier (e.g. "2x").
                self.cur_tok = "*"
                return self.cur_tok

            ident_chars: list[str] = []
            while True:
                if self.last_char == "\\":
                    self.last_char = self._get_char()
                    if self.last_char == "":
                        raise ExpressionError("Unexpected end of input after \\ character")
                    ident_chars.append(self.last_char)
                elif self.last_char == "`":
                    self.last_char = self._get_char()  # skip opening `
                    while self.last_char != "`":
                        if self.last_char == "":
                            raise ExpressionError("Unexpected end of input; expecting `")
                        ident_chars.append(self.last_char)
                        self.last_char = self._get_char()
                    # closing ` consumed below by the outer get_char()
                else:
                    ident_chars.append(self.last_char)
                self.last_char = self._get_char()
                if not (
                    (self.last_char != "" and not self.last_char.isspace()
                     and self.last_char not in _RESERVED)
                    or self.last_char in ("\\", "`")
                ):
                    break
            self.cur_ident = "".join(ident_chars)
            self.cur_tok = _TOK_IDENT
            return self.cur_tok

        if c == "(" and self.cur_tok == _TOK_NUM:
            # Implicit multiplication: number immediately followed by '('.
            self.cur_tok = "*"
            return self.cur_tok

        # Single-character reserved token (operator/punctuation).
        self.last_char = self._get_char()
        self.cur_tok = c
        return self.cur_tok


# ---------------------------------------------------------------------
# Parser -- mirrors parsePrimary/parseBinOpRHS/parseExpression/
# parseParenExpr/parseIdentifierExpr. Builds a tree of EvalFn closures
# directly (matching FieldGenerator::generate(ctx)) rather than a
# separate AST layer.
# ---------------------------------------------------------------------

_BIN_OP_PRECEDENCE = {"|": 3, "&": 5, "<": 7, ">": 7, "+": 10, "-": 10, "*": 20, "/": 20, "^": 30}

_UNSUPPORTED_IDENTS = {"sum", "ballooning", "mixmode", "tanhhat"}


def _to_bool(v: Value) -> Value:
    return jnp.not_equal(v, 0.0)


def _make_binop(op: str, lhs: EvalFn, rhs: EvalFn) -> EvalFn:
    if op == "+":
        return lambda ctx: lhs(ctx) + rhs(ctx)
    if op == "-":
        return lambda ctx: lhs(ctx) - rhs(ctx)
    if op == "*":
        return lambda ctx: lhs(ctx) * rhs(ctx)
    if op == "/":
        return lambda ctx: lhs(ctx) / rhs(ctx)
    if op == "^":
        return lambda ctx: jnp.power(lhs(ctx), rhs(ctx))
    if op == "|":
        return lambda ctx: jnp.where(jnp.logical_or(_to_bool(lhs(ctx)), _to_bool(rhs(ctx))), 1.0, 0.0)
    if op == "&":
        return lambda ctx: jnp.where(jnp.logical_and(_to_bool(lhs(ctx)), _to_bool(rhs(ctx))), 1.0, 0.0)
    if op == "<":
        return lambda ctx: jnp.where(lhs(ctx) < rhs(ctx), 1.0, 0.0)
    if op == ">":
        return lambda ctx: jnp.where(lhs(ctx) > rhs(ctx), 1.0, 0.0)
    raise ExpressionError(f"Unknown binary operator '{op}'")


def _round_half_away_from_zero(v: Value) -> Value:
    # C++'s `val > 0 ? int(val+0.5) : int(val-0.5)` -- int() truncates
    # toward zero (FieldRound::generate, fieldgenerators.hxx:249-255).
    return jnp.where(v > 0.0, jnp.floor(v + 0.5), jnp.ceil(v - 0.5))


def _make_call(name: str, args: list[EvalFn]) -> EvalFn:
    one_arg = {
        "sin": jnp.sin, "cos": jnp.cos, "tan": jnp.tan,
        "acos": jnp.arccos, "asin": jnp.arcsin,
        "sinh": jnp.sinh, "cosh": jnp.cosh, "tanh": jnp.tanh,
        "exp": jnp.exp, "log": jnp.log, "sqrt": jnp.sqrt,
        "abs": jnp.abs, "erf": jsp.erf,
    }
    if name in one_arg:
        if len(args) != 1:
            raise ExpressionError(f"Incorrect number of arguments to {name}. Expecting 1, got {len(args)}")
        fn = one_arg[name]
        arg = args[0]
        return lambda ctx: fn(arg(ctx))

    if name == "atan":
        if len(args) == 1:
            a = args[0]
            return lambda ctx: jnp.arctan(a(ctx))
        if len(args) == 2:
            a, b = args
            return lambda ctx: jnp.arctan2(a(ctx), b(ctx))
        raise ExpressionError(f"Incorrect number of arguments to atan. Expecting 1 or 2, got {len(args)}")

    if name == "gauss":
        if len(args) not in (1, 2):
            raise ExpressionError(f"Incorrect number of arguments to gauss. Expecting 1 or 2, got {len(args)}")
        x = args[0]
        s = args[1] if len(args) == 2 else (lambda ctx: 1.0)
        return lambda ctx: jnp.exp(-jnp.square(x(ctx) / s(ctx)) / 2.0) / (jnp.sqrt(2.0 * jnp.pi) * s(ctx))

    if name == "H":
        if len(args) != 1:
            raise ExpressionError(f"Incorrect number of arguments to H. Expecting 1, got {len(args)}")
        a = args[0]
        return lambda ctx: jnp.where(a(ctx) > 0.0, 1.0, 0.0)

    if name == "fmod":
        if len(args) != 2:
            raise ExpressionError(f"Incorrect number of arguments to fmod. Expecting 2, got {len(args)}")
        a, b = args
        return lambda ctx: jnp.fmod(a(ctx), b(ctx))

    if name == "power":
        if len(args) != 2:
            raise ExpressionError(f"Incorrect number of arguments to power. Expecting 2, got {len(args)}")
        a, b = args
        return lambda ctx: jnp.power(a(ctx), b(ctx))

    if name == "round":
        if len(args) != 1:
            raise ExpressionError("round function must have one input")
        a = args[0]
        return lambda ctx: _round_half_away_from_zero(a(ctx))

    if name == "min":
        if len(args) == 0:
            raise ExpressionError("min function must have some inputs")
        return lambda ctx: _reduce(args, ctx, jnp.minimum)

    if name == "max":
        if len(args) == 0:
            raise ExpressionError("max function must have some inputs")
        return lambda ctx: _reduce(args, ctx, jnp.maximum)

    if name == "clamp":
        if len(args) != 3:
            raise ExpressionError(f"clamp function must have three inputs (value, low, high) but got {len(args)}")
        value, low, high = args
        return lambda ctx: jnp.clip(value(ctx), low(ctx), high(ctx))

    if name == "where":
        if len(args) != 3:
            raise ExpressionError(f"where expects 3 arguments (test, gt0, lt0) but got {len(args)}")
        test, gt0, lt0 = args
        return lambda ctx: jnp.where(test(ctx) > 0.0, gt0(ctx), lt0(ctx))

    if name in _UNSUPPORTED_IDENTS:
        raise ExpressionError(
            f"'{name}(...)' is not supported (tokamak-topology/PRNG/profile function, "
            "not used by any real FCI/stellarator example -- see expressions.py's module docstring)"
        )

    raise ExpressionError(f"Unknown function '{name}'")


def _reduce(args: list[EvalFn], ctx: EvalContext, op: Callable) -> Value:
    result = args[0](ctx)
    for a in args[1:]:
        result = op(result, a(ctx))
    return result


_ZERO_ARG_GENERATORS: dict[str, EvalFn] = {
    "x": lambda ctx: ctx.x,
    "y": lambda ctx: ctx.y,
    "z": lambda ctx: ctx.z,
    "t": lambda ctx: ctx.t,
    "pi": lambda ctx: jnp.pi,
    "π": lambda ctx: jnp.pi,  # π
    "true": lambda ctx: 1.0,
    "True": lambda ctx: 1.0,
    "false": lambda ctx: 0.0,
    "False": lambda ctx: 0.0,
}


class _Parser:
    def __init__(self, lex: _Lexer, resolve: ResolveFn | None):
        self.lex = lex
        self.resolve = resolve

    def parse_expression(self) -> EvalFn:
        lhs = self.parse_primary()
        return self.parse_bin_op_rhs(0, lhs)

    def parse_primary(self) -> EvalFn:
        tok = self.lex.cur_tok
        if tok == _TOK_NUM:
            val = self.lex.cur_val
            self.lex.next_token()
            return lambda ctx: val
        if tok == _TOK_IDENT:
            return self.parse_identifier_expr()
        if tok == "-":
            # Unary minus: don't consume, return an implicit zero -- see
            # this module's docstring for why (matches BOUT-dev exactly,
            # including its edge-case quirks).
            return lambda ctx: 0.0
        if tok == "!":
            self.lex.next_token()
            inner = self.parse_primary()
            return lambda ctx: jnp.where(_to_bool(inner(ctx)), 0.0, 1.0)
        if tok == "(":
            return self.parse_paren_expr()
        if tok == "[":
            raise ExpressionError(
                "'[context=value]' scope blocks are not supported (not used by any "
                "real FCI/stellarator example)"
            )
        raise ExpressionError(f"Unexpected token {tok!r}")

    def parse_bin_op_rhs(self, min_prec: int, lhs: EvalFn) -> EvalFn:
        while True:
            tok = self.lex.cur_tok
            if tok in (_TOK_END, ")", ",", "]"):
                return lhs
            if tok not in _BIN_OP_PRECEDENCE:
                raise ExpressionError(f"Unexpected binary operator {tok!r}")
            tok_prec = _BIN_OP_PRECEDENCE[tok]
            if tok_prec < min_prec:
                return lhs
            self.lex.next_token()  # eat binop
            rhs = self.parse_primary()

            next_tok = self.lex.cur_tok
            if next_tok in (_TOK_END, ")", ",", "]"):
                lhs = _make_binop(tok, lhs, rhs)
                continue
            if next_tok not in _BIN_OP_PRECEDENCE:
                raise ExpressionError(f"Unexpected character {next_tok!r}")
            next_prec = _BIN_OP_PRECEDENCE[next_tok]
            if tok_prec < next_prec:
                rhs = self.parse_bin_op_rhs(tok_prec + 1, rhs)
            lhs = _make_binop(tok, lhs, rhs)

    def parse_paren_expr(self) -> EvalFn:
        self.lex.next_token()  # eat '('
        expr = self.parse_expression()
        if self.lex.cur_tok != ")":
            raise ExpressionError("Expected ')'")
        self.lex.next_token()  # eat ')'
        return expr

    def parse_identifier_expr(self) -> EvalFn:
        name = self.lex.cur_ident
        self.lex.next_token()

        if self.lex.cur_tok == "(":
            self.lex.next_token()  # eat '('
            args: list[EvalFn] = []
            if self.lex.cur_tok != ")":
                while True:
                    args.append(self.parse_expression())
                    if self.lex.cur_tok == ")":
                        break
                    if self.lex.cur_tok != ",":
                        raise ExpressionError(f"Expecting ',' or ')' in argument list ({name})")
                    self.lex.next_token()
            self.lex.next_token()  # eat ')'
            return _make_call(name, args)

        if name in _ZERO_ARG_GENERATORS:
            return _ZERO_ARG_GENERATORS[name]

        if self.resolve is None:
            raise ExpressionError(f"Couldn't find generator '{name}' (no resolve callback given)")
        return self.resolve(name)


def parse_expression(text: str, resolve: ResolveFn | None = None) -> EvalFn:
    """Parse a BOUT.inp-style expression string into an ``EvalFn`` --
    ``fn(ctx: EvalContext) -> Value``. ``resolve`` looks up any identifier
    that isn't a built-in generator/function (stage 3; a bare unqualified
    name is looked up the same way as an explicit ``section:key``
    reference -- see ``ExpressionParser::parseIdentifierExpr``, which this
    mirrors exactly)."""
    lex = _Lexer(text)
    parser = _Parser(lex, resolve)
    expr = parser.parse_expression()
    if lex.cur_tok != _TOK_END:
        raise ExpressionError(f"Unexpected trailing token {lex.cur_tok!r} in {text!r}")
    return expr


def evaluate(text: str, x: Value, y: Value, z: Value, t: Value = 0.0,
             resolve: ResolveFn | None = None) -> Value:
    """Convenience one-shot: parse and evaluate ``text`` at the given
    ``x``/``y``/``z``/``t`` (each a float or ``jnp.ndarray``)."""
    fn = parse_expression(text, resolve)
    return fn(EvalContext(x=x, y=y, z=z, t=t, resolve=resolve))
