"""Unit tests for config/expressions.py -- pure arithmetic/function checks
with no coordinate/grid dependency (that needs a real hermes-3 diagnostic
dump to verify x/y/z binding -- see test_bout_inp_loader.py, stage 2)."""

import jax.numpy as jnp
import numpy as np
import pytest

from bsting_lite.config.expressions import ExpressionError, EvalContext, evaluate, parse_expression

CTX = EvalContext(x=0.0, y=0.0, z=0.0, t=0.0, resolve=None)


def _ev(text, x=0.0, y=0.0, z=0.0, t=0.0, resolve=None):
    return float(evaluate(text, x, y, z, t, resolve=resolve))


def test_arithmetic_precedence():
    assert _ev("1 + 2 * 3") == pytest.approx(7.0)
    assert _ev("(1 + 2) * 3") == pytest.approx(9.0)
    assert _ev("2 + 3 - 1") == pytest.approx(4.0)
    assert _ev("2 * 3 / 4") == pytest.approx(1.5)
    assert _ev("2 ^ 3") == pytest.approx(8.0)
    assert _ev("2 ^ 3 ^ 2") == pytest.approx(64.0)  # left-associative: (2^3)^2, not 2^(3^2)=512


def test_unary_minus_quirk_matches_bout_dev():
    # BOUT-dev's own unary-minus-as-implicit-zero algorithm parses this as
    # (2*0) - 3 = -3, not the "obvious" 2*(-3) = -6 -- see module docstring.
    assert _ev("2*-3") == pytest.approx(-3.0)
    assert _ev("-3") == pytest.approx(-3.0)
    # Also a quirk, traced by hand against the exact algorithm: the first
    # '-' resolves as (5-0) before the second '-' is ever consumed as its
    # own binary op, giving 5 - 0 - 3 = 2, not the "obvious" 5-(-3)=8.
    assert _ev("5 - -3") == pytest.approx(2.0)
    assert _ev("-2^2") == pytest.approx(-4.0)  # 0 - (2^2), ^ binds tighter than unary -


def test_implicit_multiplication():
    assert _ev("2x", x=5.0) == pytest.approx(10.0)
    assert _ev("2(3+4)") == pytest.approx(14.0)
    assert _ev("2 x", x=3.0) == pytest.approx(6.0)


def test_constants():
    assert _ev("pi") == pytest.approx(np.pi)
    assert _ev("π") == pytest.approx(np.pi)
    assert _ev("true") == pytest.approx(1.0)
    assert _ev("false") == pytest.approx(0.0)


def test_coordinates():
    assert _ev("x + y + z + t", x=1.0, y=2.0, z=3.0, t=4.0) == pytest.approx(10.0)


def test_functions():
    assert _ev("sin(0)") == pytest.approx(0.0)
    assert _ev("cos(0)") == pytest.approx(1.0)
    assert _ev("sqrt(4)") == pytest.approx(2.0)
    assert _ev("exp(0)") == pytest.approx(1.0)
    assert _ev("abs(-5)") == pytest.approx(5.0)
    assert _ev("atan(1)") == pytest.approx(np.arctan(1.0))
    assert _ev("atan(1, 1)") == pytest.approx(np.arctan2(1.0, 1.0))
    assert _ev("H(1)") == pytest.approx(1.0)
    assert _ev("H(-1)") == pytest.approx(0.0)
    assert _ev("H(0)") == pytest.approx(0.0)  # strictly > 0, not >=
    assert _ev("min(3, 1, 2)") == pytest.approx(1.0)
    assert _ev("max(3, 1, 2)") == pytest.approx(3.0)
    assert _ev("clamp(5, 0, 3)") == pytest.approx(3.0)
    assert _ev("clamp(-5, 0, 3)") == pytest.approx(0.0)
    assert _ev("clamp(1, 0, 3)") == pytest.approx(1.0)
    assert _ev("where(1, 10, 20)") == pytest.approx(10.0)
    assert _ev("where(-1, 10, 20)") == pytest.approx(20.0)
    assert _ev("power(2, 3)") == pytest.approx(8.0)
    assert _ev("fmod(5, 3)") == pytest.approx(2.0)
    assert _ev("round(1.4)") == pytest.approx(1.0)
    assert _ev("round(1.5)") == pytest.approx(2.0)
    assert _ev("round(-1.5)") == pytest.approx(-2.0)


def test_gauss_default_width():
    # gauss(x) with default sigma=1.0
    assert _ev("gauss(0)") == pytest.approx(1.0 / np.sqrt(2 * np.pi))
    assert _ev("gauss(0, 2)") == pytest.approx(1.0 / (2 * np.sqrt(2 * np.pi)))


def test_vectorized_evaluation():
    x = jnp.array([0.0, np.pi / 2, np.pi])
    result = np.asarray(evaluate("sin(x)", x=x, y=0.0, z=0.0))
    np.testing.assert_allclose(result, [0.0, 1.0, 0.0], atol=1e-10)


def test_real_bout_inp_expressions():
    # Transcribed from real BOUT.inp function= lines in this project's
    # own validation runs.
    x, z = 0.3, 1.2
    val = _ev("1 + 0.06*sin(0.9*x) + 0.04*sin(2.0*z)", x=x, z=z)
    expected = 1 + 0.06 * np.sin(0.9 * x) + 0.04 * np.sin(2.0 * z)
    assert val == pytest.approx(expected)


def test_resolve_callback_for_unknown_identifier():
    resolve = lambda name: (lambda ctx: 42.0) if name == "height" else (_ for _ in ()).throw(KeyError(name))
    assert _ev("1 + height", resolve=resolve) == pytest.approx(43.0)


def test_unresolvable_identifier_without_callback_raises():
    with pytest.raises(ExpressionError):
        evaluate("unknown_name", x=0.0, y=0.0, z=0.0)


def test_unsupported_constructs_raise_clear_errors():
    with pytest.raises(ExpressionError):
        parse_expression("sum(i, 10, i^2)")
    with pytest.raises(ExpressionError):
        parse_expression("ballooning(x)")
    with pytest.raises(ExpressionError):
        parse_expression("mixmode(x)")
    with pytest.raises(ExpressionError):
        parse_expression("[context=1]")


def test_backtick_quoted_identifier():
    resolve = lambda name: (lambda ctx: 7.0) if name == "Nh+" else (_ for _ in ()).throw(KeyError(name))
    assert _ev("1 + `Nh+`", resolve=resolve) == pytest.approx(8.0)
