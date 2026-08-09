"""Unit tests for config/resolve.py's cross-reference resolution."""

import pytest

from bsting_lite.config.expressions import evaluate, parse_expression
from bsting_lite.config.normalization import Normalization
from bsting_lite.config.parser import parse_bout_inp
from bsting_lite.config.resolve import ResolutionError, make_resolver

INP = """
[hermes]
Tnorm = 20
Nnorm = 5e18
Bnorm = 2.5

[Nh+]
height = 0.1
width = 2.0
function = 1 + height*sin(width*x)

[Ne]
function = `Nh+:function` * 0.5

[Pe]
p_L = 1.0
p_R = 2.0
function = p_L + p_R
"""


def _parsed():
    return parse_bout_inp(INP)


def _ev(text, section_path, x=0.0, y=0.0, z=0.0, t=0.0, normalization=None, grid_file=None):
    resolve = make_resolver(_parsed(), section_path, grid_file=grid_file, normalization=normalization)
    return float(evaluate(text, x, y, z, t, resolve=resolve))


def test_bare_same_section_reference():
    # [Nh+] function = 1 + height*sin(width*x), height=0.1, width=2.0
    x = 0.3
    val = _ev("1 + height*sin(width*x)", ["Nh+"], x=x)
    import numpy as np
    assert val == pytest.approx(1 + 0.1 * np.sin(2.0 * x))


def test_bare_parent_walkup_reference():
    from bsting_lite.config.expressions import EvalContext

    parsed = {"a": {"b": {"c": {}}}, "shared": 5.0}
    resolve = make_resolver(parsed, ["a", "b", "c"])
    fn = parse_expression("shared + 1", resolve)
    ctx = EvalContext(x=0.0, y=0.0, z=0.0, t=0.0, resolve=resolve)
    assert float(fn(ctx)) == pytest.approx(6.0)


def test_qualified_cross_section_reference():
    # `Nh+:function` needs backtick-quoting: '+' is a reserved operator
    # character, so a bare "Nh+:function" would lex as "Nh" '+' ":function"
    # -- this is exactly why real BOUT.inp files backtick-quote section
    # names containing '+' (see expressions.py's module docstring).
    val = _ev("`Nh+:function` * 0.5", ["Ne"], x=0.0)
    assert val == pytest.approx(1.0 * 0.5)  # height*sin(0)=0, so Nh+:function(x=0)=1


def test_qualified_reference_resolves_nested_names_in_its_own_section():
    # [Ne] function = `Nh+:function` * 0.5 -- Nh+:function itself
    # references height/width, which must resolve relative to [Nh+], not
    # [Ne].
    import numpy as np
    x = 0.7
    val = _ev("`Nh+:function` * 0.5", ["Ne"], x=x)
    expected = (1 + 0.1 * np.sin(2.0 * x)) * 0.5
    assert val == pytest.approx(expected)


def test_units_reference():
    norm = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
    val = _ev("units:eV", ["Nh+"], normalization=norm)
    assert val == pytest.approx(20.0)
    val2 = _ev("units:Tesla", ["Nh+"], normalization=norm)
    assert val2 == pytest.approx(2.5)


def test_unresolvable_raises():
    resolve = make_resolver(_parsed(), ["Nh+"])
    with pytest.raises(ResolutionError):
        parse_expression("totally_unknown_name", resolve)


def test_infinite_recursion_detected():
    parsed = {"a": {"x": "b:x"}, "b": {"x": "a:x"}}
    resolve = make_resolver(parsed, ["a"])
    with pytest.raises(ResolutionError):
        parse_expression("a:x", resolve)
