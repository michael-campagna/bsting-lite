"""Unit tests for config/boundary_parser.py."""

import pytest

from bsting_lite.config.boundary_parser import BoundaryParseError, parse_boundary_condition


def test_bare_neumann_defaults_zero():
    bc = parse_boundary_condition("neumann")
    assert bc.kind == "neumann"
    assert bc.value == 0.0


def test_dirichlet_with_value():
    bc = parse_boundary_condition("dirichlet(1.0)")
    assert bc.kind == "dirichlet"
    assert bc.value == 1.0


def test_dirichlet_o2_synonym():
    bc = parse_boundary_condition("dirichlet_o2(1.0)")
    assert bc.kind == "dirichlet"
    assert bc.value == 1.0


def test_neumann_o2_synonyms():
    for text in ("neumann_o2", "neumann_O2", "neumann_o2(0.0)"):
        bc = parse_boundary_condition(text)
        assert bc.kind == "neumann"
        assert bc.value == 0.0


def test_expression_value():
    bc = parse_boundary_condition("dirichlet(2*pi)")
    import numpy as np
    assert bc.value == pytest.approx(2 * np.pi)


def test_whitespace_tolerant():
    bc = parse_boundary_condition("  dirichlet_o2( 1.0 )  ")
    assert bc.kind == "dirichlet"
    assert bc.value == 1.0


def test_unsupported_operator_raises():
    with pytest.raises(BoundaryParseError):
        parse_boundary_condition("robin(1.0, 2.0)")
    with pytest.raises(BoundaryParseError):
        parse_boundary_condition("free_o3")


def test_spatially_varying_value_raises():
    with pytest.raises(BoundaryParseError):
        parse_boundary_condition("neumann(x)")


def test_cross_reference_value_via_resolve():
    resolve = lambda name: (lambda ctx: 3.5) if name == "v_R" else (_ for _ in ()).throw(KeyError(name))
    bc = parse_boundary_condition("dirichlet(v_R)", resolve=resolve)
    assert bc.value == 3.5
