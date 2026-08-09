"""Unit tests for config/loader.py's "loudly ignore anything we don't
use" mechanism (UnusedOptionWarning)."""

import warnings

import pytest

from bsting_lite.config.loader import UnusedOptionWarning, _warn_unused


def test_known_key_produces_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_unused({"function": "1.0"}, "Nh+", {"function"})


def test_safe_to_ignore_key_produces_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_unused({"diagnose": True, "function": "1.0"}, "Nh+", {"function"})


def test_unknown_key_warns():
    with pytest.warns(UnusedOptionWarning, match="p_div_v"):
        _warn_unused({"p_div_v": True}, "h+", {"type", "charge", "AA"})


def test_ignored_key_warns_with_distinct_message():
    with pytest.warns(UnusedOptionWarning, match="doesn't individually respect"):
        _warn_unused({"electron_ion": True}, "collisions", set(), ignored_keys={"electron_ion"})


def test_unvisited_subsection_warns():
    with pytest.warns(UnusedOptionWarning, match="entire sub-section is not read"):
        _warn_unused({"laplacian": {"type": "petsc"}}, "vorticity", {"average_atomic_mass"})
