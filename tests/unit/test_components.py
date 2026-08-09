"""Unit tests for config/components.py's mapping table and compatibility
checking, plus RunConfig.validate()."""

from pathlib import Path

import pytest

from bsting_lite.config.components import (
    IncompatibleComponentsError,
    check_compatibility,
    classify_reaction_component,
)
from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import RunConfig


def test_classify_ionisation():
    assert classify_reaction_component("h + e -> h+ + 2e") == "ionisation"


def test_classify_recombination():
    assert classify_reaction_component("h+ + e -> h") == "recombination"


def test_classify_charge_exchange():
    assert classify_reaction_component("h + h+ -> h+ + h") == "charge_exchange"


def test_classify_non_reaction_returns_none():
    assert classify_reaction_component("collisions") is None
    assert classify_reaction_component("vorticity") is None


def test_check_compatibility_raises_on_known_conflict():
    norm = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
    config = RunConfig(
        grid_file=Path("unused"), normalization=norm,
        include_electron_force_balance=True, include_vorticity=True,
    )
    with pytest.raises(IncompatibleComponentsError):
        check_compatibility(config)
    with pytest.raises(IncompatibleComponentsError):
        config.validate()


def test_check_compatibility_passes_when_only_one_set():
    norm = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
    config = RunConfig(
        grid_file=Path("unused"), normalization=norm,
        include_electron_force_balance=True, include_vorticity=False,
    )
    config.validate()  # should not raise
