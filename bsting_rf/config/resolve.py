"""Cross-reference resolution for BOUT.inp FieldFactory expressions
(``config/expressions.py``) -- resolves any identifier that isn't a
built-in generator/function/coordinate to (a) another option's own
expression elsewhere in the same parsed BOUT.inp tree, (b) a grid-file-
derived quantity (``mesh:...``), or (c) a normalization-derived
``[units]`` constant -- mirroring ``ExpressionParser::resolve()``/
``FieldFactory::findOption()`` exactly
(``external/BOUT-dev/src/field/field_factory.cxx``:314-410).

Bare identifiers (no ``:``) are *not* restricted to the "current
section" -- ``findOption()`` walks UP the section's parent chain until it
finds the name set somewhere (lines 320-329), matching BOUT.inp's own
section-nesting/inheritance model (e.g. a species section can reference a
bare name defined at the document root). Qualified identifiers
(``section:key``, or backtick-escaped `` `section:key` ``/
`` `section`:key ``) start from the document ROOT and walk down through
each named section component, with no parent fallback (lines 331-354).

A resolved value that is itself a string is a *further* expression,
parsed and evaluated recursively (lazily, only when actually referenced)
-- with an infinite-recursion guard, matching
``FieldFactory::resolve()``'s own "already looking up this symbol" check
(field_factory.cxx:382-394). Critically, any bare names *inside* that
referenced expression resolve relative to the section where the
reference was actually found, not the section the original expression
was defined in -- so resolving a value found via a parent-chain walk-up
or a qualified cross-section reference re-scopes the resolver to that
value's own section before recursing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import xarray as xr

from bsting_rf.config.expressions import EvalFn, ExpressionError, parse_expression
from bsting_rf.config.normalization import Normalization

_UNITS = {
    "meters": lambda n: n.rho_s0,
    "seconds": lambda n: 1.0 / n.Omega_ci,
    "Tesla": lambda n: n.Bnorm,
    "eV": lambda n: n.Tnorm,
    "inv_meters_cubed": lambda n: n.Nnorm,
}


class ResolutionError(ExpressionError):
    pass


def _walk_section(root: dict, path: list[str]) -> dict:
    node = root
    for part in path:
        if part not in node or not isinstance(node[part], dict):
            raise ResolutionError(f"No such section '{':'.join(path)}'")
        node = node[part]
    return node


def _is_leaf(value: Any) -> bool:
    return not isinstance(value, dict)


def _find_bare(root: dict, section_path: list[str], name: str) -> tuple[list[str], Any]:
    """Walk UP from ``section_path`` through ancestors until ``name`` is
    found as a key -- matches ``findOption()``'s parent-chain fallback.
    Returns ``(section_path_where_found, value)``."""
    path = list(section_path)
    while True:
        node = _walk_section(root, path)
        if name in node and _is_leaf(node[name]):
            return path, node[name]
        if not path:
            raise ResolutionError(f"Cannot find variable '{name}'")
        path = path[:-1]


def _find_qualified(root: dict, name: str) -> tuple[list[str], Any]:
    """``section:key``/``a:b:key`` -- start at the root, walk down
    through each named component, then look up the final segment (no
    parent fallback). Returns ``(section_path, value)``."""
    parts = [p for p in name.split(":") if p]
    if len(parts) < 2:
        raise ResolutionError(f"'{name}' is not a qualified section:key reference")
    *section_parts, varname = parts
    node = _walk_section(root, section_parts)
    if varname not in node or not _is_leaf(node[varname]):
        raise ResolutionError(f"Cannot find variable '{name}'")
    return section_parts, node[varname]


class Resolver:
    """One instance per top-level ``function=``-style expression being
    parsed, scoped to the section it's defined in (``section_path``) --
    matches ``FieldFactory::parse(input, &specific_section)``'s own
    per-call scoping. Share ``_resolving``/``_grid_ds`` across re-scoped
    child resolvers within one top-level parse (via ``_child``) so the
    recursion guard and grid-file handle work across section boundaries."""

    def __init__(
        self,
        parsed_inp: dict,
        section_path: list[str],
        grid_file: str | Path | None = None,
        normalization: Normalization | None = None,
        _resolving: set[str] | None = None,
        _grid_ds_box: list[xr.Dataset | None] | None = None,
    ):
        self.root = parsed_inp
        self.section_path = section_path
        self.grid_file = grid_file
        self.normalization = normalization
        self._resolving = _resolving if _resolving is not None else set()
        self._grid_ds_box = _grid_ds_box if _grid_ds_box is not None else [None]

    def _child(self, section_path: list[str]) -> "Resolver":
        return Resolver(
            self.root, section_path, self.grid_file, self.normalization,
            _resolving=self._resolving, _grid_ds_box=self._grid_ds_box,
        )

    def _mesh_value(self, key: str) -> Any | None:
        if self.grid_file is None:
            return None
        if self._grid_ds_box[0] is None:
            self._grid_ds_box[0] = xr.open_dataset(self.grid_file)
        ds = self._grid_ds_box[0]
        if key not in ds:
            return None
        return jnp.asarray(ds[key].values)

    def resolve(self, name: str) -> EvalFn:
        if ":" in name:
            parts = name.split(":")
            if parts[0] == "units":
                if self.normalization is None or parts[-1] not in _UNITS:
                    raise ResolutionError(f"Cannot resolve '{name}'")
                v = _UNITS[parts[-1]](self.normalization)
                return lambda ctx: v
            if parts[0] == "mesh":
                v = self._mesh_value(parts[-1])
                if v is None:
                    raise ResolutionError(f"Cannot resolve '{name}'")
                return lambda ctx: v
            found_path, value = _find_qualified(self.root, name)
            varname = parts[-1]
        else:
            found_path, value = _find_bare(self.root, self.section_path, name)
            varname = name

        # Cycle detection keys on the *resolved location* (where the value
        # actually lives), not the caller's context or the raw name string
        # -- two different reference spellings that land on the same
        # option must be recognized as the same node, matching
        # FieldFactory::resolve()'s own cache/lookup-stack keying
        # (field_factory.cxx: `key = options->str() + ":" + name`, built
        # from the *found* section, not the caller's).
        cache_key = ":".join(found_path) + ":" + varname
        if cache_key in self._resolving:
            raise ResolutionError(f"Infinite recursion resolving '{name}'")

        return self._make_eval_fn(cache_key, found_path, value)

    def _make_eval_fn(self, cache_key: str, found_path: list[str], value: Any) -> EvalFn:
        if isinstance(value, bool):
            v = 1.0 if value else 0.0
            return lambda ctx: v
        if isinstance(value, (int, float)):
            v = float(value)
            return lambda ctx: v
        if isinstance(value, str):
            self._resolving.add(cache_key)
            try:
                child = self._child(found_path)
                fn = parse_expression(value, child.resolve)
            finally:
                self._resolving.discard(cache_key)
            return fn
        raise ResolutionError(f"'{cache_key}' does not resolve to a number or expression (got {type(value)})")


def make_resolver(
    parsed_inp: dict,
    section_path: list[str],
    grid_file: str | Path | None = None,
    normalization: Normalization | None = None,
):
    """Build a ``resolve(name) -> EvalFn`` callback (``config/
    expressions.py``'s ``ResolveFn`` contract) scoped to ``section_path``
    -- e.g. ``["Nh+"]`` for a ``[Nh+] function = ...`` expression, or
    ``["vorticity", "laplacian"]`` for ``[vorticity:laplacian]``."""
    return Resolver(parsed_inp, section_path, grid_file, normalization).resolve
