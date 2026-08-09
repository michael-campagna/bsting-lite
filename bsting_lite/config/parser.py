"""Structural parser for BOUT.inp-style option files.

BOUT.inp format: ``[section]`` / ``[section:subsection]`` headers, ``key = value``
lines, ``#`` comments. This parses the structure (nested sections -> key/value)
so bsting_lite can read real hermes-3 example inputs (grid file path, normalization
constants, solver choice) for cross-checking during validation.

Expression evaluation (backtick cross-references like `` `Nh+`:function ``,
built-in functions like ``gauss(x, 0.24)``) used by BOUT++ for spatial
initial-condition/source profiles is NOT implemented -- those values are parsed
as opaque strings. bsting_lite specifies its own initial conditions directly in
Python/JAX rather than through this expression language.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _coerce(value: str) -> Any:
    value = value.strip()
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _strip_comment(line: str) -> str:
    # BOUT.inp comments start with '#'; no in-line quoting of '#' in practice
    # for the settings bsting_lite reads (grid paths, numeric options, type names).
    idx = line.find("#")
    return line if idx == -1 else line[:idx]


def parse_bout_inp(text: str) -> dict[str, Any]:
    """Parse BOUT.inp text into a nested dict keyed by section path components."""
    root: dict[str, Any] = {}
    section: dict[str, Any] = root
    for raw_line in text.splitlines():
        line = _strip_comment(raw_line).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            path = line[1:-1].strip().split(":")
            node = root
            for part in path:
                node = node.setdefault(part, {})
            section = node
            continue
        if "=" in line:
            key, _, value = line.partition("=")
            section[key.strip()] = _coerce(value)
    return root


def load_bout_inp(path: str | Path) -> dict[str, Any]:
    return parse_bout_inp(Path(path).read_text())
