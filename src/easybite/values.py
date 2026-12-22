"""Sourced numbers, unit conversions, default loading and notice text.

Every number easybite uses carries a source: a citation, "estimate",
"definition" or "user". An estimate informed by a source it is not read
from names that source in brackets ("estimate (ranks from Kee and
Karwowski 2003)"); it is still an estimate. In TOML files a number is written
``{ value = ..., source = "..." }``; in Python it becomes a ``Sourced``.
"""

from __future__ import annotations

import copy
import math
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

NOTICE = (
    "These results come from a model that uses typical condition values which have not "
    "been validated on people with these conditions. This is not a medical device and "
    "does not replace an occupational therapist."
)

TABLE_REST_NOTE = (
    "The arm cannot rest on the table in this version, so shoulder effort is overstated "
    "for people who would prop their elbow."
)

# The environment variable that moves the user's own folder (see ``config_folder``).
CONFIG_DIR_ENV = "EASYBITE_CONFIG_DIR"

# Override keys with these prefixes belong to condition settings, not to the defaults.
_CONDITION_OVERRIDE_PREFIXES = ("joint.", "hand_posture")


class ConfigError(ValueError):
    """A configuration value is missing, malformed or out of range."""


@dataclass(frozen=True)
class Sourced:
    """A number, or a tuple of numbers, together with where it comes from."""

    value: float | tuple[float, ...]
    source: str


def _number(x: object, where: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ConfigError(f"{where}: value must be a number, got {x!r}")
    value = float(x)
    if not math.isfinite(value):
        raise ConfigError(f"{where}: value must be finite, got {x!r}")
    return value


def _to_value(raw: object, where: str) -> float | tuple[float, ...]:
    if isinstance(raw, (list, tuple)):
        return tuple(_number(x, where) for x in raw)
    return _number(raw, where)


def _sourced(entry: object, where: str) -> Sourced:
    if not isinstance(entry, Mapping):
        raise ConfigError(f"{where}: must be written {{ value = ..., source = \"...\" }}, got {entry!r}")
    if "value" not in entry:
        raise ConfigError(f"{where}: missing value")
    source = entry.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ConfigError(f"{where}: missing source (a citation, \"estimate\", \"definition\" or \"user\")")
    extra = set(entry) - {"value", "source"}
    if extra:
        raise ConfigError(f"{where}: unexpected fields {sorted(extra)}")
    return Sourced(_to_value(entry["value"], where), source)


def read_sourced(table: Mapping, key: str) -> Sourced:
    """Read ``table[key]``, which must be ``{ value = ..., source = "..." }``."""
    if key not in table:
        raise ConfigError(f"{key}: missing")
    return _sourced(table[key], key)


def _convert(node: Mapping, path: str) -> dict:
    out: dict = {}
    for key, v in node.items():
        where = f"{path}.{key}" if path else key
        if isinstance(v, Mapping) and ("value" in v or "source" in v):
            out[key] = _sourced(v, where)
        elif isinstance(v, Mapping):
            out[key] = _convert(v, where)
        elif isinstance(v, str):
            out[key] = v
        else:
            raise ConfigError(f"{where}: number without a source; write {{ value = ..., source = \"...\" }}")
    return out


def load_defaults() -> dict:
    """The packaged defaults.toml, every number a ``Sourced``. A fresh copy each call."""
    text = resources.files("easybite").joinpath("data/defaults.toml").read_text(encoding="utf-8")
    return _convert(tomllib.loads(text), "")


def with_overrides(defaults: dict, overrides: Mapping[str, float]) -> dict:
    """A copy of ``defaults`` with dotted keys such as ``"bite.food_mass_g"`` replaced.

    Each replaced number gets source ``"user"``. Keys starting ``"joint."`` or
    ``"hand_posture"`` are condition overrides and are ignored here. Keys
    starting ``"joints."`` are refused: joint values are changed only through
    conditions, as ``"joint.<name>.<field>"``. An unknown key raises
    ``ConfigError`` naming it.
    """
    out = copy.deepcopy(defaults)
    for key, new in overrides.items():
        if key.startswith(_CONDITION_OVERRIDE_PREFIXES):
            continue
        if key.startswith("joints."):
            raise ConfigError(
                f"{key}: joint values are set as condition overrides; "
                f"write joint.{key.removeprefix('joints.')} instead"
            )
        *parents, leaf = key.split(".")
        node = out
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
        old = node.get(leaf) if isinstance(node, dict) else None
        if not isinstance(old, Sourced):
            raise ConfigError(f"unknown setting {key}")
        if isinstance(old.value, tuple):
            value = _to_value(new, key)
            if not isinstance(value, tuple) or len(value) != len(old.value):
                raise ConfigError(f"{key}: expected {len(old.value)} numbers, got {new!r}")
        else:
            value = _number(new, key)
        node[leaf] = Sourced(value, "user")
    return out


def number(defaults: Mapping, table: str, key: str, *,
           least: Literal["zero", "positive"] | None = None) -> float:
    """The single number at ``[table] key`` of ``defaults``, checked to be finite.

    ``least="zero"`` also refuses a negative value, ``least="positive"`` a
    value at or below 0. Every refusal is a ``ConfigError`` naming
    ``table.key``.
    """
    section = defaults.get(table)
    entry = section.get(key) if isinstance(section, Mapping) else None
    if not isinstance(entry, Sourced) or isinstance(entry.value, tuple):
        raise ConfigError(f"{table}.{key}: missing or not a single number")
    value = float(entry.value)
    if not math.isfinite(value):
        raise ConfigError(f"{table}.{key}: value must be finite, got {entry.value!r}")
    if least == "positive" and not value > 0:
        raise ConfigError(f"{table}.{key} must be greater than 0, got {value:g}")
    if least == "zero" and value < 0:
        raise ConfigError(f"{table}.{key} must not be negative, got {value:g}")
    return value


def config_folder() -> Path:
    """The user's own easybite folder: ``$EASYBITE_CONFIG_DIR`` when set, otherwise ``~/.config/easybite``.

    Saved conditions and uploaded utensils live under it. It is read at
    each call and may not exist yet.
    """
    folder = os.environ.get(CONFIG_DIR_ENV)
    return Path(folder) if folder else Path.home() / ".config" / "easybite"


def utensils_folder() -> Path:
    """Where uploaded utensils are kept: ``utensils`` in ``config_folder()``."""
    return config_folder() / "utensils"


def hands_folder() -> Path:
    """Where uploaded hands are kept, on this computer only: ``hands`` in ``config_folder()``."""
    return config_folder() / "hands"


def deg2rad(x):
    return x * (math.pi / 180.0)


def rad2deg(x):
    return x * (180.0 / math.pi)


def mm(x_m) -> float:
    """Metres to millimetres."""
    return float(x_m) * 1000.0


def from_mm(x_mm) -> float:
    """Millimetres to metres."""
    return float(x_mm) / 1000.0
