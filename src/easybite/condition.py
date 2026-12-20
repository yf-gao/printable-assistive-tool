"""Joint list, condition files, combining conditions and overrides.

A condition is a TOML file of joint limits, locks and strengths that is
layered onto the healthy body. Per ``[joint.<name>]`` it may set
``range_min``, ``range_max`` and ``locked_at`` (degrees), ``strength_scale``
(fraction of the healthy strength limit, both directions) and ``weight``.
At the top level it has ``name``, ``description`` and an optional
``hand_posture`` (a posture name, or a table: ``fingers`` and ``thumb``, or
``index``, ``middle``, ``ring``, ``little`` and ``thumb``; see ``hand.py``).
Every number is written ``{ value = ..., source = "..." }``.

Conditions combine in order: a field set by a later condition replaces the
same field set by an earlier one. Overrides such as
``"joint.elbow_bend.range_max"`` are applied last, with source ``"user"``.
"""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from easybite.values import ConfigError, Sourced, config_folder, deg2rad, read_sourced

JOINTS: tuple[str, ...] = (
    "trunk_lean_forward", "trunk_lean_side", "trunk_twist", "neck_bend",
    "shoulder_plane", "shoulder_lift", "shoulder_rotation", "elbow_bend",
    "forearm_rotation", "wrist_bend", "wrist_side",
)
# The eating arm's joints, from the shoulder to the wrist.
ARM_JOINTS: tuple[str, ...] = JOINTS[JOINTS.index("shoulder_plane"):]
# Fields a condition or an override may set on a joint.
CONDITION_FIELDS: tuple[str, ...] = ("range_min", "range_max", "locked_at", "strength_scale", "weight")
# Fields each joint has in the defaults' [joints.<name>] tables.
_DEFAULT_FIELDS = ("range_min", "range_max", "neutral", "strength_pos", "strength_neg", "weight")
DEFAULT_HAND_POSTURE = "relaxed"
# A range limit or a lock may lie at most this far outside the joint's healthy range, and never beyond
# ±ANGLE_LIMIT_DEG: a value beyond that is taken for a typing mistake, not a body.
RANGE_ALLOWANCE_DEG = 30.0
ANGLE_LIMIT_DEG = 180.0
_TOP_LEVEL = ("name", "description", "hand_posture", "joint")
_PRESET_FOLDER = "data/conditions"
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")
# The file name (without .toml) of a user condition that list_presets lists.
_STEM = re.compile(r"[a-z0-9_-]+")


@dataclass(frozen=True)
class JointSetting:
    """One joint after conditions and overrides. Angles in radians, strengths in N·m."""

    lo: float
    hi: float
    neutral: float
    strength_pos: float
    strength_neg: float
    weight: float
    locked_at: float | None
    sources: dict[str, str]


@dataclass(frozen=True)
class Settings:
    joints: dict[str, JointSetting]
    hand_posture: str | dict
    strength_reduced: bool
    condition_names: tuple[str, ...]


@dataclass(frozen=True)
class Condition:
    """A condition as written in its file: angles in degrees, strength as a fraction."""

    name: str
    description: str
    joint: dict[str, dict[str, Sourced]]
    hand_posture: str | dict | None


def list_presets() -> list[str]:
    """The condition names: the packaged presets (``"healthy"`` first, the rest sorted), then the user's own, sorted.

    The user's own are the ``.toml`` files in ``user_conditions_folder()``. A
    user file named like a packaged preset is left out: a packaged preset
    cannot be replaced (``save_user_condition`` refuses such a name).
    """
    packaged = packaged_presets()
    return packaged + [s for s in _user_stems() if s not in packaged]


def packaged_presets() -> list[str]:
    """The packaged condition presets: ``"healthy"`` first, the rest sorted."""
    folder = resources.files("easybite").joinpath(_PRESET_FOLDER)
    stems = sorted(p.name.removesuffix(".toml") for p in folder.iterdir() if p.name.endswith(".toml"))
    return ["healthy"] + [s for s in stems if s != "healthy"]


def user_conditions_folder() -> Path:
    """Where the user's own conditions are kept: ``conditions`` in ``values.config_folder()``."""
    return config_folder() / "conditions"


def _user_stems() -> list[str]:
    folder = user_conditions_folder()
    if not folder.is_dir():
        return []
    return sorted(p.stem for p in folder.glob("*.toml") if p.is_file() and _STEM.fullmatch(p.stem))


def save_user_condition(condition: Condition) -> str:
    """Save ``condition`` among the user's own conditions, under a name made from its ``name``; return that name.

    The name is ``condition.name`` in lower case, with every run of
    characters other than letters, digits, ``_`` and ``-`` made one ``-``.
    A packaged preset's name is refused, as is a name with no letter or
    digit (``ConfigError``). A user condition of the same name is replaced.
    """
    stem = re.sub(r"[^a-z0-9_-]+", "-", condition.name.strip().lower()).strip("-")
    if not re.search(r"[a-z0-9]", stem):
        raise ConfigError(f"give the condition a name with at least one letter or digit, got {condition.name!r}")
    if stem in packaged_presets():
        raise ConfigError(f"{condition.name!r} is the name of a packaged preset ({stem}); choose another name")
    folder = user_conditions_folder()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise ConfigError(f"{folder}: cannot create the folder: {e.strerror or e}") from None
    save_condition(folder / f"{stem}.toml", condition)
    return stem


def is_condition_file(name_or_path: str | Path) -> bool:
    """Whether ``load_condition`` reads ``name_or_path`` as a file's path rather than a condition's name."""
    return isinstance(name_or_path, Path) or "/" in name_or_path or "\\" in name_or_path \
        or name_or_path.endswith(".toml")


def load_condition(name_or_path: str | Path) -> Condition:
    """A condition by name (a packaged preset such as ``"stiff-elbow"``, or one of the user's own) or by path."""
    path: Path | None = None
    if is_condition_file(name_or_path):
        path, origin = Path(name_or_path), str(name_or_path)
    elif name_or_path in packaged_presets():
        origin = name_or_path
        text = resources.files("easybite").joinpath(f"{_PRESET_FOLDER}/{name_or_path}.toml").read_text(encoding="utf-8")
    elif name_or_path in list_presets():
        path = user_conditions_folder() / f"{name_or_path}.toml"
        origin = str(path)
    else:
        raise ConfigError(f"unknown condition {name_or_path!r}; presets are {', '.join(list_presets())}")
    if path is not None:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as e:
            raise ConfigError(f"{origin}: cannot read condition file: {e.strerror}") from None
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{origin}: {e}") from None
    return _parse_condition(raw, origin)


def save_condition(path: Path, condition: Condition) -> None:
    """Write ``condition`` as a TOML file that ``load_condition`` reads back unchanged."""
    Path(path).write_text(condition_text(condition), encoding="utf-8")


def condition_text(condition: Condition) -> str:
    """``condition`` as the TOML text ``save_condition`` writes."""
    lines = [f"name = {_toml_string(condition.name)}",
             f"description = {_toml_string(condition.description)}"]
    tables: list[tuple[str, Mapping]] = []
    posture = condition.hand_posture
    if isinstance(posture, str):
        lines.append(f"hand_posture = {_toml_string(posture)}")
    elif isinstance(posture, Mapping):
        tables.append(("hand_posture", posture))
    tables += [(f"joint.{name}", fields) for name, fields in condition.joint.items()]
    for header, entries in tables:
        lines += ["", f"[{header}]"]
        for key, entry in entries.items():
            if not isinstance(entry, Sourced):
                raise ConfigError(f"{header}.{key}: every number needs a source, got {entry!r}")
            lines.append(f"{_toml_key(key)} = {{ value = {_toml_value(entry.value)}, "
                         f"source = {_toml_string(entry.source)} }}")
    return "\n".join(lines) + "\n"


def apply_conditions(defaults: dict, conditions: Sequence[Condition],
                     overrides: Mapping[str, float] | None = None) -> Settings:
    """The healthy joints of ``defaults`` with ``conditions`` layered on in order, then ``overrides``.

    Override keys are ``"joint.<name>.<field>"`` (degrees for angles) and
    ``"hand_posture"`` (a name, or a table whose numbers each become
    ``Sourced(..., "user")``); each gets source ``"user"``. Other keys belong
    to ``values.with_overrides`` and are ignored here. A lock sets
    ``lo == hi == neutral == locked_at``, even outside a reduced range. A
    range narrowed so that neutral falls outside it moves neutral to the
    nearest limit, with that limit's source. A
    range of zero width without a lock is an error; values must be finite. A
    range limit or lock more than ``RANGE_ALLOWANCE_DEG`` outside the
    joint's healthy range, or beyond ±180°, is an error. A lock set by one
    layer cannot be cleared by a later one; a later layer can only move it.
    """
    user_joint, user_posture = _parse_overrides(overrides or {})
    layers = [c.joint for c in conditions] + [user_joint]
    posture: str | dict = DEFAULT_HAND_POSTURE
    for c in conditions:
        if c.hand_posture is not None:
            posture = c.hand_posture
    if user_posture is not None:
        posture = user_posture

    joints: dict[str, JointSetting] = {}
    reduced = False
    for name in JOINTS:
        healthy = _healthy_joint(defaults, name)
        chosen: dict[str, Sourced] = {}
        for layer in layers:
            chosen.update(layer.get(name, {}))
        joints[name] = _joint_setting(name, healthy, chosen)
        reduced |= (joints[name].strength_pos < healthy["strength_pos"].value
                    or joints[name].strength_neg < healthy["strength_neg"].value)
    return Settings(joints=joints, hand_posture=posture, strength_reduced=reduced,
                    condition_names=tuple(c.name for c in conditions))


def _joint_setting(name: str, healthy: Mapping[str, Sourced], chosen: Mapping[str, Sourced]) -> JointSetting:
    lo = chosen.get("range_min", healthy["range_min"])
    hi = chosen.get("range_max", healthy["range_max"])
    if lo.value > hi.value:
        raise ConfigError(f"joint.{name}: range_min ({lo.value:g}°) is above range_max ({hi.value:g}°)")
    lock = chosen.get("locked_at")
    for field, entry in (("range_min", lo), ("range_max", hi), ("locked_at", lock)):
        if entry is not None:
            _check_angle(name, field, entry.value, healthy)
    if lock is None and lo.value == hi.value:
        raise ConfigError(f"joint.{name}: range_min equals range_max ({lo.value:g}°); "
                          f"to fix the joint at one angle, set joint.{name}.locked_at instead")
    weight = chosen.get("weight", healthy["weight"])
    if weight.value < 0:
        raise ConfigError(f"joint.{name}.weight must not be negative, got {weight.value:g}")
    strength_pos, strength_neg = healthy["strength_pos"], healthy["strength_neg"]
    scale = chosen.get("strength_scale")
    if scale is not None:
        if not scale.value > 0:
            raise ConfigError(f"joint.{name}.strength_scale must be greater than 0, got {scale.value:g}")
        strength_pos = Sourced(strength_pos.value * scale.value, scale.source)
        strength_neg = Sourced(strength_neg.value * scale.value, scale.source)
    neutral = healthy["neutral"]
    if lock is not None:
        # A locked joint sits at its lock, so its neutral posture is the lock too.
        lo = hi = neutral = lock
    elif neutral.value < lo.value:
        # A narrowed range that leaves neutral outside moves it to the nearest limit.
        neutral = lo
    elif neutral.value > hi.value:
        neutral = hi
    return JointSetting(
        lo=deg2rad(lo.value), hi=deg2rad(hi.value), neutral=deg2rad(neutral.value),
        strength_pos=strength_pos.value, strength_neg=strength_neg.value, weight=weight.value,
        locked_at=None if lock is None else deg2rad(lock.value),
        sources={
            "range_min": lo.source, "range_max": hi.source, "neutral": neutral.source,
            "strength_pos": strength_pos.source, "strength_neg": strength_neg.source,
            "weight": weight.source,
            # A joint with no lock is free by definition.
            "locked_at": "definition" if lock is None else lock.source,
        },
    )


def _check_angle(name: str, field: str, value: float, healthy: Mapping[str, Sourced]) -> None:
    """A range limit or lock outside the healthy range widened by ``RANGE_ALLOWANCE_DEG`` (within ±180°) is refused."""
    h_lo, h_hi = healthy["range_min"].value, healthy["range_max"].value
    lo = max(h_lo - RANGE_ALLOWANCE_DEG, -ANGLE_LIMIT_DEG)
    hi = min(h_hi + RANGE_ALLOWANCE_DEG, ANGLE_LIMIT_DEG)
    if not lo <= value <= hi:
        widened = (h_lo - RANGE_ALLOWANCE_DEG, h_hi + RANGE_ALLOWANCE_DEG)
        clipped = " and kept within ±180°" if (lo, hi) != widened else ""
        raise ConfigError(f"joint.{name}.{field} must be between {lo:g}° and {hi:g}° (the healthy range "
                          f"{h_lo:g}° to {h_hi:g}°, widened by {RANGE_ALLOWANCE_DEG:g}° on each side{clipped}), "
                          f"got {value:g}°; angles are in degrees")


def _healthy_joint(defaults: Mapping, name: str) -> dict[str, Sourced]:
    try:
        table = defaults["joints"][name]
        out = {field: table[field] for field in _DEFAULT_FIELDS}
    except (KeyError, TypeError):
        raise ConfigError(f"defaults: joints.{name} must have {', '.join(_DEFAULT_FIELDS)}") from None
    for field, entry in out.items():
        if not isinstance(entry, Sourced) or isinstance(entry.value, tuple):
            raise ConfigError(f"defaults: joints.{name}.{field} must be a single sourced number")
    return out


def _check_joint_field(joint: str, field: str, where: str) -> None:
    if joint not in JOINTS:
        raise ConfigError(f"{where}: unknown joint {joint!r}; joints are {', '.join(JOINTS)}")
    if field not in CONDITION_FIELDS:
        raise ConfigError(f"{where}: unknown field {field!r} for joint {joint}; "
                          f"fields are {', '.join(CONDITION_FIELDS)}")


def _parse_overrides(overrides: Mapping) -> tuple[dict[str, dict[str, Sourced]], str | dict | None]:
    joint: dict[str, dict[str, Sourced]] = {}
    posture = None
    for key, new in overrides.items():
        if key == "hand_posture":
            if not isinstance(new, (str, Mapping)):
                raise ConfigError(f"hand_posture: must be a posture name or a table, got {new!r}")
            posture = new if isinstance(new, str) else \
                {k: _user_value(v, f"hand_posture.{k}") for k, v in new.items()}
            continue
        if key.startswith("hand_posture"):
            raise ConfigError(f"unknown setting {key}")
        if not key.startswith("joint."):
            continue
        parts = key.split(".")
        if len(parts) != 3:
            raise ConfigError(f"{key}: write joint.<name>.<field>")
        _, name, field = parts
        _check_joint_field(name, field, key)
        if isinstance(new, (list, tuple)):
            raise ConfigError(f"{key}: value must be a single number, got {new!r}")
        joint.setdefault(name, {})[field] = _user_value(new, key)
    return joint, posture


def _user_value(new: object, where: str) -> Sourced:
    """An override value, a finite number or list of finite numbers, with source ``"user"``."""
    items = new if isinstance(new, (list, tuple)) else (new,)
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in items):
        raise ConfigError(f"{where}: value must be a number or a list of numbers, got {new!r}")
    value = tuple(float(x) for x in items) if isinstance(new, (list, tuple)) else float(new)
    return _finite(Sourced(value, "user"), where)


def _finite(entry: Sourced, where: str) -> Sourced:
    values = entry.value if isinstance(entry.value, tuple) else (entry.value,)
    if not all(math.isfinite(v) for v in values):
        raise ConfigError(f"{where}: value must be finite, got {entry.value!r}")
    return entry


def _parse_condition(raw: Mapping, origin: str) -> Condition:
    extra = [k for k in raw if k not in _TOP_LEVEL]
    if extra:
        raise ConfigError(f"{origin}: unexpected entries {extra}; a condition has {', '.join(_TOP_LEVEL)}")
    for key in ("name", "description"):
        if not isinstance(raw.get(key), str):
            raise ConfigError(f"{origin}: {key} must be text")

    posture = raw.get("hand_posture")
    if isinstance(posture, Mapping):
        posture = {key: _read(posture, key, f"{origin}: hand_posture") for key in posture}
    elif posture is not None and not isinstance(posture, str):
        raise ConfigError(f"{origin}: hand_posture must be a posture name or a table, got {posture!r}")

    joints = raw.get("joint", {})
    if not isinstance(joints, Mapping):
        raise ConfigError(f"{origin}: joint must be tables [joint.<name>]")
    parsed: dict[str, dict[str, Sourced]] = {}
    for name, table in joints.items():
        where = f"{origin}: joint.{name}"
        if not isinstance(table, Mapping):
            raise ConfigError(f"{where}: must be a table [joint.{name}]")
        parsed[name] = {}
        for field in table:
            _check_joint_field(name, field, f"{where}.{field}")
            entry = _read(table, field, where)
            if isinstance(entry.value, tuple):
                raise ConfigError(f"{where}.{field}: must be a single number")
            parsed[name][field] = entry
    return Condition(name=raw["name"], description=raw["description"], joint=parsed, hand_posture=posture)


def _read(table: Mapping, key: str, where: str) -> Sourced:
    """``read_sourced`` with ``where`` in front of its message; the value must be finite."""
    try:
        entry = read_sourced(table, key)
    except ConfigError as e:
        raise ConfigError(f"{where}.{e}") from None
    return _finite(entry, f"{where}.{key}")


def _toml_key(key: str) -> str:
    return key if _BARE_KEY.fullmatch(key) else _toml_string(key)


def _toml_string(text: str) -> str:
    escapes = {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\t": "\\t", "\r": "\\r"}
    out = []
    for ch in text:
        if ch in escapes:
            out.append(escapes[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _toml_value(value: float | tuple[float, ...]) -> str:
    if isinstance(value, tuple):
        return "[" + ", ".join(_toml_number(x) for x in value) + "]"
    return _toml_number(value)


def _toml_number(x: float) -> str:
    if math.isfinite(x) and x.is_integer() and abs(x) < 2**53:
        return str(int(x))
    return repr(float(x))
