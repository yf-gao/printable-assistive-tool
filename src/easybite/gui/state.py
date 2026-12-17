"""What the setup panel holds, and the plain functions the page is built on. No NiceGUI here.

``GuiState`` is everything typed or ticked in the setup column.
``to_config`` turns it into the ``RunConfig`` the command line would build
for the same choices, and checks it the way the command line does, so a
mistake gives the same message on the screen as on the command line; the
error also names the part of the setup that caused it
(``FieldError.field``). ``editable_values`` lists the numbers shown under
"edit values", each with its source. ``clamp_dish`` keeps a dragged dish on
the table, ``view_transform`` mirrors the drawing for a left arm (the model
is always of a right arm), ``condition_to_save`` and
``save_uploaded_utensil`` prepare what the user keeps in their own folder.

Lengths are in centimetres and millimetres, angles in degrees, as the field
names say; drawing positions are in metres.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from easybite.condition import CONDITION_FIELDS, JOINTS, Condition, load_condition
from easybite.evaluate import RunConfig, run_defaults, run_settings
from easybite.person import Person, body_dims
from easybite.pose import Pose
from easybite.scene import SceneSetup, dish, validate_scene
from easybite.utensil import KINDS, load_utensil
from easybite.values import ConfigError, Sourced, config_folder, load_defaults, number

SCOOP_STYLES = ("pitch", "roll")
MAX_UPLOAD_BYTES = 20_000_000           # per uploaded file
# The bite values listed under "edit values" besides its tolerances.
_BITE_KEYS = ("fork_press_force_n", "food_mass_g")
_COST_KEYS = ("balance_posture", "balance_effort", "balance_smoothness")
_SCENE_FIELDS = ("from_edge_cm", "sideways_cm", "radius_cm", "seat_height_cm", "table_height_cm", "edge_distance_cm")
_UNITS = {"mm": "mm", "cm": "cm", "deg": "°", "n": "N", "g": "g", "s": "s"}
_JOINT_UNITS = {"range_min": "°", "range_max": "°", "locked_at": "°", "strength_scale": "× healthy", "weight": ""}
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")
_MIRROR_Y = np.diag([1.0, -1.0, 1.0])


class FieldError(ConfigError):
    """A ``ConfigError`` whose message is unchanged, with ``field``: the part of the setup that caused it.

    ``field`` is a ``GuiState`` field name (``"height_cm"``, ``"radius_cm"``,
    …), an "edit values" key (``"joint.elbow_bend.weight"``), or one of
    ``"dishes"``, ``"dish_position"``, ``"scoop"``, ``"utensil"``,
    ``"conditions"``.
    """

    def __init__(self, message: str, field: str) -> None:
        super().__init__(message)
        self.field = field


@dataclass
class GuiState:
    height_cm: float = 170.0; weight_kg: float = 65.0; arm: str = "right"
    ticked_conditions: list[str] = field(default_factory=list)
    edits: dict[str, float] = field(default_factory=dict)      # override key -> value
    utensil: str = "spoon"; dishes: list[str] = field(default_factory=lambda: ["plate"])
    from_edge_cm: float = 20.0; sideways_cm: float = 5.0; radius_cm: float = 5.0
    seat_height_cm: float = 45.0; table_height_cm: float = 74.0; edge_distance_cm: float = 10.0
    scoop_pitch: bool = True; scoop_roll: bool = True
    pose: Pose = Pose(0, 15, 20, 20, 0, 0)


@dataclass(frozen=True)
class EditRow:
    """One number under "edit values"."""

    key: str                    # the override key, as --set takes it
    label: str
    value: float | None
    unit: str
    source: str                 # a citation, "estimate", "definition" or "user"
    group: str                  # "condition", "movement" (joint weights), "bite" or "cost"


# --- the run --------------------------------------------------------------------------------------------

def utensil_kind(utensil: str) -> str | None:
    """``"spoon"`` or ``"fork"`` for an example utensil or an STL whose description says so; otherwise ``None``."""
    if utensil in KINDS:
        return utensil
    try:
        kind = tomllib.loads(Path(utensil).with_suffix(".toml").read_text(encoding="utf-8")).get("kind")
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    return kind if kind in KINDS else None


def _scoop_styles(state: GuiState) -> tuple[str, ...]:
    # A fork does not scoop: its run takes the command line's default, whatever the hidden tick boxes say.
    if utensil_kind(state.utensil) == "fork":
        return SCOOP_STYLES
    return tuple(style for style, ticked in zip(SCOOP_STYLES, (state.scoop_pitch, state.scoop_roll)) if ticked)


def _edit_key(message: str, state: GuiState) -> str | None:
    """The "edit values" key a message is about, if it starts with one the user typed."""
    for key in state.edits:
        if re.match(re.escape(key) + r"(?![\w.])", message) or message == f"unknown setting {key}":
            return key
    return None


def _scene_field(message: str, state: GuiState) -> str:
    for name in _SCENE_FIELDS:
        if message.startswith(name):
            return name
    if message.startswith(("tick at least one dish", "dishes", "unknown dish")):
        return "dishes"
    return "dish_position"


def _person_field(message: str, state: GuiState) -> str:
    return next((name for name in ("weight_kg", "arm") if message.startswith(name)), "height_cm")


def _defaults_field(message: str, state: GuiState) -> str:
    if "scoop style" in message:
        return "scoop"
    return _edit_key(message, state) or "conditions"


def _conditions_field(message: str, state: GuiState) -> str:
    return _edit_key(message, state) or "conditions"


def _checked(step, where, state: GuiState):
    try:
        return step()
    except FieldError:
        raise
    except ConfigError as e:
        raise FieldError(str(e), where(str(e), state)) from None


def _check_utensil(utensil: str) -> None:
    if utensil not in KINDS and not Path(utensil).is_file():
        raise FieldError(f"utensil file {utensil} not found; give spoon, fork or the path of an STL file", "utensil")


def to_config(state: GuiState) -> RunConfig:
    """The run the setup describes, checked as the command line checks it.

    Nothing ticked means ``("healthy",)``; the edits become the overrides, in
    the order typed. The scoop tick boxes apply to a spoon only. Raises
    ``FieldError`` (a ``ConfigError``) with the command line's message, in
    the command line's order of checks: the utensil, the overrides and scoop
    styles, the scene, the conditions, the person.
    """
    _check_utensil(state.utensil)
    cfg = RunConfig(
        person=Person(height_cm=state.height_cm, weight_kg=state.weight_kg, arm=state.arm),
        conditions=tuple(state.ticked_conditions) or ("healthy",),
        overrides=tuple(state.edits.items()),
        utensil=state.utensil,
        scene=SceneSetup(dishes=tuple(state.dishes), **{name: getattr(state, name) for name in _SCENE_FIELDS}),
        scoop_styles=_scoop_styles(state),
    )
    defaults = _checked(lambda: run_defaults(cfg), _defaults_field, state)
    _checked(lambda: validate_scene(cfg.scene, defaults), _scene_field, state)
    _checked(lambda: run_settings(cfg, defaults), _conditions_field, state)
    _checked(lambda: body_dims(cfg.person, defaults), _person_field, state)
    return cfg


# --- "edit values" --------------------------------------------------------------------------------------

def _words(name: str) -> str:
    return name.replace("_", " ")


def _row(key: str, label: str, entry: Sourced, unit: str, group: str, edits: dict) -> EditRow:
    if key in edits:
        return EditRow(key, label, edits[key], unit, "user", group)
    return EditRow(key, label, float(entry.value), unit, entry.source, group)


def _value_row(table: str, name: str, entry: Sourced, group: str, edits: dict) -> EditRow:
    stem, _, suffix = name.rpartition("_")
    unit = _UNITS.get(suffix, "")
    label = _words(stem if unit else name).removeprefix("balance ")
    return _row(f"{table}.{name}", label, entry, unit, group, edits)


def editable_values(state: GuiState) -> list[EditRow]:
    """The numbers listed under "edit values", each with its source, the user's own marked ``"user"``.

    First every joint field the ticked conditions set, as they combine (a
    later condition replaces an earlier one), in joint order (group
    ``"condition"``); then every joint's weight (``"movement"``); then the
    bite's tolerances, fork press force and food mass (``"bite"``) and the
    three cost balances (``"cost"``), from the packaged defaults. Raises
    ``ConfigError`` for a condition that cannot be read.
    """
    defaults = load_defaults()
    chosen: dict[tuple[str, str], Sourced] = {}
    for condition in (load_condition(name) for name in state.ticked_conditions):
        for joint, fields in condition.joint.items():
            chosen.update({(joint, name): entry for name, entry in fields.items()})
    rows = [_row(f"joint.{joint}.{name}", f"{_words(joint)}: {_words(name)}", chosen[(joint, name)],
                 _JOINT_UNITS[name], "condition", state.edits)
            for joint in JOINTS for name in CONDITION_FIELDS if name != "weight" and (joint, name) in chosen]
    rows += [_row(f"joint.{joint}.weight", _words(joint),
                  chosen.get((joint, "weight"), defaults["joints"][joint]["weight"]), "", "movement", state.edits)
             for joint in JOINTS]
    rows += [_value_row("bite", name, entry, "bite", state.edits) for name, entry in defaults["bite"].items()
             if "tolerance" in name or name in _BITE_KEYS]
    rows += [_value_row("cost", name, defaults["cost"][name], "cost", state.edits) for name in _COST_KEYS]
    return rows


def edits_still_listed(state: GuiState) -> dict[str, float]:
    """The edits whose numbers ``editable_values`` still lists, as after a condition is unticked."""
    listed = {row.key for row in editable_values(state)}
    return {key: value for key, value in state.edits.items() if key in listed}


def condition_to_save(state: GuiState, name: str) -> Condition:
    """The ticked conditions combined, with the edited joint values, as one condition called ``name``.

    The edited joint values carry source ``"user"``; the bite and cost values
    are not part of a condition and are left out. Raises ``ConfigError`` if
    the setup has a mistake, so that nothing broken is saved.
    """
    to_config(state)
    conditions = [load_condition(c) for c in state.ticked_conditions]
    joint: dict[str, dict[str, Sourced]] = {}
    posture = None
    for condition in conditions:
        for joint_name, fields in condition.joint.items():
            joint.setdefault(joint_name, {}).update(fields)
        if condition.hand_posture is not None:
            posture = condition.hand_posture
    for key, value in state.edits.items():
        if key.startswith("joint."):
            _, joint_name, field_name = key.split(".")
            joint.setdefault(joint_name, {})[field_name] = Sourced(float(value), "user")
    based_on = ", ".join(c.name for c in conditions) or "Healthy"
    return Condition(name=name.strip(), description=f"Saved from the interface; based on {based_on}.",
                     joint=joint, hand_posture=posture)


# --- the dish and the drawing ---------------------------------------------------------------------------

def clamp_dish(state: GuiState, from_edge_cm: float, sideways_cm: float, defaults: dict) -> tuple[float, float]:
    """The dish position nearest ``(from_edge_cm, sideways_cm)`` at which every ticked dish and its ring fit the table.

    A position that already fits is returned unchanged. The ring's reach is
    taken as the variation radius in every direction.
    """
    depth = number(defaults, "scene", "table_depth_cm")
    half_width = number(defaults, "scene", "table_width_cm") / 2.0
    rim = max((dish(kind, defaults).radius_m * 100.0 for kind in state.dishes), default=0.0)
    reach = rim + max(state.radius_cm, 0.0)
    if reach * 2.0 > depth:
        from_edge_cm = depth / 2.0
    else:
        from_edge_cm = min(max(from_edge_cm, reach), depth - reach)
    if reach > half_width:
        sideways_cm = 0.0
    else:
        sideways_cm = min(max(sideways_cm, -(half_width - reach)), half_width - reach)
    return from_edge_cm, sideways_cm


def view_transform(arm: str, pos: np.ndarray, R: np.ndarray) -> tuple[list, list]:
    """A world position and rotation as drawn: unchanged for the right arm, mirrored in y for the left.

    The model is always of a right arm. Mirroring the position and turning
    ``R`` into ``M·R·M`` (M flips y) draws a left-armed person exactly when
    each mesh is mirrored in y too.
    """
    p, R = np.asarray(pos, dtype=float), np.asarray(R, dtype=float)
    if arm == "left":
        p, R = p * np.array([1.0, -1.0, 1.0]), _MIRROR_Y @ R @ _MIRROR_Y
    return [float(x) for x in p], R.tolist()


# --- the user's utensils --------------------------------------------------------------------------------

def utensils_folder() -> Path:
    """Where uploaded utensils are kept: ``utensils`` in ``values.config_folder()``."""
    return config_folder() / "utensils"


def uploaded_utensils() -> list[Path]:
    """The STL files in ``utensils_folder()`` that have a description beside them, by name."""
    folder = utensils_folder()
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.glob("*.stl") if p.with_suffix(".toml").is_file())


def save_uploaded_utensil(filename: str, stl: bytes, description: bytes, folder: Path) -> Path:
    """Keep an uploaded STL and its description in ``folder``, if ``load_utensil`` accepts them; return the STL's path.

    The name is the uploaded file's name without ``.stl``, each character
    other than a letter, digit, ``-`` or ``_`` made ``_`` (no part of a path
    is taken from it). A file over ``MAX_UPLOAD_BYTES`` is refused. The
    files are checked by ``load_utensil`` in a temporary folder; one it
    refuses raises its ``ConfigError`` and nothing is kept.
    """
    for what, data in (("STL", stl), ("description", description)):
        if len(data) > MAX_UPLOAD_BYTES:
            raise ConfigError(f"the {what} file is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB")
    stem = filename[:-4] if filename.lower().endswith(".stl") else filename
    name = _UNSAFE.sub("_", stem) or "utensil"
    with tempfile.TemporaryDirectory() as tmp:
        checked = Path(tmp) / f"{name}.stl"
        checked.write_bytes(stl)
        checked.with_suffix(".toml").write_bytes(description)
        load_utensil(checked)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            kept = folder / checked.name
            shutil.copyfile(checked, kept)
            shutil.copyfile(checked.with_suffix(".toml"), kept.with_suffix(".toml"))
        except OSError as e:
            raise ConfigError(f"{folder}: cannot keep the utensil: {e.strerror or e}") from None
    return kept


# --- labels ---------------------------------------------------------------------------------------------

def pose_label(field_name: str) -> tuple[str, str]:
    """A pose field's name in words and its unit: ``"tilt_up_deg"`` gives ``("tilt up", "°")``."""
    name, unit = field_name.rsplit("_", 1)
    return _words(name), _UNITS.get(unit, unit)
