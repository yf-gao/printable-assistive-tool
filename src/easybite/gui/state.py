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

The "Holder" group of the setup is the ``holder_*`` fields of ``GuiState``:
``to_holder_request`` turns them into the library's ``HolderRequest``
(checked as the command line checks it, errors naming the field),
``holder_values`` lists the ``[holder]`` numbers for "edit holder settings",
``save_uploaded_clip`` keeps an uploaded band and ``save_uploaded_hand`` an
aligned hand, and ``band_preview`` / ``band_view`` place the band on the
model hand, or on the uploaded hand chosen, for the 3D view, in the palm
frame in metres, with ``fit_words`` for the fit line. ``HolderState`` is
what a page keeps of the holder it generated (``can_generate`` says when the
button is offered, ``holder_words`` / ``holder_lines`` what is said, and
``holder_shape`` the mesh drawn on the hand in place of the band).

``RunState`` is the run in progress or last finished, kept by the server
(not by a page), so a page opened during a run shows it. ``table_rows``
turns results into the rows of the results table, every number through
``report.result_cells``, each with its tested points (``report.point_rows``,
which the HTML report shows too); ``first_to_watch`` picks the row
that plays first; ``frames_for`` samples a solved bite for playback;
``idle_posture`` (from ``solver``, shared with ``easybite view``) is the
posture drawn before anything has run.

Lengths are in centimetres and millimetres, angles in degrees, as the field
names say; drawing positions are in metres.
"""

from __future__ import annotations

import functools
import io
import math
import os
import re
import tempfile
import uuid
import tomllib
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import trimesh

from easybite.condition import CONDITION_FIELDS, JOINTS, Condition, load_condition
from easybite.evaluate import PointResult, PoseResult, RunConfig, run_defaults, run_settings
from easybite.holder.assemble import (CONTOURED_CLIP, Holder, HolderRequest, band_place, check_contoured, check_side,
                                      load_request_clip)
from easybite.holder.band import (NO_PALM_AT_POSITION, BandFit, BandPlacement, PlacedBand, check_scale, place_band,
                                  prefill_scale)
from easybite.holder.checks import warnings as band_warnings
from easybite.holder.clip import Clip, load_clip
from easybite.holder.contoured import build_contoured_band
from easybite.holder.hand_mesh import CustomHand, load_hand
from easybite.holder.replay import Replay
from easybite.holder.settings import HolderSettings, holder_settings
from easybite.holder.solid import canonical, to_trimesh
from easybite.model import SimModel
from easybite.person import Person, body_dims
from easybite.pose import POSE_FIELDS, Pose
from easybite.reference import export_reference
from easybite.report import (COLUMNS, point_label, point_rows, pose_words, result_cells, write_report_html,
                             write_result_json)
from easybite.scene import SceneSetup, dish, validate_scene
from easybite.search import search_settings
from easybite.solver import idle_posture
from easybite.utensil import KINDS, load_utensil
from easybite.values import (ConfigError, Sourced, config_folder, hands_folder, load_defaults, number,
                             utensils_folder)

SCOOP_STYLES = ("pitch", "roll")
MAX_UPLOAD_BYTES = 20_000_000           # per uploaded file
MAX_NAME_CHARS = 100                    # an uploaded utensil's name is cut to this many characters
# The bite values listed under "edit values" besides its tolerances, and its phase durations.
_BITE_KEYS = ("scoop_entry_tilt_deg", "scoop_stroke_cm", "scoop_depth_cm", "fork_press_force_n", "food_mass_g")
_PHASE_KEYS = ("reach_in_s", "stroke_s", "press_s", "lift_s", "carry_s", "mouth_s", "return_s")
_COST_KEYS = ("balance_posture", "balance_effort", "balance_smoothness")
# Labels that say more than the key's words.
_LABELS = {"scoop_stroke_cm": "scoop stroke length", "stroke_s": "stroke (spoon)", "press_s": "press (fork)"}
# The search's sizes listed under "edit values", with their labels.
_SEARCH_KEYS = {"n_round1": "poses in round 1", "n_round2": "poses in round 2", "shortlist": "short list size"}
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


def _band_position_default() -> float:
    """The band's default position toward the fingers (mm): the ``[holder] band_toward_fingers_mm`` setting."""
    return float(load_defaults()["holder"]["band_toward_fingers_mm"].value)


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
    # The holder group: the hand (None: the model hand, or the path of an uploaded hand's STL), the clip ("example",
    # "contoured": shaped to the uploaded hand, or the path of an uploaded clip's STL), the scale factor (None: the
    # prefilled one), the closed end's side, how far toward the fingers the band sits (mm; by default the
    # [holder] band_toward_fingers_mm setting), and the typed [holder] numbers (override key -> value). They are
    # never part of the run.
    holder_clip: str = "example"; holder_scale: float | None = None; holder_closed_end: str = "thumb"
    holder_toward_fingers_mm: float = field(default_factory=_band_position_default)
    holder_edits: dict[str, float] = field(default_factory=dict)
    holder_strap_openings: bool = True          # cut the hook-and-loop strap openings (a clip's own are kept)
    holder_hand: str | None = None


@dataclass(frozen=True)
class EditRow:
    """One number under "edit values"."""

    key: str                    # the override key, as --set takes it
    label: str
    value: float | None
    unit: str
    source: str                 # a citation, "estimate", "definition" or "user"
    group: str                  # "condition", "movement" (joint weights), "bite", "phases", "cost" or "search"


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


def to_config(state: GuiState, *, search: bool = False) -> RunConfig:
    """The run the setup describes, checked as the command line checks it.

    Nothing ticked means ``("healthy",)``; the edits become the overrides, in
    the order typed. The scoop tick boxes apply to a spoon only. Raises
    ``FieldError`` (a ``ConfigError``) with the command line's message, in
    the command line's order of checks: the utensil, the overrides and scoop
    styles, the scene, the conditions, the person, and with ``search`` the
    search's own numbers (as ``easybite search`` reads them).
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
    if search:
        _checked(lambda: search_settings(defaults), _defaults_field, state)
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
    label = _LABELS.get(name, _words(stem if unit else name).removeprefix("balance "))
    return _row(f"{table}.{name}", label, entry, unit, group, edits)


def editable_values(state: GuiState) -> list[EditRow]:
    """The numbers listed under "edit values", each with its source, the user's own marked ``"user"``.

    First every joint field the ticked conditions set, as they combine (a
    later condition replaces an earlier one), in joint order (group
    ``"condition"``); then every joint's weight (``"movement"``); then the
    bite's tolerances, the scoop's entry tilt, stroke and depth, the fork
    press force and the food mass (``"bite"``), the bite's phase durations
    (``"phases"``), the three cost balances (``"cost"``) and the search's
    two round sizes and short-list size (``"search"``), from the packaged
    defaults. Each is overridden as ``--set`` overrides it. Raises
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
    rows += [_value_row("bite", name, defaults["bite"][name], "phases", state.edits) for name in _PHASE_KEYS]
    rows += [_value_row("cost", name, defaults["cost"][name], "cost", state.edits) for name in _COST_KEYS]
    rows += [_row(f"search.{name}", label, defaults["search"][name], "", "search", state.edits)
             for name, label in _SEARCH_KEYS.items()]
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

def _described(folder: Path) -> list[Path]:
    """The STL files in ``folder`` that have a description beside them, by name."""
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.glob("*.stl") if p.with_suffix(".toml").is_file())


def uploaded_utensils() -> list[Path]:
    """The STL files in ``utensils_folder()`` that have a description beside them, by name."""
    return _described(utensils_folder())


def _write_atomic(dest: Path, data: bytes) -> None:
    """Write ``data`` to a sibling temp file and atomically replace ``dest``."""
    part = dest.with_name(f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        part.write_bytes(data)
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _kept_name(filename: str, default_name: str) -> str:
    stem = filename[:-4] if filename.lower().endswith(".stl") else filename
    return _UNSAFE.sub("_", stem)[:MAX_NAME_CHARS] or default_name


def _save_upload(filename: str, stl: bytes, description: bytes, folder: Path, check, default_name: str,
                 what: str) -> Path:
    for part, data in (("STL", stl), ("description", description)):
        if len(data) > MAX_UPLOAD_BYTES:
            raise ConfigError(f"the {part} file is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB")
    name = _kept_name(filename, default_name)
    with tempfile.TemporaryDirectory() as tmp:
        checked = Path(tmp) / f"{name}.stl"
        try:
            checked.write_bytes(stl)
            checked.with_suffix(".toml").write_bytes(description)
        except OSError as e:
            raise ConfigError(f"cannot check the uploaded {what}: {e.strerror or e}") from None
        check(checked)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            kept = folder / checked.name
            _write_atomic(kept.with_suffix(".toml"), description)
            _write_atomic(kept, stl)
        except OSError as e:
            raise ConfigError(f"{folder}: cannot keep the {what}: {e.strerror or e}") from None
    return kept


def save_uploaded_utensil(filename: str, stl: bytes, description: bytes, folder: Path) -> Path:
    """Keep an uploaded STL and its description in ``folder``, if ``load_utensil`` accepts them; return the STL's path.

    The name is the uploaded file's name without ``.stl``, each character
    other than a letter, digit, ``-`` or ``_`` made ``_`` (no part of a path
    is taken from it), cut to ``MAX_NAME_CHARS``. A file over ``MAX_UPLOAD_BYTES`` is refused. The
    files are checked by ``load_utensil`` in a temporary folder; one it
    refuses raises its ``ConfigError`` and nothing is kept.
    """
    return _save_upload(filename, stl, description, folder, load_utensil, "utensil", "utensil")


# --- the holder group -----------------------------------------------------------------------------------

_HOLDER_UNITS = {"mm": "mm", "mm2": "mm²"}
# Not under "edit holder settings": the band position has its own field; the scale limits are definitions of the
# method (still settable with --set).
_HOLDER_OWN_FIELD = ("band_toward_fingers_mm", "scale_min", "scale_max")
_CLOSED_ENDS = ("thumb", "little_finger")


def clips_folder() -> Path:
    """Where uploaded clips are kept: ``clips`` in ``config_folder()``."""
    return config_folder() / "clips"


def uploaded_clips() -> list[Path]:
    """The STL files in ``clips_folder()`` that have a description beside them, by name."""
    return _described(clips_folder())


def save_uploaded_clip(filename: str, stl: bytes, description: bytes, folder: Path) -> Path:
    """Keep an uploaded clip STL and its description in ``folder``, if ``load_clip`` accepts them; return the STL's path.

    Named, size-limited and checked as ``save_uploaded_utensil`` does, with
    ``load_clip``'s ``ConfigError`` for one it refuses; nothing is kept then.
    """
    return _save_upload(filename, stl, description, folder, load_clip, "clip", "clip")


def uploaded_hands() -> list[Path]:
    """The STL files in ``hands_folder()`` that have a description beside them, by name."""
    return _described(hands_folder())


def kept_hand(name: str) -> Path | None:
    """The hand already kept under ``name``, which ``save_uploaded_hand`` would replace, or ``None``."""
    path = hands_folder() / f"{_kept_name(name, 'hand')}.stl"
    return path if path.is_file() or path.with_suffix(".toml").is_file() else None


def check_hand_size(mesh: trimesh.Trimesh) -> None:
    """``ConfigError`` for a hand mesh whose STL would be over ``MAX_UPLOAD_BYTES`` (84 bytes, and 50 a triangle)."""
    most = (MAX_UPLOAD_BYTES - 84) // 50
    if len(mesh.faces) > most:
        raise ConfigError(f"the hand mesh has {len(mesh.faces):,} triangles and at most {most:,} can be kept; "
                          f"make it simpler first (decimate it)")


def save_uploaded_hand(name: str, mesh: trimesh.Trimesh, toml_text: str, folder: Path) -> Path:
    """Keep a hand mesh, in its file's own coordinates and unit, and the description that aligns it; return the STL's
    path.

    Named as ``save_uploaded_utensil`` names a file and written as a canonical STL, whatever format it was uploaded
    in. The two are checked by ``load_hand`` in a temporary folder; its ``ConfigError`` is raised and nothing is kept.
    """
    check_hand_size(mesh)
    stl = trimesh.exchange.stl.export_stl(canonical(mesh))
    return _save_upload(name, stl, toml_text.encode("utf-8"), folder, load_hand, "hand", "hand")


def _holder_field(message: str, state: GuiState) -> str:
    """The field a holder setting's message is about: the typed key it starts with, else the list as a whole."""
    for key in state.holder_edits:
        if re.match(re.escape(key) + r"(?![\w.])", message) or message == f"unknown setting {key}":
            return key
    return "holder_edits"


def to_holder_request(state: GuiState) -> HolderRequest:
    """The holder the setup describes, checked as the library checks it before building anything.

    Raises ``FieldError`` (a ``ConfigError``) with the library's message,
    ``field`` being ``"holder_scale"``, ``"holder_toward_fingers_mm"``,
    ``"holder_closed_end"``, ``"holder_clip"``, ``"holder_hand"``, or the key
    of the typed holder number that is wrong. A band shaped to the uploaded
    hand takes no scale factor: what the hidden box holds is left out. Its
    position is left to the library while the box holds the default, so that it
    follows a small palm.
    """
    overrides = tuple(state.holder_edits.items())
    try:
        settings = holder_settings(load_defaults(), dict(overrides))
    except ConfigError as e:
        raise FieldError(str(e), _holder_field(str(e), state)) from None
    if state.holder_hand is not None and not Path(state.holder_hand).is_file():
        raise FieldError(f"hand file {state.holder_hand} not found; choose the model hand or an uploaded hand",
                         "holder_hand")
    contoured = state.holder_clip == CONTOURED_CLIP
    if state.holder_clip != "example" and not contoured and not Path(state.holder_clip).is_file():
        raise FieldError(f"clip file {state.holder_clip} not found; choose the example band or an uploaded clip",
                         "holder_clip")
    scale = None if contoured else state.holder_scale
    if scale is not None:
        _holder_checked(lambda: check_scale(state.holder_scale, settings), "holder_scale")
    if state.holder_closed_end not in _CLOSED_ENDS:
        raise FieldError(f"closed end: must be 'thumb' or 'little_finger', got {state.holder_closed_end!r}",
                         "holder_closed_end")
    toward = state.holder_toward_fingers_mm
    if isinstance(toward, bool) or not isinstance(toward, (int, float)) or not math.isfinite(toward):
        raise FieldError(f"band position toward the fingers: must be a finite number of millimetres, got {toward!r}",
                         "holder_toward_fingers_mm")
    toward = None if contoured and toward == _band_position_default() else float(toward)
    request = HolderRequest(clip=state.holder_clip, scale=scale, closed_end=state.holder_closed_end,
                            toward_fingers_mm=toward, overrides=overrides,
                            strap_openings=bool(state.holder_strap_openings), hand=state.holder_hand)
    _holder_checked(lambda: check_contoured(request), "holder_clip")
    return request


def _holder_checked(step, where: str):
    try:
        return step()
    except FieldError:
        raise
    except ConfigError as e:
        raise FieldError(str(e), where) from None


def holder_values(state: GuiState) -> list[EditRow]:
    """The ``[holder]`` numbers listed under "edit holder settings", each with its source, the user's own marked ``"user"``.

    Every number of the ``[holder]`` table except the band's position, which
    has its own field, and the scale factor's two limits. Keys are ``holder.<name>``, as ``--set`` takes them.
    """
    rows = []
    for name, entry in load_defaults()["holder"].items():
        if name in _HOLDER_OWN_FIELD:
            continue
        stem, _, suffix = name.rpartition("_")
        unit = _HOLDER_UNITS.get(suffix, "")
        label = _words(stem if unit else name)
        if name == "density_g_cm3":
            label, unit = "density", "g/cm³"
        elif name == "warn_thickness_scale":
            unit = "share"                      # how far a hand's thickness may be stretched before a warning
        rows.append(_row(f"holder.{name}", label, entry, unit, "holder", state.holder_edits))
    return rows


@functools.lru_cache(maxsize=4)
def _cached_clip(name: str, stamp: tuple) -> Clip:
    return load_request_clip(HolderRequest(clip=name))


def _stamp(name: str, what: str, where: str) -> tuple:
    """When an uploaded STL and its description were last written; ``FieldError`` when one cannot be read."""
    try:
        path = Path(name)
        return tuple(p.stat().st_mtime_ns for p in (path, path.with_suffix(".toml")))
    except OSError as e:
        raise FieldError(f"{what} file {name}: {e.strerror or e}", where) from None


def _clip(name: str) -> Clip:
    """The clip ``name`` ("example" or an STL's path), loaded once for as long as its files stay as they are."""
    stamp = () if name == "example" else _stamp(name, "clip", "holder_clip")
    return _holder_checked(lambda: _cached_clip(name, stamp), "holder_clip")


# The [holder] numbers a loaded hand depends on: changing any other one does not load it again.
_HAND_SETTINGS = ("skin_clearance_mm", "band_hand_smooth_mm", "warn_thickness_scale")


@functools.lru_cache(maxsize=2)
def _cached_hand(name: str, stamp: tuple, used: tuple) -> tuple[CustomHand, trimesh.Trimesh]:
    hand = load_hand(Path(name), settings=replace(holder_settings(load_defaults()), **dict(zip(_HAND_SETTINGS, used))))
    return hand, _in_metres(hand.mesh_mm)


def _in_metres(mesh_mm: trimesh.Trimesh) -> trimesh.Trimesh:
    return trimesh.Trimesh(np.asarray(mesh_mm.vertices) * 0.001, mesh_mm.faces, process=False)


def _hand(state: GuiState, settings: HolderSettings) -> tuple[CustomHand | None, trimesh.Trimesh | None]:
    """The uploaded hand chosen and its mesh in metres, loaded once for as long as its files stay as they are; nothing
    for the model hand. ``FieldError`` for a hand that cannot be loaded or is not the hand of the arm."""
    if state.holder_hand is None:
        return None, None
    stamp = _stamp(state.holder_hand, "hand", "holder_hand")
    used = tuple(getattr(settings, name) for name in _HAND_SETTINGS)
    hand, mesh = _holder_checked(lambda: _cached_hand(state.holder_hand, stamp, used), "holder_hand")
    _holder_checked(lambda: check_side(hand, state.arm), "holder_hand")
    return hand, mesh


def hand_shape(state: GuiState) -> trimesh.Trimesh | None:
    """The uploaded hand chosen as the view draws it (palm frame, metres), or ``None`` for the model hand."""
    return _hand(state, holder_settings(load_defaults(), dict(state.holder_edits)))[1]


def _prefill(clip: Clip, sim: SimModel, hand: CustomHand | None) -> float:
    if hand is None:
        return prefill_scale(clip, sim.dims.hand_length)
    return prefill_scale(clip, sim.dims.hand_length, hand)


def prefilled_scale(state: GuiState, sim: SimModel) -> float | None:
    """The scale factor an empty box means for this clip and this person or uploaded hand (rounded, not limited to the
    allowed range); ``None`` for a band shaped to the hand, which has none."""
    if state.holder_clip == CONTOURED_CLIP:
        return None
    clip, hand = _clip(state.holder_clip), None
    if state.holder_hand is not None:
        hand, _ = _hand(state, holder_settings(load_defaults(), dict(state.holder_edits)))
    return _prefill(clip, sim, hand)


def _placed(state: GuiState, sim: SimModel, request: HolderRequest, settings: HolderSettings,
            hand: CustomHand | None) -> tuple[PlacedBand, tuple[str, ...]]:
    """The band where the holder would have it, and what to say of its place."""
    contoured = request.clip == CONTOURED_CLIP
    toward, moved = request.toward_fingers_mm, ()
    if toward is None:
        toward, moved = band_place(hand if contoured else None, settings)
    position = NO_PALM_AT_POSITION.format(x=toward)

    def on_hand(place):
        try:
            return place()
        except ConfigError as e:
            raise FieldError(str(e), "holder_toward_fingers_mm" if str(e) == position or contoured
                             else "holder_clip") from None

    if contoured:
        return on_hand(lambda: build_contoured_band(hand, request.closed_end, toward, settings)), moved
    clip = _clip(request.clip)
    scale = request.scale if request.scale is not None else _prefill(clip, sim, hand)
    scale = _holder_checked(lambda: check_scale(scale, settings), "holder_scale")
    placement = BandPlacement(scale, request.closed_end, toward)
    return on_hand(lambda: place_band(clip, placement, sim, settings, hand)), moved


def band_preview(state: GuiState, sim: SimModel) -> tuple[trimesh.Trimesh, BandFit, list[str]]:
    """The band as the holder would place it on ``sim``'s hand, or on the uploaded hand chosen: its mesh, its fit, and
    its own warnings, an uploaded hand's first.

    The mesh is in the palm frame in metres (right arm; the view mirrors it
    for a left arm). The warnings are the holder report's sentences for a band
    moved back on a small palm, a thin band and one overlapping the hand. Raises ``FieldError`` (a
    ``ConfigError``) for a mistake in the holder fields, a scale factor
    outside its limits (typed, or prefilled) included.
    """
    request = to_holder_request(state)
    settings = holder_settings(load_defaults(), dict(request.overrides))
    hand, _ = _hand(state, settings)
    placed, moved = _placed(state, sim, request, settings, hand)
    mesh = to_trimesh(placed.solid)
    mesh.vertices = mesh.vertices * 0.001
    notes = band_warnings(placed.fit, settings.wall_mm, settings.warn_overlap_mm, settings.warn_bridge_mm,
                          None, (), None, uploaded=hand is not None, contoured=request.clip == CONTOURED_CLIP)
    return mesh, placed.fit, [*(() if hand is None else hand.warnings), *moved, *notes]


def fit_words(fit: BandFit) -> str:
    """The fit line: the band's gap and inner length against the palm's thickness and breadth."""
    return (f"gap {fit.gap_mm:.1f} mm for a palm {fit.palm_thickness_mm:.1f} mm thick; "
            f"inner length {fit.inner_length_mm:.0f} mm for a palm {fit.palm_breadth_mm:.0f} mm broad")


@dataclass(frozen=True)
class BandView:
    """What the page shows of the band: the prefilled scale factor, and either the band or why there is none.

    ``hand_mesh`` is the uploaded hand it goes on, in the palm frame in metres, or ``None`` for the model hand.
    """

    prefill: float | None
    mesh: trimesh.Trimesh | None = None
    fit: BandFit | None = None
    warnings: tuple[str, ...] = ()
    error: ConfigError | None = None
    hand_mesh: trimesh.Trimesh | None = None


def band_view(state: GuiState, sim: SimModel) -> BandView:
    """``band_preview`` and ``prefilled_scale`` together, a ``ConfigError`` kept in ``error`` rather than raised.

    It touches nothing but ``state``'s holder fields and arm and ``sim``'s
    hand and dimensions, so it may run in a thread. The uploaded hand is
    shown even when no band can be put on it.
    """
    hand_mesh = None
    try:
        if state.holder_hand is not None:
            to_holder_request(state)
            hand_mesh = hand_shape(state)
        prefill = prefilled_scale(state, sim)
    except ConfigError as e:
        return BandView(None, error=e, hand_mesh=hand_mesh)
    try:
        mesh, fit, notes = band_preview(state, sim)
    except ConfigError as e:
        return BandView(prefill, error=e, hand_mesh=hand_mesh)
    return BandView(prefill, mesh, fit, tuple(notes), hand_mesh=hand_mesh)


# --- runs and results -----------------------------------------------------------------------------------

RUN_IN_PROGRESS = "A run is already in progress. Cancel it or wait."
PLAYBACK_FPS = 20
STOP_WAIT_S = 30.0              # how long the server waits, when it stops, for a cancelled search or tracking to end
# Sorting a column by a feasible pose's number rather than by its text; other columns sort by their text.
_SORT_NUMBERS = {
    "shoulder_lift": lambda r: r.worst.shoulder_lift_deg,
    "trunk_lean": lambda r: r.worst.trunk_lean_deg,
    "neck_bend": lambda r: r.worst.neck_bend_deg,
    "margin": lambda r: r.worst.margin_deg,
    "effort": lambda r: r.worst.effort_share,
    "sort_order": lambda r: r.score,
    "rula": lambda r: r.rula,
}
_TIME_EPS = 1e-9


@dataclass
class RunState:
    """The run in progress, or the last one, for the whole server: at most one runs at a time."""

    running: bool = False; progress: tuple[int, int] = (0, 0)
    rows: list[tuple[str, PoseResult]] = field(default_factory=list)   # label, result
    caveat: str = ""; watching: str | None = None; ghost: str | None = None; point_index: int = 0
    kind: str = ""                          # "score" or "search": what was started last
    cfg: RunConfig | None = None            # the setup the rows were run with (not the setup shown now)
    started_at: float | None = None         # time.monotonic() at the start; only for the elapsed time shown
    extra: dict | None = None               # what the report keeps besides the rows, as the command line writes it
    message: str = ""                       # why the last run gave no results (a mistake in the setup, a failure)
    # A video run's VideoRun (gui/video.py, typed loosely so that this module does not import it); None for a run
    # of the setup. What its progress says in words.
    video: object | None = None
    progress_words: str = ""


@dataclass
class HolderState:
    """What one page keeps of the holder it generated for the pose being watched.

    ``label`` and ``result`` say which pose it was made for (a holder is cleared when another is watched or a run
    starts). ``error`` is why no holder came back at all (a mistake raised rather than a refusal).
    """

    label: str | None = None
    holder: Holder | None = None
    replay: Replay | None = None
    running: bool = False
    result: PoseResult | None = None
    error: str = ""
    notes: dict | None = None               # a video run's holder notes (video.report.holder_notes), else None


_UNSET = object()


def can_generate(run: RunState, hs: HolderState, watching: object = _UNSET) -> bool:
    """Whether "Generate holder" is offered: a pose is watched, and no run and no generation is in progress."""
    label = run.watching if watching is _UNSET else watching
    return label is not None and label in dict(run.rows) and not run.running and not hs.running


def holder_words(h: Holder, r: Replay | None) -> list[str]:
    """What is said of a generated holder, one sentence per line: the outcome, its warnings, then the replay.

    A replay with hits comes first (it is the thing to act on); the holder's own sentence (built, or why not) then
    its warnings follow, and a replay that hit nothing or was not done comes last.
    """
    lines = [h.reason, *h.warnings]
    if r is None:
        return lines
    return [r.reason, *lines] if r.outcome == "hits" else [*lines, r.reason]


def holder_lines(hs: HolderState) -> list[str]:
    """The lines shown under the buttons for ``hs``: ``holder_words``, or the error, or nothing.

    A video run's holder says which movement the replay used, or why there was no replay (its notes'
    ``replay_line``): directly after the replay's own sentence, or last when there was no replay.
    """
    if hs.holder is None:
        return [hs.error] if hs.error else []
    lines = holder_words(hs.holder, hs.replay)
    line = None if hs.notes is None else hs.notes.get("replay_line")
    if line is None:
        return lines
    if hs.replay is not None and hs.replay.outcome == "hits":
        return [lines[0], line, *lines[1:]]
    return [*lines, line]


def holder_shape(h: Holder) -> trimesh.Trimesh | None:
    """The built holder as the 3D view draws it: the right arm's solid, palm frame, in metres (None if not built)."""
    if h.outcome != "built" or h.right_solid is None:
        return None
    mesh = to_trimesh(h.right_solid)
    mesh.vertices = mesh.vertices * 0.001
    return mesh


def run_pose(pose: Pose) -> Pose:
    """``pose`` with every number a float, as the command line reads it, so a run writes the command line's bytes."""
    return Pose(*(float(getattr(pose, name)) for name in POSE_FIELDS))


def can_start(run: RunState) -> tuple[bool, str]:
    """Whether a run may start now, and if not, why."""
    return (False, RUN_IN_PROGRESS) if run.running else (True, "")


def can_play(point: PointResult) -> bool:
    """Whether ``point`` has a movement to play."""
    return point.bite.outcome == "found" and point.bite.curve is not None


def is_playable(r: PoseResult) -> bool:
    """Whether a row can be watched: not an error, and a movement was found at one of its points at least."""
    return r.status != "error" and any(can_play(p) for p in r.points)


def can_export(r: PoseResult) -> bool:
    """Whether a reference file is offered for ``r``: only for a feasible pose."""
    return r.status == "feasible"


def _table_row(label: str, r: PoseResult) -> dict:
    return {**result_cells(label, r), "label": label, "playable": is_playable(r), "exportable": can_export(r),
            "pose_words": pose_words(r.pose), "points": point_rows(r)}


def table_rows(rows: Sequence[tuple[str, PoseResult]], sort_key: str = "sort_order",
               descending: bool = False) -> list[dict]:
    """The results table's rows: ``result_cells`` of each, plus its ``label``, sorted by ``sort_key``.

    Feasible poses are sorted by the number behind the column (by its text
    for the pose, scoop and status columns); every other pose comes after
    them, in the order given, whichever way the sort goes. Each row also says
    whether it can be watched (``playable``), whether a reference file is
    offered for it (``exportable``), and holds its six pose numbers in words
    (``report.pose_words``) and its ``point_rows``.
    """
    if sort_key not in dict(COLUMNS):
        raise ValueError(f"unknown column {sort_key!r}")
    feasible = [(label, r) for label, r in rows if r.status == "feasible"]
    others = [(label, r) for label, r in rows if r.status != "feasible"]
    number = _SORT_NUMBERS.get(sort_key)
    key = (lambda lr: number(lr[1])) if number is not None else (lambda lr: result_cells(*lr)[sort_key])
    feasible.sort(key=key, reverse=descending)
    return [_table_row(label, r) for label, r in feasible + others]


def first_to_watch(rows: Sequence[tuple[str, PoseResult]]) -> str | None:
    """The label of the best feasible row by the default sort (lowest sort order, the first on a tie), else ``None``."""
    feasible = [(label, r) for label, r in rows if r.status == "feasible"]
    return min(feasible, key=lambda lr: lr[1].score)[0] if feasible else None


def playback_times(T: float, fps: int = PLAYBACK_FPS) -> np.ndarray:
    """Instants every ``1/fps`` seconds from 0 to ``T``, ``T`` itself included."""
    n = math.floor(T * fps + _TIME_EPS)
    times = np.arange(n + 1) / fps
    if T - times[-1] > _TIME_EPS:
        return np.append(times, T)
    times[-1] = T
    return times


def frames_for(sim: SimModel, point: PointResult, fps: int = PLAYBACK_FPS) -> list[dict]:
    """The bite at ``point`` as drawing frames (``SimModel.frame``): its curve every ``1/fps`` s, the last instant too.

    ``sim`` must be the run's model with the pose of the result set on it.
    Raises ``ValueError`` for a point with no movement.
    """
    if not can_play(point):
        raise ValueError("no movement was found at this point, so there is nothing to play")
    curve = point.bite.curve
    return [sim.frame(q) for q in curve.at(playback_times(curve.T, fps))]


# --- downloads ------------------------------------------------------------------------------------------

REFERENCE_ZIP = "easybite-reference.zip"
RESULT_FILE, REPORT_FILE = "result.json", "report.html"      # the names the command line's --out writes


def reference_zip(cfg: RunConfig, pose: Pose, label: str) -> bytes:
    """The files ``reference.export_reference`` writes for ``pose``, as one zip archive (``REFERENCE_ZIP``)."""
    buffer = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp:
        paths = export_reference(Path(tmp), cfg, pose, label=label)
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                # A fixed date: the same export gives the same bytes.
                info = zipfile.ZipInfo(path.name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, path.read_bytes())
    return buffer.getvalue()


def report_files(cfg: RunConfig, rows: Sequence[tuple[str, PoseResult]], extra: dict | None) -> dict[str, bytes]:
    """``result.json`` and ``report.html`` as the command line's ``--out`` writes them, by file name."""
    with tempfile.TemporaryDirectory() as tmp:
        result, report = Path(tmp) / RESULT_FILE, Path(tmp) / REPORT_FILE
        write_result_json(result, cfg, rows, extra)
        write_report_html(report, cfg, rows, extra)
        return {RESULT_FILE: result.read_bytes(), REPORT_FILE: report.read_bytes()}


# --- labels ---------------------------------------------------------------------------------------------

def pose_label(field_name: str) -> tuple[str, str]:
    """A pose field's name in words and its unit: ``"tilt_up_deg"`` gives ``("tilt up", "°")``."""
    name, unit = field_name.rsplit("_", 1)
    return _words(name), _UNITS.get(unit, unit)
