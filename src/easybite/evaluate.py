"""A run's configuration, and one pose scored over every ticked dish and tested dish position.

``RunConfig`` is everything a run is set up with. ``build`` turns it into a
model; ``evaluate_pose`` places the utensil on that model at a pose and, for
each ticked dish in the order ticked and each of its tested positions in the
order ``scene.dish_points`` gives (the selected position, then the ring),
solves a bite (``solver.solve_bite``) and measures it
(``measures.measure_bite``). The model is built once and the dish is moved
between points, so the solver reuses the problems it built for the model.
Every ring point is warm-started from the centre point's result for the same
dish.

A pose is ``rejected`` before any bite is solved when, at the neutral
posture, the utensil overlaps the hand or forearm by more than
``[search] hand_overlap_mm`` (``SimModel.hand_clearance``, MuJoCo's exact
distances). Otherwise it is ``error`` if any point's outcome is ``error``,
``infeasible`` if any is ``not_found``, and ``feasible`` when a movement was
found at every point. Only a feasible pose carries the worst headline over
all points (``measures.worst``), a score (the largest point score, a sort
order only) and a RULA number (the largest).

``as_dict`` turns any of these results into plain data for comparison and
reports; ``config_to_dict`` and ``config_from_dict`` do the same for a
``RunConfig`` and back. ``run_defaults`` and ``run_settings`` give the
defaults and the joint settings a run is built from; ``run_files`` gives
what a run names by file and is not packaged (a user's condition, an
uploaded utensil), so that a saved result can be run again elsewhere, and
``saved_config`` is the configuration as a saved result writes it: a file
by its name only, never by a path that would show the user's folders.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal

import numpy as np

from easybite.condition import Settings, apply_conditions, condition_text, is_condition_file, load_condition, \
    packaged_presets
from easybite.measures import BiteMeasures, Headline, measure_bite, worst
from easybite.model import SimModel, build_sim
from easybite.person import Person
from easybite.pose import Pose
from easybite.scene import SceneSetup, dish_points, validate_scene
from easybite.solver import START_POSTURES, BiteResult, solve_bite
from easybite.utensil import KINDS, Utensil, example_utensil, load_utensil
from easybite.values import ConfigError, load_defaults, number, with_overrides

REJECTED_REASON = "The utensil passes through the hand at this pose."
FEASIBLE_REASON = "A movement was found at every tested point."
# Override keys with these prefixes go to ``apply_conditions``; every other key goes to ``with_overrides``.
_CONDITION_KEYS = ("joint.", "hand_posture")
# SceneSetup fields that [scene] also holds: they are set in the scene setup, never as overrides.
_SETUP_FIELDS = tuple(f.name for f in fields(SceneSetup) if f.name != "dishes")


@dataclass(frozen=True)
class RunConfig:
    person: Person = Person()
    conditions: tuple[str, ...] = ("healthy",)
    overrides: tuple[tuple[str, float], ...] = ()     # (dotted key, value); hand_posture takes a name or a table
    utensil: str = "spoon"                             # "spoon", "fork" or the path of an STL
    scene: SceneSetup = SceneSetup()
    n_starts: int = 4
    check_hand: bool = True
    scoop_styles: tuple[str, ...] = ("pitch", "roll")


@dataclass(frozen=True)
class PointResult:
    dish: str
    from_edge_m: float
    sideways_m: float
    bite: BiteResult
    measures: BiteMeasures | None      # None unless the bite was found


@dataclass(frozen=True)
class PoseResult:
    pose: Pose
    status: Literal["feasible", "infeasible", "rejected", "error"]
    points: tuple[PointResult, ...]
    worst: Headline | None             # set only when feasible
    score: float | None                # the largest point score: a sort order only; set only when feasible
    rula: int | None                   # the largest point RULA; set only when feasible
    reason: str                        # one sentence
    scoops_used: tuple[str, ...]       # scoop styles used across the points, in order of first use; empty for a fork


# --- configuration ----------------------------------------------------------------------------------

def _is_condition_key(key: str) -> bool:
    return key.startswith(_CONDITION_KEYS)


def _check(cfg: RunConfig) -> None:
    styles = cfg.scoop_styles
    if isinstance(styles, str) or not isinstance(styles, (tuple, list)):
        raise ConfigError(f"scoop_styles must be a list of scoop styles (pitch, roll), got {styles!r}")
    if not styles:
        raise ConfigError("allow at least one scoop style (pitch, roll)")
    n = cfg.n_starts
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(START_POSTURES):
        raise ConfigError(f"n_starts must be a whole number from 1 to {len(START_POSTURES)}, got {n!r}")
    seen: set[str] = set()
    for pair in cfg.overrides:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2 or not isinstance(pair[0], str):
            raise ConfigError(f"an override is a (dotted key, value) pair, got {pair!r}")
        key = pair[0]
        if key in seen:
            raise ConfigError(f"overrides: {key} is given twice")
        seen.add(key)
        if key.startswith("holder."):
            raise ConfigError(f"{key} is a holder setting, not part of the run; holder settings go to "
                              f"`easybite holder` (--set {key}=VALUE) or the interface's Holder group")
        if key.startswith("scene.") and key.removeprefix("scene.") in _SETUP_FIELDS:
            raise ConfigError(f"{key} is part of the scene setup; set {key.removeprefix('scene.')} there, "
                              f"not as an override")


def run_defaults(cfg: RunConfig) -> dict:
    """The packaged defaults with ``cfg``'s overrides applied, except ``joint.*`` and ``hand_posture``.

    These are the defaults the model is built from and the ones every bite is
    solved and measured with. Raises ``ConfigError`` for a malformed config.
    """
    _check(cfg)
    return with_overrides(load_defaults(), {k: v for k, v in cfg.overrides if not _is_condition_key(k)})


def _utensil(name_or_path: str) -> Utensil:
    if name_or_path in KINDS:
        return example_utensil(name_or_path)
    return load_utensil(Path(name_or_path))


def run_settings(cfg: RunConfig, defaults: dict | None = None) -> Settings:
    """The joints and hand posture of ``cfg``: its conditions in order, then its condition overrides.

    The conditions and the ``joint.*`` and ``hand_posture`` overrides are
    layered on ``defaults``, ``run_defaults(cfg)`` when ``None``; these are
    the settings ``build`` gives the model.
    """
    defaults = run_defaults(cfg) if defaults is None else defaults
    conditions = [load_condition(c) for c in cfg.conditions]
    return apply_conditions(defaults, conditions, {k: v for k, v in cfg.overrides if _is_condition_key(k)})


def _file_name(path: str) -> str:
    """The last part of ``path``, whether its folders are separated by ``/`` or ``\\``."""
    return re.split(r"[\\/]", path)[-1]


def saved_name(name_or_path: str, kind: str) -> str:
    """How a saved result names a condition (``kind`` ``"condition"``) or a utensil (``"utensil"``).

    A packaged preset, one of the user's own conditions and an example
    utensil keep their names; a file given by path is named by its file name
    alone, so no folder of the user's reaches a saved file.
    """
    if kind == "utensil":
        return name_or_path if name_or_path in KINDS else _file_name(name_or_path)
    return _file_name(str(name_or_path)) if is_condition_file(name_or_path) else name_or_path


def saved_config(cfg: RunConfig) -> dict:
    """``config_to_dict(cfg)`` with every condition and the utensil as ``saved_name`` gives them.

    A run of packaged presets and an example utensil gives exactly
    ``config_to_dict(cfg)``. The contents of the files named go with it
    (``run_files``).
    """
    d = config_to_dict(cfg)
    d["conditions"] = [saved_name(name, "condition") for name in cfg.conditions]
    d["utensil"] = saved_name(cfg.utensil, "utensil")
    return d


def run_files(cfg: RunConfig) -> dict:
    """What ``cfg`` names by file and is not packaged, with enough to run it again on another computer.

    ``"user_conditions"``: each condition that is not a packaged preset (one
    of the user's own, or a condition file), by its ``saved_name``, as the
    TOML text ``condition.save_condition`` writes. ``"utensil_files"``: for
    a utensil given by path, the STL's file name and SHA-256 and its
    description's file name and text. No path is kept. A key is left out
    when there is nothing to keep. The files are read when this is called.
    Raises ``ConfigError`` when a file cannot be read, or when two condition
    files of the run have the same file name (they could not be told apart).
    """
    out: dict = {}
    packaged = packaged_presets()
    user: dict[str, str] = {}
    for name in cfg.conditions:
        if name in packaged:
            continue
        key = saved_name(name, "condition")
        text = condition_text(load_condition(name))
        if user.get(key, text) != text:
            raise ConfigError(f"two conditions of the run are both called {key}; rename one of the files")
        user[key] = text
    if user:
        out["user_conditions"] = user
    if cfg.utensil not in KINDS:
        stl = Path(cfg.utensil)
        description = stl.with_suffix(".toml")
        try:
            out["utensil_files"] = {"stl_name": stl.name, "stl_sha256": hashlib.sha256(stl.read_bytes()).hexdigest(),
                                    "description_name": description.name,
                                    "description": description.read_text(encoding="utf-8")}
        except (OSError, UnicodeDecodeError) as e:
            raise ConfigError(f"utensil {cfg.utensil}: cannot read its files: {getattr(e, 'strerror', None) or e}") \
                from None
    return out


def _build(cfg: RunConfig, defaults: dict, holder_pieces: Sequence[np.ndarray] | None = None) -> SimModel:
    return build_sim(cfg.person, run_settings(cfg, defaults), cfg.scene, _utensil(cfg.utensil), defaults,
                     holder_pieces)


def build(cfg: RunConfig, holder_pieces: Sequence[np.ndarray] | None = None) -> SimModel:
    """The model ``cfg`` describes: its person, conditions, overrides, utensil and scene.

    ``joint.*`` and ``hand_posture`` overrides go to ``apply_conditions``;
    every other override goes to ``with_overrides``. The utensil is at the
    zero pose and the first ticked dish at the selected position.
    ``holder_pieces`` are the holder's convex pieces for the replay check (``model.build_sim``).
    """
    return _build(cfg, run_defaults(cfg), holder_pieces)


# --- one pose -----------------------------------------------------------------------------------------

def _cm(x_m: float) -> str:
    return f"{round(x_m * 100.0, 1) + 0.0:g}"


def _failure_reason(p: PointResult) -> str:
    message = p.bite.message.rstrip(". ")
    return (f"{message}, with the {p.dish} {_cm(p.from_edge_m)} cm from the table edge "
            f"and {_cm(p.sideways_m)} cm sideways.")


def _solve_points(cfg: RunConfig, sim: SimModel, defaults: dict, stop_at_first_failure: bool) -> list[PointResult]:
    points: list[PointResult] = []
    positions = dish_points(cfg.scene, defaults)
    for dish in cfg.scene.dishes:
        centre: BiteResult | None = None
        for from_edge_m, sideways_m in positions:
            sim.set_dish(dish, from_edge_m, sideways_m)
            bite = solve_bite(sim, sim.utensil.kind, defaults, styles=tuple(cfg.scoop_styles),
                              n_starts=cfg.n_starts, warm_start=centre)
            if centre is None:
                centre = bite
            measures = measure_bite(sim, bite, defaults) if bite.outcome == "found" else None
            points.append(PointResult(dish, from_edge_m, sideways_m, bite, measures))
            if stop_at_first_failure and bite.outcome != "found":
                return points
    return points


def _combine(pose: Pose, points: list[PointResult]) -> PoseResult:
    scoops = tuple(dict.fromkeys(p.bite.scoop_style for p in points if p.bite.scoop_style is not None))
    for outcome, status in (("error", "error"), ("not_found", "infeasible")):
        failed = next((p for p in points if p.bite.outcome == outcome), None)
        if failed is not None:
            return PoseResult(pose, status, tuple(points), None, None, None, _failure_reason(failed), scoops)
    measures = [p.measures for p in points]
    return PoseResult(pose, "feasible", tuple(points), worst([m.headline for m in measures]),
                      max(m.score for m in measures), max(m.rula for m in measures), FEASIBLE_REASON, scoops)


def passes_through_hand(cfg: RunConfig, sim: SimModel, defaults: dict) -> bool:
    """Whether level 1 rejects the pose set on ``sim``: with ``cfg.check_hand``, the utensil overlaps the hand or
    forearm at the neutral posture by more than ``[search] hand_overlap_mm`` (``REJECTED_REASON``)."""
    if not cfg.check_hand:
        return False
    allowed_m = number(defaults, "search", "hand_overlap_mm", least="zero") / 1000.0
    return sim.hand_clearance() < -allowed_m


def evaluate_pose(cfg: RunConfig, pose: Pose, sim: SimModel | None = None, *,
                  stop_at_first_failure: bool = False) -> PoseResult:
    """``pose`` scored over every ticked dish and tested dish position of ``cfg``.

    ``sim`` is a model from ``build(cfg)``, given so that one model (and the
    problems the solver built for it) serves many poses; ``None`` builds one.
    The pose is left set on it. The dish is moved from point to point and,
    on every return (a rejected pose and ``stop_at_first_failure`` included)
    and on an exception, put back where ``build`` leaves it: the first ticked
    dish at the selected position, the other parked. With
    ``stop_at_first_failure``, no point is solved after the first one whose
    outcome is ``not_found`` or ``error``. Configuration mistakes raise
    ``ConfigError``.
    """
    defaults = run_defaults(cfg)
    validate_scene(cfg.scene, defaults)
    sim = _build(cfg, defaults) if sim is None else sim
    selected = dish_points(cfg.scene, defaults)[0]
    sim.set_pose(pose)
    try:
        if passes_through_hand(cfg, sim, defaults):
            return PoseResult(pose, "rejected", (), None, None, None, REJECTED_REASON, ())
        return _combine(pose, _solve_points(cfg, sim, defaults, stop_at_first_failure))
    finally:
        sim.set_dish(cfg.scene.dishes[0], *selected)


# --- plain data ---------------------------------------------------------------------------------------

def _plain(x):
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _plain(getattr(x, f.name)) for f in fields(x)}
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Mapping):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def as_dict(result) -> dict:
    """A result (``PoseResult``, ``PointResult``, ``BiteResult``, or any other result dataclass) as plain data.

    Every field is kept, nested results included: dataclasses become dicts
    keyed by field name, arrays and tuples become lists, numbers become
    Python ``int``, ``float`` or ``bool``. Two results are the same exactly
    when their dicts are equal.
    """
    if not dataclasses.is_dataclass(result) or isinstance(result, type):
        raise TypeError(f"as_dict takes a result dataclass, got {type(result).__name__}")
    return _plain(result)


_CONFIG_FIELDS = tuple(f.name for f in fields(RunConfig))


def config_to_dict(cfg: RunConfig) -> dict:
    """``cfg`` as plain data: lists for tuples, the overrides as a table ``{dotted key: value}``.

    The scene's ``no_dish`` is written only when it is true, so a level 1 config keeps the keys it always had.
    """
    _check(cfg)
    d = _plain(cfg)
    if not cfg.scene.no_dish:
        del d["scene"]["no_dish"]
    d["overrides"] = {k: _plain(v) for k, v in cfg.overrides}
    return d


def _record(cls, data: object, where: str) -> dict:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where} must be a table, got {data!r}")
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ConfigError(f"{where}: unknown fields {', '.join(map(str, unknown))}; "
                          f"fields are {', '.join(sorted(names))}")
    return dict(data)


def _strings(data: object, where: str) -> tuple[str, ...]:
    if isinstance(data, str) or not isinstance(data, (list, tuple)):
        raise ConfigError(f"{where} must be a list, got {data!r}")
    return tuple(data)


def config_from_dict(d: Mapping) -> RunConfig:
    """The ``RunConfig`` that ``config_to_dict`` gave ``d`` for; a missing field takes its default.

    The scene's ``no_dish`` is read when it is present and is false when it is not.

    Raises ``ConfigError`` for an unknown field or a field of the wrong shape.
    """
    d = _record(RunConfig, d, "config")
    if "person" in d:
        d["person"] = Person(**_record(Person, d["person"], "person"))
    if "scene" in d:
        scene = _record(SceneSetup, d["scene"], "scene")
        if "dishes" in scene:
            scene["dishes"] = _strings(scene["dishes"], "scene.dishes")
        d["scene"] = SceneSetup(**scene)
    for key in ("conditions", "scoop_styles"):
        if key in d:
            d[key] = _strings(d[key], key)
    if "overrides" in d:
        if not isinstance(d["overrides"], Mapping):
            raise ConfigError(f"overrides must be a table of dotted keys, got {d['overrides']!r}")
        d["overrides"] = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in d["overrides"].items())
    cfg = RunConfig(**d)
    _check(cfg)
    return cfg
