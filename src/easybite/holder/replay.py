"""The replay check (design 5.8): a solved bite replayed with the holder attached to the hand.

Level 1 solved its movements with the utensil alone. Here the holder, as a set of convex pieces that contain it
(``convex_pieces``), is added to the level 1 model (``evaluate.build(cfg, holder_pieces)``) and, at every instant of
every solved bite, its distance to the dish rim, the dish floor, the table, the trunk, the head, the upper arm and
the forearm is measured. A movement without a dish (``dish`` ``None``: one taken from a clip, on a scene with
``no_dish``) is measured against all but the rim and the dish floor. A hit is a distance below the run's collision
margin (``symbolic.collision_margin_m``), as level 1 uses. Nothing is solved here. The pieces are slightly larger
than the holder, so a hit is a warning to look at.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import manifold3d as m3
import numpy as np

from easybite.condition import JOINTS
from easybite.evaluate import PoseResult, RunConfig, build, run_defaults
from easybite.holder.assemble import Holder
from easybite.solver import phase_at
from easybite.symbolic import collision_margin_m

REPLAY_STEP_S = 0.01
AGAINST: tuple[str, ...] = ("rim", "dish_floor", "table", "trunk", "head", "upper_arm", "forearm")
CLEAR = "The holder clears the dish, table and body through every replayed bite."
CLEAR_NO_DISH = "The holder clears the table and body through every replayed movement."
NO_MOVEMENT = "The replay was not done: no movement was found for this pose."
NOT_BUILT = "The replay was not done: the holder was not built."
_DISH_GROUPS = ("rim", "dish_floor")    # measured only when the movement has a dish
_GRID_EPS_S = 1e-9
_MIN_PIECE_MM3 = 1e-3          # a part smaller than this has no volume worth a piece


@dataclass(frozen=True)
class Movement:
    """One solved bite at one food position, sampled every ``REPLAY_STEP_S``: postures in radians, a phase per instant.

    ``dish`` is ``None`` for a movement without a dish; its ``from_edge_m`` and ``sideways_m`` are then 0.0 and unused.
    """

    dish: str | None
    from_edge_m: float
    sideways_m: float
    times: np.ndarray            # (n,) seconds
    Q: np.ndarray                # (n, 11), JOINTS order
    phases: tuple[str, ...]      # (n,)


@dataclass(frozen=True)
class Hit:
    against: str
    dish: str | None             # None: the movement had no dish
    from_edge_cm: float
    sideways_cm: float
    phase: str
    time_s: float
    depth_mm: float


@dataclass(frozen=True)
class Replay:
    outcome: Literal["clear", "hits", "not_done"]
    hits: tuple[Hit, ...]            # deepest per (food position, against), deepest first
    reason: str


def convex_pieces(solid: m3.Manifold, cell_mm: float = 15.0) -> list[np.ndarray]:
    """Convex stand-ins for ``solid`` (palm frame, mm): vertex arrays in the palm frame, in metres.

    The solid is cut on a grid of ``cell_mm`` cells, each cell's share is split into its connected parts, and each
    part is replaced by its convex hull, so the pieces together contain the solid and follow its shape within a
    cell. Order is by cell (x, then y, then z).
    """
    lo, hi = (np.asarray(v, dtype=float) for v in (solid.bounding_box()[:3], solid.bounding_box()[3:]))
    pieces: list[np.ndarray] = []
    counts = np.maximum(np.ceil((hi - lo) / cell_mm).astype(int), 1)
    for i in range(counts[0]):
        for j in range(counts[1]):
            for k in range(counts[2]):
                origin = lo + cell_mm * np.array([i, j, k])
                cell = m3.Manifold.cube((cell_mm,) * 3).translate(tuple(origin))
                for part in (solid ^ cell).decompose():
                    if part.volume() < _MIN_PIECE_MM3:
                        continue
                    hull = m3.Manifold.hull_points(np.asarray(part.to_mesh().vert_properties, dtype=float)[:, :3]
                                                   .tolist())
                    pieces.append(np.asarray(hull.to_mesh().vert_properties, dtype=float)[:, :3] / 1000.0)
    return pieces


def _grid(last_s: float) -> np.ndarray:
    n = math.floor(last_s / REPLAY_STEP_S + _GRID_EPS_S)
    times = np.arange(n + 1) * REPLAY_STEP_S
    if last_s - times[-1] > _GRID_EPS_S:
        times = np.append(times, last_s)
    return times


def movements_from_result(r: PoseResult) -> list[Movement]:
    """Every found point of ``r`` as a movement: its joint curve sampled exactly every ``REPLAY_STEP_S``."""
    out = []
    for p in r.points:
        bite = p.bite
        if bite.outcome != "found":
            continue
        times = _grid(bite.curve.T)
        phases = tuple(phase_at(bite, float(t)) for t in times)
        out.append(Movement(p.dish, p.from_edge_m, p.sideways_m, times, bite.curve.at(times), phases))
    return out


_POINT_KEYS = ("dish", "from_edge_cm", "sideways_cm", "times_s", "phases", "joint_angles_deg")


def movements_from_file(pose_entry: Mapping) -> list[Movement]:
    """Every found point of a pose entry of ``result.json`` as a movement.

    The stored angles (degrees, one every 0.1 s and the last instant) are interpolated linearly onto the replay
    grid. Each instant takes the stored phase of the stored instant at or before it. A point that cannot be read
    (a key missing, lists of the wrong length) raises ``ValueError`` saying which point and what is wrong.
    """
    points = pose_entry.get("points") if isinstance(pose_entry, Mapping) else None
    if not isinstance(points, list):
        raise ValueError("the pose has no list of points")
    out = []
    for n, p in enumerate(points, start=1):
        if not isinstance(p, Mapping):
            raise ValueError(f"point {n} is not a table")
        if p.get("outcome") != "found":
            continue
        missing = [key for key in _POINT_KEYS if p.get(key) is None]
        if missing:
            raise ValueError(f"point {n} was found but has no {', '.join(missing)}")
        try:
            stored = np.asarray(p["times_s"], dtype=float)
            angles = p["joint_angles_deg"]
            columns = [np.asarray(angles[name], dtype=float) for name in JOINTS]
            if stored.ndim != 1 or len(stored) < 1 or len(p["phases"]) != len(stored) or \
                    any(c.shape != stored.shape for c in columns):
                raise ValueError("its times_s, phases and joint_angles_deg are not lists of the same length")
            times = _grid(float(stored[-1]))
            Q = np.column_stack([np.interp(times, stored, np.radians(c)) for c in columns])
            before = np.searchsorted(stored, times + _GRID_EPS_S, side="right") - 1
            phases = tuple(str(p["phases"][i]) for i in before)
            movement = Movement(str(p["dish"]), float(p["from_edge_cm"]) / 100.0, float(p["sideways_cm"]) / 100.0,
                                times, Q, phases)
        except KeyError as e:
            raise ValueError(f"point {n}: joint_angles_deg has no {e.args[0]}") from None
        except (TypeError, ValueError, IndexError) as e:
            raise ValueError(f"point {n}: {e}") from None
        out.append(movement)
    return out


def replay(cfg: RunConfig, holder: Holder, movements: Sequence[Movement]) -> Replay:
    """Replay ``movements`` with ``holder`` attached to the hand and report what it hits.

    ``not_done`` when the holder was not built or there is no movement. Otherwise ``clear``, or ``hits`` with a
    hit per food position and thing hit (the deepest instant of it), deepest first. A movement whose ``dish`` is
    ``None`` places no dish and is not measured against the rim or the dish floor; its hits are counted per movement,
    and a clear replay of such movements alone says ``CLEAR_NO_DISH``.
    """
    if holder.outcome != "built" or holder.right_solid is None:
        return Replay("not_done", (), NOT_BUILT)
    if not movements:
        return Replay("not_done", (), NO_MOVEMENT)
    defaults = run_defaults(cfg)
    sim = build(cfg, convex_pieces(holder.right_solid))
    sim.set_pose(holder.pose)
    margin = collision_margin_m(defaults)
    hits: list[Hit] = []
    undished: list[set[str]] = []        # per movement without a dish, what it hits
    for m in movements:
        if m.dish is None:
            against = tuple(a for a in AGAINST if a not in _DISH_GROUPS)
        else:
            against = AGAINST
            sim.set_dish(m.dish, m.from_edge_m, m.sideways_m)
        pairs = [("holder", a) for a in against]
        deepest: dict[str, tuple[float, int]] = {}
        for i, q in enumerate(m.Q):
            for a, d in zip(against, sim.distances(q, pairs)):
                if d < margin and margin - d > deepest.get(a, (0.0, 0))[0]:
                    deepest[a] = (margin - d, i)
        hits += [Hit(a, m.dish, 100.0 * m.from_edge_m, 100.0 * m.sideways_m, m.phases[i], float(m.times[i]),
                     1000.0 * depth) for a, (depth, i) in deepest.items()]
        if m.dish is None:
            undished.append(set(deepest))
    if not hits:
        return Replay("clear", (), CLEAR_NO_DISH if all(m.dish is None for m in movements) else CLEAR)
    hits.sort(key=lambda h: -h.depth_mm)
    worst = hits[0]
    if worst.dish is None:
        n = sum(worst.against in hit for hit in undished)
        where = f"in {n} of {len(movements)} replayed movements"
    else:
        n = len({(h.dish, h.from_edge_cm, h.sideways_cm) for h in hits
                 if h.against == worst.against and h.dish is not None})
        where = f"at {n} of {len(movements)} food positions"
    reason = (f"The holder hits {worst.against} {where}; "
              f"the deepest is {worst.depth_mm:.1f} mm, in the {worst.phase} phase.")
    return Replay("hits", tuple(hits), reason)
