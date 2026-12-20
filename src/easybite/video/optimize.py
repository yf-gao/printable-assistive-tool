"""A utensil pose scored along a recorded movement: stage 1's cost, stage 2's smallest change, the status.

Spec 5.8. The recorded movement is ``track.retarget.Q`` (radians, ``JOINTS``
order) on the even grid ``track.retarget.times_s`` (seconds from the clip's
start), played on the model of ``tracked_config(track, ...)``: a table at
the bite's table plane and no dish. Positions are metres in the world frame
(x forward, y to the person's left, z up); reported numbers are millimetres
and degrees, as their names say.

- **Kinematics** (``prepare``): the palm's position and orientation and the
  mouth's position and the face's forward direction at every instant, once
  per track. A pose then places the working end by matrix products alone.
- **Stage 1's cost** (``path_cost``): the motion spike's ``geometry_score``
  with the dish replaced by the bite's scoop point and table plane, weighted
  by ``[video.cost]``; a sort order, never a verdict.
- **Stage 2** (``_adjusted``): at key instants in the load window, the carry
  and the mouth window, a bounded least-squares fit stays as close to the
  recorded posture as it can while bringing the working end to the mouth
  and the scoop point, inside the mouth cone, level through the carry and
  the mouth window, and above the table plane. A joint may leave the range
  the clip shows by ``[video] tube_rom_margin_deg`` at most. The change is
  interpolated linearly between key instants. The first and the last instant
  are key instants: one that lies in the load window, the carry or the mouth
  window (the clip may start with the utensil in the food) is adjusted like
  any other, and the change stays at its value there to that end of the
  movement; one outside them keeps no change. Nothing steers away from the
  body: that is only measured.
- **Status** (``score_pose``): the exact clearances (``SimModel.distances``)
  at every instant, on the recorded and on the adjusted movement, and one
  sentence. A spoon in the mouth is inside the head for as long as it stays
  there, and it goes in through the mouth, so the head does not count in the
  mouth window nor while the working end is in the mouth's own zone
  (``in_mouth_zone``): a cylinder along the face's forward axis through the
  mouth site, ``[video] mouth_radius_mm`` around it, from ``mouth_depth_mm``
  behind the mouth's plane to ``mouth_zone_mm`` in front. The limit that
  remains: while the working end is there, a handle touching the face is not
  seen (the holder itself is tested against the head at every instant by the
  replay). The recorded numbers and the adjusted numbers are both kept and
  never replace each other. The table plane is a stand-in for a table nobody
  measured: coming near it is a warning, never a status. So are a carry tilt
  and an approach to the mouth that stage 2 left beyond their limits: the
  status is decided by the gaps, the trunk and the head, and the size of the
  change alone. A feasible pose's sentence always says how much the recorded
  movement had to change: it is never said to work as recorded.
- **Display** (``down``): a clearance or a gap that a verdict compares with
  a limit is shown rounded down to two decimals, so that what is shown never
  contradicts the verdict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from functools import cached_property
from typing import Literal

import numpy as np
from scipy.optimize import least_squares

from easybite.condition import JOINTS
from easybite.evaluate import REJECTED_REASON, RunConfig, build, run_defaults
from easybite.holder.replay import Movement, _grid
from easybite.model import DISTMAX_M, SimModel
from easybite.pose import POSE_FIELDS, Pose, pose_matrix
from easybite.symbolic import collision_margin_m
from easybite.values import number
from easybite.video.retarget import fit_bounds
from easybite.video.types import Track

FEASIBLE = ("This pose completes the bite when the recorded movement is changed by {rms:.1f} degrees RMS, at most "
            "{max:.1f} degrees ({joint}).")
MUST_CHANGE = "The movement must change: {joint} by {d:.0f} degrees at {t:.1f} s."
STAYS_AWAY = "The working end stays {g:.1f} mm from the {what} however the movement is adjusted."
HITS_NEAR = "The utensil comes within {d:.2f} mm of the {part} at {t:.2f} s; the margin is {m:g} mm."
HITS_INTO = "The utensil goes {d:.2f} mm into the {part} at {t:.2f} s."
TABLE_NEAR = "The utensil comes within {d:.2f} mm of the estimated table at {t:.2f} s."
TABLE_INTO = "The utensil comes {d:.2f} mm into the estimated table at {t:.2f} s."
STILL_TILTS = "After the adjustment the {utensil} still tilts up to {d:.1f} degrees while carrying; the limit is {t:.1f}."
STILL_OFF_AXIS = ("After the adjustment the working end still approaches the mouth {d:.1f} degrees off the face's "
                  "forward direction; the limit is {t:.1f}.")
# Shown to this many decimals, rounded down (``down``): a clearance a verdict compares with a limit.
SHOWN_DECIMALS = 2
_SHOWN = Decimal(1).scaleb(-SHOWN_DECIMALS)
_MM_PER_M = 1000.0
# Window edges fall on grid instants up to rounding.
_TIME_TOLERANCE_S = 1e-9
_DOWN = np.array([0.0, 0.0, -1.0])
_COST_KEYS = ("mouth_gap_scale_mm", "scoop_gap_scale_mm", "cone_weight", "cone_scale_deg", "spill_weight",
              "spill_scale_deg", "carry_rms_weight", "carry_rms_scale_deg", "mouth_tilt_weight",
              "mouth_tilt_scale_deg", "load_tilt_weight", "load_tilt_scale_deg", "below_table_weight",
              "below_table_scale_mm", "offset_weight", "offset_scale_mm", "bridge_weight", "bridge_out_scale_mm",
              "bridge_thumb_scale_mm", "tube_track_weight", "tube_mouth_weight", "tube_scoop_weight",
              "tube_level_weight", "tube_cone_weight", "tube_table_weight", "tube_key_step", "tube_tolerance",
              "tube_max_evaluations")
_SCALES = {key for key in _COST_KEYS if "_scale_" in key} | {"tube_key_step", "tube_tolerance", "tube_max_evaluations"}
BODY_PAIRS = (("utensil", "trunk"), ("utensil", "table"))
HEAD_PAIR = (("utensil", "head"),)


# --- the results ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PathMetrics:
    """How the working end does along one movement: gaps in mm, angles in degrees, clearances in mm."""

    mouth_gap_mm: float            # smallest distance from the working end to the mouth in the mouth window
    scoop_gap_mm: float            # distance from the working end to the scoop point at the load instant
    mouth_cone_deg: float          # the approach's angle from the face's backward direction, at the closest instant
    mouth_tilt_deg: float          # the up side's angle from world up at that instant
    carry_max_tilt_deg: float      # over the carry and the mouth window
    carry_rms_tilt_deg: float
    clearance_mm: dict[str, float]            # "hand", "trunk", "head", "table"; head where head_counts, else DISTMAX_M


@dataclass(frozen=True)
class Change:
    """Stage 2's change to the movement, degrees: RMS over all joints and instants, and the largest one."""

    rms_deg: float
    max_deg: float
    max_joint: str
    max_time_s: float


@dataclass(frozen=True, eq=False)
class TrackedPoseResult:
    pose: Pose
    status: Literal["feasible", "needs_adjustment", "infeasible", "rejected"]
    reason: str
    recorded: PathMetrics | None              # None only when rejected
    adjusted: PathMetrics | None
    change: Change | None
    warnings: tuple[str, ...]                 # table-plane hits, limits stage 2 left broken, the track's bite warnings
    cost: float | None                        # stage 1's cost on the recorded movement; a sort order only
    times_s: np.ndarray
    phases: tuple[str, ...]
    Q_recorded: np.ndarray
    Q_adjusted: np.ndarray | None

    def to_movement(self, variant: Literal["recorded", "adjusted"]) -> Movement:
        """The recorded or the adjusted movement on the replay's grid, in the clip's time.

        The grid starts at the first tracked instant and steps by the replay's
        step, so a hit the replay reports is at its time in the clip, as every
        other time a user reads. Postures are interpolated linearly; each
        instant takes the phase of the tracked instant at or before it. A
        rejected pose has no adjusted movement: ``ValueError``.
        """
        if variant not in ("recorded", "adjusted"):
            raise ValueError(f"the movement is 'recorded' or 'adjusted', got {variant!r}")
        Q = self.Q_recorded if variant == "recorded" else self.Q_adjusted
        if Q is None:
            raise ValueError("this pose has no adjusted movement: it was rejected")
        tracked = np.asarray(self.times_s, dtype=float)
        times = float(tracked[0]) + _grid(float(tracked[-1] - tracked[0]))
        times[-1] = min(times[-1], float(tracked[-1]))      # the last instant is the last tracked one, not past it
        Qg = np.column_stack([np.interp(times, tracked, Q[:, j]) for j in range(Q.shape[1])])
        before = np.searchsorted(tracked, times + _TIME_TOLERANCE_S, side="right") - 1
        return Movement(None, 0.0, 0.0, times, Qg, tuple(self.phases[i] for i in before))


# --- the track's kinematics and what the cost reads ------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Plan:
    """The bite's instants as grid indices and masks, its targets, and the settings the cost and stage 2 use."""

    mouth: int
    load: int
    mouth_window: np.ndarray       # (N,) bool
    load_window: np.ndarray
    carry: np.ndarray
    spill: np.ndarray              # the carry and the mouth window
    scoop: np.ndarray              # (3,)
    table_z: float
    g: dict[str, float]            # [video.cost]
    level_tol_deg: float
    cone_tol_deg: float
    load_tol_deg: float            # a spoon's up side from world up, or a fork's press direction from down
    bridge_out_mm: float
    bridge_thumb_mm: float
    mouth_zone: tuple[float, float, float]   # metres behind the mouth's plane, off the face's axis, in front


def _kinematics(sim: SimModel, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The palm's position (N, 3) and frame (N, 3, 3), the mouth (N, 3) and the face's forward direction (N, 3)."""
    p_palm, R_palm = np.empty((len(Q), 3)), np.empty((len(Q), 3, 3))
    p_mouth, f_mouth = np.empty((len(Q), 3)), np.empty((len(Q), 3))
    for i, q in enumerate(Q):
        sim.set_q(q)
        p_palm[i], R_palm[i] = sim.site_pos("palm"), sim.site_mat("palm")
        p_mouth[i], f_mouth[i] = sim.site_pos("mouth"), sim.site_mat("mouth")[:, 0]
    return p_palm, R_palm, p_mouth, f_mouth


def _window(times: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    return (times >= window[0] - _TIME_TOLERANCE_S) & (times <= window[1] + _TIME_TOLERANCE_S)


@dataclass(eq=False)
class Prepared:
    """One model and the per-instant kinematics of one track."""

    cfg: RunConfig
    sim: SimModel
    defaults: dict
    track: Track
    p_palm: np.ndarray             # (N, 3)
    R_palm: np.ndarray             # (N, 3, 3)
    p_mouth: np.ndarray            # (N, 3)
    f_mouth: np.ndarray            # (N, 3)

    @cached_property
    def plan(self) -> Plan:
        d, bite, kind = self.defaults, self.track.bite, self.sim.utensil.kind
        times = np.asarray(self.track.retarget.times_s, dtype=float)
        table = {"video.cost": d["video"].get("cost")}
        g = {key: number(table, "video.cost", key, least="positive" if key in _SCALES else "zero")
             for key in _COST_KEYS}
        mouth_window, load_window = _window(times, bite.mouth_window_s), _window(times, bite.load_window_s)
        carry = np.array([p == "carry" for p in bite.phases])
        return Plan(
            mouth=int(np.argmin(np.abs(times - bite.mouth_time_s))),
            load=int(np.argmin(np.abs(times - bite.load_time_s))),
            mouth_window=mouth_window, load_window=load_window, carry=carry, spill=carry | mouth_window,
            scoop=np.asarray(bite.scoop_point_m, dtype=float), table_z=float(bite.table_height_m), g=g,
            level_tol_deg=number(d, "bite", "spoon_level_tolerance_deg" if kind == "spoon"
                                 else "fork_carry_tolerance_deg", least="zero"),
            cone_tol_deg=number(d, "bite", "mouth_cone_half_angle_deg", least="zero"),
            load_tol_deg=number(d, "video", "load_tilt_max_deg", least="zero") if kind == "spoon"
            else number(d, "bite", "fork_press_tolerance_deg", least="zero"),
            bridge_out_mm=number(d, "video", "bridge_out_target_mm", least="zero"),
            bridge_thumb_mm=number(d, "video", "bridge_thumb_target_mm", least="zero"),
            mouth_zone=tuple(number(d, "video", key, least="zero") / _MM_PER_M
                             for key in ("mouth_depth_mm", "mouth_radius_mm", "mouth_zone_mm")))


def prepare(track: Track, cfg: RunConfig) -> Prepared:
    """The model of ``cfg`` (from ``tracked_config(track, ...)``) and the kinematics of ``track``'s movement."""
    sim = build(cfg)
    Q = np.asarray(track.retarget.Q, dtype=float)
    return Prepared(cfg, sim, run_defaults(cfg), track, *_kinematics(sim, Q))


def _working_end(sim: SimModel, pose: Pose, p_palm: np.ndarray, R_palm: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """The working end's position (N, 3), axes (N, 3, 3) and a fork's press direction (N, 3) at ``pose``."""
    T, u = pose_matrix(pose), sim.utensil
    point = T[:3, :3] @ u.working_point + T[:3, 3]
    axes = R_palm @ (T[:3, :3] @ u.working_axes)
    press = None if u.press_direction is None else R_palm @ (T[:3, :3] @ u.press_direction)
    return p_palm + R_palm @ point, axes, press


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))


def _geometry(plan: Plan, p: np.ndarray, axes: np.ndarray, press: np.ndarray | None, p_mouth: np.ndarray,
              f_mouth: np.ndarray) -> dict[str, float]:
    """The gaps (mm), angles (degrees) and the working end's depth under the table (mm) along one movement."""
    window = np.flatnonzero(plan.mouth_window)
    gaps = np.linalg.norm(p[window] - p_mouth[window], axis=1)
    best = int(window[np.argmin(gaps)])
    tilt = _angle_deg(axes[:, :, 2], -_DOWN)
    spill = tilt[plan.spill]
    load_angle = _angle_deg(press[plan.load], _DOWN) if press is not None else tilt[plan.load]
    return {"mouth_gap_mm": _MM_PER_M * float(gaps.min()),
            "scoop_gap_mm": _MM_PER_M * float(np.linalg.norm(p[plan.load] - plan.scoop)),
            "mouth_cone_deg": float(_angle_deg(f_mouth[best], -axes[best, :, 0])),
            "mouth_tilt_deg": float(tilt[best]),
            "carry_max_tilt_deg": float(spill.max()),
            "carry_rms_tilt_deg": float(np.sqrt(np.mean(spill ** 2))),
            "spill_excess_rms_deg": float(np.sqrt(np.mean(np.maximum(0.0, spill - plan.level_tol_deg) ** 2))),
            "load_excess_deg": max(0.0, float(load_angle) - plan.load_tol_deg),
            "below_table_mm": _MM_PER_M * max(0.0, plan.table_z - float(p[:, 2].min()))}


def path_cost(prepared: Prepared, x: np.ndarray) -> float:
    """Stage 1's cost of the pose ``x`` (the six pose numbers, mm and degrees) on the recorded movement."""
    plan, x = prepared.plan, np.asarray(x, dtype=float)
    p, axes, press = _working_end(prepared.sim, Pose(*(float(v) for v in x)), prepared.p_palm, prepared.R_palm)
    m, g = _geometry(plan, p, axes, press, prepared.p_mouth, prepared.f_mouth), plan.g
    bridge = (max(0.0, x[1] - plan.bridge_out_mm) / g["bridge_out_scale_mm"]
              + max(0.0, abs(x[2]) - plan.bridge_thumb_mm) / g["bridge_thumb_scale_mm"])
    return float(
        (m["mouth_gap_mm"] / g["mouth_gap_scale_mm"]) ** 2
        + (m["scoop_gap_mm"] / g["scoop_gap_scale_mm"]) ** 2
        + g["cone_weight"] * (max(0.0, m["mouth_cone_deg"] - plan.cone_tol_deg) / g["cone_scale_deg"]) ** 2
        + g["spill_weight"] * (m["spill_excess_rms_deg"] / g["spill_scale_deg"]) ** 2
        + g["carry_rms_weight"] * (m["carry_rms_tilt_deg"] / g["carry_rms_scale_deg"]) ** 2
        + g["mouth_tilt_weight"] * (max(0.0, m["mouth_tilt_deg"] - plan.level_tol_deg)
                                    / g["mouth_tilt_scale_deg"]) ** 2
        + g["load_tilt_weight"] * (m["load_excess_deg"] / g["load_tilt_scale_deg"]) ** 2
        + g["below_table_weight"] * (m["below_table_mm"] / g["below_table_scale_mm"]) ** 2
        + g["offset_weight"] * (float(np.linalg.norm(x[:3])) / g["offset_scale_mm"]) ** 2
        + g["bridge_weight"] * bridge ** 2)


# --- stage 2 -----------------------------------------------------------------------------------------------------

def _tube_bounds(prepared: Prepared) -> tuple[np.ndarray, np.ndarray]:
    """Per joint: the clip's observed range widened by ``tube_rom_margin_deg``, within the fitting bounds."""
    margin = number(prepared.defaults, "video", "tube_rom_margin_deg", least="zero")
    observed = np.radians([prepared.track.retarget.observed_range_deg[name] for name in JOINTS])
    lo, hi = fit_bounds(prepared.sim)
    return (np.maximum(observed[:, 0] - math.radians(margin), lo),
            np.minimum(observed[:, 1] + math.radians(margin), hi))


def _adjusted(prepared: Prepared) -> np.ndarray:
    """Stage 2 for the pose set on the model: the recorded movement changed as little as makes the bite exact."""
    plan, g, sim = prepared.plan, prepared.plan.g, prepared.sim
    Q = np.asarray(prepared.track.retarget.Q, dtype=float)
    lo, hi = _tube_bounds(prepared)
    free = lo < hi                                           # a joint the bounds pin is not moved
    level_tol, cone_tol = math.radians(plan.level_tol_deg), math.radians(plan.cone_tol_deg)
    last = len(Q) - 1
    keys = sorted(set(range(0, last + 1, int(g["tube_key_step"]))) | {plan.load, plan.mouth, last})
    dq = np.zeros((len(keys), len(JOINTS)))
    for k, i in enumerate(keys):
        if not (plan.load_window[i] or plan.spill[i]):
            continue                                         # outside the bite, the first and last included: no change
        q_rec, mouth, load = Q[i], i == plan.mouth, i == plan.load
        level = bool(plan.spill[i])

        def residual(z, q_rec=q_rec, mouth=mouth, load=load, level=level):
            q = q_rec.copy()
            q[free] = z
            sim.set_q(q)
            tip, axes = sim.site_pos("working_point"), sim.site_mat("working_point")
            parts = [g["tube_track_weight"] * (z - q_rec[free])]
            if mouth:
                parts.append(g["tube_mouth_weight"] * (tip - sim.site_pos("mouth")))
                cone = math.acos(float(np.clip(-sim.site_mat("mouth")[:, 0] @ axes[:, 0], -1.0, 1.0)))
                parts.append([g["tube_cone_weight"] * max(0.0, cone - cone_tol)])
            if load:
                parts.append(g["tube_scoop_weight"] * (tip - plan.scoop))
            if level:
                tilt = math.acos(float(np.clip(axes[2, 2], -1.0, 1.0)))
                parts.append([g["tube_level_weight"] * max(0.0, tilt - level_tol)])
            parts.append([g["tube_table_weight"] * max(0.0, plan.table_z - float(tip[2]))])
            return np.concatenate(parts)

        z0 = np.clip(q_rec[free], lo[free], hi[free])
        sol = least_squares(residual, z0, bounds=(lo[free], hi[free]), method="trf", ftol=g["tube_tolerance"],
                            xtol=g["tube_tolerance"], max_nfev=int(g["tube_max_evaluations"]))
        dq[k, free] = sol.x - q_rec[free]
    instants = np.arange(len(Q))
    # The keys hold the first and the last instant: an end instant in the bite keeps its own change, not zero.
    change = np.column_stack([np.interp(instants, keys, dq[:, j]) for j in range(len(JOINTS))])
    return np.clip(Q + change, lo, hi)


# --- measuring and the status -------------------------------------------------------------------------------------

def in_mouth_zone(offset: np.ndarray, forward: np.ndarray, zone: tuple[float, float, float]) -> np.ndarray:
    """(N,) bool: whether each working end is in the mouth's own zone.

    ``offset`` (N, 3) is the working end minus the mouth site, ``forward``
    (N, 3) the face's unit forward direction, ``zone`` the depth behind the
    mouth's plane, the radius around the face's forward axis and the reach
    in front, metres: a cylinder along that axis through the mouth site.
    """
    depth, radius, front = zone
    ahead = np.sum(offset * forward, axis=1)
    off_axis = np.linalg.norm(offset - ahead[:, None] * forward, axis=1)
    return (-ahead <= depth) & (off_axis <= radius) & (ahead <= front)


def _head_counts_at(prepared: Prepared, pose: Pose, kinematics: tuple) -> np.ndarray:
    p_palm, R_palm, p_mouth, f_mouth = kinematics
    p, _, _ = _working_end(prepared.sim, pose, p_palm, R_palm)
    plan = prepared.plan
    return ~plan.mouth_window & ~in_mouth_zone(p - p_mouth, f_mouth, plan.mouth_zone)


def head_counts(prepared: Prepared, pose: Pose, Q: np.ndarray | None = None) -> np.ndarray:
    """(N,) bool: the instants at which the utensil's distance to the head counts, for ``pose`` along ``Q``.

    It counts outside the mouth window wherever the working end is outside
    the mouth's own zone (``in_mouth_zone``) at that instant. ``Q``
    is a movement on the track's grid; ``None`` is the recorded movement,
    whose kinematics ``prepare`` computed (no MuJoCo call). Another ``Q`` is
    played on ``prepared.sim``.
    """
    kinematics = ((prepared.p_palm, prepared.R_palm, prepared.p_mouth, prepared.f_mouth) if Q is None
                  else _kinematics(prepared.sim, np.asarray(Q, dtype=float)))
    return _head_counts_at(prepared, pose, kinematics)


def _clearances(prepared: Prepared, Q: np.ndarray, head: np.ndarray, known: dict[bytes, np.ndarray]
                ) -> dict[str, tuple[float, int]]:
    """The smallest exact distance (mm) of the utensil to the trunk, the table and the head, and its instant.

    The head is measured only at the instants where ``head`` (``head_counts``)
    is true; with none, its distance is ``DISTMAX_M``. ``known`` holds the
    distances of postures already measured at this pose, by their bytes.
    """
    out: dict[str, tuple[float, int]] = {"trunk": (math.inf, 0), "head": (_MM_PER_M * DISTMAX_M, 0),
                                         "table": (math.inf, 0)}
    for i, q in enumerate(Q):
        pairs = BODY_PAIRS + HEAD_PAIR if head[i] else BODY_PAIRS
        key = q.tobytes() + bytes([len(pairs)])
        if key not in known:
            known[key] = _MM_PER_M * prepared.sim.distances(q, pairs)
        for (_, group), d in zip(pairs, known[key]):
            if d < out[group][0]:
                out[group] = (float(d), i)
    return out


def _metrics(prepared: Prepared, pose: Pose, kinematics: tuple, hand_mm: float,
             clearances: dict[str, tuple[float, int]]) -> PathMetrics:
    p_palm, R_palm, p_mouth, f_mouth = kinematics
    p, axes, press = _working_end(prepared.sim, pose, p_palm, R_palm)
    m = _geometry(prepared.plan, p, axes, press, p_mouth, f_mouth)
    return PathMetrics(m["mouth_gap_mm"], m["scoop_gap_mm"], m["mouth_cone_deg"], m["mouth_tilt_deg"],
                       m["carry_max_tilt_deg"], m["carry_rms_tilt_deg"],
                       {"hand": hand_mm, **{key: clearances[key][0] for key in ("trunk", "head", "table")}})


def _change(times: np.ndarray, Q: np.ndarray, Q_adjusted: np.ndarray) -> Change:
    dq = np.degrees(Q_adjusted - Q)
    i, j = np.unravel_index(int(np.argmax(np.abs(dq))), dq.shape)
    return Change(float(np.sqrt(np.mean(dq ** 2))), float(abs(dq[i, j])), JOINTS[j], float(times[i]))


def down(x: float) -> float:
    """``x`` rounded down to ``SHOWN_DECIMALS``: shown so, a distance under a limit never reads as at the limit.

    The float's exact value is rounded (``decimal``), so no product on the way
    can carry it up to the limit.
    """
    return float(Decimal(x).quantize(_SHOWN, rounding=ROUND_FLOOR)) + 0.0


def up(x: float) -> float:
    """``x`` rounded up to ``SHOWN_DECIMALS``: shown so, a depth past a limit never reads as zero."""
    return float(Decimal(x).quantize(_SHOWN, rounding=ROUND_CEILING)) + 0.0


def joint_words(joint: str) -> str:
    """A joint's name as words: ``shoulder lift``."""
    return joint.replace("_", " ")


def _hit(part: str, d: float, t: float, margin_mm: float) -> str:
    """The sentence for the utensil coming ``d`` mm from ``part`` (negative: into it) at ``t``, under the margin."""
    if d >= 0.0:
        return HITS_NEAR.format(d=down(d), part=part, t=t, m=margin_mm)
    return HITS_INTO.format(d=up(-d), part=part, t=t)


def _status(prepared: Prepared, adjusted: PathMetrics, change: Change, clearances: dict[str, tuple[float, int]],
            times: np.ndarray, margin_mm: float) -> tuple[str, str]:
    d = prepared.defaults
    reach = number(d, "video", "tube_max_reach_mm", least="zero")
    gaps = {"mouth": adjusted.mouth_gap_mm, "scoop": adjusted.scoop_gap_mm}
    far = {what: gap for what, gap in gaps.items() if not gap < reach}
    if far:
        what = max(far, key=far.get)
        return "infeasible", STAYS_AWAY.format(g=far[what], what=what)
    hits = {what: clearances[what] for what in ("trunk", "head") if clearances[what][0] < margin_mm}
    if hits:
        what = min(hits, key=lambda w: hits[w][0])
        return "infeasible", _hit(what, hits[what][0], float(times[hits[what][1]]), margin_mm)
    if (change.rms_deg <= number(d, "video", "tube_max_rms_deg", least="zero")
            and change.max_deg <= number(d, "video", "tube_max_joint_deg", least="zero")):
        return "feasible", FEASIBLE.format(rms=change.rms_deg, max=change.max_deg, joint=joint_words(change.max_joint))
    return "needs_adjustment", MUST_CHANGE.format(joint=joint_words(change.max_joint), d=change.max_deg,
                                                  t=change.max_time_s)


def _table_warnings(found: list[tuple[float, int]], times: np.ndarray, margin_mm: float) -> tuple[str, ...]:
    """One sentence for the closest the utensil comes to the table plane, recorded or adjusted, under the margin."""
    d, i = min(found)
    if not d < margin_mm:
        return ()
    t = float(times[i])
    return (TABLE_NEAR.format(d=down(d), t=t),) if d >= 0.0 else (TABLE_INTO.format(d=up(-d), t=t),)


def _spill_warnings(plan: Plan, adjusted: PathMetrics, utensil: str) -> tuple[str, ...]:
    """A sentence for each limit the adjusted movement still breaks: the carry's tilt, the approach to the mouth.

    Warnings only: the status does not read them. The angle and the limit are
    given to a tenth, so a value just over the limit never reads as equal to it.
    """
    out = []
    if adjusted.carry_max_tilt_deg > plan.level_tol_deg:
        out.append(STILL_TILTS.format(utensil=utensil, d=adjusted.carry_max_tilt_deg, t=plan.level_tol_deg))
    if adjusted.mouth_cone_deg > plan.cone_tol_deg:
        out.append(STILL_OFF_AXIS.format(d=adjusted.mouth_cone_deg, t=plan.cone_tol_deg))
    return tuple(out)


def score_pose(prepared: Prepared, pose: Pose) -> TrackedPoseResult:
    """``pose`` scored along the recorded movement, adjusted by stage 2, with both sets of numbers and a status.

    The pose is left set on ``prepared.sim``. A pose whose utensil passes
    through the hand by more than ``[search] hand_overlap_mm`` (with
    ``cfg.check_hand``) is ``rejected`` before anything else is measured.
    """
    track, sim, d = prepared.track, prepared.sim, prepared.defaults
    times = np.asarray(track.retarget.times_s, dtype=float)
    Q = np.asarray(track.retarget.Q, dtype=float)
    phases = tuple(track.bite.phases)
    sim.set_pose(pose)
    hand_mm = _MM_PER_M * sim.hand_clearance()
    if prepared.cfg.check_hand and hand_mm < -number(d, "search", "hand_overlap_mm", least="zero"):
        return TrackedPoseResult(pose, "rejected", REJECTED_REASON, None, None, None, tuple(track.bite.warnings),
                                 None, times, phases, Q, None)
    cost = path_cost(prepared, np.array([getattr(pose, f) for f in POSE_FIELDS], dtype=float))
    known: dict[bytes, np.ndarray] = {}
    recorded_kin = (prepared.p_palm, prepared.R_palm, prepared.p_mouth, prepared.f_mouth)
    recorded_clear = _clearances(prepared, Q, _head_counts_at(prepared, pose, recorded_kin), known)
    recorded = _metrics(prepared, pose, recorded_kin, hand_mm, recorded_clear)
    Q_adjusted = _adjusted(prepared)
    adjusted_kin = _kinematics(sim, Q_adjusted)
    adjusted_clear = _clearances(prepared, Q_adjusted, _head_counts_at(prepared, pose, adjusted_kin), known)
    adjusted = _metrics(prepared, pose, adjusted_kin, hand_mm, adjusted_clear)
    change = _change(times, Q, Q_adjusted)
    margin_mm = _MM_PER_M * collision_margin_m(d)
    status, reason = _status(prepared, adjusted, change, adjusted_clear, times, margin_mm)
    warnings = (_table_warnings([recorded_clear["table"], adjusted_clear["table"]], times, margin_mm)
                + _spill_warnings(prepared.plan, adjusted, sim.utensil.kind))
    return TrackedPoseResult(pose, status, reason, recorded, adjusted, change, warnings + tuple(track.bite.warnings),
                             cost, times, phases, Q, Q_adjusted)
