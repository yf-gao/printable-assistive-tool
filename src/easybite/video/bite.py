"""The bite in a retargeted movement: its two instants, the food point, the scoop point, the table, the fingers.

Spec 5.7 and the carry's finger posture (5.6 step 3). Everything comes from
the retargeted movement alone (``Retarget``), played on a model built with
the clip's proportions: the wrist, palm and mouth sites at each instant of
the even grid. Positions are metres in the world frame (x forward, y to the
person's left, z up); the food point is in the palm frame (x toward the
fingers, y out of the palm, z toward the thumb); times are seconds from the
clip's start; finger angles are degrees.

- **Mouth instant:** among the grid instants where the hand is raised, the
  one with the smallest wrist-to-mouth distance. The hand is raised when the
  palm is at or above ``lowest + raised_palm_fraction × (highest − lowest)``
  of its heights over the grid instants: a share of the height range, which
  does not depend on how long the hand dwells low or high. **Mouth
  window:** ±``mouth_window_s``.
- **Food point:** the mouth in the palm frame at the mouth instant.
- **Load instant:** the grid instant before the mouth window at which the
  food point, carried with the palm, is lowest (a tie goes to the latest).
  **Load window:** ±``load_window_s``, ending before the mouth window.
- **Scoop point:** the carried food point at the load instant. **Table
  edge:** ``[scene] edge_distance_cm`` in front of the trunk, level 1's
  default. **Table plane:** ``table_below_scoop_mm`` under the lowest point
  over the table, over all grid instants, of the carried food point, the
  model's palm slab (its eight corner spheres) and its forearm (spheres at
  ``FOREARM_SAMPLES`` points from the elbow to the wrist): the real table is
  at or below everything the food and the hand did above it. A point counts
  at an instant only when it is in front of the table's near edge; an elbow
  beside the trunk says nothing about the table. The scoop point always
  counts (the food was on the table). Food can sit above the table (in a
  tall bowl, with the hand resting beside it), so the scoop alone does not
  set the plane. The fingers are left out: their posture is itself found
  from the bite.
- **Hand posture:** each finger angle's median over the detected raw frames
  of the carry, with its spread (the 75th minus the 25th percentile).

A typed instant replaces the found one and is moved to the nearest grid
instant.
"""

from __future__ import annotations

import numpy as np

from easybite.hand import FINGER_ANGLE_RANGE_DEG, FINGERS
from easybite.model import SimModel
from easybite.values import ConfigError, load_defaults, number
from easybite.video.types import Bite, RawTrack, Retarget

NO_BITE = "No bite was found in the clip: the hand never comes near the mouth. Trim it with --start and --end."
NO_TIME_BEFORE_MOUTH = ("The clip starts at the mouth: the mouth instant ({t:.2f} s) is within {h:g} s of the "
                        "clip's first tracked instant ({s:.2f} s), so there is no time before it to pick up the food.")
CARRY_TOO_SHORT = "The carry is too short to measure the fingers; the finger posture is taken over the whole clip."
HAND_CHANGED = "The hand changed shape while carrying (up to {d:.0f} degrees); the finger posture is its middle value."
# Times closer than this are the same instant: window edges fall on grid instants up to rounding.
_TIME_TOLERANCE_S = 1e-9
_FRACTION_MAX = 1.0
_SPREAD_PERCENTILES = (25.0, 75.0)
_MM_PER_M = 1000.0
# The forearm is tested for the table plane at this many evenly spaced points from the elbow to the wrist,
# both ends included, each a sphere of the forearm's radius: a sampling density, not a setting.
FOREARM_SAMPLES = 5
_CM_PER_M = 100.0


def _stature_m(sim: SimModel) -> float:
    """The person's stature: the model's trunk length over the packaged ``[body] trunk_length`` fraction.

    ``find_bite`` takes no height. The trunk length is never taken from a clip
    (spec 5.4): the model's is the typed height times that fraction, so
    dividing by the fraction gives the height back.
    """
    return sim.dims.trunk_length / load_defaults()["body"]["trunk_length"].value


def _sites(sim: SimModel, Q: np.ndarray) -> dict[str, np.ndarray]:
    """The elbow, wrist, palm and mouth positions (N, 3) and the palm frame (N, 3, 3) at each posture of ``Q``."""
    out = {"elbow": [], "wrist": [], "palm": [], "mouth": [], "palm_frame": []}
    for q in Q:
        sim.set_q(q)
        for name in ("elbow", "wrist", "palm", "mouth"):
            out[name].append(sim.site_pos(name))
        out["palm_frame"].append(sim.site_mat("palm"))
    return {key: np.array(value) for key, value in out.items()}


def _lowest_reached(sim: SimModel, sites: dict[str, np.ndarray], carried: np.ndarray, scoop: np.ndarray,
                    edge_x: float) -> float:
    """The lowest height over the table: of the scoop point, and of the carried food point, the palm slab's
    spheres and the forearm's spheres wherever, at each instant, they are in front of the edge (world x > ``edge_x``).
    """
    t = np.linspace(0.0, 1.0, FOREARM_SAMPLES)[None, :, None]
    forearm = (1.0 - t) * sites["elbow"][:, None, :] + t * sites["wrist"][:, None, :]
    palm = sites["palm"][:, None, :] + np.einsum("nij,kj->nki", sites["palm_frame"], sim.hand.palm_spheres)
    lowest = float(scoop[2])
    for points, radius in ((carried, 0.0), (palm.reshape(-1, 3), sim.hand.palm_sphere_radius),
                           (forearm.reshape(-1, 3), sim.dims.forearm_radius)):
        over = points[points[:, 0] > edge_x]
        if len(over):
            lowest = min(lowest, float(over[:, 2].min()) - radius)
    return lowest


def _typed_instant(times: np.ndarray, typed: float, flag: str) -> int:
    """The grid instant nearest a typed time; a time outside the movement is a ``ConfigError``."""
    a, b = float(times[0]), float(times[-1])
    t = float(typed)
    if not a <= t <= b:
        raise ConfigError(f"{flag} must be between {a:.2f} and {b:.2f} s, the tracked part of the clip; got {t:g}")
    return int(np.argmin(np.abs(times - t)))


def _mouth_instant(sim: SimModel, sites: dict[str, np.ndarray], defaults: dict) -> int:
    """The wrist's closest approach to the mouth while the palm is raised; too far is ``NO_BITE``."""
    fraction = number(defaults, "video", "raised_palm_fraction", least="zero")
    if fraction > _FRACTION_MAX:
        raise ConfigError(f"video.raised_palm_fraction must be at most {_FRACTION_MAX:g}, got {fraction:g}")
    farthest = number(defaults, "video", "bite_max_wrist_mouth", least="positive") * _stature_m(sim)
    height = sites["palm"][:, 2]
    lowest, highest = float(height.min()), float(height.max())
    raised = np.flatnonzero(height >= min(lowest + fraction * (highest - lowest), highest))   # never empty
    distance = np.linalg.norm(sites["wrist"][raised] - sites["mouth"][raised], axis=1)
    best = int(np.argmin(distance))
    if distance[best] > farthest:
        raise ConfigError(NO_BITE)
    return int(raised[best])


def _hand_posture(retarget: Retarget, raw: RawTrack, after_s: float, before_s: float, defaults: dict
                  ) -> tuple[dict[str, list[float]], dict[str, list[float]], list[str]]:
    """Each finger angle's median and spread over the detected raw frames between the two times, and warnings."""
    times = np.asarray(raw.times_s, dtype=float)
    usable = np.asarray(raw.detected, dtype=bool).copy()
    for angles in retarget.finger_deg.values():
        usable &= np.all(np.isfinite(angles), axis=1)
    carry = usable & (times > after_s + _TIME_TOLERANCE_S) & (times < before_s - _TIME_TOLERANCE_S)
    warnings = []
    if np.count_nonzero(carry) < number(defaults, "video", "min_carry_frames", least="positive"):
        carry = usable
        warnings.append(CARRY_TOO_SHORT)
    lo, hi = FINGER_ANGLE_RANGE_DEG
    posture, spread = {}, {}
    for name, angles in retarget.finger_deg.items():
        values = np.asarray(angles, dtype=float)[carry]
        middle = np.median(values, axis=0)
        if name in FINGERS:
            middle = np.clip(middle, lo, hi)
        q1, q3 = np.percentile(values, _SPREAD_PERCENTILES, axis=0)
        posture[name] = [float(x) for x in middle]
        spread[name] = [float(x) for x in q3 - q1]
    widest = max(max(angles) for angles in spread.values())
    if not warnings and widest > number(defaults, "video", "finger_iqr_warn_deg", least="zero"):
        warnings.append(HAND_CHANGED.format(d=widest))
    return posture, spread, warnings


def find_bite(sim: SimModel, retarget: Retarget, raw: RawTrack, defaults: dict, *,
              mouth_time_s: float | None = None, load_time_s: float | None = None) -> Bite:
    """The bite of a retargeted movement: its instants and windows, food and scoop points, table and fingers.

    ``sim`` is a model built with the clip's proportions and any table (its
    posture is changed); ``retarget`` and ``raw`` are the clip's. A typed
    ``mouth_time_s`` or ``load_time_s`` replaces the instant found. A clip
    whose hand never comes near the mouth, a typed instant outside the
    movement and a load instant that is not before the mouth window are
    each a ``ConfigError``.
    """
    times = np.asarray(retarget.times_s, dtype=float)
    sites = _sites(sim, np.asarray(retarget.Q, dtype=float))

    if mouth_time_s is None:
        mouth = _mouth_instant(sim, sites, defaults)
    else:
        mouth = _typed_instant(times, mouth_time_s, "--mouth-time")
    mouth_half = number(defaults, "video", "mouth_window_s", least="zero")
    mouth_window = (float(times[mouth] - mouth_half), float(times[mouth] + mouth_half))
    food_point = sites["palm_frame"][mouth].T @ (sites["mouth"][mouth] - sites["palm"][mouth])
    carried = sites["palm"] + sites["palm_frame"] @ food_point

    before_mouth = times < mouth_window[0] - _TIME_TOLERANCE_S
    if load_time_s is None:
        if not before_mouth.any():
            raise ConfigError(NO_TIME_BEFORE_MOUTH.format(t=float(times[mouth]), h=mouth_half, s=float(times[0])))
        candidates = np.flatnonzero(before_mouth)
        heights = carried[candidates, 2]
        load = int(candidates[np.flatnonzero(heights == heights.min())[-1]])
    else:
        load = _typed_instant(times, load_time_s, "--load-time")
        if not before_mouth[load]:
            raise ConfigError(f"--load-time ({float(load_time_s):g} s) must be before the mouth window, "
                              f"which starts at {mouth_window[0]:.2f} s")
    load_half = number(defaults, "video", "load_window_s", least="zero")
    load_window = (float(times[load] - load_half), float(min(times[load] + load_half, mouth_window[0])))

    phases = np.where(times > mouth_window[1] + _TIME_TOLERANCE_S, "return",
                      np.where(~before_mouth, "mouth",
                               np.where(times <= load_window[1] + _TIME_TOLERANCE_S, "load", "carry")))

    scoop = carried[load].copy()
    below = number(defaults, "video", "table_below_scoop_mm", least="zero") / _MM_PER_M
    edge = number(defaults, "scene", "edge_distance_cm", least="zero") / _CM_PER_M
    table_height = _lowest_reached(sim, sites, carried, scoop, sim.dims.trunk_half_depth + edge) - below

    posture, spread, warnings = _hand_posture(retarget, raw, load_window[1], mouth_window[0], defaults)
    return Bite(mouth_time_s=float(times[mouth]), load_time_s=float(times[load]), mouth_window_s=mouth_window,
                load_window_s=load_window, phases=tuple(str(p) for p in phases), food_point_palm_m=food_point,
                scoop_point_m=scoop, table_height_m=table_height, edge_distance_m=edge, hand_posture=posture,
                posture_spread_deg=spread, warnings=tuple(warnings))
