"""Synthetic clips made from the model itself: the test oracle for the video pipeline.

``synthetic_movement`` solves a known eating movement on a model: the
working end held above a scoop point, down to it, along a straight line to
the mouth and back, the spoon kept level. ``synthetic_raw`` turns a
movement into the landmarks a tracker would report from a phone in front of
the person, in the camera's frame (x right, y down, z away from the camera)
and at a tracker's scale that is not the person's. ``synthetic_config`` is
the run such a clip is made on: a table and no dish, with the per-finger
posture ``PER`` and any ``[body]`` fractions given.

The video tests assert that the pipeline recovers what these put in, so
everything here is fixed: same model, same movement, same landmarks, byte
for byte. Postures are radians in ``JOINTS`` order; positions are metres in
the world frame (x forward, y to the person's left, z up) unless they are
landmarks.

The helpers at the end (``standard_sim``, ``standard_movement``,
``standard_raw``, ``clip_of``) build the stand-in clip once per test run;
``tests/video_fixtures.py`` gives them to tests as fixtures.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Mapping

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from easybite.condition import JOINTS
from easybite.evaluate import RunConfig, build
from easybite.hand import FINGERS, hand_shape
from easybite.model import SimModel
from easybite.person import Person
from easybite.pose import Pose
from easybite.scene import SceneSetup
from easybite.values import load_defaults
from easybite.video.types import ARM_LANDMARKS, LANDMARKS, RawTrack

KNOWN_POSE = Pose(10.0, 20.0, 15.0, 20.0, -10.0, 15.0)
# The clip's per-finger hand posture, degrees: fingers MCP, PIP, DIP; thumb abduction, flexion, MCP, IP.
PER = {"index": [38.8, 37.1, 13.2], "middle": [41.9, 60.7, 19.8], "ring": [25.9, 67.9, 23.9],
       "little": [4.0, 56.7, 31.5], "thumb": [14.1, 27.4, -3.8, 7.2]}

# The movement: waypoints every WAYPOINT_STEP_S. Held ABOVE_SCOOP_M above the scoop until HOLD_S, down to the
# scoop at LOAD_S (the lowest point), a straight line to the mouth reached at MOUTH_S, straight back to above
# the scoop by END_S. The scoop is SCOOP_FORWARD_M in front of the trunk's front, SCOOP_SIDEWAYS_M to the left
# of the midline (negative: toward the eating arm) and SCOOP_HEIGHT_M above the floor.
WAYPOINT_STEP_S = 0.1
HOLD_S, LOAD_S, MOUTH_S, END_S = 0.5, 1.0, 3.0, 4.5
ABOVE_SCOOP_M = 0.06
SCOOP_FORWARD_M, SCOOP_SIDEWAYS_M, SCOOP_HEIGHT_M = 0.25, -0.12, 0.80
# Least-squares weights: per metre of the working end's position, per radian of its up axis off world z,
# per radian of each joint away from the previous waypoint's posture.
POSITION_WEIGHT, UP_WEIGHT, STAY_WEIGHT = 100.0, 5.0, 0.05
# The person sits upright and still: these joints stay at their neutral angles (0) and the others are solved.
# Left free, the least-squares solve leans the trunk back by up to 25 degrees and sideways by 35 (both at
# their bounds); no quarter of that clip is upright, and the pitch spec 5.5 measures from it is 7.7 degrees, not 15.
STILL_JOINTS = ("trunk_lean_forward", "trunk_lean_side", "trunk_twist")

# The phone: where it is in the world (in front of the person, at chest height), metres. A tracker's
# camera-frame positions are relative to the camera, so the pipeline may use only differences of landmarks.
CAMERA_AT_M = np.array([1.6, 0.0, 1.1])
# The head landmark: this far up the head body's z axis from its origin, metres.
HEAD_UP_M = 0.10
# The landmark points of a finger and of the thumb: (capsule segment, its end).
_FINGER_ENDS = {"mcp": ("proximal", "p0"), "pip": ("proximal", "p1"), "dip": ("middle", "p1"),
                "tip": ("distal", "p1")}
_THUMB_ENDS = {"cmc": ("metacarpal", "p0"), "mcp": ("metacarpal", "p1"), "ip": ("proximal", "p1"),
               "tip": ("distal", "p1")}
_UP = np.array([0.0, 0.0, 1.0])


# --- the movement -----------------------------------------------------------------------------------------

def scoop_point(sim: SimModel) -> np.ndarray:
    """The scoop point of the synthetic movement, world, metres."""
    return np.array([sim.dims.trunk_half_depth + SCOOP_FORWARD_M, SCOOP_SIDEWAYS_M, SCOOP_HEIGHT_M])


def _waypoint(k: int, scoop: np.ndarray, above: np.ndarray):
    """Waypoint ``k`` (at ``k`` steps) as ``(a, b, s)``: the target is ``(1 − s)·a + s·b``; ``"mouth"`` moves with q."""
    hold, load, mouth, end = (round(t / WAYPOINT_STEP_S) for t in (HOLD_S, LOAD_S, MOUTH_S, END_S))
    if k <= hold:
        return above, above, 0.0
    if k <= load:
        return above, scoop, (k - hold) / (load - hold)
    if k <= mouth:
        return scoop, "mouth", (k - load) / (mouth - load)
    return "mouth", above, (k - mouth) / (end - mouth)


def _solve(sim: SimModel, q_prev: np.ndarray, a, b, s: float) -> np.ndarray:
    free = (sim.lo < sim.hi) & ~np.isin(JOINTS, STILL_JOINTS)
    lo, hi = sim.lo[free], sim.hi[free]

    def residual(x):
        q = q_prev.copy()
        q[free] = x
        end, axes = sim.working_point(q)
        mouth = sim.site_pos("mouth")
        pa = mouth if isinstance(a, str) else a
        pb = mouth if isinstance(b, str) else b
        target = (1.0 - s) * pa + s * pb
        return np.concatenate([POSITION_WEIGHT * (end - target), UP_WEIGHT * (axes[:, 2] - _UP),
                               STAY_WEIGHT * (q - q_prev)])

    fit = least_squares(residual, np.clip(q_prev[free], lo, hi), bounds=(lo, hi), xtol=1e-12, ftol=1e-12,
                        gtol=1e-12)
    q = q_prev.copy()
    q[free] = fit.x
    return q


def synthetic_movement(sim: SimModel, pose: Pose = KNOWN_POSE,
                       fps: float = 30.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """A known eating movement on ``sim`` with the utensil at ``pose``: times (N,) s, postures Q (N, 11) rad, facts.

    One posture is solved per waypoint, each from the previous one (the
    first from the neutral posture), with the trunk held upright
    (``STILL_JOINTS``), and the postures are interpolated with
    a cubic spline to ``fps``. The facts are ``load_time_s`` (the working end
    at the scoop, its lowest point), ``mouth_time_s`` (the working end at the
    mouth) and ``scoop_point_m`` (world).
    """
    sim.set_pose(pose)
    scoop = scoop_point(sim)
    above = scoop + np.array([0.0, 0.0, ABOVE_SCOOP_M])
    n_knots = round(END_S / WAYPOINT_STEP_S) + 1
    q = sim.neutral_q()
    knots = []
    for k in range(n_knots):
        q = _solve(sim, q, *_waypoint(k, scoop, above))
        knots.append(q)
    spline = CubicSpline(np.arange(n_knots) * WAYPOINT_STEP_S, np.array(knots), axis=0)
    times = np.arange(round(END_S * fps) + 1) / fps
    return times, spline(times), {"load_time_s": LOAD_S, "mouth_time_s": MOUTH_S, "scoop_point_m": scoop}


# --- the landmarks ----------------------------------------------------------------------------------------

def camera_rotation(camera_pitch_deg: float) -> np.ndarray:
    """The rotation from world to the camera (p_camera = C @ p_world): level, facing the person, pitched down."""
    t = np.radians(camera_pitch_deg)
    return np.array([[0.0, 1.0, 0.0],                      # camera x: the person's left, the image's right
                     [np.sin(t), 0.0, -np.cos(t)],         # camera y: down in the image
                     [-np.cos(t), 0.0, -np.sin(t)]])       # camera z: from the camera toward the person


def _model_stature_m(sim: SimModel) -> float:
    """The model's stature: its trunk length over the packaged fraction (the clip never sets body.trunk_length)."""
    return sim.dims.trunk_length / load_defaults()["body"]["trunk_length"].value


def _finger_points(capsules) -> dict[str, np.ndarray]:
    """Arm landmark name (without its side) -> point in the palm frame, for the fingers and the thumb."""
    ends = {c.name: c for c in capsules}
    points = {}
    for finger in FINGERS:
        for name, (segment, end) in _FINGER_ENDS.items():
            points[f"{finger}_{name}"] = getattr(ends[f"{finger}_{segment}"], end)
    for name, (segment, end) in _THUMB_ENDS.items():
        points[f"thumb_{name}"] = getattr(ends[f"thumb_{segment}"], end)
    return points


def world_landmarks(sim: SimModel, Q, times=None, open_hand_outside: tuple[float, float] | None = None
                    ) -> dict[str, np.ndarray]:
    """Every landmark's world position at every posture of ``Q``: LANDMARKS -> (N, 3), metres.

    With ``open_hand_outside=(t0, t1)`` (and ``times``) the finger points are
    those of a flat hand outside ``t0 <= t <= t1``.
    """
    Q = np.asarray(Q, dtype=float)
    held = _finger_points(sim.hand.capsules)
    flat = _finger_points(hand_shape(sim.dims.hand_length, "flat", load_defaults()).capsules)
    trunk, head = sim.model.body("trunk").id, sim.model.body("head").id
    out = {name: np.empty((len(Q), 3)) for name in LANDMARKS}
    mirror = np.diag([1.0, -1.0, 1.0])
    for i, q in enumerate(Q):
        sim.set_q(q)
        origin, Rt = sim.data.xpos[trunk].copy(), sim.data.xmat[trunk].reshape(3, 3)
        flip = Rt @ mirror @ Rt.T                            # mirror in the trunk's x-z plane
        neck, Rh = sim.data.xpos[head].copy(), sim.data.xmat[head].reshape(3, 3)
        palm, Rp = sim.site_pos("palm"), sim.site_mat("palm")
        open_hand = open_hand_outside is not None and not open_hand_outside[0] <= times[i] <= open_hand_outside[1]
        fingers = flat if open_hand else held
        right = {"elbow": sim.site_pos("elbow"), "wrist": sim.site_pos("wrist"),
                 **{name: palm + Rp @ p for name, p in fingers.items()}}
        shoulder = sim.site_pos("shoulder")
        points = {"spine_base": origin, "spine_top": neck, "neck": neck, "head": neck + HEAD_UP_M * Rh[:, 2],
                  "mouth": sim.site_pos("mouth"), "shoulder_right": shoulder,
                  "shoulder_left": origin + flip @ (shoulder - origin)}
        for name in ARM_LANDMARKS:
            points[f"{name}_right"] = right[name]
            points[f"{name}_left"] = origin + flip @ (right[name] - origin)
        for name in LANDMARKS:
            out[name][i] = points[name]
    return out


def synthetic_raw(sim: SimModel, times, Q, *, camera_pitch_deg: float = 15.0, tracker_scale: float = 1.25,
                  open_hand_outside: tuple[float, float] | None = None) -> RawTrack:
    """The landmarks of the movement ``(times, Q)`` on ``sim`` as a tracker reports them from a phone.

    World positions are moved to the camera at ``CAMERA_AT_M``, turned into
    its frame (``camera_rotation(camera_pitch_deg)``) and multiplied by
    ``tracker_scale``; ``stature_m`` is ``tracker_scale`` times the model's
    stature. Every frame is detected.
    """
    times = np.asarray(times, dtype=float)
    C = camera_rotation(camera_pitch_deg)
    world = world_landmarks(sim, Q, times, open_hand_outside)
    joints = {name: tracker_scale * (world[name] - CAMERA_AT_M) @ C.T for name in LANDMARKS}
    fps = 1.0 / float(times[1] - times[0]) if len(times) > 1 else 30.0
    metadata = {"backend": "synthetic", "backbone": "none", "revision": "none", "source_fps": fps,
                "duration_s": float(times[-1] - times[0]), "sample_fps": fps, "coverage": 1.0, "device": "cpu",
                "filename": "synthetic.mp4"}
    return RawTrack(times_s=times.copy(), detected=np.ones(len(times), dtype=bool), joints=joints,
                    stature_m=tracker_scale * _model_stature_m(sim), camera_drift_deg=None, metadata=metadata)


def synthetic_config(height_cm: float = 170.0, body: Mapping[str, float] = {}, posture=PER) -> RunConfig:
    """The run a synthetic clip is made on: a table and no dish, ``posture`` and the ``[body]`` fractions ``body``."""
    overrides = (("hand_posture", posture), *((f"body.{key}", value) for key, value in body.items()))
    return RunConfig(person=Person(height_cm=height_cm), overrides=overrides, scene=SceneSetup(no_dish=True))


# --- built once per test run ----------------------------------------------------------------------------

@functools.cache
def _clip_parts(height_cm: float, body: tuple[tuple[str, float], ...]):
    sim = build(synthetic_config(height_cm, dict(body)))
    times, Q, facts = synthetic_movement(sim)
    raw = synthetic_raw(sim, times, Q)
    return sim, times, Q, facts, raw


def standard_sim() -> SimModel:
    """The model of ``synthetic_config()``, built once. It is shared: set the pose and posture you need."""
    return _clip_parts(170.0, ())[0]


def standard_movement() -> tuple[np.ndarray, np.ndarray, dict]:
    """``synthetic_movement(standard_sim())``, solved once; copies, so a test may change them."""
    _, times, Q, facts, _ = _clip_parts(170.0, ())
    return times.copy(), Q.copy(), copy.deepcopy(facts)


def standard_raw() -> RawTrack:
    """``synthetic_raw`` of the standard movement with its defaults (15° pitch, scale 1.25); a fresh copy."""
    return copy.deepcopy(_clip_parts(170.0, ())[4])


def clip_of(cfg: RunConfig) -> RawTrack:
    """The synthetic clip of the model ``cfg`` builds, with the known movement and the default camera; a fresh copy.

    ``cfg`` is one ``synthetic_config`` made with the posture ``PER``: its height and ``body.*`` overrides pick
    the cached clip.
    """
    body = tuple((key.removeprefix("body."), float(value)) for key, value in cfg.overrides
                 if key.startswith("body."))
    if cfg != synthetic_config(cfg.person.height_cm, dict(body)):
        raise ValueError("clip_of takes a configuration that synthetic_config made with the posture PER")
    return copy.deepcopy(_clip_parts(float(cfg.person.height_cm), body)[4])
