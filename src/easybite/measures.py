"""The numbers a person reads about a found movement: per joint, headline, combined score and RULA.

Every measure is taken over all rows of ``BiteResult.Q``, the fine
verification grid. Angles are reported in degrees.

Per joint (``JointMeasure``):

- ``travel_deg``: the total distance the joint moves, the sum of the
  absolute changes between rows.
- ``min_deg`` and ``peak_deg``: the smallest and largest angle.
- ``margin_deg``: the smallest distance, over the movement, from the
  joint's angle to each of its limits that is not the joint's own neutral
  angle (``SimModel.neutral``, the one the cost uses; "is" means within
  1e-9 rad). A resting joint is thus not "at its limit": shoulder_lift's
  lower limit 0, where the arm hangs, is skipped and its margin is the
  distance to the upper limit. ``None`` for a locked joint and for a joint
  whose both limits are its neutral.
- ``effort_share``: the largest, over the movement, of the holding torque
  (``BiteResult.torques``) divided by the joint's strength limit in the
  torque's direction (``SimModel.cap_pos`` / ``cap_neg``, the limits of the
  strength rule), at least 0. ``None`` for a locked joint, which has no
  strength rule.

Headline (``Headline``): the largest shoulder lift (the upper arm's
elevation from hanging, ``|shoulder_lift|``), the largest forward trunk lean
(``trunk_lean_forward``, 0 if the trunk never leans forward), the largest
neck bend either way (``|neck_bend|``), the smallest joint margin with its
joint and the largest effort share of the arm's joints (``ARM_JOINTS``,
shoulder_plane to wrist_side) with its joint. The trunk's and neck's effort
shares stay in the per-joint measures only: for a healthy person the neck
holding the head has the largest share whatever the pose, so a headline over
every joint could not tell poses apart, and the trunk lean and neck bend
already have headline angles. With every arm joint locked the headline
effort is 0.0 with joint ``""``. A tie names the joint that comes first in
``JOINTS``. ``worst`` combines headlines over dishes
and food positions; ``dominates`` compares two.

``score`` is the movement cost (``result.cost.total``), a sort order only.

RULA (``rula.rula_score``) is scored at every row and the bite's score is
the highest, legs scored 1 (seated, supported), no muscle-use or force
additions. The model's angles map to RULA's inputs as follows (``[rula]``
in ``defaults.toml``; "snapped" means a value within ``neutral_deg`` of 0
counts as 0, RULA's neutral):

==========================  ===========================================================
RULA input                  From the model
==========================  ===========================================================
upper arm                   elevation from hanging, ``|shoulder_lift|``, in any plane;
                            negative (extension) when the arm points more backward than
                            out to the side (shoulder_plane below -45° for a positive
                            lift; the default range stops at -30°)
shoulder_abducted           the upper arm points more than ``shoulder_abducted_deg``
                            out to the side of the shoulder's sagittal plane:
                            asin(sin(shoulder_lift)·cos(shoulder_plane))
lower arm                   ``elbow_bend``
wrist                       ``wrist_bend``, snapped
wrist deviation             ``wrist_side``, snapped (any non-zero value adds 1)
wrist twist                 ``forearm_rotation`` (0 is mid-range, the thumb-forward
                            hand-shake position); ``wrist_twist_end_deg`` or more either
                            way is "at or near the end of the range"
neck                        ``neck_bend`` (chin down positive), snapped
trunk                       ``trunk_lean_forward``, snapped
trunk_twisted               ``|trunk_twist|`` above ``trunk_twisted_deg``
trunk_side_bent             ``|trunk_lean_side|`` above ``trunk_side_bent_deg``
==========================  ===========================================================

The body has no joints for raising the shoulder girdle, for twisting or
side-bending the neck, or for an arm resting on the table, so RULA's
adjustments for those are never added; nor is the lower arm's "across the
midline or out to the side".
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from easybite.condition import ARM_JOINTS, JOINTS
from easybite.model import SimModel
from easybite.rula import rula_score
from easybite.solver import BiteResult
from easybite.values import load_defaults, number

# A limit this close to the joint's neutral angle (radians) is the neutral angle.
_AT_NEUTRAL_RAD = 1e-9
_J = {name: i for i, name in enumerate(JOINTS)}


@dataclass(frozen=True)
class JointMeasure:
    travel_deg: float
    min_deg: float
    peak_deg: float
    margin_deg: float | None
    effort_share: float | None


@dataclass(frozen=True)
class Headline:
    shoulder_lift_deg: float
    trunk_lean_deg: float
    neck_bend_deg: float
    margin_deg: float
    margin_joint: str
    effort_share: float
    effort_joint: str


@dataclass(frozen=True)
class BiteMeasures:
    joints: dict[str, JointMeasure]
    headline: Headline
    score: float           # the movement cost: a sort order only
    rula: int


# --- per joint ------------------------------------------------------------------------------------

def _margin_deg(sim: SimModel, i: int, angles: np.ndarray) -> float | None:
    if not sim.free[i]:
        return None
    lo, hi, neutral = sim.lo[i], sim.hi[i], sim.neutral[i]
    distances = []
    if abs(lo - neutral) > _AT_NEUTRAL_RAD:
        distances.append(np.min(angles - lo))
    if abs(hi - neutral) > _AT_NEUTRAL_RAD:
        distances.append(np.min(hi - angles))
    return math.degrees(float(min(distances))) if distances else None


def _effort_share(sim: SimModel, i: int, torques: np.ndarray) -> float | None:
    if not sim.free[i]:
        return None
    share = np.maximum(torques / sim.cap_pos[i], -torques / sim.cap_neg[i])
    return max(0.0, float(np.max(share)))


def _joint_measure(sim: SimModel, i: int, Q: np.ndarray, torques: np.ndarray) -> JointMeasure:
    angles = Q[:, i]
    deg = np.degrees(angles)
    return JointMeasure(travel_deg=float(np.sum(np.abs(np.diff(deg)))), min_deg=float(np.min(deg)),
                        peak_deg=float(np.max(deg)), margin_deg=_margin_deg(sim, i, angles),
                        effort_share=_effort_share(sim, i, torques[:, i]))


# --- headline -------------------------------------------------------------------------------------

def _headline(Q: np.ndarray, joints: dict[str, JointMeasure]) -> Headline:
    margins = [(m.margin_deg, name) for name, m in joints.items() if m.margin_deg is not None]
    efforts = [(m.effort_share, name) for name, m in joints.items()
               if name in ARM_JOINTS and m.effort_share is not None]
    margin, margin_joint = min(margins, key=lambda x: x[0]) if margins else (math.inf, "")
    effort, effort_joint = max(efforts, key=lambda x: x[0]) if efforts else (0.0, "")
    deg = np.degrees(Q)
    return Headline(shoulder_lift_deg=float(np.max(np.abs(deg[:, _J["shoulder_lift"]]))),
                    trunk_lean_deg=max(0.0, float(np.max(deg[:, _J["trunk_lean_forward"]]))),
                    neck_bend_deg=float(np.max(np.abs(deg[:, _J["neck_bend"]]))),
                    margin_deg=margin, margin_joint=margin_joint, effort_share=effort, effort_joint=effort_joint)


# --- RULA -----------------------------------------------------------------------------------------

def _rula_row(q: np.ndarray, defaults: dict) -> int:
    def rula(key: str) -> float:
        return number(defaults, "rula", key, least="zero")

    deg = {name: math.degrees(float(q[i])) for i, name in enumerate(JOINTS)}
    neutral = rula("neutral_deg")

    def snapped(name: str) -> float:
        return 0.0 if abs(deg[name]) <= neutral else deg[name]

    lift, plane = float(q[_J["shoulder_lift"]]), float(q[_J["shoulder_plane"]])
    forward, outward = math.sin(lift) * math.sin(plane), math.sin(lift) * math.cos(plane)
    elevation = abs(deg["shoulder_lift"])
    upper_arm = -elevation if -forward > abs(outward) else elevation
    sideways = math.degrees(math.asin(max(-1.0, min(1.0, outward))))
    return rula_score(upper_arm, deg["elbow_bend"], snapped("wrist_bend"), snapped("wrist_side"),
                      deg["forearm_rotation"], snapped("neck_bend"), snapped("trunk_lean_forward"),
                      shoulder_abducted=sideways > rula("shoulder_abducted_deg"),
                      trunk_twisted=abs(deg["trunk_twist"]) > rula("trunk_twisted_deg"),
                      trunk_side_bent=abs(deg["trunk_lean_side"]) > rula("trunk_side_bent_deg"),
                      twist_end_deg=number(defaults, "rula", "wrist_twist_end_deg", least="positive"))


# --- public ---------------------------------------------------------------------------------------

def measure_bite(sim: SimModel, result: BiteResult, defaults: dict | None = None) -> BiteMeasures:
    """Per-joint and headline measures, combined score and RULA of a found movement.

    ``defaults`` gives ``[rula]``; ``None`` reads the packaged defaults.
    Raises ``ValueError`` unless ``result.outcome == "found"``.
    """
    if result.outcome != "found":
        raise ValueError(f"only a found movement can be measured; this one is {result.outcome}")
    Q, torques = np.asarray(result.Q, dtype=float), np.asarray(result.torques, dtype=float)
    if Q.ndim != 2 or Q.shape[1] != len(JOINTS) or len(Q) == 0 or torques.shape != Q.shape:
        raise ValueError(f"a found movement has (rows, {len(JOINTS)}) postures and torques, "
                         f"got {Q.shape} and {torques.shape}")
    defaults = load_defaults() if defaults is None else defaults
    joints = {name: _joint_measure(sim, i, Q, torques) for i, name in enumerate(JOINTS)}
    return BiteMeasures(joints=joints, headline=_headline(Q, joints), score=float(result.cost.total),
                        rula=max(_rula_row(q, defaults) for q in Q))


def worst(headlines: Sequence[Headline]) -> Headline:
    """The worst of each headline measure: the largest lift, lean, neck bend and effort, the smallest margin.

    Each margin and effort keeps its own joint; on a tie the earlier headline's joint is named.
    """
    if not headlines:
        raise ValueError("worst needs at least one headline")
    margin = min(headlines, key=lambda h: h.margin_deg)
    effort = max(headlines, key=lambda h: h.effort_share)
    return Headline(shoulder_lift_deg=max(h.shoulder_lift_deg for h in headlines),
                    trunk_lean_deg=max(h.trunk_lean_deg for h in headlines),
                    neck_bend_deg=max(h.neck_bend_deg for h in headlines),
                    margin_deg=margin.margin_deg, margin_joint=margin.margin_joint,
                    effort_share=effort.effort_share, effort_joint=effort.effort_joint)


def _badness(h: Headline) -> tuple[float, ...]:
    """The five headline measures, each turned so that smaller is better."""
    return (h.shoulder_lift_deg, h.trunk_lean_deg, h.neck_bend_deg, -h.margin_deg, h.effort_share)


def dominates(a: Headline, b: Headline) -> bool:
    """Whether ``a`` is no worse than ``b`` on all five headline measures and better on at least one."""
    pairs = list(zip(_badness(a), _badness(b)))
    return all(x <= y for x, y in pairs) and any(x < y for x, y in pairs)
