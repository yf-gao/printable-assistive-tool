"""RULA, the Rapid Upper Limb Assessment, for one posture.

Source: McAtamney L., Corlett E.N. (1993). RULA: a survey method for the
investigation of work-related upper limb disorders. Applied Ergonomics
24(2): 91-99. Tables A, B and C are transcribed from The Ergonomics Center
(NC State University), "RULA Quick Reference Tables" (2020), which credits
that paper; retrieved 2026-12-16 from
https://ergocenter.ncsu.edu/wp-content/uploads/sites/358/2025/12/RULA-Quick-Reference-Tables-2020.pdf
(the address the plan gives, under ``sites/18/2020/07/``, now answers 404).
That document holds the tables but not the angle bands; the bands are
transcribed from the same centre's RULA worksheet, "TEC-RULA-Calculator-2024.xlsx"
(sheet "RULA", version 2.0, which also cites the 1993 paper), retrieved the
same day from
https://ergocenter.ncsu.edu/wp-content/uploads/sites/358/2025/11/TEC-RULA-Calculator-2024.xlsx

Angles are in degrees. ``rula_score`` scores the bands exactly as printed:
a value scores neutral only at exactly 0. Deciding when a model's angle
counts as neutral, and when the yes/no adjustments hold, is the caller's
mapping (``measures.py``). Not scored here: muscle use and force (both 0),
legs (1: seated and supported), the upper arm's "shoulder raised" and
"arm supported or person leaning", the lower arm's "working across the
midline or out to the side", and the neck's twist and side bend.
"""

from __future__ import annotations

from easybite.values import load_defaults, number

# Table A: (upper arm score 1-6, lower arm score 1-3) -> scores for
# wrist 1 twist 1, wrist 1 twist 2, wrist 2 twist 1, ..., wrist 4 twist 2.
TABLE_A: dict[tuple[int, int], tuple[int, ...]] = {
    (1, 1): (1, 2, 2, 2, 2, 3, 3, 3), (1, 2): (2, 2, 2, 2, 3, 3, 3, 3), (1, 3): (2, 3, 3, 3, 3, 3, 4, 4),
    (2, 1): (2, 3, 3, 3, 3, 4, 4, 4), (2, 2): (3, 3, 3, 3, 3, 4, 4, 4), (2, 3): (3, 4, 4, 4, 4, 4, 5, 5),
    (3, 1): (3, 3, 4, 4, 4, 4, 5, 5), (3, 2): (3, 4, 4, 4, 4, 4, 5, 5), (3, 3): (4, 4, 4, 4, 4, 5, 5, 5),
    (4, 1): (4, 4, 4, 4, 4, 5, 5, 5), (4, 2): (4, 4, 4, 4, 4, 5, 5, 5), (4, 3): (4, 4, 4, 5, 5, 5, 6, 6),
    (5, 1): (5, 5, 5, 5, 5, 6, 6, 7), (5, 2): (5, 6, 6, 6, 6, 7, 7, 7), (5, 3): (6, 6, 6, 7, 7, 7, 7, 8),
    (6, 1): (7, 7, 7, 7, 7, 8, 8, 9), (6, 2): (8, 8, 8, 8, 8, 9, 9, 9), (6, 3): (9, 9, 9, 9, 9, 9, 9, 9),
}
# Table B: neck score 1-6 -> scores for trunk 1 legs 1, trunk 1 legs 2, trunk 2 legs 1, ..., trunk 6 legs 2.
TABLE_B: dict[int, tuple[int, ...]] = {
    1: (1, 3, 2, 3, 3, 4, 5, 5, 6, 6, 7, 7),
    2: (2, 3, 2, 3, 4, 5, 5, 5, 6, 7, 7, 7),
    3: (3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7),
    4: (5, 5, 5, 6, 6, 7, 7, 7, 7, 7, 8, 8),
    5: (7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8),
    6: (8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9),
}
# Table C: score C (1-7, then 8+) -> grand score for score D 1-6, then 7+.
TABLE_C: dict[int, tuple[int, ...]] = {
    1: (1, 2, 3, 3, 4, 5, 5),
    2: (2, 2, 3, 4, 4, 5, 5),
    3: (3, 3, 3, 4, 4, 5, 6),
    4: (3, 3, 3, 4, 5, 6, 6),
    5: (4, 4, 4, 5, 6, 7, 7),
    6: (4, 4, 5, 6, 6, 7, 7),
    7: (5, 5, 6, 6, 7, 7, 7),
    8: (5, 5, 6, 7, 7, 7, 7),
}
LEGS_SEATED = 1


def _upper_arm(deg: float) -> int:
    """20° extension to 20° flexion: 1; over 20° extension: 2; 20-45°: 2; 45-90°: 3; over 90°: 4."""
    if deg < -20:
        return 2
    if deg <= 20:
        return 1
    if deg <= 45:
        return 2
    return 3 if deg <= 90 else 4


def _lower_arm(deg: float) -> int:
    """60-100° flexion: 1; under 60° or over 100°: 2."""
    return 1 if 60 <= deg <= 100 else 2


def _wrist(deg: float) -> int:
    """0°: 1; up to 15° flexion or extension: 2; over 15°: 3."""
    if deg == 0:
        return 1
    return 2 if abs(deg) <= 15 else 3


def _neck(deg: float) -> int:
    """0-10° flexion: 1; 10-20°: 2; over 20°: 3; in extension: 4."""
    if deg < 0:
        return 4
    if deg <= 10:
        return 1
    return 2 if deg <= 20 else 3


def _trunk(deg: float) -> int:
    """0° (upright, or leaning back, supported): 1; 0-20° flexion: 2; 20-60°: 3; over 60°: 4."""
    if deg <= 0:
        return 1
    if deg <= 20:
        return 2
    return 3 if deg <= 60 else 4


def twist_end_default() -> float:
    """``[rula] wrist_twist_end_deg`` from the packaged defaults."""
    return number(load_defaults(), "rula", "wrist_twist_end_deg", least="positive")


def rula_score(upper_arm_deg, lower_arm_deg, wrist_deg, wrist_side_deg, forearm_rotation_deg,
               neck_deg, trunk_deg, *, shoulder_abducted: bool, trunk_twisted: bool, trunk_side_bent: bool,
               twist_end_deg: float | None = None) -> int:
    """RULA grand score (1-7) of one posture, legs seated and supported, no muscle-use or force additions.

    ``upper_arm_deg`` is flexion (negative: extension), ``lower_arm_deg``
    elbow flexion, ``wrist_deg`` wrist flexion or extension (either sign),
    ``wrist_side_deg`` deviation toward either side (any non-zero value adds
    1), ``forearm_rotation_deg`` the twist from mid-range (at or beyond
    ``twist_end_deg`` either way it is "at or near the end of the range";
    ``None`` reads ``[rula] wrist_twist_end_deg``), ``neck_deg`` neck
    flexion (negative: extension), ``trunk_deg`` trunk flexion.
    """
    if twist_end_deg is None:
        twist_end_deg = twist_end_default()
    upper = min(_upper_arm(upper_arm_deg) + int(shoulder_abducted), 6)
    lower = _lower_arm(lower_arm_deg)
    wrist = min(_wrist(wrist_deg) + int(wrist_side_deg != 0), 4)
    twist = 2 if abs(forearm_rotation_deg) >= twist_end_deg else 1
    score_a = TABLE_A[(upper, lower)][2 * (wrist - 1) + (twist - 1)]
    neck = _neck(neck_deg)
    trunk = min(_trunk(trunk_deg) + int(trunk_twisted) + int(trunk_side_bent), 6)
    score_b = TABLE_B[neck][2 * (trunk - 1) + (LEGS_SEATED - 1)]
    return TABLE_C[min(score_a, 8)][min(score_b, 7) - 1]
