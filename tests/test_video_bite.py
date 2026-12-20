"""The bite: the synthetic clip's instants, food point and scoop point come back; the carry's fingers; refusals."""

from __future__ import annotations

import numpy as np
import pytest

from easybite.pose import pose_matrix
from easybite.values import ConfigError
from easybite.video.bite import find_bite
from video_fixtures import Q, defaults, facts, sim, times, track_parts  # noqa: F401  (fixtures)
from video_standins import KNOWN_POSE, parts_of, parts_of_resting_arm, synthetic_raw


def _lowest_point(sim, Q, food_point_palm_m, scoop, edge_x) -> float:
    """The lowest height over the table (world x beyond ``edge_x``) of the food point, the palm slab's corner
    spheres and five spheres along the forearm over ``Q``; the scoop point always counts."""
    heights = [scoop[2]]
    for q in Q:
        sim.set_q(q)
        palm, frame = sim.site_pos("palm"), sim.site_mat("palm")
        elbow, wrist = sim.site_pos("elbow"), sim.site_pos("wrist")
        spheres = [(palm + frame @ food_point_palm_m, 0.0)]
        spheres += [(palm + frame @ c, sim.hand.palm_sphere_radius) for c in sim.hand.palm_spheres]
        spheres += [(elbow + k / 4 * (wrist - elbow), sim.dims.forearm_radius) for k in range(5)]
        heights += [p[2] - r for p, r in spheres if p[0] > edge_x]
    return float(min(heights))


def test_the_known_bite_is_found(sim, track_parts, facts, defaults):          # facts from synthetic_movement
    b = find_bite(sim, *track_parts, defaults)
    assert abs(b.mouth_time_s - facts["mouth_time_s"]) <= 1 / 30 + 1e-9
    assert abs(b.load_time_s - facts["load_time_s"]) <= 1 / 30 + 1e-9
    np.testing.assert_allclose(b.scoop_point_m, facts["scoop_point_m"], atol=0.003)
    edge_x = sim.dims.trunk_half_depth + defaults["scene"]["edge_distance_cm"].value / 100
    lowest = _lowest_point(sim, track_parts[0].Q, b.food_point_palm_m, b.scoop_point_m, edge_x)
    assert b.table_height_m == pytest.approx(lowest - 0.010, abs=1e-12)
    assert b.edge_distance_m == pytest.approx(defaults["scene"]["edge_distance_cm"].value / 100)
    sim.set_pose(KNOWN_POSE)
    known = pose_matrix(KNOWN_POSE)[:3, :3] @ sim.utensil.working_point + pose_matrix(KNOWN_POSE)[:3, 3]
    np.testing.assert_allclose(b.food_point_palm_m, known, atol=0.003)
    assert b.phases[0] == "load" and b.phases[-1] == "return" and set(b.phases) == {"load", "carry", "mouth", "return"}


def test_moving_an_instant_moves_the_bite(sim, track_parts, defaults):
    a = find_bite(sim, *track_parts, defaults)
    b = find_bite(sim, *track_parts, defaults, mouth_time_s=a.mouth_time_s - 0.3)
    assert not np.allclose(a.food_point_palm_m, b.food_point_palm_m)
    assert not np.allclose(a.scoop_point_m, b.scoop_point_m)


def test_fingers_are_taken_over_the_carry_only(sim, times, Q, defaults):
    # A flat hand except between the scoop and the mouth.
    parts = parts_of(synthetic_raw(sim, times, Q, open_hand_outside=(1.3, 2.8)))
    b = find_bite(sim, *parts, defaults)
    np.testing.assert_allclose(b.hand_posture["ring"], [25.9, 67.9, 23.9], atol=1.0)


def test_a_clip_without_a_bite_is_refused(sim, defaults):                     # Review Focus 1
    parts = parts_of_resting_arm(sim)                                         # every posture the all-zero one
    with pytest.raises(ConfigError, match="No bite was found"):
        find_bite(sim, *parts, defaults)


@pytest.mark.parametrize("kw, words", [                                       # Review Focus 2
    ({"mouth_time_s": 99.0}, "must be between"),
    ({"load_time_s": 4.0}, "before the mouth window"),
])
def test_bad_instants_are_refused(sim, track_parts, defaults, kw, words):
    with pytest.raises(ConfigError, match=words):
        find_bite(sim, *track_parts, defaults, **kw)


def test_a_clip_that_starts_at_the_mouth_is_refused(sim, track_parts, defaults):
    # The mouth window starts before the clip's first instant: no time before the clip's start is named (M2).
    with pytest.raises(ConfigError, match=r"^The clip starts at the mouth: the mouth instant \(0\.07 s\) is within "
                                          r"0\.15 s of the clip's first tracked instant \(0\.00 s\), so there is no "
                                          r"time before it to pick up the food\.$"):
        find_bite(sim, *track_parts, defaults, mouth_time_s=0.05)
