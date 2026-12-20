"""The bite: the synthetic clip's instants, food point and scoop point come back; the carry's fingers; refusals."""

from __future__ import annotations

import numpy as np
import pytest

from easybite.pose import pose_matrix
from easybite.values import ConfigError
from easybite.video.bite import find_bite
from video_fixtures import Q, defaults, facts, sim, times, track_parts  # noqa: F401  (fixtures)
from video_standins import KNOWN_POSE, parts_of, parts_of_resting_arm, synthetic_raw


def _lowest_point(sim, Q, food_point_palm_m) -> float:
    """The lowest height the food point, the palm slab's corner spheres or the forearm's ends reach over ``Q``."""
    lowest = np.inf
    for q in Q:
        sim.set_q(q)
        palm, frame = sim.site_pos("palm"), sim.site_mat("palm")
        food = palm + frame @ food_point_palm_m
        corners = [palm + frame @ c for c in sim.hand.palm_spheres]
        lowest = min(lowest, food[2], min(c[2] for c in corners) - sim.hand.palm_sphere_radius,
                     sim.site_pos("elbow")[2] - sim.dims.forearm_radius,
                     sim.site_pos("wrist")[2] - sim.dims.forearm_radius)
    return float(lowest)


def test_the_known_bite_is_found(sim, track_parts, facts, defaults):          # facts from synthetic_movement
    b = find_bite(sim, *track_parts, defaults)
    assert abs(b.mouth_time_s - facts["mouth_time_s"]) <= 1 / 30 + 1e-9
    assert abs(b.load_time_s - facts["load_time_s"]) <= 1 / 30 + 1e-9
    np.testing.assert_allclose(b.scoop_point_m, facts["scoop_point_m"], atol=0.003)
    assert b.table_height_m == pytest.approx(_lowest_point(sim, track_parts[0].Q, b.food_point_palm_m) - 0.010,
                                             abs=1e-12)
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
    with pytest.raises(ConfigError, match=r"^The clip starts at the mouth: .* which starts at -0\.08 s"):
        find_bite(sim, *track_parts, defaults, mouth_time_s=0.05)
