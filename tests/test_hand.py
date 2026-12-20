import numpy as np
import pytest

from easybite.hand import FINGERS, hand_mesh, hand_shape, palm_mesh
from easybite.values import ConfigError, Sourced, load_defaults

D = load_defaults(); HL = 0.108 * 1.70


def test_palm_skin_is_the_plane_y_zero():
    m = palm_mesh(hand_shape(HL, "flat", D))
    assert m.bounds[1][1] == pytest.approx(0.0, abs=1e-4)
    assert m.bounds[0][1] == pytest.approx(-0.15 * HL, abs=1e-4)
    assert m.bounds[1][0] - m.bounds[0][0] == pytest.approx(0.56 * HL, abs=1e-4)


def test_flat_fingers_point_forward():
    s = hand_shape(HL, "flat", D)
    tip = next(c for c in s.capsules if c.name == "middle_distal").p1
    assert tip[0] == pytest.approx(0.28 * HL + (0.266 + 0.170 + 0.108) * HL, rel=1e-3)
    assert abs(tip[1] + 0.075 * HL) < 0.02 * HL       # level with the middle of the slab


def test_curled_fingers_come_out_of_the_palm():
    flat = hand_shape(HL, "flat", D); rel = hand_shape(HL, "relaxed", D); grip = hand_shape(HL, "gripping", D)
    t = lambda s: next(c for c in s.capsules if c.name == "index_distal").p1
    assert t(flat)[1] < t(rel)[1] < t(grip)[1] or t(grip)[0] < t(rel)[0] < t(flat)[0]
    assert t(rel)[1] > 0                                 # fingertip is on the palm side


def test_index_is_on_the_thumb_side():
    s = hand_shape(HL, "flat", D)
    z = lambda n: next(c for c in s.capsules if c.name == n).p0[2]
    assert z("index_proximal") > z("middle_proximal") > z("ring_proximal") > z("little_proximal")
    assert z("thumb_metacarpal") >= 0.2 * HL


def test_fifteen_capsules():
    assert len(hand_shape(HL, "relaxed", D).capsules) == 15


def test_custom_posture():
    s = hand_shape(HL, {"fingers": [90, 0, 0], "thumb": [0, 0, 0, 0]}, D)
    tip = next(c for c in s.capsules if c.name == "middle_distal").p1
    assert tip[1] > 0.4 * HL                             # fingers stick straight out of the palm


def test_unknown_posture():
    with pytest.raises(ConfigError, match="hand_posture"): hand_shape(HL, "claw", D)


def test_hand_mesh_is_one_closed_body():
    m = hand_mesh(hand_shape(HL, "relaxed", D))
    assert m.is_watertight and m.body_count == 1


# Beyond the brief: the posture forms condition.apply_conditions produces, bad postures,
# and the thumb geometry stated in hand.py's docstring.

def _capsule(s, name):
    return next(c for c in s.capsules if c.name == name)


def test_posture_given_as_sourced_tuples_matches_the_named_posture():
    named = hand_shape(HL, "relaxed", D)
    table = {"fingers": Sourced((30.0, 40.0, 20.0), "user"), "thumb": Sourced((30.0, 10.0, 15.0, 10.0), "user")}
    custom = hand_shape(HL, table, D)
    for a, b in zip(named.capsules, custom.capsules):
        assert a.name == b.name
        np.testing.assert_allclose(a.p1, b.p1)


@pytest.mark.parametrize("posture", [
    {"fingers": [0, 0, 0]},                                    # thumb missing
    {"fingers": [0, 0], "thumb": [0, 0, 0, 0]},                # wrong length
    {"fingers": [0, 0, 0], "thumb": [0, 0, 0, "x"]},           # not a number
    {"fingers": [0, 0, True], "thumb": [0, 0, 0, 0]},          # bool is not a number
    {"fingers": [0, 0, float("nan")], "thumb": [0, 0, 0, 0]},  # not finite
    {"fingers": [0, 0, 0], "thumb": [0, 0, 0, 0], "wrist": [0]},
    42,
])
def test_bad_posture_names_hand_posture(posture):
    with pytest.raises(ConfigError, match="hand_posture"):
        hand_shape(HL, posture, D)


def test_wrist_and_centre_of_mass():
    s = hand_shape(HL, "relaxed", D)
    np.testing.assert_allclose(s.wrist_in_palm, [-0.28 * HL, -0.075 * HL, 0.0])
    np.testing.assert_allclose(s.com_in_palm, [(-0.28 + 0.506) * HL, -0.075 * HL, 0.0])


def test_thumb_at_zero_lies_alongside_the_index_finger():
    s = hand_shape(HL, "flat", D)
    meta = _capsule(s, "thumb_metacarpal")
    np.testing.assert_allclose(meta.p0, [-0.28 * HL + 0.20 * HL, -0.075 * HL, 0.22 * HL])
    tip = _capsule(s, "thumb_distal").p1
    np.testing.assert_allclose(tip, meta.p0 + [(0.251 + 0.196 + 0.158) * HL, 0, 0])


def test_thumb_abduction_swings_away_from_the_fingers_and_flexion_across_the_palm():
    base = _capsule(hand_shape(HL, "flat", D), "thumb_distal").p1
    abducted = _capsule(hand_shape(HL, {"fingers": [0, 0, 0], "thumb": [45, 0, 0, 0]}, D), "thumb_distal").p1
    flexed = _capsule(hand_shape(HL, {"fingers": [0, 0, 0], "thumb": [0, 45, 0, 0]}, D), "thumb_distal").p1
    assert abducted[2] > base[2] and abducted[1] == pytest.approx(base[1])
    assert flexed[1] > base[1] and flexed[2] == pytest.approx(base[2])


# Per-finger postures (the video feature measures each finger on its own).

PER = {"index": [38.8, 37.1, 13.2], "middle": [41.9, 60.7, 19.8], "ring": [25.9, 67.9, 23.9],
       "little": [4.0, 56.7, 31.5], "thumb": [14.1, 27.4, -3.8, 7.2]}


def test_four_equal_fingers_equal_the_shared_form():
    shared = {"fingers": [30, 40, 20], "thumb": [30, 10, 15, 10]}
    per = {**{f: [30, 40, 20] for f in FINGERS}, "thumb": [30, 10, 15, 10]}
    a, b = hand_shape(0.18, shared, D), hand_shape(0.18, per, D)
    assert all(np.array_equal(x.p1, y.p1) and x.name == y.name for x, y in zip(a.capsules, b.capsules))
    assert hand_mesh(a).vertices.tobytes() == hand_mesh(b).vertices.tobytes()


def test_each_finger_takes_its_own_angles():
    shape = hand_shape(0.18, PER, D)
    tips = {c.name: c.p1 for c in shape.capsules}
    assert tips["little_proximal"][1] < tips["index_proximal"][1]     # 4 deg of MCP bend against 38.8
    assert hand_mesh(shape).is_watertight


@pytest.mark.parametrize("table, words", [
    ({**PER, "fingers": [30, 40, 20]}, "fingers"),                    # both forms
    ({k: v for k, v in PER.items() if k != "ring"}, "ring"),          # a finger missing
    ({**PER, "index": [140, 0, 0]}, "135"),                           # out of range
])
def test_bad_per_finger_tables_are_refused(table, words):
    with pytest.raises(ConfigError, match=words):
        hand_shape(0.18, table, D)


def test_the_shared_form_has_no_new_range_check():
    hand_shape(0.18, {"fingers": [150, 0, 0], "thumb": [0, 0, 0, 0]}, D)   # accepted today, so still accepted
