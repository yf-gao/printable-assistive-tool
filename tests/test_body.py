import math
import warnings

import numpy as np
import pytest

from conftest import Q, build
from easybite.condition import JOINTS
from easybite.person import Person, body_dims
from easybite.values import load_defaults

sim = build(conditions=["healthy"], person=Person(170, 65))
D = body_dims(Person(170, 65), load_defaults())
UA, FA, TL = D.upper_arm, D.forearm, D.trunk_length


def P(name, **angles_deg):
    """World position of site ``name`` with the named joints set (degrees), the rest at zero."""
    return sim.site_pos_at(Q(**angles_deg), name)


def palm_axes(**angles_deg):
    """Palm frame axes in world (columns: toward fingers, out of palm, toward thumb)."""
    sim.set_q(Q(**angles_deg))
    return sim.site_mat("palm")


def sum_of_body_masses(s):
    return float(np.sum(s.model.body_mass))


sh = P("shoulder")


def test_joints_and_ranges_are_radians():
    names = [sim.model.joint(i).name for i in range(sim.model.njnt)]
    assert tuple(names) == JOINTS
    assert sim.hi[JOINTS.index("elbow_bend")] == pytest.approx(math.radians(150))
    assert sim.model.jnt_range[JOINTS.index("elbow_bend")][1] == pytest.approx(math.radians(150))

def test_arm_hangs_down_at_neutral_zero():
    assert P("elbow") == pytest.approx(sh + [0, 0, -UA], abs=1e-6)
def test_lift_in_forward_plane():
    assert P("elbow", shoulder_plane=90, shoulder_lift=90) == pytest.approx(sh + [UA, 0, 0], abs=1e-6)
def test_lift_out_to_the_side_is_minus_y():
    assert P("elbow", shoulder_plane=0, shoulder_lift=90) == pytest.approx(sh + [0, -UA, 0], abs=1e-6)
def test_elbow_bend_brings_forearm_forward():
    assert P("wrist", elbow_bend=90) == pytest.approx(P("elbow", elbow_bend=90) + [FA, 0, 0], abs=1e-6)
def test_inward_rotation_swings_forearm_across_the_body():
    assert P("wrist", elbow_bend=90, shoulder_rotation=90) == pytest.approx(P("elbow") + [0, FA, 0], abs=1e-6)
def test_palm_faces_inward_with_thumb_up_at_zero_forearm_rotation():
    R = palm_axes(elbow_bend=90)                       # columns: toward fingers, out of palm, toward thumb
    assert R[:, 0] == pytest.approx([1, 0, 0], abs=1e-6)
    assert R[:, 1] == pytest.approx([0, 1, 0], abs=1e-6)
    assert R[:, 2] == pytest.approx([0, 0, 1], abs=1e-6)
def test_forearm_rotation_turns_palm_down():
    assert palm_axes(elbow_bend=90, forearm_rotation=90)[:, 1] == pytest.approx([0, 0, -1], abs=1e-6)
def test_wrist_bend_moves_fingers_toward_the_palm_side():
    assert palm_axes(elbow_bend=90, wrist_bend=90)[:, 0] == pytest.approx([0, 1, 0], abs=1e-6)
def test_wrist_side_moves_fingers_toward_the_little_finger():
    assert palm_axes(elbow_bend=90, wrist_side=90)[:, 0] == pytest.approx([0, 0, -1], abs=1e-6)
def test_trunk_lean_moves_shoulder_forward():
    assert P("shoulder", trunk_lean_forward=30)[0] - sh[0] == pytest.approx(TL * math.sin(math.radians(30)), abs=1e-6)
def test_trunk_side_lean_is_toward_the_eating_arm():
    assert P("shoulder", trunk_lean_side=20)[1] < sh[1]
def test_neck_bend_lowers_the_mouth():
    assert P("mouth", neck_bend=30)[2] < P("mouth")[2]
def test_mouth_faces_forward():
    assert sim.mouth(sim.neutral_q() * 0)[1] == pytest.approx([1, 0, 0], abs=1e-6)
def test_shoulder_position():
    assert sh == pytest.approx([0, -0.129 * 1.70, 0.45 + (0.045 + 0.288) * 1.70], abs=1e-6)
def test_total_mass():
    assert sum_of_body_masses(sim) == pytest.approx((0.497 + 0.081 + 0.028 + 0.016 + 0.006) * 65 + 0.035, rel=1e-3)
def test_locked_joint_has_equal_bounds():
    s = build(conditions=["wrist-fixed-straight"]); i = JOINTS.index("wrist_bend")
    assert s.lo[i] == s.hi[i] == 0.0 and not s.free[i]


# --- checks added in review ---------------------------------------------------

def test_trunk_tops_out_at_the_shoulder_line():
    frame = sim.frame(Q())
    trunk = [g for g in sim.visual_geoms() if g.name.startswith("trunk/")]
    assert len(trunk) == 3
    for g in trunk:
        radius, half_length = g.size
        pos, R = frame[g.name]
        top = pos[2] + abs(R[2, 2]) * half_length + radius
        assert top == pytest.approx(sh[2], abs=1e-9)


def test_add_body_reads_radians_on_a_fresh_spec():
    import mujoco

    from easybite.body import add_body
    from easybite.condition import apply_conditions
    from easybite.hand import hand_shape

    defaults = load_defaults()
    spec = mujoco.MjSpec()
    add_body(spec, D, apply_conditions(defaults, []), hand_shape(D.hand_length, "relaxed", defaults), 0.45)
    with warnings.catch_warnings():                      # the hanging arm's gimbal, see build_sim
        warnings.filterwarnings("ignore", message="Inertia matrix is too close to singular")
        model = spec.compile()
    assert model.jnt_range[JOINTS.index("elbow_bend")][1] == pytest.approx(math.radians(150))
