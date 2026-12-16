from dataclasses import astuple, replace

import numpy as np
import pytest

from easybite.pose import Pose, pose_from_matrix, pose_matrix, shifted

Z = Pose(0, 0, 0, 0, 0, 0)
def x_axis(p): return pose_matrix(p)[:3, 0]
def test_zero_pose_points_toward_thumb_with_up_at_back_of_hand():
    T = pose_matrix(Z)
    assert np.allclose(T[:3, 0], [0, 0, 1]) and np.allclose(T[:3, 2], [0, -1, 0])
def test_swing_90_points_toward_fingers():
    assert np.allclose(x_axis(replace(Z, swing_toward_fingers_deg=90)), [1, 0, 0], atol=1e-9)
def test_tilt_up_90_points_out_of_back_of_hand():
    assert np.allclose(x_axis(replace(Z, tilt_up_deg=90)), [0, -1, 0], atol=1e-9)
def test_roll_keeps_the_handle_direction():
    assert np.allclose(x_axis(replace(Z, roll_deg=70)), [0, 0, 1])
def test_offsets_are_millimetres():
    assert np.allclose(pose_matrix(Pose(10, 20, 30, 0, 0, 0))[:3, 3], [0.010, 0.020, 0.030])
def test_matrix_is_a_rotation():
    R = pose_matrix(Pose(3, 9, -4, 35, -20, 50))[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1)
def test_round_trip():
    p = Pose(3, 9, -4, 35, -20, 50)
    assert astuple(pose_from_matrix(pose_matrix(p))) == pytest.approx(astuple(p))
def test_shifted():
    assert shifted(Z, "roll_deg", 5).roll_deg == 5
