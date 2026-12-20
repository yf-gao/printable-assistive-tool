"""The tracker's 127-joint skeleton read as easybite's named landmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from easybite.video.io import read_landmarks
from easybite.video.mhr import MHR_JOINTS, rawtrack_from_mhr
from easybite.video.types import LANDMARKS

DATA = Path(__file__).resolve().parent / "data" / "video"
# The tracker's joint names in index order, saved from Task 1's gate run (its npz's joint_names).
MHR_NAMES = (DATA / "mhr_joint_names.txt").read_text(encoding="utf-8").split()


def test_the_indices_name_the_tracker_s_joints():
    assert len(MHR_NAMES) == 127
    for name, index in MHR_JOINTS.items():
        assert MHR_NAMES[index] == name, name


def test_landmarks_take_the_named_joints():
    jc = np.arange(2 * 127 * 3, dtype=float).reshape(2, 127, 3)
    raw = rawtrack_from_mhr(jc, np.array([0.0, 1 / 30]), np.array([True, True]), 1.5, {})
    assert set(raw.joints) == set(LANDMARKS)
    np.testing.assert_array_equal(raw.joints["wrist_right"], jc[:, MHR_JOINTS["r_wrist"]])
    np.testing.assert_array_equal(raw.joints["mouth"], jc[:, MHR_JOINTS["c_teeth"]])
    np.testing.assert_array_equal(raw.joints["little_mcp_left"], jc[:, MHR_JOINTS["l_pinky1"]])
    np.testing.assert_array_equal(raw.joints["thumb_tip_right"], jc[:, MHR_JOINTS["r_thumb_null"]])
    np.testing.assert_array_equal(raw.joints["shoulder_left"], jc[:, MHR_JOINTS["l_uparm"]])


def test_a_frame_without_a_person_has_no_landmarks():
    jc = np.ones((3, 127, 3))
    raw = rawtrack_from_mhr(jc, np.array([0.0, 0.1, 0.2]), np.array([True, False, True]), 1.5, {})
    assert np.isnan(raw.joints["head"][1]).all() and not np.isnan(raw.joints["head"][[0, 2]]).any()


def test_the_committed_landmarks_of_the_test_clip():
    raw = read_landmarks(DATA / "eating_test_landmarks.json")
    assert raw.times_s.shape == (222,) and raw.detected.all() and raw.stature_m > 1.0
    assert raw.metadata["filename"] == "Eating-test.mp4" and raw.metadata["coverage"] == 1.0
