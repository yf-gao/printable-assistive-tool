"""The tracker's skeleton as easybite's named landmarks.

SAM 3D Body fits Meta's MHR body model, whose skeleton has 127 joints (the
names of ``mhr_model.pt``'s ``character_torch.skeleton.joint_names``). This
module picks the joints that easybite's landmarks (``types.LANDMARKS``) are:

- ``spine_base`` and ``spine_top`` are ``c_spine0`` and ``c_spine3``;
  ``neck``, ``head`` and ``mouth`` are ``c_neck``, ``c_head`` and
  ``c_teeth``;
- on each side, ``shoulder``, ``elbow`` and ``wrist`` are ``uparm``,
  ``lowarm`` and ``wrist``;
- each finger's ``mcp``, ``pip``, ``dip`` and ``tip`` are its joints 1, 2,
  3 and ``null`` (the tracker calls the little finger ``pinky``);
- the thumb's ``cmc``, ``mcp``, ``ip`` and ``tip`` are ``thumb1``,
  ``thumb2``, ``thumb3`` and ``thumb_null``, its second to fifth joints, as
  the motion spike measured the thumb.

Positions stay in the tracker's camera frame and scale (metres of its fitted
body). The indices are constants here: nothing is read from the tracker or
from its output files.
"""

from __future__ import annotations

import numpy as np

from easybite.hand import FINGERS
from easybite.video.types import FINGER_POINTS, LANDMARKS, THUMB_POINTS, RawTrack

# The number of joints in the tracker's skeleton.
MHR_JOINT_COUNT = 127

# The tracker's joint names this module uses -> their index in its 127-joint skeleton.
MHR_JOINTS: dict[str, int] = {
    "c_spine0": 34, "c_spine3": 37, "c_neck": 110, "c_head": 113, "c_teeth": 115,
    # The right arm and hand.
    "r_uparm": 39, "r_lowarm": 40, "r_wrist": 42,
    "r_pinky1": 44, "r_pinky2": 45, "r_pinky3": 46, "r_pinky_null": 47,
    "r_ring1": 48, "r_ring2": 49, "r_ring3": 50, "r_ring_null": 51,
    "r_middle1": 52, "r_middle2": 53, "r_middle3": 54, "r_middle_null": 55,
    "r_index1": 56, "r_index2": 57, "r_index3": 58, "r_index_null": 59,
    "r_thumb1": 61, "r_thumb2": 62, "r_thumb3": 63, "r_thumb_null": 64,
    # The left arm and hand.
    "l_uparm": 75, "l_lowarm": 76, "l_wrist": 78,
    "l_pinky1": 80, "l_pinky2": 81, "l_pinky3": 82, "l_pinky_null": 83,
    "l_ring1": 84, "l_ring2": 85, "l_ring3": 86, "l_ring_null": 87,
    "l_middle1": 88, "l_middle2": 89, "l_middle3": 90, "l_middle_null": 91,
    "l_index1": 92, "l_index2": 93, "l_index3": 94, "l_index_null": 95,
    "l_thumb1": 97, "l_thumb2": 98, "l_thumb3": 99, "l_thumb_null": 100,
}

_FINGER_JOINT = {"mcp": "1", "pip": "2", "dip": "3", "tip": "_null"}
_THUMB_JOINT = {"cmc": "1", "mcp": "2", "ip": "3", "tip": "_null"}
_TRACKER_FINGER = {"index": "index", "middle": "middle", "ring": "ring", "little": "pinky"}


def _landmark_joints() -> dict[str, str]:
    """Each landmark -> the tracker's joint name it is."""
    out = {"spine_base": "c_spine0", "spine_top": "c_spine3", "neck": "c_neck", "head": "c_head",
           "mouth": "c_teeth"}
    for side in ("right", "left"):
        s = side[0]
        out[f"shoulder_{side}"] = f"{s}_uparm"
        out[f"elbow_{side}"] = f"{s}_lowarm"
        out[f"wrist_{side}"] = f"{s}_wrist"
        for finger in FINGERS:
            for point in FINGER_POINTS:
                out[f"{finger}_{point}_{side}"] = f"{s}_{_TRACKER_FINGER[finger]}{_FINGER_JOINT[point]}"
        for point in THUMB_POINTS:
            out[f"thumb_{point}_{side}"] = f"{s}_thumb{_THUMB_JOINT[point]}"
    return {name: out[name] for name in LANDMARKS}


# Each landmark -> the tracker's joint name it is, in LANDMARKS order.
LANDMARK_JOINTS: dict[str, str] = _landmark_joints()


def rawtrack_from_mhr(joint_coords: np.ndarray, times_s, detected, stature_m: float, metadata: dict,
                      camera_drift_deg: dict | None = None) -> RawTrack:
    """The landmarks of the tracker's joints ``joint_coords`` (T, 127, 3) on frames at ``times_s`` (T,).

    Frames where ``detected`` (T,) is false get NaN landmarks. The positions
    are copied as float64 in the tracker's camera frame and scale.
    """
    jc = np.asarray(joint_coords, dtype=float)
    times = np.array(times_s, dtype=float)
    found = np.array(detected, dtype=bool)
    if jc.ndim != 3 or jc.shape[1:] != (MHR_JOINT_COUNT, 3):
        raise ValueError(f"the tracker's joints must be (T, {MHR_JOINT_COUNT}, 3), got {jc.shape}")
    if times.shape != (len(jc),) or found.shape != (len(jc),):
        raise ValueError(f"times {times.shape} and detected {found.shape} must each have one entry per frame "
                         f"({len(jc)})")
    joints = {}
    for name, joint in LANDMARK_JOINTS.items():
        a = jc[:, MHR_JOINTS[joint]].copy()
        a[~found] = np.nan
        joints[name] = a
    drift = None if camera_drift_deg is None else {k: float(v) for k, v in camera_drift_deg.items()}
    return RawTrack(times_s=times, detected=found, joints=joints, stature_m=float(stature_m),
                    camera_drift_deg=drift, metadata=dict(metadata))
