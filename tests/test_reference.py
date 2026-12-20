import json

import numpy as np
import pytest
import trimesh

from conftest import TEST_POSE, variant
from easybite.evaluate import RunConfig, build
from easybite.hand import hand_mesh
from easybite.person import Person
from easybite.pose import pose_matrix
from easybite.reference import export_reference
from easybite.utensil import example_utensil
from easybite.values import NOTICE, TABLE_REST_NOTE

FILES = ("hand.stl", "utensil.stl", "reference.stl", "pose.json", "README.txt")


def closest_point(mesh: trimesh.Trimesh, p: np.ndarray) -> np.ndarray:
    """The point of ``mesh``'s surface nearest to ``p`` (checking every triangle; needs no spatial index)."""
    points = trimesh.triangles.closest_point(mesh.triangles, np.tile(p, (len(mesh.triangles), 1)))
    return points[np.argmin(np.linalg.norm(points - p, axis=1))]


def length(mesh: trimesh.Trimesh) -> float:
    """The largest distance between two points of ``mesh``, whatever way it is turned."""
    v = mesh.convex_hull.vertices
    return float(np.linalg.norm(v[:, None] - v[None], axis=-1).max())


def test_files_written(tmp_path):
    paths = export_reference(tmp_path, RunConfig(), TEST_POSE)
    assert {p.name for p in paths} == set(FILES)
    assert all(p.parent == tmp_path and p.is_file() for p in paths)


def test_folder_is_created(tmp_path):
    paths = export_reference(tmp_path / "a" / "b", RunConfig(), TEST_POSE)
    assert all(p.is_file() for p in paths)


def test_millimetres_and_palm_frame(tmp_path):
    export_reference(tmp_path, RunConfig(), TEST_POSE)
    hand = trimesh.load(tmp_path / "hand.stl"); ut = trimesh.load(tmp_path / "utensil.stl")
    assert 150 < hand.extents.max() < 260 and 170 < length(ut) < 190
    seat = closest_point(ut, np.array([0.0, 15.0, 20.0])); assert np.linalg.norm(seat - [0, 15, 20]) < 6
    placed = example_utensil("spoon").mesh.copy(); placed.apply_transform(pose_matrix(TEST_POSE))
    assert ut.bounds == pytest.approx(placed.bounds * 1000.0, abs=1e-3)
    # The palm skin is the plane y = 0 and the palm centre the origin.
    assert closest_point(hand, np.array([0.0, 5.0, 0.0])) == pytest.approx([0, 0, 0], abs=0.5)


def test_meshes_are_closed_bodies(tmp_path):
    export_reference(tmp_path, RunConfig(), TEST_POSE)
    for name in ("hand.stl", "utensil.stl"):
        m = trimesh.load(tmp_path / name)
        assert m.is_watertight and m.volume > 0, name


def test_hand_is_the_simulated_hand(tmp_path):
    cfg = RunConfig(person=Person(height_cm=185.0, weight_kg=80.0), conditions=("healthy",),
                    overrides=(("hand_posture", "gripping"),))
    export_reference(tmp_path, cfg, TEST_POSE)
    exported = trimesh.load(tmp_path / "hand.stl")
    simulated = hand_mesh(build(cfg).hand)
    assert exported.bounds == pytest.approx(simulated.bounds * 1000.0, abs=1e-3)
    assert exported.volume == pytest.approx(simulated.volume * 1e9, rel=1e-6)


def test_reference_holds_both_bodies_unmerged(tmp_path):
    export_reference(tmp_path, RunConfig(), TEST_POSE)
    hand, ut, both = (trimesh.load(tmp_path / n) for n in ("hand.stl", "utensil.stl", "reference.stl"))
    assert len(both.faces) == len(hand.faces) + len(ut.faces)
    bodies = both.split(only_watertight=False)
    assert len(bodies) == len(hand.split(only_watertight=False)) + len(ut.split(only_watertight=False))
    assert both.bounds[0] == pytest.approx(np.minimum(hand.bounds[0], ut.bounds[0]), abs=1e-3)
    assert both.bounds[1] == pytest.approx(np.maximum(hand.bounds[1], ut.bounds[1]), abs=1e-3)


def test_pose_json(tmp_path):
    export_reference(tmp_path, RunConfig(conditions=("stiff-elbow",)), TEST_POSE)
    d = json.loads((tmp_path / "pose.json").read_text())
    assert d["pose"]["out_of_palm_mm"] == 15 and d["conditions"] == ["stiff-elbow"] and d["notice"] == NOTICE and d["units"] == "mm"
    assert d["pose"] == {"toward_fingers_mm": 0, "out_of_palm_mm": 15, "toward_thumb_mm": 20,
                         "swing_toward_fingers_deg": 20, "tilt_up_deg": 0, "roll_deg": 0}
    assert d["arm"] == "right" and d["person"] == {"height_cm": 170.0, "weight_kg": 65.0, "arm": "right"}
    assert d["label"] == "pose" and d["utensil"] == {"name": "spoon", "kind": "spoon"}
    assert d["hand_posture"] == {"name": "relaxed", "fingers_deg": [30, 40, 20], "thumb_deg": [30, 10, 15, 10]}
    assert d["notes"] == []


def test_pose_json_custom_posture_label_and_note(tmp_path):
    cfg = RunConfig(conditions=("weak-shoulder",),
                    overrides=(("hand_posture", {"fingers": [10, 20, 30], "thumb": [1, 2, 3, 4]}),))
    export_reference(tmp_path, cfg, TEST_POSE, label="B")
    d = json.loads((tmp_path / "pose.json").read_text())
    assert d["hand_posture"] == {"name": None, "fingers_deg": [10, 20, 30], "thumb_deg": [1, 2, 3, 4]}
    assert d["label"] == "B" and d["notes"] == [TABLE_REST_NOTE]
    readme = (tmp_path / "README.txt").read_text()
    assert TABLE_REST_NOTE in readme and "B" in readme


def test_left_arm_is_mirrored(tmp_path):
    export_reference(tmp_path / "r", RunConfig(), TEST_POSE); export_reference(tmp_path / "l", RunConfig(person=Person(arm="left")), TEST_POSE)
    r = trimesh.load(tmp_path / "r" / "hand.stl"); l = trimesh.load(tmp_path / "l" / "hand.stl")
    assert r.bounds[1][2] == pytest.approx(-l.bounds[0][2], abs=1e-3) and l.volume > 0
    for name in ("hand.stl", "utensil.stl", "reference.stl"):
        right = trimesh.load(tmp_path / "r" / name); left = trimesh.load(tmp_path / "l" / name)
        assert left.bounds[:, :2] == pytest.approx(right.bounds[:, :2], abs=1e-3), name
        assert left.bounds[:, 2] == pytest.approx(-right.bounds[::-1, 2], abs=1e-3), name
        assert left.volume == pytest.approx(right.volume, rel=1e-6) and left.volume > 0, name
        if name != "reference.stl":
            assert left.is_watertight, name
    ut = trimesh.load(tmp_path / "l" / "utensil.stl")
    assert np.linalg.norm(closest_point(ut, np.array([0.0, 15.0, -20.0])) - [0, 15, -20]) < 6
    d = json.loads((tmp_path / "l" / "pose.json").read_text())
    assert d["arm"] == "left" and d["person"]["arm"] == "left"
    assert d["mirrored"] is True and json.loads((tmp_path / "r" / "pose.json").read_text())["mirrored"] is False
    assert d["pose"]["toward_thumb_mm"] == 20
    assert "left" in (tmp_path / "l" / "README.txt").read_text()


def test_same_export_gives_the_same_bytes(tmp_path):
    export_reference(tmp_path / "1", RunConfig(), TEST_POSE)
    export_reference(tmp_path / "2", RunConfig(), TEST_POSE)
    for name in FILES:
        assert (tmp_path / "1" / name).read_bytes() == (tmp_path / "2" / name).read_bytes(), name


def test_readme(tmp_path):
    export_reference(tmp_path, RunConfig(), TEST_POSE, label="A")
    text = (tmp_path / "README.txt").read_text()
    for word in ("hand.stl", "utensil.stl", "reference.stl", "pose.json", "millimetres", "palm",
                 "toward the fingers", "out of the palm", "toward the thumb", NOTICE):
        assert word in text, word


def test_utensil_from_a_file(tmp_path):
    stl, _ = variant(tmp_path)
    export_reference(tmp_path / "out", RunConfig(utensil=str(stl)), TEST_POSE)
    d = json.loads((tmp_path / "out" / "pose.json").read_text())
    assert d["utensil"] == {"name": "spoon", "kind": "spoon"}
    ut = trimesh.load(tmp_path / "out" / "utensil.stl")
    assert 170 < length(ut) < 190


# Per-finger postures: pose.json gives each finger's angles; a named posture's file is as before.

PER = {"index": [38.8, 37.1, 13.2], "middle": [41.9, 60.7, 19.8], "ring": [25.9, 67.9, 23.9],
       "little": [4.0, 56.7, 31.5], "thumb": [14.1, 27.4, -3.8, 7.2]}


def test_pose_json_per_finger_posture(tmp_path):
    export_reference(tmp_path, RunConfig(overrides=(("hand_posture", PER),)), TEST_POSE)
    d = json.loads((tmp_path / "pose.json").read_text())
    assert d["hand_posture"] == {"name": None, "index_deg": [38.8, 37.1, 13.2], "middle_deg": [41.9, 60.7, 19.8],
                                 "ring_deg": [25.9, 67.9, 23.9], "little_deg": [4.0, 56.7, 31.5],
                                 "thumb_deg": [14.1, 27.4, -3.8, 7.2]}
    assert "fingers_deg" not in d["hand_posture"]


def test_pose_json_named_posture_is_unchanged(tmp_path):
    export_reference(tmp_path, RunConfig(overrides=(("hand_posture", "gripping"),)), TEST_POSE)
    today = {"arm": "right", "conditions": ["healthy"], "frame": "palm",
             "hand_posture": {"fingers_deg": [70.0, 80.0, 40.0], "name": "gripping",
                              "thumb_deg": [40.0, 30.0, 30.0, 30.0]},
             "label": "pose", "mirrored": False, "notes": [], "notice": NOTICE,
             "person": {"arm": "right", "height_cm": 170.0, "weight_kg": 65.0},
             "pose": {"out_of_palm_mm": 15, "roll_deg": 0, "swing_toward_fingers_deg": 20, "tilt_up_deg": 0,
                      "toward_fingers_mm": 0, "toward_thumb_mm": 20},
             "units": "mm", "utensil": {"kind": "spoon", "name": "spoon"}}
    text = json.dumps(today, sort_keys=True, indent=1, ensure_ascii=False) + "\n"
    assert (tmp_path / "pose.json").read_bytes() == text.encode("utf-8")
