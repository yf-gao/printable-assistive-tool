"""The track file: what is written reads back the same, and a file easybite cannot use is refused."""

from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np
import pytest

from easybite.condition import JOINTS
from easybite.hand import FINGERS
from easybite.values import ConfigError
from easybite.video.io import FORMAT, read_landmarks, read_track, track_sha256, write_landmarks, write_track
from easybite.video.types import LANDMARKS, Bite, RawTrack, Retarget, Track

ERRORS = ("palm_orientation_deg", "wrist_to_mouth_mm", "trunk_deg", "upper_arm_deg", "forearm_deg")
METADATA = {"backend": "sam3d_body", "backbone": "dinov3", "revision": "abc123", "source_fps": 29.998,
            "duration_s": 0.133347, "sample_fps": 29.998, "coverage": 0.75, "device": "a GPU",
            "filename": "Eating-test.mp4"}


@pytest.fixture
def small_track() -> Track:
    """A hand-built track: T = 4 raw frames (the second not detected), N = 5 retargeted instants."""
    rng = np.random.default_rng(7)
    T, N = 4, 5
    detected = np.array([True, False, True, True])
    joints = {name: rng.normal(size=(T, 3)) for name in LANDMARKS}
    for a in joints.values():
        a[~detected] = np.nan
    finger_deg = {f: rng.uniform(0, 60, size=(T, 3)) for f in FINGERS} | {"thumb": rng.uniform(0, 60, size=(T, 4))}
    for a in finger_deg.values():
        a[~detected] = np.nan
    raw = RawTrack(times_s=np.arange(T) / 30.0, detected=detected, joints=joints, stature_m=1.6231,
                   camera_drift_deg={"roll": 1.1, "tilt": 2.0, "pan": 4.4}, metadata=dict(METADATA))
    times = np.linspace(0.0, 0.1, N)
    retarget = Retarget(times_s=times, Q=rng.uniform(-1, 1, size=(N, len(JOINTS))), finger_deg=finger_deg,
                        error_series={k: rng.uniform(0, 10, size=N) for k in ERRORS},
                        observed_range_deg={j: (-10.0 - i, 20.5 + i) for i, j in enumerate(JOINTS)},
                        trimmed_s=(0.0, 0.033333), jump_frames=2)
    bite = Bite(mouth_time_s=0.075, load_time_s=0.025, mouth_window_s=(0.05, 0.1), load_window_s=(0.0, 0.04),
                phases=("load", "load", "carry", "mouth", "return"),
                food_point_palm_m=np.array([0.12, -0.03, 0.04]), scoop_point_m=np.array([0.35, -0.1, 0.81]),
                table_height_m=0.8, edge_distance_m=0.1,
                hand_posture={f: [38.8, 37.1, 13.2] for f in FINGERS} | {"thumb": [40.0, 10.0, 5.0, 2.0]},
                posture_spread_deg={f: [5.0, 6.0, 7.0] for f in FINGERS} | {"thumb": [1.0, 2.0, 3.0, 4.0]},
                warnings=("The camera turned 6 degrees while filming.",))
    return Track(height_cm=115.0, arm="right", camera_pitch_deg=14.2, camera_pitch_from="person", raw=raw,
                 body={"upper_arm": 0.169, "forearm": 0.163}, body_fell_back=("hand",), body_typed=("forearm",),
                 retarget=retarget, bite=bite)


def _same(a, b, where: str) -> None:
    """``a`` and ``b`` hold the same values, arrays to 1e-6 with NaN where NaN."""
    if dataclasses.is_dataclass(a):
        assert type(a) is type(b), where
        for f in dataclasses.fields(a):
            _same(getattr(a, f.name), getattr(b, f.name), f"{where}.{f.name}")
    elif isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), where
        for k in a:
            _same(a[k], b[k], f"{where}[{k}]")
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype.kind == b.dtype.kind, where
        np.testing.assert_allclose(b, a, atol=1e-6, err_msg=where) if a.dtype.kind == "f" \
            else np.testing.assert_array_equal(b, a, err_msg=where)
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]")
    elif isinstance(a, float):
        assert isinstance(b, float) and b == pytest.approx(a, abs=1e-6), where
    else:
        assert a == b, where


def test_a_track_reads_back_the_same(tmp_path, small_track):
    write_track(tmp_path / "t.json", small_track)
    back = read_track(tmp_path / "t.json")
    assert back.height_cm == small_track.height_cm and back.arm == small_track.arm
    np.testing.assert_allclose(back.retarget.Q, small_track.retarget.Q, atol=1e-6)
    assert np.isnan(back.raw.joints["wrist_right"][1]).all()           # a frame that was not detected
    write_track(tmp_path / "u.json", back)
    assert (tmp_path / "u.json").read_bytes() == (tmp_path / "t.json").read_bytes()


def test_every_field_survives_a_write_and_a_read(tmp_path, small_track):
    write_track(tmp_path / "t.json", small_track)
    _same(small_track, read_track(tmp_path / "t.json"), "track")


def test_the_file_has_the_spec_layout(tmp_path, small_track):
    write_track(tmp_path / "t.json", small_track)
    d = json.loads((tmp_path / "t.json").read_text())
    assert list(d) == ["format", "easybite_version", "person", "source", "tracker", "camera", "landmarks", "body",
                       "hand_posture", "retarget", "bite"]
    assert d["format"] == FORMAT == 1
    assert d["source"] == {"filename": "Eating-test.mp4", "duration_s": 0.133347, "fps": 29.998}
    assert d["tracker"]["frames"] == 4 and d["tracker"]["detection_coverage"] == 0.75
    assert d["landmarks"]["joints"]["wrist_right"][1] == [None, None, None]
    assert d["retarget"]["joints"] == list(JOINTS)
    assert d["retarget"]["q_deg"][0][0] == pytest.approx(np.degrees(small_track.retarget.Q[0, 0]), abs=1e-6)
    assert d["bite"]["scoop_point_cm"] == [35.0, -10.0, 81.0]


# Each pattern matches only the sentence for its own change: every refusal names the file and says
# "easybite", so a bare key word such as "bite" would match any of them.
@pytest.mark.parametrize("change, words", [
    (lambda d: d.update(format=2), r"format 2, which this version of easybite cannot read; track the clip again\."),
    (lambda d: d.pop("bite"), r"it has no bite\.$"),
    (lambda d: d["landmarks"]["joints"].pop("wrist_right"), r"it has no landmarks\.joints\.wrist_right\.$"),
    (lambda d: d["retarget"]["q_deg"][2].pop(), r"retarget\.q_deg should be 5 rows of 11 numbers\.$"),
    (lambda d: d["person"].update(arm="both"), r"person\.arm should be right or left\.$"),
], ids=["format", "no bite", "no wrist_right", "short q_deg row", "arm"])
def test_a_bad_track_file_is_refused(tmp_path, small_track, change, words):
    write_track(tmp_path / "t.json", small_track)
    d = json.loads((tmp_path / "t.json").read_text())
    change(d)
    (tmp_path / "t.json").write_text(json.dumps(d))
    with pytest.raises(ConfigError, match=words):
        read_track(tmp_path / "t.json")


@pytest.mark.parametrize("keys", [("hand_posture",), ("hand_posture", "spread_deg")], ids=".".join)
@pytest.mark.parametrize("change, words", [
    (lambda t: t.pop("thumb"), r"it has no {}\.thumb\.$"),
    (lambda t: t.update(index=[1.0]), r"{}\.index should be 3 numbers\.$"),
    (lambda t: t.update(toe=[2.0]), r"{}\.toe is not one of index, middle, ring, little, thumb\.$"),
], ids=["no thumb", "one index angle", "a toe"])
def test_a_bad_hand_posture_is_refused(tmp_path, small_track, keys, change, words):
    write_track(tmp_path / "t.json", small_track)
    d = json.loads((tmp_path / "t.json").read_text())
    table = d
    for k in keys:
        table = table[k]
    change(table)
    (tmp_path / "t.json").write_text(json.dumps(d))
    with pytest.raises(ConfigError, match=words.format(r"\.".join(keys))):
        read_track(tmp_path / "t.json")


@pytest.mark.parametrize("field", ["hand_posture", "posture_spread_deg"])
def test_a_bad_hand_posture_is_not_written(tmp_path, small_track, field):
    for table in ({k: v for k, v in getattr(small_track.bite, field).items() if k != "thumb"},
                  getattr(small_track.bite, field) | {"index": [1.0]}):
        track = dataclasses.replace(small_track, bite=dataclasses.replace(small_track.bite, **{field: table}))
        with pytest.raises(ValueError, match=field):
            write_track(tmp_path / "t.json", track)


def test_a_file_that_is_not_json_is_refused(tmp_path):
    (tmp_path / "t.json").write_text("not a track")
    with pytest.raises(ConfigError, match="t.json"):
        read_track(tmp_path / "t.json")
    with pytest.raises(ConfigError, match="missing.json"):
        read_track(tmp_path / "missing.json")


def test_a_track_file_holds_no_path(tmp_path, small_track):
    write_track(tmp_path / "t.json", small_track)
    assert str(tmp_path) not in (tmp_path / "t.json").read_text()
    raw = dataclasses.replace(small_track.raw, metadata=METADATA | {"filename": str(tmp_path / "Eating-test.mp4")})
    write_track(tmp_path / "t.json", dataclasses.replace(small_track, raw=raw))
    assert str(tmp_path) not in (tmp_path / "t.json").read_text()
    assert read_track(tmp_path / "t.json").raw.metadata["filename"] == "Eating-test.mp4"


def test_landmarks_alone_read_back_the_same(tmp_path, small_track):
    write_landmarks(tmp_path / "l.json", small_track.raw)
    assert list(json.loads((tmp_path / "l.json").read_text())) == ["format", "easybite_version", "source",
                                                                    "tracker", "camera", "landmarks"]
    _same(small_track.raw, read_landmarks(tmp_path / "l.json"), "raw")
    write_track(tmp_path / "t.json", small_track)
    _same(small_track.raw, read_landmarks(tmp_path / "t.json"), "raw")


def test_a_camera_drift_not_measured_reads_back_as_none(tmp_path, small_track):
    write_landmarks(tmp_path / "l.json", dataclasses.replace(small_track.raw, camera_drift_deg=None))
    assert read_landmarks(tmp_path / "l.json").camera_drift_deg is None


def test_the_sha256_is_the_file_s(tmp_path, small_track):
    write_track(tmp_path / "t.json", small_track)
    assert track_sha256(tmp_path / "t.json") == hashlib.sha256((tmp_path / "t.json").read_bytes()).hexdigest()


def test_the_frames_left_out_as_jumps_survive(tmp_path, small_track):
    write_track(tmp_path / "t.json", small_track)
    assert json.loads((tmp_path / "t.json").read_text())["retarget"]["jump_frames"] == 2
    assert read_track(tmp_path / "t.json").retarget.jump_frames == 2


@pytest.mark.parametrize("change, words", [
    (lambda r: r.pop("jump_frames"), r"it has no retarget\.jump_frames\.$"),
    (lambda r: r.update(jump_frames=-1), r"retarget\.jump_frames should be a whole number of at least 0\.$"),
    (lambda r: r.update(jump_frames=1.5), r"retarget\.jump_frames should be a whole number of at least 0\.$"),
], ids=["missing", "negative", "not whole"])
def test_bad_jump_frames_are_refused(tmp_path, small_track, change, words):
    write_track(tmp_path / "t.json", small_track)
    d = json.loads((tmp_path / "t.json").read_text())
    change(d["retarget"])
    (tmp_path / "t.json").write_text(json.dumps(d))
    with pytest.raises(ConfigError, match=words):
        read_track(tmp_path / "t.json")
