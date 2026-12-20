"""The video commands: ``easybite track`` and ``track-setup``, and ``--track`` on ``score``, ``search`` and ``holder``.

Each test goes through ``cli.main`` on a track file written from the standard synthetic clip (170 cm, right arm).
The clip path of ``track`` is run with a stand-in backend whose ``track_video`` returns that clip's landmarks.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import subprocess
import sys

import pytest

from easybite.cli import main
from easybite.evaluate import RunConfig
from easybite.report import write_result_json
from easybite.scene import SceneSetup
from easybite.values import ConfigError, load_defaults
from easybite.video import backend
from easybite.video.io import read_track, write_landmarks, write_track
from easybite.video.track import make_track
from holder_poses import BUILDS
from standins import played_pose
from video_standins import standard_raw

POSE = "10,20,15,20,-10,15"          # KNOWN_POSE


def cli(capsys, *argv):
    """``main(argv)``: its exit code, standard output and standard error."""
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


@pytest.fixture(scope="module")
def track_file(tmp_path_factory):
    """The standard synthetic clip's track at 170 cm, right arm, written to a file once for this module."""
    path = tmp_path_factory.mktemp("track") / "synthetic-track.json"
    write_track(path, make_track(standard_raw(), 170.0, "right", load_defaults()))
    return path


@pytest.fixture(scope="module")
def searched(tmp_path_factory, track_file):
    """``search --track`` run once, written to a folder: the folder, the exit code, standard output and error."""
    folder = tmp_path_factory.mktemp("searched") / "s"
    out, err = io.StringIO(), io.StringIO()          # capsys is for one test; this runs once for the module
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(["search", "--track", str(track_file), "--out", str(folder)])
    return folder, code, out.getvalue(), err.getvalue()


class StandInTracker:
    """A tracker that returns the synthetic clip's landmarks and records how it was asked."""

    name = "stand-in"

    def __init__(self, cancelled: bool = False):
        self.calls, self.cancelled = [], cancelled

    def check_ready(self, models_dir):
        self.calls.append(("check_ready", models_dir))

    def track_video(self, video_path, *, sample_fps, start_s, end_s, progress=None, cancel=None):
        self.calls.append(("track_video", video_path, sample_fps, start_s, end_s))
        if progress is not None:
            progress(1, 2, "Tracking frame 1 of 2")
            progress(2, 2, "Tracking frame 2 of 2")
        if self.cancelled:
            raise backend.Cancelled()
        return standard_raw()


@pytest.fixture
def stand_in(monkeypatch):
    tracker = StandInTracker()
    monkeypatch.setattr("easybite.video.backend.get_backend", lambda name="sam3d_body", backbone="dinov3": tracker)
    return tracker


# --- track ----------------------------------------------------------------------------------------------------

def test_track_without_the_extra_says_how_to_get_it(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("easybite.video.backend.extra_installed", lambda: False)
    assert main(["track", "clip.mp4", "--height", "170", "--out", str(tmp_path / "t.json")]) == 2
    assert "uv sync --extra video" in capsys.readouterr().err


def test_track_setup_without_the_extra_says_how_to_get_it(capsys, monkeypatch):
    monkeypatch.setattr("easybite.video.backend.extra_installed", lambda: False)
    code, _, err = cli(capsys, "track-setup")
    assert code == 2 and backend.NEEDS_EXTRA in err


def test_the_extra_is_looked_for_before_the_clip(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("easybite.video.backend.extra_installed", lambda: False)
    code, _, err = cli(capsys, "track", tmp_path / "no-such-clip.mp4", "--height", "170", "--out", tmp_path / "t.json")
    assert code == 2 and backend.NEEDS_EXTRA in err


def test_without_the_tracker_module_the_backend_needs_the_extra(monkeypatch):
    monkeypatch.setattr("easybite.video.backend.extra_installed", lambda: True)
    monkeypatch.setitem(sys.modules, "easybite.video.sam3d", None)      # the import fails
    with pytest.raises(ConfigError, match="uv sync --extra video"):
        backend.get_backend()


def test_the_models_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_MODELS_DIR", str(tmp_path / "m"))
    assert backend.models_dir() == tmp_path / "m"
    monkeypatch.delenv("EASYBITE_MODELS_DIR")
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path / "cfg"))
    assert backend.models_dir() == tmp_path / "cfg" / "models"


def test_a_track_file_is_tracked_again_on_cpu(tmp_path, track_file, capsys):
    assert main(["track", str(track_file), "--camera-pitch", "20", "--out", str(tmp_path / "t.json")]) == 0
    assert read_track(tmp_path / "t.json").camera_pitch_from == "typed"
    assert "Wrote" in capsys.readouterr().out


def test_tracking_a_track_file_again_gives_the_same_bytes(tmp_path, track_file, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    first = cli(capsys, "track", track_file, "--out", a)
    second = cli(capsys, "track", track_file, "--out", b)
    assert first[0] == second[0] == 0 and a.read_bytes() == b.read_bytes()
    assert first[1].replace(str(a), "OUT") == second[1].replace(str(b), "OUT")
    assert "Camera pitch:" in first[1] and "Mouth instant:" in first[1] and first[1].endswith(f"Wrote {a}\n")


def test_a_track_files_height_and_arm_are_the_default_and_can_be_typed(tmp_path, track_file, capsys):
    assert cli(capsys, "track", track_file, "--height", "160", "--set", "body.forearm=0.15",
               "--out", tmp_path / "t.json")[0] == 0
    t = read_track(tmp_path / "t.json")
    assert t.height_cm == 160.0 and t.arm == "right" and t.body["forearm"] == 0.15 and t.body_typed == ("forearm",)


def test_a_landmarks_file_needs_the_height(tmp_path, capsys):
    landmarks = tmp_path / "landmarks.json"
    write_landmarks(landmarks, standard_raw())
    code, _, err = cli(capsys, "track", landmarks, "--out", tmp_path / "t.json")
    assert code == 2 and "--height is needed: the person's height in centimetres" in err
    assert cli(capsys, "track", landmarks, "--height", "170", "--out", tmp_path / "t.json")[0] == 0
    assert read_track(tmp_path / "t.json").arm == "right"


def test_the_clips_options_are_refused_for_a_track_file(tmp_path, track_file, capsys):
    code, _, err = cli(capsys, "track", track_file, "--start", "1", "--backbone", "vith", "--out", tmp_path / "t.json")
    assert code == 2 and "--backbone, --start needs the clip; a track file is already tracked" in err
    assert not (tmp_path / "t.json").exists()


@pytest.mark.parametrize("setting", ["joint.elbow_bend.range_max=100", "hand_posture=relaxed", "body.knee=0.2"])
def test_track_takes_only_body_proportions(tmp_path, track_file, capsys, setting):
    code, _, err = cli(capsys, "track", track_file, "--set", setting, "--out", tmp_path / "t.json")
    assert code == 2 and "body.forearm" in err and "Traceback" not in err


def test_a_clip_needs_the_height(tmp_path, capsys):
    code, _, err = cli(capsys, "track", "clip.mp4", "--out", tmp_path / "t.json")
    assert code == 2 and "--height is needed: the person's height in centimetres" in err


def test_a_clip_is_tracked_by_the_backend(tmp_path, capsys, stand_in, monkeypatch):
    monkeypatch.setenv("EASYBITE_MODELS_DIR", str(tmp_path / "models"))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not looked at by the stand-in")
    code, out, err = cli(capsys, "track", clip, "--height", "170", "--start", "0.5", "--out", tmp_path / "t.json")
    assert code == 0, err
    assert stand_in.calls == [("check_ready", tmp_path / "models"), ("track_video", clip, 30.0, 0.5, None)]
    assert "Tracking frame 2 of 2" in err and f"Wrote {tmp_path / 't.json'}" in out
    assert read_track(tmp_path / "t.json").height_cm == 170.0


def test_a_missing_clip_is_refused(tmp_path, capsys, stand_in):
    code, _, err = cli(capsys, "track", tmp_path / "gone.mp4", "--height", "170", "--out", tmp_path / "t.json")
    assert code == 2 and "gone.mp4" in err and not any(c[0] == "track_video" for c in stand_in.calls)


def test_a_cancelled_tracking_is_an_interruption(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("easybite.video.backend.get_backend",
                        lambda name="sam3d_body", backbone="dinov3": StandInTracker(cancelled=True))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    code, _, err = cli(capsys, "track", clip, "--height", "170", "--out", tmp_path / "t.json")
    assert code == 130 and "easybite: interrupted" in err and not (tmp_path / "t.json").exists()


# --- score, search, holder with --track -----------------------------------------------------------------------

def test_score_search_and_holder_on_a_track(tmp_path, track_file, capsys):
    pose = POSE
    assert main(["score", "--track", str(track_file), "--pose", pose]) == 0
    assert "feasible" in capsys.readouterr().out
    assert main(["search", "--track", str(track_file), "--out", str(tmp_path / "s")]) == 0
    label = json.loads((tmp_path / "s" / "result.json").read_text())["poses"][0]["label"]
    assert main(["holder", "--result", str(tmp_path / "s" / "result.json"), "--label", label,
                 "--out", str(tmp_path / "h")]) == 0
    assert main(["holder", "--track", str(track_file), "--pose", pose, "--out", str(tmp_path / "h2")]) == 0


def test_score_prints_the_table_and_the_status_and_writes_the_same_bytes(tmp_path, track_file, capsys):
    a = cli(capsys, "score", "--track", track_file, "--pose", POSE, "--out", tmp_path / "a")
    b = cli(capsys, "score", "--track", track_file, "--pose", POSE, "--out", tmp_path / "b")
    assert a[0] == b[0] == 0
    assert "mouth gap mm (recorded / adjusted)" in a[1] and "\nStatus: feasible. " in a[1]
    assert a[1].replace(str(tmp_path / "a"), "OUT") == b[1].replace(str(tmp_path / "b"), "OUT")
    for name in ("result.json", "report.html", "track.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    data = json.loads((tmp_path / "a" / "result.json").read_text())
    assert data["mode"] == "video" and data["hand_posture"] == "clip" and data["poses"][0]["label"] == "your pose"
    assert data["track"]["name"] == track_file.name


def test_search_prints_progress_the_table_and_writes(searched):
    folder, code, out, err = searched
    assert code == 0
    assert "Step 1 of" in err and "mouth gap mm (recorded / adjusted)" in out
    assert (folder / "result.json").exists() and (folder / "report.html").exists() and (folder / "track.json").exists()
    assert f"Wrote {folder / 'result.json'}, {folder / 'report.html'} and {folder / 'track.json'}." in out


def test_search_prints_the_searchs_message(track_file, capsys, monkeypatch):
    from easybite.video import search as video_search
    real = video_search.search

    def with_message(prepared, **kw):
        return dataclasses.replace(real(prepared, **kw), message="A message from the search.")

    monkeypatch.setattr(video_search, "search", with_message)
    code, out, _ = cli(capsys, "search", "--track", track_file)
    assert code == 0 and out.rstrip().endswith("A message from the search.")


def test_the_instants_and_the_hand_reach_the_saved_result(tmp_path, track_file, capsys):
    t = read_track(track_file)
    code, _, err = cli(capsys, "score", "--track", track_file, "--pose", POSE, "--hand-posture", "default",
                       "--mouth-time", t.bite.mouth_time_s, "--out", tmp_path / "o")
    assert code == 0, err
    data = json.loads((tmp_path / "o" / "result.json").read_text())
    assert data["hand_posture"] == "default" and data["instants"]["mouth_time_s"] == t.bite.mouth_time_s


def test_holder_on_a_track_prints_the_pose_status_first(tmp_path, track_file, capsys):
    code, out, err = cli(capsys, "holder", "--track", track_file, "--pose", POSE, "--out", tmp_path / "h")
    assert code == 0, err
    lines = out.splitlines()
    assert lines[0].startswith("Status: feasible. ") and "The holder was built." in lines[1]
    assert (tmp_path / "h" / "holder.stl").exists() and (tmp_path / "h" / "holder.json").exists()
    assert json.loads((tmp_path / "h" / "holder.json").read_text())["replay"]["outcome"] in ("clear", "hits")


def test_holder_from_a_video_result_replays(tmp_path, searched, capsys):
    folder = searched[0]
    label = json.loads((folder / "result.json").read_text())["poses"][0]["label"]
    code, out, err = cli(capsys, "holder", "--result", folder / "result.json", "--label", label,
                         "--out", tmp_path / "h")
    assert code == 0, err
    assert out.startswith("Status: ") and "The replay was not done" not in out
    assert (tmp_path / "h" / "holder.stl").exists()


@pytest.mark.parametrize("extra, words", [
    (["--hand-posture", "default"], "--hand-posture goes with --track"),
    (["--height", "170"], "--result takes the run from the saved result"),
    (["--set", "bite.food_mass_g=20"], "--result takes the run from the saved result"),
])
def test_a_video_result_keeps_its_run(tmp_path, searched, capsys, extra, words):
    folder = searched[0]
    code, _, err = cli(capsys, "holder", "--result", folder / "result.json", "--label", "A", *extra,
                       "--out", tmp_path / "h")
    assert code == 2 and words in err and not (tmp_path / "h").exists()


def test_holder_on_a_track_takes_a_pose_not_a_result(tmp_path, track_file, searched, capsys):
    code, _, err = cli(capsys, "holder", "--track", track_file, "--result", searched[0] / "result.json",
                       "--label", "A", "--out", tmp_path / "h")
    assert code == 2 and "--track" in err and "--pose" in err
    code, _, err = cli(capsys, "holder", "--track", track_file, "--pose", POSE, "--label", "A", "--out", tmp_path / "h")
    assert code == 2 and "--label goes with --result" in err and not (tmp_path / "h").exists()


@pytest.mark.parametrize("extra, words", [
    (["--height", "170", "--dish", "bowl"], "--dish, --height cannot be given with --track"),
    (["--poses", "10,5"], "the video search does not use it"),
    (["--set", "hand_posture=relaxed"], "--hand-posture"),
    (["--set", "body.forearm=0.2"], "easybite track"),
    (["--set", "joint.elbow_bend.range_max=100"], "the clip is the condition"),
])
def test_options_the_clip_already_answers_are_refused(track_file, capsys, extra, words):
    assert main(["search", "--track", str(track_file), *extra]) == 2
    assert words in capsys.readouterr().err


@pytest.mark.parametrize("command, extra, words", [
    ("score", ["--arm", "left", "--weight", "60", "--condition", "stiff-elbow", "--scoop", "roll"],
     "--arm, --condition, --scoop, --weight cannot be given with --track: the clip already says it"),
    ("score", ["--from-edge", "20", "--sideways", "1", "--radius", "0", "--seat-height", "45",
               "--table-height", "70", "--edge-distance", "10"],
     ("--edge-distance, --from-edge, --radius, --seat-height, --sideways, --table-height cannot be given with "
      "--track: the clip already says it")),
    ("score", ["--export-reference", "ref"],
     "--export-reference cannot be given with --track: the video search does not use it"),
    ("search", ["--workers", "2", "--poses", "1,1"],
     "--poses, --workers cannot be given with --track: the video search does not use it"),
    ("holder", ["--height", "170"], "--height cannot be given with --track: the clip already says it"),
])
def test_each_refusal_names_every_option(tmp_path, track_file, capsys, command, extra, words):
    pose = ["--pose", POSE] if command != "search" else []
    out = ["--out", str(tmp_path / "o")] if command == "holder" else []
    code, _, err = cli(capsys, command, "--track", track_file, *pose, *extra, *out)
    assert code == 2 and words in err and not (tmp_path / "o").exists() and not (tmp_path / "ref").exists()


def test_the_default_hand_can_be_chosen(track_file, capsys):
    assert main(["score", "--track", str(track_file), "--pose", "10,20,15,20,-10,15", "--hand-posture", "default"]) == 0


def test_a_missing_track_file_is_a_mistake(tmp_path, capsys):
    code, _, err = cli(capsys, "score", "--track", tmp_path / "gone.json", "--pose", POSE)
    assert code == 2 and "gone.json" in err


def test_a_track_file_of_another_format_is_refused(tmp_path, track_file, capsys):
    data = json.loads(track_file.read_text())
    data["format"] = 2
    other = tmp_path / "other.json"
    other.write_text(json.dumps(data))
    code, _, err = cli(capsys, "score", "--track", other, "--pose", POSE)
    assert code == 2 and "format 2" in err


def test_level_1_commands_are_as_before(capsys):
    assert main(["score", "--pose", "0,0,0,0,0,0", "--mouth-time", "1"]) == 2
    assert "--mouth-time goes with --track" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["score", "search", "holder"])
def test_every_track_option_goes_with_track(tmp_path, capsys, command):
    pose = ["--pose", POSE] if command != "search" else []
    out = ["--out", str(tmp_path / "o")] if command == "holder" else []
    code, _, err = cli(capsys, command, *pose, "--load-time", "1", "--hand-posture", "clip", "--mouth-time", "2", *out)
    assert code == 2 and "--hand-posture, --load-time, --mouth-time goes with --track" in err


def test_a_level_1_result_with_no_dish_but_a_dish_in_its_points_is_refused(tmp_path, capsys):
    scene = SceneSetup(radius_cm=0)
    path = tmp_path / "saved" / "result.json"
    path.parent.mkdir()
    write_result_json(path, RunConfig(scene=scene), [("your pose", played_pose(pose=BUILDS, setup=scene))])
    data = json.loads(path.read_text())
    data["config"]["scene"]["no_dish"] = True                  # edited by hand
    path.write_text(json.dumps(data))
    code, _, err = cli(capsys, "holder", "--result", path, "--label", "your pose", "--out", tmp_path / "o")
    assert code == 2 and "Traceback" not in err and not (tmp_path / "o").exists()
    assert (f"{path}: the saved run has no dish, but its poses were solved with one; it cannot be replayed"
            in err)


def test_the_video_modules_are_not_imported_by_level_1():
    code = ("import sys; import easybite.cli; "
            "print(sorted(m for m in sys.modules if m.startswith('easybite.video') or m in ('torch', 'cv2', "
            "'rtmlib')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
