"""The video commands: ``easybite track`` and ``track-setup``, and ``--track`` on ``score``, ``search`` and ``holder``.

Each test goes through ``cli.main`` on a track file written from the standard synthetic clip (170 cm, right arm).
The clip path of ``track`` is run with a stand-in backend whose ``track_video`` returns that clip's landmarks.
"""

from __future__ import annotations

import contextlib
import dataclasses
import html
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
from easybite.video.bite import NO_BITE
from easybite.video.io import read_landmarks, read_track, write_landmarks, write_track
from easybite.video.report import CLAIMS, SEARCH_NOTE
from easybite.video.track import make_track
from hand_fixtures import HandFile, refined, right_hand
from holder_poses import BUILDS
from standins import played_pose
from video_standins import standard_movement, standard_raw, standard_sim, synthetic_raw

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
    """A tracker that returns the synthetic clip's landmarks (or ``raw``) and records how it was asked."""

    name = "stand-in"

    def __init__(self, cancelled: bool = False, raw=None):
        self.calls, self.cancelled, self.raw = [], cancelled, raw

    def check_ready(self, models_dir):
        self.calls.append(("check_ready", models_dir))

    def track_video(self, video_path, *, sample_fps, start_s, end_s, progress=None, cancel=None):
        self.calls.append(("track_video", video_path, sample_fps, start_s, end_s))
        if progress is not None:
            progress(1, 2, "Tracking frame 1 of 2")
            progress(2, 2, "Tracking frame 2 of 2")
        if self.cancelled:
            raise backend.Cancelled()
        return standard_raw() if self.raw is None else self.raw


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
    code, _, err = cli(capsys, "track", track_file, "--sample-fps", "12", "--backbone", "vith", "--start", "1",
                       "--out", tmp_path / "t.json")
    assert code == 2 and "--backbone, --sample-fps needs the clip; a track file is already tracked" in err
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


def test_holder_on_a_track_takes_an_uploaded_hand(tmp_path, track_file, capsys):
    hand = HandFile(refined(right_hand(), 6.0)).write(tmp_path, "my-hand")
    code, out, err = cli(capsys, "holder", "--track", track_file, "--pose", POSE, "--hand", hand, "--out", tmp_path / "h")
    assert code == 0 and "The holder was built." in out, err
    report = json.loads((tmp_path / "h" / "holder.json").read_text())
    assert report["request"]["hand"] == "my-hand.stl" and report["request"]["clip"] == "contoured"
    assert report["custom_hand"]["side"] == "right" and report["replay"]["outcome"] in ("clear", "hits")
    code, _, err = cli(capsys, "holder", "--track", track_file, "--pose", POSE, "--clip", "contoured", "--out",
                       tmp_path / "o")
    assert code == 2 and "no hand was given" in err and not (tmp_path / "o").exists()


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


# --- the final review's findings --------------------------------------------------------------------------------

def test_a_clips_landmarks_are_written_beside_the_track_first(tmp_path, capsys, stand_in, monkeypatch):
    """I10: the tracker's work is kept before anything can refuse it."""
    monkeypatch.setenv("EASYBITE_MODELS_DIR", str(tmp_path / "models"))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    code, out, err = cli(capsys, "track", clip, "--height", "170", "--out", tmp_path / "my-track.json")
    assert code == 0, err
    landmarks = tmp_path / "my-track.landmarks.json"
    assert out.startswith(f"Wrote the tracker's landmarks to {landmarks}.\n")
    assert read_landmarks(landmarks).times_s == pytest.approx(standard_raw().times_s, abs=1e-6)


def test_a_refusal_after_tracking_says_the_landmarks_are_kept(tmp_path, capsys, monkeypatch):
    """I10: a clip without a bite is refused after the tracker ran; its landmarks stay, and the sentence says so."""
    times = standard_movement()[0]
    resting = synthetic_raw(standard_sim(), times, standard_movement()[1] * 0.0)
    monkeypatch.setattr("easybite.video.backend.get_backend",
                        lambda name="sam3d_body", backbone="dinov3": StandInTracker(raw=resting))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    code, _, err = cli(capsys, "track", clip, "--height", "170", "--out", tmp_path / "t.json")
    landmarks = tmp_path / "t.landmarks.json"
    assert code == 2 and not (tmp_path / "t.json").exists() and landmarks.is_file()
    assert (f"{NO_BITE} The tracker's landmarks are kept in {landmarks} and can be given to 'easybite track' in "
            f"place of the clip.") in err


def test_start_and_end_choose_the_frames_of_a_landmarks_file(tmp_path, capsys):
    """I10: --start and --end work on a landmarks file (so the refusal's remedy can be applied); times stay the clip's."""
    landmarks = tmp_path / "landmarks.json"
    write_landmarks(landmarks, standard_raw())
    code, _, err = cli(capsys, "track", landmarks, "--height", "170", "--start", "0.5", "--end", "4.4",
                       "--out", tmp_path / "t.json")
    assert code == 0, err
    t = read_track(tmp_path / "t.json")
    assert t.raw.times_s[0] == pytest.approx(0.5) and t.raw.times_s[-1] == pytest.approx(4.4)
    assert t.retarget.times_s[0] == pytest.approx(0.5) and 2.9 < t.bite.mouth_time_s < 3.1


def test_tracking_a_track_file_again_keeps_what_was_typed(tmp_path, track_file, capsys):
    """M1: the proportions and the camera pitch typed when a track was made are kept, and said, unless retyped."""
    assert cli(capsys, "track", track_file, "--camera-pitch", "12", "--set", "body.forearm=0.15",
               "--out", tmp_path / "a.json")[0] == 0
    code, out, err = cli(capsys, "track", tmp_path / "a.json", "--height", "160", "--out", tmp_path / "b.json")
    assert code == 0, err
    b = read_track(tmp_path / "b.json")
    assert b.camera_pitch_from == "typed" and b.camera_pitch_deg == 12.0
    assert b.body["forearm"] == 0.15 and b.body_typed == ("forearm",) and b.height_cm == 160.0
    assert "Kept from a.json, as typed when it was made: camera pitch 12.0 degrees, body.forearm=0.15.\n" in out
    code, out, _ = cli(capsys, "track", tmp_path / "a.json", "--camera-pitch", "20", "--set", "body.forearm=0.16",
                       "--out", tmp_path / "c.json")
    c = read_track(tmp_path / "c.json")
    assert code == 0 and c.camera_pitch_deg == 20.0 and c.body["forearm"] == 0.16 and "Kept from" not in out


def test_a_bite_setting_takes_effect_without_a_typed_instant(tmp_path, track_file, capsys):
    """I5: --set video.table_below_scoop_mm moves the table whether or not an instant is typed."""
    tables = []
    for extra in ([], ["--set", "video.table_below_scoop_mm=60"],
                  ["--set", "video.table_below_scoop_mm=60", "--mouth-time", read_track(track_file).bite.mouth_time_s]):
        folder = tmp_path / str(len(tables))
        assert cli(capsys, "score", "--track", track_file, "--pose", POSE, *extra, "--out", folder)[0] == 0
        tables.append(json.loads((folder / "result.json").read_text())["poses"][0]["recorded"]["clearance_mm"]["table"])
    assert tables[1] > tables[0] + 40.0 and tables[2] == tables[1]


@pytest.mark.parametrize("setting", ["video.fit.palm_weight=2", "video.min_run_s=1", "video.savgol_window_s=0.5"])
def test_settings_that_shaped_the_track_are_refused_with_track(track_file, capsys, setting):
    """I5: a setting easybite track used before the bite cannot take effect on a track: it is refused."""
    code, _, err = cli(capsys, "score", "--track", track_file, "--pose", POSE, "--set", setting)
    key = setting.split("=")[0]
    assert code == 2 and (f"{key} cannot be given with --track: it shaped the movement 'easybite track' worked out "
                          f"from the clip, and this version of easybite cannot change it for a track") in err


@pytest.fixture(scope="module")
def weak_track_file(tmp_path_factory):
    """The synthetic track with frames left out as jumps and time trimmed at the start: weak tracking to name."""
    t = make_track(standard_raw(), 170.0, "right", load_defaults())
    t = dataclasses.replace(t, retarget=dataclasses.replace(t.retarget, trimmed_s=(0.13, 0.0), jump_frames=4))
    path = tmp_path_factory.mktemp("weak") / "weak-track.json"
    write_track(path, t)
    return path


WEAK = ["The clip's first 0.13 s and last 0.00 s could not be used.",
        "4 frames were left out because the hand jumped between them (a tracking fault)."]


def test_weak_tracking_reaches_score_search_holder_and_the_saved_files(tmp_path, weak_track_file, capsys):
    """I6: whoever opens the track sees what was weak in its tracking, once, in each command and file."""
    block = "About the tracking:\n" + "".join(f"- {w}\n" for w in WEAK)
    code, out, err = cli(capsys, "score", "--track", weak_track_file, "--pose", POSE, "--out", tmp_path / "s")
    assert code == 0, err
    assert out.count(block) == 1
    data = json.loads((tmp_path / "s" / "result.json").read_text())
    assert data["tracking_warnings"] == WEAK
    page = (tmp_path / "s" / "report.html").read_text()
    assert all(html.escape(w) in page for w in WEAK) and "About the tracking" in page
    code, out, err = cli(capsys, "search", "--track", weak_track_file, "--out", tmp_path / "f")
    assert code == 0 and out.count(block) == 1
    assert json.loads((tmp_path / "f" / "result.json").read_text())["tracking_warnings"] == WEAK
    code, out, err = cli(capsys, "holder", "--track", weak_track_file, "--pose", POSE, "--out", tmp_path / "h")
    assert code == 0, err
    assert out.startswith(block) and out.splitlines()[len(WEAK) + 1].startswith("Status: ")
    assert json.loads((tmp_path / "h" / "holder.json").read_text())["video"]["tracking_warnings"] == WEAK
    assert block in (tmp_path / "h" / "README.txt").read_text()


def test_no_weak_tracking_no_block(tmp_path, track_file, capsys):
    code, out, _ = cli(capsys, "score", "--track", track_file, "--pose", POSE, "--out", tmp_path / "s")
    assert code == 0 and "About the tracking" not in out
    assert json.loads((tmp_path / "s" / "result.json").read_text())["tracking_warnings"] == []
    assert "About the tracking" not in (tmp_path / "s" / "report.html").read_text()


def test_the_search_says_holders_are_not_checked(searched):
    """M6: after the search's table, in the terminal and on the page."""
    folder, code, out, _ = searched
    assert code == 0 and SEARCH_NOTE == "Holders are not checked here; a feasible pose may still be refused when built."
    table_end = out.index("\n\n")
    assert out[table_end:].startswith(f"\n\n{SEARCH_NOTE}\n")
    assert SEARCH_NOTE in (folder / "report.html").read_text()


def test_a_holder_on_a_track_says_it_was_replayed_on_the_adjusted_movement(tmp_path, track_file, capsys):
    """I1: the terminal, README.txt and holder.json of a --track holder name the adjusted movement and its change,
    give the score command with --track and the run's options, and end with the claims."""
    code, out, err = cli(capsys, "holder", "--track", track_file, "--pose", POSE, "--hand-posture", "default",
                         "--set", "bite.collision_margin_mm=3", "--out", tmp_path / "h")
    assert code == 0, err
    data = json.loads((tmp_path / "h" / "holder.json").read_text())
    video = data["video"]
    ch = video["change"]
    line = (f"The replay used the adjusted movement, which differs from the recorded one by {ch['rms_deg']:.1f} "
            f"degrees RMS, at most {ch['max_deg']:.1f} degrees ({ch['max_joint'].replace('_', ' ')}).")
    assert video["replay_line"] == line and video["replayed_on"] == "adjusted" and line in out.splitlines()
    assert out.splitlines().index(line) + 1 == out.splitlines().index(data["replay"]["reason"])
    command = ("easybite score --track synthetic-track.json --pose=10.0,20.0,15.0,20.0,-10.0,15.0 --hand-posture "
               "default --set bite.collision_margin_mm=3.0")
    assert video["score_command"] == command and video["claims"] == list(CLAIMS)
    assert all(c in out for c in CLAIMS)
    readme = (tmp_path / "h" / "README.txt").read_text()
    assert f"To score it again on the track: {command}\n" in readme
    assert line in readme and readme.rstrip().endswith(CLAIMS[-1])
    assert "solved" not in readme and data["mass_note"] is None
    assert "The replay used the movements saved with the result" not in readme
    assert "To score it again: easybite score --pose" not in readme


def test_a_holder_from_a_video_result_names_the_track_copy(tmp_path, searched, capsys):
    folder = searched[0]
    code, out, err = cli(capsys, "holder", "--result", folder / "result.json", "--label", "A", "--out", tmp_path / "h")
    assert code == 0, err
    video = json.loads((tmp_path / "h" / "holder.json").read_text())["video"]
    assert video["score_command"].startswith("easybite score --track track.json --pose=")
    assert "The replay used the adjusted movement" in out
