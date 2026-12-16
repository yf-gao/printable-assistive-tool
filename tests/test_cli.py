import json
import multiprocessing
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import TEST_POSE, StandInSolver
from easybite.cli import _label, main
from easybite.condition import list_presets
from easybite.evaluate import PoseResult, RunConfig, evaluate_pose
from easybite.person import Person
from easybite.pose import Pose
from easybite.scene import SceneSetup
from easybite.search import search
from easybite.values import NOTICE, TABLE_REST_NOTE
from standins import error_evaluate, stand_in_evaluate

slow = pytest.mark.slow
REPO = Path(__file__).resolve().parents[1]
POSE = "0,15,20,20,0,0"


def run(*a):
    """The installed ``easybite`` command, run for real."""
    return subprocess.run(["uv", "run", "easybite", *a], capture_output=True, text=True, cwd=REPO)


def cli(capsys, *argv):
    """``main(argv)`` in this process: its exit code, standard output and standard error."""
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


class ScoopSolver(StandInSolver):
    """``StandInSolver`` whose found bite uses the first scoop style the run allows (none for a fork)."""

    def __call__(self, sim, kind, defaults, *, styles=("pitch", "roll"), n_starts=4, warm_start=None):
        result = super().__call__(sim, kind, defaults, styles=styles, n_starts=n_starts, warm_start=warm_start)
        result = replace(result, kind=kind, scoop_style=styles[0] if kind == "spoon" else None)
        self.results[-1] = result
        return result


@pytest.fixture
def scored(monkeypatch):
    """Score commands run the real ``evaluate_pose`` on a stand-in solver; each (config, pose) scored is recorded."""
    monkeypatch.setattr("easybite.evaluate.solve_bite", ScoopSolver())
    seen = []

    def recording(cfg, pose, sim=None, **kw):
        seen.append((cfg, pose))
        return evaluate_pose(cfg, pose, sim, **kw)

    monkeypatch.setattr("easybite.cli.evaluate_pose", recording)
    return seen


def scoring_gives(monkeypatch, outcome):
    """Score commands get ``outcome`` (a ``PoseResult``, or an exception to raise); returns the configs seen."""
    seen = []

    def stand_in(cfg, pose, sim=None, **kw):
        seen.append(cfg)
        if isinstance(outcome, BaseException):
            raise outcome
        return replace(outcome, pose=pose)

    monkeypatch.setattr("easybite.cli.evaluate_pose", stand_in)
    return seen


@pytest.fixture
def searched(monkeypatch):
    """Search commands run the real search with ``stand_in_evaluate`` in its workers; (config, settings) recorded."""
    seen = []

    def stand_in_search(cfg, settings=None, **kw):
        seen.append((cfg, settings))
        return search(cfg, settings, evaluate=stand_in_evaluate, **kw)

    monkeypatch.setattr("easybite.cli.search", stand_in_search)
    return seen


@pytest.fixture(autouse=True)
def no_worker_is_left_running():
    yield
    assert multiprocessing.active_children() == []


# --- presets, score -------------------------------------------------------------------------------

def test_presets(capsys):
    code, out, _ = cli(capsys, "presets")
    assert code == 0 and "wrist-fixed-straight" in out
    assert [line.split()[0] for line in out.splitlines()] == list_presets()


def test_score_prints_table_and_notice(capsys, scored, tmp_path):
    code, out, err = cli(capsys, "score", "--pose", POSE, "--radius", "0", "--out", str(tmp_path))
    assert code == 0 and "shoulder lift" in out and NOTICE in out
    assert TABLE_REST_NOTE not in out
    assert (tmp_path / "result.json").exists() and (tmp_path / "report.html").exists()
    assert json.loads((tmp_path / "result.json").read_text())["poses"][0]["label"] == "your pose"
    assert scored == [(RunConfig(scene=SceneSetup(radius_cm=0.0)), TEST_POSE)]


def test_score_twice_is_identical(capsys, scored, tmp_path):
    for n in "ab":
        assert cli(capsys, "score", "--pose", POSE, "--radius", "0", "--out", str(tmp_path / n))[0] == 0
    assert (tmp_path / "a/result.json").read_bytes() == (tmp_path / "b/result.json").read_bytes()


def test_no_movement_found_is_a_result(capsys, monkeypatch):
    reason = "No movement found: elbow_bend reaches its range limit, with the plate 20 cm from the table edge."
    scoring_gives(monkeypatch, PoseResult(TEST_POSE, "infeasible", (), None, None, None, reason, ()))
    code, out, _ = cli(capsys, "score", "--pose", POSE, "--radius", "0")
    assert code == 0 and "No movement found" in out and "elbow" in out


def test_bad_input_is_exit_two_without_traceback(capsys, scored):
    code, out, err = cli(capsys, "score", "--pose", POSE, "--height", "1.7")
    assert code == 2 and "centimetres" in err and "Traceback" not in err
    assert len(err.strip().splitlines()) == 1


def test_bad_pose_string(capsys, scored):
    code, _, err = cli(capsys, "score", "--pose", "1,2,3")
    assert code == 2 and "--pose" in err and "toward fingers" in err
    assert cli(capsys, "score", "--pose", "0,15,20,20,0,x")[0] == 2
    assert cli(capsys, "score", "--pose", "0,15,20,20,0,nan")[0] == 2
    assert scored == []


@pytest.mark.parametrize("argv, words", [
    (["--set", "joint.elbow_bend.range_max"], "KEY=VALUE"),
    (["--set", "joint.elbow_bend.range_max=wide"], "number"),
    (["--set", "joint.elbow_bend.range_max=inf"], "finite"),
    (["--set", "joint.elbow_bend.range_max=100", "--set", "joint.elbow_bend.range_max=110"], "twice"),
    (["--set", "scene.from_edge_cm=30"], "scene setup"),
    (["--set", "no.such.setting=1"], "unknown setting"),
    (["--utensil", "/nowhere/holder-spoon.stl"], "/nowhere/holder-spoon.stl"),
    (["--condition", "no-such-condition"], "unknown condition"),
    (["--dish", "cup"], "invalid choice"),
    (["--weight", "heavy"], "invalid float"),
])
def test_other_bad_input_is_exit_two(capsys, scored, argv, words):
    code, _, err = cli(capsys, "score", "--pose", POSE, "--radius", "0", *argv)
    assert code == 2 and words in err and "Traceback" not in err


def test_weak_shoulder_adds_table_note(capsys, scored):
    code, out, _ = cli(capsys, "score", "--pose", POSE, "--radius", "0", "--condition", "weak-shoulder")
    assert code == 0 and TABLE_REST_NOTE in out


def test_scoop_style_is_shown_and_can_be_restricted(capsys, scored):
    code, out, _ = cli(capsys, "score", "--pose", POSE, "--radius", "0", "--scoop", "roll")
    assert code == 0 and "roll" in out
    assert scored[-1][0].scoop_styles == ("roll",)
    assert cli(capsys, "score", "--pose", POSE, "--scoop", "sideways")[0] == 2
    assert len(scored) == 1


def test_export_reference(capsys, scored, tmp_path):
    code, out, _ = cli(capsys, "score", "--pose", POSE, "--radius", "0", "--export-reference", str(tmp_path / "ref"))
    assert code == 0 and str(tmp_path / "ref") in out
    assert (tmp_path / "ref" / "reference.stl").exists()
    assert json.loads((tmp_path / "ref" / "pose.json").read_text())["pose"]["out_of_palm_mm"] == 15.0


def test_every_option_reaches_the_run(capsys, monkeypatch):
    seen = scoring_gives(monkeypatch, PoseResult(TEST_POSE, "rejected", (), None, None, None, "Rejected.", ()))
    code, _, err = cli(capsys, "score", "--pose", "1,15,20,20,0,-5",
                       "--condition", "stiff-elbow", "--condition", "weak-shoulder",
                       "--set", "joint.elbow_bend.range_max=100", "--set", "hand_posture=relaxed",
                       "--utensil", "fork", "--scoop", "roll", "--dish", "bowl", "--dish", "plate",
                       "--from-edge", "22", "--sideways", "3", "--radius", "4", "--seat-height", "46",
                       "--table-height", "75", "--edge-distance", "12", "--height", "180", "--weight", "70",
                       "--arm", "left", "--no-hand-check")
    assert code == 0, err
    (cfg,) = seen
    assert cfg.person == Person(height_cm=180.0, weight_kg=70.0, arm="left")
    assert cfg.conditions == ("stiff-elbow", "weak-shoulder")
    assert cfg.overrides == (("joint.elbow_bend.range_max", 100.0), ("hand_posture", "relaxed"))
    assert cfg.utensil == "fork"
    assert cfg.scene == SceneSetup(dishes=("bowl", "plate"), from_edge_cm=22.0, sideways_cm=3.0, radius_cm=4.0,
                                   seat_height_cm=46.0, table_height_cm=75.0, edge_distance_cm=12.0)
    assert cfg.scoop_styles == ("roll",)
    assert cfg.check_hand is False
    assert cfg.n_starts == RunConfig().n_starts


def test_omitted_options_take_the_defaults(capsys, monkeypatch):
    seen = scoring_gives(monkeypatch, PoseResult(TEST_POSE, "rejected", (), None, None, None, "Rejected.", ()))
    assert cli(capsys, "score", "--pose", POSE)[0] == 0
    assert seen == [RunConfig()]


def test_internal_error_is_exit_one(capsys, monkeypatch):
    scoring_gives(monkeypatch, RuntimeError("a hand-built\nfailure"))
    code, out, err = cli(capsys, "score", "--pose", POSE, "--radius", "0")
    assert code == 1 and "Traceback" not in err
    assert err.count("\n") == 1 and "RuntimeError" in err and "a hand-built failure" in err


def test_error_status_is_shown_as_an_error(capsys, monkeypatch):
    scoring_gives(monkeypatch, PoseResult(TEST_POSE, "error", (), None, None, None, "The solver failed: boom.", ()))
    code, out, _ = cli(capsys, "score", "--pose", POSE, "--radius", "0")
    assert code == 1 and "Error: The solver failed: boom." in out and NOTICE in out


# --- search ---------------------------------------------------------------------------------------

def test_search_small(capsys, searched, tmp_path):
    code, out, err = cli(capsys, "search", "--poses", "8,4", "--workers", "2", "--radius", "0",
                         "--condition", "wrist-fixed-straight", "--out", str(tmp_path))
    assert code == 0 and "12 poses were tried" in out and "sort order (not a verdict)" in out
    ((cfg, settings),) = searched
    assert cfg.conditions == ("wrist-fixed-straight",)
    assert (settings.n_round1, settings.n_round2, settings.workers, settings.shortlist) == (8, 4, 2, 5)
    assert (tmp_path / "result.json").exists() and (tmp_path / "report.html").exists()
    data = json.loads((tmp_path / "result.json").read_text())
    assert data["extra"]["caveat"].startswith("12 poses were tried")
    assert sum(data["extra"]["counts"].values()) == 12
    assert re.search(r"Scored \d+ of \d+ poses", err)


def test_search_lists_baseline_then_short_list(capsys, searched):
    code, out, err = cli(capsys, "search", "--baseline", POSE, "--poses", "8,4", "--workers", "2", "--radius", "0")
    assert code == 0
    table = out.split(NOTICE)[0].splitlines()[2:]
    labels = [line.split("  ")[0] for line in table if line.strip()]
    assert labels[0] == "your pose" and labels[1:] == [chr(ord("A") + i) for i in range(len(labels) - 1)]
    assert len(labels) > 1
    # every pose's six numbers with names and units; each short-listed pose's pose-error check
    assert re.search(r"your pose +toward fingers 0\.0 mm, out of palm 15\.0 mm, toward thumb 20\.0 mm, "
                     r"swing toward fingers 20\.0°, tilt up 0\.0°, roll 0\.0°", out)
    for label in labels[1:]:
        assert re.search(rf"^{label} +toward fingers -?\d+\.\d mm, .*pose-error check: (held 12/12|did not hold: "
                         rf"\d+/12)$", out, re.MULTILINE)
    assert "--pose 0.0,15.0,20.0,20.0,0.0,0.0" in out
    assert re.search(r"Tried poses by status: \d+ feasible, \d+ infeasible, \d+ rejected, 0 error", out)
    # a stderr that is not a terminal gets one line per scored pose
    assert len(re.findall(r"^Scored \d+ of \d+ poses$", err, re.MULTILINE)) > 12


def test_search_where_every_pose_ends_in_error_is_exit_one(capsys, monkeypatch):
    monkeypatch.setattr("easybite.cli.search",
                        lambda cfg, settings=None, **kw: search(cfg, settings, evaluate=error_evaluate, **kw))
    code, out, _ = cli(capsys, "search", "--poses", "4,0", "--workers", "1", "--radius", "0")
    assert code == 1 and "0 feasible" in out and "4 error" in out


@pytest.mark.parametrize("argv, words", [
    (["--poses", "8"], "--poses"),
    (["--poses", "8,2.5"], "--poses"),
    (["--workers", "0"], "workers"),
    (["--baseline", "1,2"], "--baseline"),
    (["--height", "1.7"], "centimetres"),
    (["--utensil", "/nowhere/holder-spoon.stl"], "/nowhere/holder-spoon.stl"),
])
def test_bad_search_input_is_exit_two(capsys, searched, argv, words):
    code, _, err = cli(capsys, "search", "--radius", "0", *argv)
    assert code == 2 and words in err and "Traceback" not in err
    assert searched == []


def test_short_list_labels():
    assert [_label(i) for i in (0, 1, 25, 26, 27, 52)] == ["A", "B", "Z", "AA", "AB", "BA"]


# --- view, gui --------------------------------------------------------------------------------------

def test_view_opens_the_viewer_at_the_neutral_posture(capsys, monkeypatch):
    shown = []
    monkeypatch.setattr("easybite.model.view", lambda sim, q: shown.append((sim, q)))
    code, _, _ = cli(capsys, "view", "--pose", POSE, "--utensil", "fork", "--radius", "0")
    assert code == 0
    ((sim, q),) = shown
    assert sim.pose == TEST_POSE and sim.utensil.kind == "fork"
    assert (q == sim.neutral_q()).all()


def test_view_without_a_pose_shows_the_zero_pose(capsys, monkeypatch):
    shown = []
    monkeypatch.setattr("easybite.model.view", lambda sim, q: shown.append(sim))
    assert cli(capsys, "view")[0] == 0
    assert shown[0].pose == Pose(0, 0, 0, 0, 0, 0)


def test_gui_is_not_installed_yet(capsys):
    code, _, err = cli(capsys, "gui", "--port", "8099")
    assert code == 2 and "not installed" in err and len(err.strip().splitlines()) == 1


def test_no_command_is_exit_two(capsys):
    assert cli(capsys)[0] == 2
    assert cli(capsys, "--help")[0] == 0


# --- the installed command, run for real ----------------------------------------------------------

def test_entry_point_is_installed():
    r = run("presets")
    assert r.returncode == 0 and "wrist-fixed-straight" in r.stdout


@slow
def test_real_score_runs_end_to_end(tmp_path):
    r = run("score", "--pose", POSE, "--radius", "0", "--utensil", "fork", "--out", str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert "shoulder lift" in r.stdout and NOTICE in r.stdout
    assert (tmp_path / "report.html").exists()
    assert json.loads((tmp_path / "result.json").read_text())["poses"][0]["label"] == "your pose"


@slow
def test_no_movement_found_is_exit_zero():
    r = run("score", "--pose", POSE, "--radius", "0", "--utensil", "fork", "--set", "joint.elbow_bend.locked_at=0")
    assert r.returncode == 0 and "No movement found" in r.stdout and "elbow" in r.stdout
