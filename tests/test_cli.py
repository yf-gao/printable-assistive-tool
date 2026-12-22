import html
import json
import multiprocessing
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import TEST_POSE, StandInSolver, variant
from easybite.cli import main
from easybite.condition import list_presets, load_condition, save_condition
from easybite.evaluate import PoseResult, RunConfig, evaluate_pose, run_defaults
from easybite.person import Person
from easybite.pose import POSE_FIELDS, Pose
from easybite.report import short_list_label, write_result_json
from easybite.scene import SceneSetup
from easybite.search import search
from easybite.solver import idle_posture
from easybite.values import NOTICE, TABLE_REST_NOTE, ConfigError
from hand_fixtures import HandFile, refined, right_hand
from holder_poses import BUILDS, ON_SKIN
from standins import error_evaluate, played_pose, stand_in_evaluate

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
    """Search commands run the real search with ``stand_in_evaluate`` in its workers.

    Each search is recorded as (config, settings, result).
    """
    seen = []

    def stand_in_search(cfg, settings=None, **kw):
        result = search(cfg, settings, evaluate=stand_in_evaluate, **kw)
        seen.append((cfg, settings, result))
        return result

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


def test_presets_go_on_past_an_unreadable_condition_of_your_own(capsys, monkeypatch, tmp_path):
    # Deferred [253]: one broken file of the user's stopped the list part-way with exit 2.
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    folder = tmp_path / "conditions"
    folder.mkdir()
    (folder / "a-broken.toml").write_text("name = \n", encoding="utf-8")
    save_condition(folder / "b-fine.toml", load_condition("stiff-elbow"))
    code, out, err = cli(capsys, "presets")
    lines = out.splitlines()
    assert [line.split()[0] for line in lines] == list_presets() and list_presets()[-2:] == ["a-broken", "b-fine"]
    assert "cannot be read:" in lines[-2] and lines[-1].split(None, 1)[1] == load_condition("stiff-elbow").description
    assert code == 2 and err.strip() == ("easybite: error: 1 condition of your own could not be read; "
                                         "its line above says why")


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
    ((cfg, settings, _),) = searched
    assert cfg.conditions == ("wrist-fixed-straight",)
    assert (settings.n_round1, settings.n_round2, settings.workers, settings.shortlist) == (8, 4, 2, 5)
    assert (tmp_path / "result.json").exists() and (tmp_path / "report.html").exists()
    data = json.loads((tmp_path / "result.json").read_text())
    assert data["extra"]["caveat"].startswith("12 poses were tried")
    assert sum(data["extra"]["counts"].values()) == 12
    assert re.search(r"Scored \d+ of \d+ poses", err)


def test_search_lists_baseline_then_short_list(capsys, searched, tmp_path):
    code, out, err = cli(capsys, "search", "--baseline", POSE, "--poses", "8,4", "--workers", "2", "--radius", "0",
                         "--out", str(tmp_path))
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
    assert "--pose=0.0,15.0,20.0,20.0,0.0,0.0" in out
    assert re.search(r"Tried poses by status: \d+ feasible, \d+ infeasible, \d+ rejected, 0 error", out)
    # a stderr that is not a terminal gets one line per scored pose
    assert len(re.findall(r"^Scored \d+ of \d+ poses$", err, re.MULTILINE)) > 12
    # both files say which pose each label is, with the same exact --pose line as the screen
    lines = dict(re.findall(r"^(your pose|[A-Z]+) +toward fingers .*\n +(--pose=\S+)$", out, re.MULTILINE))
    assert list(lines) == labels
    assert json.loads((tmp_path / "result.json").read_text())["extra"]["poses"] == lines
    page = (tmp_path / "report.html").read_text()
    for label, line in lines.items():
        assert html.escape(f'"{label}": "{line}"') in page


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
    assert [short_list_label(i) for i in (0, 1, 25, 26, 27, 52)] == ["A", "B", "Z", "AA", "AB", "BA"]


def test_printed_pose_lines_can_be_typed_back(capsys, searched, monkeypatch):
    code, out, _ = cli(capsys, "search", "--poses", "8,4", "--workers", "2", "--radius", "0")
    assert code == 0
    ((_, _, result),) = searched
    printed = re.findall(r"^ +(--pose=\S+)$", out, re.MULTILINE)
    assert len(printed) == len(result.shortlist)
    negative = [(line, r.pose) for line, r in zip(printed, result.shortlist) if r.pose.toward_fingers_mm < 0]
    assert negative, "the stand-in search should short-list a pose with a negative first number"
    poses = []
    monkeypatch.setattr("easybite.cli.evaluate_pose", lambda cfg, pose, sim=None, **kw: poses.append(pose) or
                        PoseResult(pose, "rejected", (), None, None, None, "Rejected.", ()))
    for line, pose in negative:
        for typed in ([line], line.split("=", 1)):       # as printed, and with a space instead of "="
            assert cli(capsys, "score", *typed, "--radius", "0")[0] == 0
            assert poses.pop() == pose                   # exactly the short-listed numbers


# --- negative pose numbers, output folders ----------------------------------------------------------

NEGATIVE = "-5,15,20,20,0,-7.5"
NEGATIVE_POSE = Pose(-5, 15, 20, 20, 0, -7.5)


@pytest.mark.parametrize("form", [["--pose", NEGATIVE], ["--pose=" + NEGATIVE]])
def test_negative_first_number_is_accepted_by_score(capsys, monkeypatch, form):
    poses = []
    monkeypatch.setattr("easybite.cli.evaluate_pose", lambda cfg, pose, sim=None, **kw: poses.append(pose) or
                        PoseResult(pose, "rejected", (), None, None, None, "Rejected.", ()))
    assert cli(capsys, "score", *form, "--radius", "0")[0] == 0
    assert poses == [NEGATIVE_POSE]


@pytest.mark.parametrize("form", [["--baseline", NEGATIVE], ["--baseline=" + NEGATIVE]])
def test_negative_first_number_is_accepted_by_search(capsys, searched, form):
    code, out, err = cli(capsys, "search", *form, "--poses", "4,0", "--workers", "1", "--radius", "0")
    assert code == 0, err
    ((_, _, result),) = searched
    assert result.baseline.pose == NEGATIVE_POSE
    assert "--pose=-5.0,15.0,20.0,20.0,0.0,-7.5" in out


@pytest.mark.parametrize("form", [["--pose", NEGATIVE], ["--pose=" + NEGATIVE]])
def test_negative_first_number_is_accepted_by_view(capsys, monkeypatch, form):
    shown = []
    monkeypatch.setattr("easybite.model.view", lambda sim, q: shown.append(sim))
    assert cli(capsys, "view", *form)[0] == 0
    assert shown[0].pose == NEGATIVE_POSE


def test_a_negative_value_that_is_not_a_pose_is_still_reported(capsys, scored):
    code, _, err = cli(capsys, "score", "--pose", "-5,15,20,20,0,x")
    assert code == 2 and "roll_deg" in err and scored == []


@pytest.mark.parametrize("option", ["--out", "--export-reference"])
def test_score_folder_that_cannot_be_made_stops_before_solving(capsys, scored, tmp_path, option):
    taken = tmp_path / "taken"
    taken.write_text("a file, not a folder")
    code, _, err = cli(capsys, "score", "--pose", POSE, "--radius", "0", option, str(taken))
    assert code == 2 and str(taken) in err and option in err and len(err.strip().splitlines()) == 1
    assert scored == []


def test_search_folder_that_cannot_be_made_stops_before_searching(capsys, searched, tmp_path):
    taken = tmp_path / "taken"
    taken.write_text("a file, not a folder")
    code, _, err = cli(capsys, "search", "--poses", "4,0", "--radius", "0", "--out", str(taken / "inside"))
    assert code == 2 and str(taken / "inside") in err
    assert searched == []


@pytest.mark.parametrize("command", [["score", "--pose", POSE], ["search", "--poses", "4,0"]])
@pytest.mark.parametrize("mistake", [["--height", "1.7"], ["--from-edge", "500"]])
def test_no_folder_is_made_for_a_run_that_is_refused(capsys, scored, searched, tmp_path, command, mistake):
    folders = ["--out", str(tmp_path / "out")]
    if command[0] == "score":
        folders += ["--export-reference", str(tmp_path / "ref")]
    assert cli(capsys, *command, "--radius", "0", *mistake, *folders)[0] == 2
    assert list(tmp_path.iterdir()) == []
    assert scored == [] and searched == []


def two_files_called_mine(tmp_path) -> list[str]:
    """Two different condition files, both called mine.toml, given as ``--condition`` options."""
    options = []
    for folder, name in (("a", "stiff-elbow"), ("b", "weak-shoulder")):
        (tmp_path / folder).mkdir()
        save_condition(tmp_path / folder / "mine.toml", load_condition(name))
        options += ["--condition", str(tmp_path / folder / "mine.toml")]
    return options


@pytest.mark.parametrize("command", [["score", "--pose", POSE], ["search", "--poses", "4,0", "--workers", "1"]])
def test_two_condition_files_of_one_name_are_refused_before_solving(capsys, scored, searched, tmp_path, command):
    # Final review I5: the refusal came when the result was written, after the run.
    out = tmp_path / "out"
    code, _, err = cli(capsys, *command, "--radius", "0", *two_files_called_mine(tmp_path), "--out", str(out))
    assert code == 2 and "both called mine.toml" in err and len(err.strip().splitlines()) == 1
    assert scored == [] and searched == [] and not out.exists()


# --- view, gui --------------------------------------------------------------------------------------

def test_view_opens_the_viewer_in_the_interfaces_starting_posture(capsys, monkeypatch):
    # Final review M6: the neutral posture put the hand under the table; the page draws idle_posture.
    shown = []
    monkeypatch.setattr("easybite.model.view", lambda sim, q: shown.append((sim, q)))
    code, _, _ = cli(capsys, "view", "--pose", POSE, "--utensil", "fork", "--radius", "0",
                     "--condition", "wrist-fixed-angle")
    assert code == 0
    ((sim, q),) = shown
    assert sim.pose == TEST_POSE and sim.utensil.kind == "fork"
    cfg = RunConfig(utensil="fork", conditions=("wrist-fixed-angle",), scene=SceneSetup(radius_cm=0.0))
    assert (q == idle_posture(sim, run_defaults(cfg))).all() and not (q == sim.neutral_q()).all()


def test_view_without_a_pose_shows_the_zero_pose(capsys, monkeypatch):
    shown = []
    monkeypatch.setattr("easybite.model.view", lambda sim, q: shown.append(sim))
    assert cli(capsys, "view")[0] == 0
    assert shown[0].pose == Pose(0, 0, 0, 0, 0, 0)


def test_gui_starts_the_interface_with_the_host_and_port_given(capsys, monkeypatch):
    from easybite.gui import app
    started = []
    monkeypatch.setattr(app, "run", lambda **kwargs: started.append(kwargs))
    assert cli(capsys, "gui", "--port", "8099", "--host", "127.0.0.2")[0] == 0
    assert cli(capsys, "gui")[0] == 0
    assert started == [{"host": "127.0.0.2", "port": 8099}, {"host": "127.0.0.1", "port": 8080}]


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


# --- pocket-test -----------------------------------------------------------------------------------

def test_pocket_test_command(tmp_path, capsys):
    code, out, err = cli(capsys, "pocket-test", "--out", str(tmp_path / "pt"), "--set", "holder.clearance_mm=0.4")
    assert code == 0, err
    for name in ("pocket-test.stl", "screw.stl", "utensil.stl"):
        assert (tmp_path / "pt" / name).exists() and name in out


def test_pocket_test_refuses_other_settings(tmp_path, capsys):
    code, out, err = cli(capsys, "pocket-test", "--out", str(tmp_path / "pt"), "--set", "bite.food_mass_g=20")
    assert code == 2 and "only holder settings" in err
    assert not (tmp_path / "pt").exists()


def test_pocket_test_refuses_a_missing_utensil(tmp_path, capsys):
    code, out, err = cli(capsys, "pocket-test", "--out", str(tmp_path), "--utensil", str(tmp_path / "nope.stl"))
    assert code == 2 and "not found" in err


@pytest.mark.parametrize("setting", ["holder.screw_diameter_mm=6", "holder.screw_pitch_mm=10",
                                     "holder.knob_diameter_mm=10.5"])
def test_pocket_test_refuses_a_screw_that_cannot_work(tmp_path, capsys, setting):
    code, out, err = cli(capsys, "pocket-test", "--out", str(tmp_path / "pt"), "--set", setting)
    assert code == 2 and setting.split("=")[0] in err
    assert not (tmp_path / "pt").exists()


# --- holder ----------------------------------------------------------------------------------------

def pose_text(pose):
    return ",".join(repr(float(getattr(pose, f))) for f in POSE_FIELDS)


@pytest.fixture
def saved_result(tmp_path):
    scene = SceneSetup(radius_cm=0)
    path = tmp_path / "saved" / "result.json"
    path.parent.mkdir()
    write_result_json(path, RunConfig(scene=scene), [("your pose", played_pose(pose=BUILDS, setup=scene))])
    return path


def test_holder_command_with_a_pose(tmp_path, capsys):
    assert main(["holder", "--pose", pose_text(BUILDS), "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "The holder was built." in out and "The replay was not done" in out and (tmp_path / "holder.stl").exists()


def test_holder_command_refused(tmp_path, capsys):
    assert main(["holder", "--pose", pose_text(ON_SKIN), "--out", str(tmp_path / "o")]) == 0
    assert "No room for the pocket" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()                 # a refused holder makes no folder


def test_holder_command_error_makes_no_folder(tmp_path, capsys, monkeypatch):
    from easybite.holder import assemble

    def fault(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(assemble, "_bridge", fault)
    assert main(["holder", "--pose", pose_text(BUILDS), "--out", str(tmp_path / "o")]) == 1
    assert "RuntimeError: boom" in capsys.readouterr().out and not (tmp_path / "o").exists()


def test_holder_command_bad_request_makes_no_folder(tmp_path, capsys):
    assert main(["holder", "--pose", pose_text(BUILDS), "--set", "holder.wall_mm=-1", "--out", str(tmp_path / "o")]) == 2
    assert "holder.wall_mm" in capsys.readouterr().err and not (tmp_path / "o").exists()


def test_holder_command_refuses_a_utensil_that_is_not_the_saved_one(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path / "cfg"))
    stl, toml = variant(tmp_path)
    scene = SceneSetup(radius_cm=0)
    result = tmp_path / "result.json"
    write_result_json(result, RunConfig(utensil=str(stl), scene=scene), [("A", played_pose(pose=BUILDS, setup=scene))])
    folder = tmp_path / "cfg" / "utensils"
    folder.mkdir(parents=True)
    (folder / stl.name).write_bytes(stl.read_bytes() + b"\n")     # the same name, other bytes
    (folder / toml.name).write_text(toml.read_text())
    code, out, err = cli(capsys, "holder", "--result", str(result), "--label", "A", "--out", str(tmp_path / "o"))
    assert code == 2 and stl.name in err and "SHA-256" in err and not (tmp_path / "o").exists()


def test_holder_command_refuses_a_malformed_movement(tmp_path, capsys, saved_result):
    data = json.loads(saved_result.read_text())
    del data["poses"][0]["points"][0]["joint_angles_deg"]
    saved_result.write_text(json.dumps(data))
    code, out, err = cli(capsys, "holder", "--result", str(saved_result), "--label", "your pose",
                         "--out", str(tmp_path / "o"))
    assert code == 2 and "result.json" in err and "joint_angles_deg" in err and "Traceback" not in err
    assert not (tmp_path / "o").exists()


def test_holder_command_takes_a_user_condition_from_the_result(tmp_path, capsys, monkeypatch):
    # The user's condition (here, the hand's posture) is edited after the result was saved: the holder is built for
    # the run as saved, so it comes out the same.
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path / "cfg"))
    own = tmp_path / "cfg" / "conditions" / "my-hand.toml"
    own.parent.mkdir(parents=True)

    def mine(posture):
        own.write_text(f'name = "My hand"\ndescription = "mine"\nhand_posture = "{posture}"\n', encoding="utf-8")

    mine("relaxed")
    scene = SceneSetup(radius_cm=0)
    result = tmp_path / "result.json"
    write_result_json(result, RunConfig(conditions=("my-hand",), scene=scene),
                      [("A", played_pose(pose=BUILDS, setup=scene))])
    args = ["holder", "--result", str(result), "--label", "A"]
    first = cli(capsys, *args, "--out", str(tmp_path / "a"))
    mine("gripping")                                  # level 1 rejects BUILDS with a gripping hand
    second = cli(capsys, *args, "--out", str(tmp_path / "b"))
    assert first[0] == second[0] == 0 and "The holder was built." in first[1]
    assert first[1].replace(str(tmp_path / "a"), "OUT") == second[1].replace(str(tmp_path / "b"), "OUT")
    for name in ("holder.json", "README.txt", "holder.stl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert json.loads((tmp_path / "a" / "holder.json").read_text())["config"]["conditions"] == ["my-hand"]


def test_result_and_pose_together_refused(tmp_path):
    assert main(["holder", "--pose", pose_text(BUILDS), "--result", "r.json", "--label", "A", "--out", str(tmp_path)]) == 2


@pytest.mark.parametrize("extra", [["--height", "170"], ["--utensil", "fork"], ["--set", "bite.food_mass_g=20"]])
def test_result_with_a_common_option_refused(tmp_path, capsys, saved_result, extra):
    assert main(["holder", "--result", str(saved_result), "--label", "your pose", "--out", str(tmp_path / "o"),
                 *extra]) == 2
    assert "--result" in capsys.readouterr().err and not (tmp_path / "o").exists()


def test_result_needs_a_label_and_a_label_a_result(tmp_path, capsys, saved_result):
    assert main(["holder", "--result", str(saved_result), "--out", str(tmp_path)]) == 2
    assert "--label" in capsys.readouterr().err
    assert main(["holder", "--pose", pose_text(BUILDS), "--label", "A", "--out", str(tmp_path)]) == 2
    assert main(["holder", "--out", str(tmp_path)]) == 2


def test_unknown_label_names_the_labels(tmp_path, saved_result, capsys):
    assert main(["holder", "--result", str(saved_result), "--label", "Z", "--out", str(tmp_path)]) == 2
    assert "no pose labelled 'Z'; the file has: your pose" in capsys.readouterr().err


def test_bad_scale_refused(tmp_path, capsys):
    assert main(["holder", "--pose", pose_text(BUILDS), "--scale", "3", "--out", str(tmp_path)]) == 2
    assert "scale factor: must be a number from 0.5 to 2" in capsys.readouterr().err


def test_holder_setting_and_the_run_setting_are_split(tmp_path, capsys):
    assert main(["holder", "--pose", pose_text(BUILDS), "--set", "holder.wall_mm=2.6",
                 "--set", "bite.food_mass_g=20", "--out", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "holder.json").read_text())
    assert data["settings"]["wall_mm"] == {"value": 2.6, "source": "user"}
    assert data["config"]["overrides"] == {"bite.food_mass_g": 20.0}


def test_holder_command_with_a_saved_result_replays(tmp_path, saved_result, capsys):
    assert main(["holder", "--result", str(saved_result), "--label", "your pose", "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "The holder was built." in out and "was not done" not in out
    data = json.loads((tmp_path / "o" / "holder.json").read_text())
    assert data["replay"]["outcome"] in ("clear", "hits")


def test_holder_closed_end_and_position(tmp_path):
    assert main(["holder", "--pose", pose_text(BUILDS), "--closed-end", "little-finger", "--band-position", "30",
                 "--out", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "holder.json").read_text())
    assert data["request"]["closed_end"] == "little_finger" and data["request"]["toward_fingers_mm"] == 30.0


def test_holder_out_folder_that_cannot_be_made_is_a_mistake(tmp_path, capsys):
    # The folder is made once the holder is built (so a refusal leaves none); one that cannot be made is exit 2.
    (tmp_path / "file").write_text("x")
    assert main(["holder", "--pose", pose_text(BUILDS), "--out", str(tmp_path / "file" / "sub")]) == 2
    assert "--out" in capsys.readouterr().err


def test_no_strap_openings_flag(tmp_path, capsys):
    assert main(["holder", "--pose", pose_text(BUILDS), "--no-strap-openings", "--out", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "holder.json").read_text())["request"]["strap_openings"] is False


# --- holder on an uploaded hand --------------------------------------------------------------------

@pytest.fixture(scope="module")
def hand_file(tmp_path_factory):
    return HandFile(refined(right_hand(), 6.0)).write(tmp_path_factory.mktemp("private-folder"), "my-hand")


def test_holder_command_with_a_hand_shapes_the_band_to_it(tmp_path, capsys, hand_file):
    code, out, err = cli(capsys, "holder", "--hand", str(hand_file), "--pose", "45,20,10,30,0,0", "--out",
                         str(tmp_path / "h"))
    assert code == 0 and "The holder was built." in out, err
    assert {p.name for p in (tmp_path / "h").iterdir()} == {"holder.stl", "screw.stl", "pocket-test.stl", "holder.json",
                                                            "README.txt"}
    text = (tmp_path / "h" / "holder.json").read_text()
    request = json.loads(text)["request"]
    assert (request["clip"], request["hand"], request["scale"]) == ("contoured", "my-hand.stl", None)
    assert "private-folder" not in text + out + (tmp_path / "h" / "README.txt").read_text()


def test_holder_command_puts_a_named_clip_on_the_hand(tmp_path, capsys, hand_file):
    code, _, err = cli(capsys, "holder", "--hand", str(hand_file), "--clip", "example", "--scale", "1.1", "--pose",
                       pose_text(BUILDS), "--out", str(tmp_path / "h"))
    assert code == 0, err
    request = json.loads((tmp_path / "h" / "holder.json").read_text())["request"]
    assert (request["clip"], request["hand"], request["scale"]) == ("example", "my-hand.stl", 1.1)


@pytest.mark.parametrize("given, hand, words", [
    (["--clip", "contoured"], False, "no hand was given"), (["--scale", "1.1"], True, "takes no scale factor"),
    (["--clip", "contoured", "--scale", "1.1"], True, "takes no scale factor"),
    (["--arm", "left"], True, "This hand model is a right hand, but the run is for the left arm.")])
def test_holder_command_refuses_a_hand_or_band_that_does_not_fit_the_run(tmp_path, capsys, hand_file, given, hand,
                                                                         words):
    code, _, err = cli(capsys, "holder", *(["--hand", str(hand_file)] if hand else []), *given, "--pose",
                       pose_text(BUILDS), "--out", str(tmp_path / "o"))
    assert code == 2 and words in err and not (tmp_path / "o").exists()


@pytest.mark.parametrize("given, clip", [([], "example"), (["--clip", "example"], "example"),
                                         (["--hand", "h.stl"], "contoured"),
                                         (["--hand", "h.stl", "--clip", "my.stl"], "my.stl")])
def test_the_clip_defaults_to_the_hand_when_there_is_one(monkeypatch, capsys, tmp_path, given, clip):
    from easybite.holder import assemble
    asked = []

    def ask(cfg, pose, request):
        asked.append(request)
        raise ConfigError("stop here")

    monkeypatch.setattr(assemble, "generate_holder", ask)
    assert cli(capsys, "holder", *given, "--pose", pose_text(BUILDS), "--out", str(tmp_path / "o"))[0] == 2
    assert asked[0].clip == clip and asked[0].hand == ("h.stl" if "--hand" in given else None)
