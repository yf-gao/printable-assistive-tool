import base64
import html
import json
import math
import re
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import TEST_POSE, Qn, assert_no_network_references, found, not_found_result
from easybite.bite import ScoopChoice, timeline
from easybite.condition import JOINTS, apply_conditions, load_condition
from easybite.curve import JointCurve, n_control
from easybite.evaluate import FEASIBLE_REASON, REJECTED_REASON, PointResult, PoseResult, RunConfig, build, \
    run_defaults
from easybite.measures import Headline, measure_bite
from easybite.person import Person
from easybite.pose import Pose
from easybite.problems import segment_grid
from easybite.report import COLUMNS, SCHEMA_VERSION, check_words, notices, point_rows, pose_option, pose_words, \
    result_cells, result_dict, search_extra, terminal_table, write_report_html, write_result_json
from easybite.scene import SceneSetup
from easybite.search import Robustness
from easybite.solver import BiteResult, StyleAttempt, _measure, phase_at
from easybite.symbolic import params_of
from easybite.values import NOTICE, TABLE_REST_NOTE, load_defaults

D = load_defaults()
CFG = RunConfig(scene=SceneSetup(radius_cm=0.0))
# The worst headline of the hand-built feasible pose: the cells the brief expects.
HEADLINE = Headline(shoulder_lift_deg=31.2, trunk_lean_deg=7.6, neck_bend_deg=14.5, margin_deg=18.0,
                    margin_joint="elbow_bend", effort_share=0.34, effort_joint="shoulder_lift")


# --- hand-built results -------------------------------------------------------------------------

def run_model(cfg=CFG):
    """``build(cfg)`` with the pose and the centre point the hand-built results are for."""
    sim = build(cfg)
    sim.set_pose(TEST_POSE)
    sim.set_dish("plate", 0.20, 0.05)
    return sim


def made_bite(sim, defaults=D, dt=0.025, style="pitch", converged=True):
    """A ``found`` spoon bite measured the way the solver measures one, on a verification grid of step ``dt``.

    The arm rises to the mouth and back along a hand-made curve; times, postures, torques, palm wrenches and
    cost come from ``solver._measure`` on ``sim`` (pose and dish set), so they are what a solved bite holds.
    """
    tl = timeline("spoon", "pitch" if style == "pitch" else "roll_left", defaults)
    up = np.sin(np.linspace(0.0, np.pi, n_control(tl.T, 0.3)))
    control = np.stack([Qn(sim, shoulder_plane=60, shoulder_lift=10 + 20 * k, elbow_bend=60 + 50 * k,
                           forearm_rotation=30, wrist_bend=10 * k, trunk_lean_forward=5 * k, neck_bend=12 * k)
                        for k in up])
    curve = JointCurve(tl.T, control)
    choice = ScoopChoice(math.radians(30.0), 0.01, -0.005)
    times, Q, torques, wrenches, cost = _measure(sim, tl, choice, curve, segment_grid(tl, dt),
                                                 params_of(sim, defaults), defaults)
    attempts = (StyleAttempt(style if style == "pitch" else "roll_left", "found", cost.total, "made by hand"),)
    return BiteResult("found", "spoon", style, tl, choice, curve, times, Q, torques, wrenches, cost, converged,
                      None, attempts, 4, 0, f"Movement found with a {style} scoop (made by hand).")


def feasible_pose(bite, sim, worst=HEADLINE, scoops=("pitch",)):
    measures = replace(measure_bite(sim, bite), headline=worst)
    point = PointResult("plate", 0.20, 0.05, bite, measures)
    return PoseResult(TEST_POSE, "feasible", (point,), worst, measures.score, measures.rula, FEASIBLE_REASON,
                      scoops)


@pytest.fixture(scope="module")
def sim():
    return run_model()


@pytest.fixture(scope="module")
def bite(sim):
    return made_bite(sim)


@pytest.fixture(scope="module")
def feasible(sim, bite):
    return feasible_pose(bite, sim)


@pytest.fixture(scope="module")
def feasible_unconverged(sim, bite):
    return feasible_pose(replace(bite, converged=False), sim)


@pytest.fixture(scope="module")
def fork_feasible(sim):
    rows = np.stack([Qn(sim, shoulder_lift=20 * k, elbow_bend=60 + 30 * k) for k in (0.0, 0.5, 1.0)])
    fork = replace(found(rows, sim), kind="fork", scoop_style=None)
    return feasible_pose(fork, sim, scoops=())


@pytest.fixture(scope="module")
def infeasible():
    point = PointResult("plate", 0.20, 0.05, not_found_result, None)
    return PoseResult(TEST_POSE, "infeasible", (point,), None, None, None,
                      "No movement found: a hand-built result, with the plate 20 cm from the table edge "
                      "and 5 cm sideways.", ())


@pytest.fixture(scope="module")
def errored():
    bite = replace(not_found_result, outcome="error", blocker=None, message="The solver failed: RuntimeError: boom.")
    point = PointResult("plate", 0.20, 0.05, bite, None)
    return PoseResult(TEST_POSE, "error", (point,), None, None, None,
                      "The solver failed: RuntimeError: boom, with the plate 20 cm from the table edge "
                      "and 5 cm sideways.", ())


@pytest.fixture(scope="module")
def rejected():
    return PoseResult(TEST_POSE, "rejected", (), None, None, None, REJECTED_REASON, ())


@pytest.fixture(scope="module")
def cfg():
    return CFG


@pytest.fixture(scope="module")
def rows(feasible, infeasible, errored, rejected, fork_feasible):
    return [("your pose", feasible), ("C", infeasible), ("D", errored), ("R", rejected), ("F", fork_feasible)]


@pytest.fixture(scope="module")
def healthy_settings():
    return apply_conditions(D, [load_condition("healthy")])


@pytest.fixture(scope="module")
def weak_shoulder_settings():
    return apply_conditions(D, [load_condition("weak-shoulder")])


def no_constants(name):
    raise ValueError(f"{name} is not valid JSON")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=no_constants)


# --- the brief's tests ---------------------------------------------------------------------------

def test_cells_for_a_feasible_pose(feasible):
    c = result_cells("A", feasible)
    assert c["shoulder_lift"] == "31°" and c["margin"] == "18° (elbow bend)" and c["effort"] == "34% (shoulder lift)"


def test_infeasible_has_no_numbers(infeasible):
    c = result_cells("C", infeasible)
    assert c["shoulder_lift"] == c["sort_order"] == "" and c["status"].startswith("No movement found")


def test_error_is_worded_differently(errored):
    c = result_cells("D", errored); assert c["status"].startswith("Error:") and "No movement found" not in c["status"]


def test_scoop_cell(feasible, fork_feasible):
    assert result_cells("A", feasible)["scoop"] in {"pitch", "roll", "pitch, roll", "roll, pitch"} and result_cells("F", fork_feasible)["scoop"] == ""


def test_unconverged_result_is_flagged(feasible_unconverged):
    assert "may not be the lowest" in result_cells("A", feasible_unconverged)["status"]


def test_sort_order_heading():
    assert dict(COLUMNS)["sort_order"] == "sort order (not a verdict)"


def test_notices(healthy_settings, weak_shoulder_settings):
    assert notices(healthy_settings) == [NOTICE]
    assert notices(weak_shoulder_settings) == [NOTICE, TABLE_REST_NOTE]


def test_terminal_table_carries_the_notice(feasible):
    assert NOTICE in terminal_table([("your pose", feasible)])


def test_json_is_complete_and_stable(tmp_path, cfg, rows):
    write_result_json(tmp_path / "a.json", cfg, rows); write_result_json(tmp_path / "b.json", cfg, rows)
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    d = json.loads((tmp_path / "a.json").read_text())
    assert d["schema_version"] == 1 and d["notices"][0] == NOTICE and d["config"]["utensil"] == "spoon"
    p = d["poses"][0]["points"][0]
    assert {"dish", "from_edge_cm", "sideways_cm", "outcome", "n_starts", "n_refinements", "converged", "scoop_style", "scoop_heading_deg",
            "attempts", "times_s", "phases", "joint_angles_deg", "torques_nm", "palm_wrench", "measures"} <= set(p)
    assert p["times_s"][1] - p["times_s"][0] == pytest.approx(0.1)        # stored at 0.1 s, not at the fine grid
    assert isinstance(d["sources"]["joints"]["elbow_bend"]["range_max"], str)


def test_html_has_table_plots_and_notice(tmp_path, cfg, rows):
    write_report_html(tmp_path / "r.html", cfg, rows); h = (tmp_path / "r.html").read_text()
    assert NOTICE in h and "sort order (not a verdict)" in h and h.count("<img") >= 11
    assert_no_network_references(h)


# --- cells ---------------------------------------------------------------------------------------

def test_every_cell_is_a_column(rows):
    for label, r in rows:
        assert list(result_cells(label, r)) == [key for key, _ in COLUMNS]
    assert dict(COLUMNS)["rula"] == "RULA (coarse; made for healthy workers)"


def test_feasible_cells(feasible):
    c = result_cells("A", feasible)
    assert c["pose"] == "A" and c["trunk_lean"] == "8°" and c["neck_bend"] == "15°"      # whole degrees, half up
    assert c["sort_order"] == f"{feasible.score:.3f}" and c["rula"] == str(feasible.rula) and c["status"] == ""


def test_a_failed_pose_has_no_numbers(infeasible, errored, rejected):
    for r in (infeasible, errored, rejected):
        c = result_cells("X", r)
        assert all(c[k] == "" for k in ("shoulder_lift", "trunk_lean", "neck_bend", "margin", "effort",
                                        "sort_order", "rula"))
    assert result_cells("R", rejected)["status"] == REJECTED_REASON
    assert result_cells("D", errored)["status"] == "Error: " + errored.reason


def test_no_free_joint_and_no_free_arm_joint(feasible):
    locked = replace(HEADLINE, margin_deg=math.inf, margin_joint="", effort_share=0.0, effort_joint="")
    c = result_cells("L", replace(feasible, worst=locked))
    assert c["margin"] == "no free joint" and c["effort"] == "0% (no free arm joint)"


def test_roll_scoop_cell(feasible):
    assert result_cells("A", replace(feasible, scoops_used=("roll", "pitch")))["scoop"] == "roll, pitch"


def test_terminal_table(feasible, infeasible, weak_shoulder_settings):
    text = terminal_table([("your pose", feasible), ("C", infeasible)])
    lines = text.splitlines()
    assert "sort order (not a verdict)" in lines[0] and "RULA (coarse; made for healthy workers)" in lines[0]
    assert lines[2].startswith("your pose") and "18° (elbow bend)" in lines[2]
    assert lines[3].startswith("C ") and "No movement found" in lines[3]
    assert TABLE_REST_NOTE not in text
    assert terminal_table([("A", feasible)], weak_shoulder_settings).endswith(NOTICE + "\n" + TABLE_REST_NOTE)


# --- result file -----------------------------------------------------------------------------------

def test_the_movement_is_the_fine_grid_rows_at_each_tenth_of_a_second(tmp_path, cfg, feasible, bite):
    d = result_dict(cfg, [("A", feasible)])
    p = d["poses"][0]["points"][0]
    T = bite.timeline.T
    assert p["times_s"] == pytest.approx(np.arange(0, round(T / 0.1) + 1) * 0.1, abs=1e-9) and p["times_s"][-1] == T
    rows = [int(np.argmin(np.abs(bite.times - t))) for t in p["times_s"]]
    for i, name in enumerate(JOINTS):
        assert p["joint_angles_deg"][name] == [round(math.degrees(bite.Q[k, i]), 6) + 0.0 for k in rows]
        assert p["torques_nm"][name] == [round(float(bite.torques[k, i]), 6) + 0.0 for k in rows]
    assert p["palm_wrench"]["force_n"][3] == [round(float(x), 6) + 0.0 for x in bite.palm_wrenches[rows[3], :3]]
    assert p["phases"] == [phase_at(bite, t) for t in bite.times[rows]]
    assert p["phases"][0] == "load" and p["phases"][-1] == "return" and "carry" in p["phases"]
    assert p["scoop_heading_deg"] == pytest.approx(30.0) and p["scoop_style"] == "pitch"
    assert p["from_edge_cm"] == 20.0 and p["sideways_cm"] == 5.0


def test_off_the_fine_grid_the_movement_is_taken_from_the_model(cfg, sim, bite):
    coarse = made_bite(sim, dt=0.03)                   # 0.1 s is not on a 0.03 s grid
    assert np.min(np.abs(coarse.times - 0.1)) > 1e-3
    on = result_dict(cfg, [("A", feasible_pose(bite, sim))])["poses"][0]["points"][0]
    off = result_dict(cfg, [("A", feasible_pose(coarse, sim))])["poses"][0]["points"][0]
    assert off["times_s"] == pytest.approx(on["times_s"], abs=1e-9) and off["phases"] == on["phases"]
    for key in ("joint_angles_deg", "torques_nm"):
        for name in JOINTS:
            assert off[key][name] == pytest.approx(on[key][name], abs=2e-6)
    for key in ("force_n", "torque_nm"):
        assert np.allclose(off["palm_wrench"][key], on["palm_wrench"][key], atol=2e-6)


def test_the_last_instant_is_stored_when_the_bite_is_not_whole_tenths():
    cfg = RunConfig(scene=SceneSetup(radius_cm=0.0), overrides=(("bite.stroke_s", 1.05),))
    sim = run_model(cfg)
    bite = made_bite(sim, run_defaults(cfg))
    assert bite.timeline.T == pytest.approx(5.75)
    t = result_dict(cfg, [("A", feasible_pose(bite, sim))])["poses"][0]["points"][0]["times_s"]
    assert t[-2:] == [5.7, 5.75] and len(t) == 59


def test_failed_points_and_poses_are_written(cfg, rows):
    d = result_dict(cfg, rows)
    assert [p["label"] for p in d["poses"]] == ["your pose", "C", "D", "R", "F"]
    c, e, r = d["poses"][1], d["poses"][2], d["poses"][3]
    assert c["status"] == "infeasible" and c["worst"] is None and c["score"] is None
    assert c["points"][0]["outcome"] == "not_found" and c["points"][0]["times_s"] is None
    assert c["points"][0]["blocker"]["subject"] == "elbow_bend" and c["points"][0]["measures"] is None
    assert e["points"][0]["outcome"] == "error" and e["cells"]["status"].startswith("Error:")
    assert r["status"] == "rejected" and r["points"] == []
    assert d["poses"][0]["pose"]["out_of_palm_mm"] == 15 and d["poses"][0]["cells"]["margin"] == "18° (elbow bend)"


def test_no_infinity_or_nan_in_the_result_file(tmp_path, cfg, feasible):
    locked = replace(HEADLINE, margin_deg=math.inf, margin_joint="")
    pose = replace(feasible, worst=locked)
    write_result_json(tmp_path / "r.json", cfg, [("L", pose)], extra={"odd": [math.nan, -math.inf, 1.0]})
    text = (tmp_path / "r.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    d = read_json(tmp_path / "r.json")
    assert d["poses"][0]["worst"]["margin_deg"] is None and d["poses"][0]["worst"]["margin_joint"] == ""
    assert d["extra"] == {"odd": [None, None, 1.0]}


def test_extra_is_kept(cfg, feasible):
    extra = {"caveat": "12 poses were tried. A better pose outside those tried may exist.", "tried": 12}
    assert result_dict(cfg, [("A", feasible)], extra)["extra"] == extra
    assert "extra" not in result_dict(cfg, [("A", feasible)])


def test_sources_follow_conditions_and_overrides(feasible):
    cfg = RunConfig(conditions=("healthy", "weak-shoulder"), scene=SceneSetup(radius_cm=0.0),
                    overrides=(("bite.food_mass_g", 12.0), ("joint.elbow_bend.range_max", 120.0)))
    d = result_dict(cfg, [("A", feasible)])
    s = d["sources"]
    weak = load_condition("weak-shoulder").joint["shoulder_lift"]["strength_scale"].source
    assert s["bite"]["food_mass_g"] == "user" and s["joints"]["elbow_bend"]["range_max"] == "user"
    assert s["joints"]["shoulder_lift"]["strength_pos"] == weak
    assert s["joints"]["elbow_bend"]["range_min"] == D["joints"]["elbow_bend"]["range_min"].source
    assert s["joints"]["elbow_bend"]["locked_at"] == "definition"
    assert s["scene"]["radius_cm"] == "user" and s["scene"]["from_edge_cm"] == D["scene"]["from_edge_cm"].source
    assert s["solver"]["dt_verify_s"] == "definition" and s["hand"]["postures"]["relaxed"]["fingers"] == "estimate"
    assert d["notices"] == [NOTICE, TABLE_REST_NOTE]


def test_the_settings_of_an_uploaded_hand_are_not_in_a_runs_sources(feasible):
    from easybite.holder.settings import CUSTOM_HAND_SETTINGS
    holder = result_dict(CFG, [("A", feasible)])["sources"]["holder"]
    assert "clearance_mm" in holder and not set(holder) & set(CUSTOM_HAND_SETTINGS)


def test_a_hand_posture_table_has_its_sources(feasible):
    posture = {"fingers": [10.0, 10.0, 10.0], "thumb": [10.0, 10.0, 10.0, 10.0]}
    cfg = RunConfig(scene=SceneSetup(radius_cm=0.0), overrides=(("hand_posture", posture),))
    assert result_dict(cfg, [("A", feasible)])["sources"]["hand_posture"] == {"fingers": "user", "thumb": "user"}


def test_the_result_file_follows_its_schema_version(cfg, feasible):
    assert result_dict(cfg, [("A", feasible)])["schema_version"] == SCHEMA_VERSION == 1


# --- HTML -----------------------------------------------------------------------------------------

def test_html_shows_cells_notes_failures_and_sources(tmp_path, rows):
    cfg = RunConfig(conditions=("weak-shoulder",), scene=SceneSetup(radius_cm=0.0))
    write_report_html(tmp_path / "r.html", cfg, rows, extra={"caveat": "5 poses were tried."})
    h = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert h.startswith("<!DOCTYPE html>") and TABLE_REST_NOTE in h and "5 poses were tried." in h
    assert "18° (elbow bend)" in h and "RULA (coarse; made for healthy workers)" in h
    assert "No movement found: a hand-built result" in h and "Error: The solver failed" in h
    assert "joints.elbow_bend.range_max" in h
    body = h.split("<body")[1]
    assert h.count("<img") == 2 * len(JOINTS)          # the two feasible poses; none for the failed ones
    assert "<script" not in body and "src=\"data:image/png;base64," in body


def test_html_escapes_text(tmp_path, cfg, feasible):
    write_report_html(tmp_path / "r.html", cfg, [("<b>&", feasible)])
    h = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "<b>&" not in h and "&lt;b&gt;&amp;" in h


def test_the_html_is_the_same_bytes_each_time(tmp_path, cfg, rows):
    write_report_html(tmp_path / "a.html", cfg, rows); write_report_html(tmp_path / "b.html", cfg, rows)
    assert (tmp_path / "a.html").read_bytes() == (tmp_path / "b.html").read_bytes()
    png = re.search(r'base64,([^"]*)"', (tmp_path / "a.html").read_text()).group(1)
    assert b"Matplotlib" not in base64.b64decode(png)          # no version in the images


def test_a_cited_address_is_text_not_a_reference(tmp_path, feasible):
    condition = tmp_path / "cited.toml"
    condition.write_text('name = "Cited"\ndescription = "A citation with an address."\n[joint.elbow_bend]\n'
                         'range_max = { value = 120, source = "Study, https://example.org/s?a=1&b=2" }\n',
                         encoding="utf-8")
    cfg = RunConfig(conditions=("healthy", str(condition)), scene=SceneSetup(radius_cm=0.0))
    write_report_html(tmp_path / "r.html", cfg, [("A", feasible)])
    h = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "Study, https://example.org/s?a=1&amp;b=2" in h
    assert_no_network_references(h)


def test_the_network_check_catches_references():
    assert_no_network_references('<img src="data:image/png;base64,AAAA"><a href="#x">x</a><p>see https://a.org</p>')
    for page in ('<script>1</script>', '<link rel="stylesheet" href="s.css">', '<style>@import "s.css";</style>',
                 '<img src="https://a.org/i.png">', "<a href='//a.org'>a</a>", '<img src=pic.png>',
                 '<div style="background: url(https://a.org/b.png)"></div>'):
        with pytest.raises(AssertionError):
            assert_no_network_references(page)


def test_sources_of_the_person(feasible):
    default = result_dict(CFG, [("A", feasible)])["sources"]["person"]
    assert default == {"height_cm": "estimate", "weight_kg": "estimate", "arm": "definition"}
    cfg = RunConfig(person=Person(height_cm=158.0, arm="left"), scene=SceneSetup(radius_cm=0.0))
    assert result_dict(cfg, [("A", feasible)])["sources"]["person"] == \
        {"height_cm": "user", "weight_kg": "estimate", "arm": "user"}


# --- the pose-error check in words (final review I7) ------------------------------------------------------

@pytest.mark.parametrize("n_feasible, n_tried, holds, words", [
    (12, 12, True, "held 12/12"), (9, 12, False, "did not hold: 9/12"), (0, 0, False, "not checked"),
    (5, 5, False, "checked 5 of 12, cancelled"), (3, 7, False, "checked 7 of 12, cancelled")])
def test_check_words(n_feasible, n_tried, holds, words):
    assert check_words(Robustness(holds, n_feasible, n_tried, 12, None)) == words


def test_a_searchs_check_words_reach_the_result_file_and_the_report(tmp_path, cfg, feasible):
    result = SimpleNamespace(caveat="1 poses were tried.", counts={"feasible": 1})
    labeled = [("A", feasible, Robustness(False, 0, 0, 12, None)), ("B", feasible, Robustness(False, 4, 4, 12, None))]
    extra = search_extra(result, labeled)
    assert extra["pose_error_check_words"] == {"A": "not checked", "B": "checked 4 of 12, cancelled"}
    rows = [(label, r) for label, r, _ in labeled]
    write_result_json(tmp_path / "result.json", cfg, rows, extra)
    write_report_html(tmp_path / "report.html", cfg, rows, extra)
    assert read_json(tmp_path / "result.json")["extra"]["pose_error_check_words"] == extra["pose_error_check_words"]
    page = (tmp_path / "report.html").read_text()
    assert "not checked" in page and "checked 4 of 12, cancelled" in page and "did not hold" not in page


# --- every tested point in the report and on the terminal (final review I1) --------------------------------

@pytest.fixture(scope="module")
def three_of_four_failing(bite, sim):
    """A pose that fails at three of its four tested points: two with no movement, one an error."""
    error = replace(not_found_result, outcome="error", blocker=None, message="The solver failed: RuntimeError: boom.")
    good = PointResult("plate", 0.20, 0.05, bite, measure_bite(sim, bite))
    points = (good, PointResult("plate", 0.25, 0.05, not_found_result, None),
              PointResult("plate", 0.20, 0.10, error, None), PointResult("bowl", 0.20, 0.05, not_found_result, None))
    return PoseResult(TEST_POSE, "error", points, None, None, None, "first failure only", ("pitch",))


def test_the_terminal_lists_every_failing_point(three_of_four_failing):
    text = terminal_table([("your pose", three_of_four_failing)])
    lines = text.splitlines()
    start = lines.index("Tested points with no movement:")
    failing = lines[start + 1:start + 4]
    assert len(failing) == 3 and all(line.startswith("your pose: ") for line in failing)
    assert "plate 25 cm from the table edge and 5 cm sideways" in failing[0] and "No movement found" in failing[0]
    assert failing[1].startswith("your pose: Error: The solver failed") and "10 cm sideways" in failing[1]
    assert "the bowl 20 cm" in failing[2]
    assert lines[start + 4] == "" and lines[start + 5] == NOTICE


def test_a_terminal_table_with_every_point_found_has_no_failing_lines(feasible):
    assert "Tested points with no movement" not in terminal_table([("your pose", feasible)])


def test_the_report_has_a_table_of_every_tested_point_under_each_pose(tmp_path, cfg, feasible,
                                                                      three_of_four_failing, rejected):
    rows = [("your pose", three_of_four_failing), ("A", feasible), ("R", rejected)]
    write_report_html(tmp_path / "r.html", cfg, rows)
    h = (tmp_path / "r.html").read_text()
    section = h[h.index("<h2>Every tested point</h2>"):h.index("<h2>Setup</h2>")]
    assert section.count("<table>") == 2 and "No point was tested" in section
    for row in point_rows(three_of_four_failing):        # the page's expanded rows, cell for cell
        assert "<tr>" + "".join(f"<td>{html.escape(row[key])}</td>" for key, _ in COLUMNS) + "</tr>" in section
    assert "plate, ring 1 (25 cm from the edge, 5 cm sideways)" in section and "Error: The solver failed" in section
    assert html.escape(pose_words(TEST_POSE)) in section
    assert_no_network_references(h)


# --- the six pose numbers (final review I2) ----------------------------------------------------------------

def test_pose_words_are_the_exact_numbers_of_the_pose_option():
    pose = Pose(2.150101438164711, 31.373960077762604, -11.644508466124535, 57.298151291906834, -0.0, 60.0)
    words = pose_words(pose)
    assert words == ("toward fingers 2.150101438164711 mm, out of palm 31.373960077762604 mm, "
                     "toward thumb -11.644508466124535 mm, swing toward fingers 57.298151291906834°, "
                     "tilt up 0.0°, roll 60.0°")
    numbers = [float(x) for x in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", words)]
    assert numbers == [float(x) for x in pose_option(pose).removeprefix("--pose=").split(",")]
