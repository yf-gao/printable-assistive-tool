"""The model against published eating data and the acceptance checks, run for real (Task 18).

These tests solve real bites and run three full searches: about five and a
half hours on 24 cores (measured 2026-12-17: the default search 2 h, the
fixed-wrist search 1.6 h, the bowl search 1.8 h, the rest 4 minutes). They
are left out of the default run; run them with

    OMP_NUM_THREADS=1 uv run pytest -m validation -v

Each test writes what it measured under ``results/validation/`` (git-ignored),
from which ``docs/validation.md`` quotes its numbers. Do not run anything else
on the machine meanwhile: ``test_search_speed`` measures time.
"""

from __future__ import annotations

import dataclasses
import json
import multiprocessing
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

import stage_a_diagnosis
from conftest import TEST_POSE
from easybite.condition import JOINTS
from easybite.evaluate import PoseResult, RunConfig, as_dict, evaluate_pose
from easybite.measures import Headline, dominates
from easybite.pose import POSE_FIELDS, Pose
from easybite.report import write_result_json
from easybite.scene import SceneSetup
from easybite.search import SearchResult, search

pytestmark = pytest.mark.validation

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "validation"
EATING_ROM = Path(__file__).resolve().parent / "data" / "eating_rom.toml"
S0 = SceneSetup(radius_cm=0)

# The ordinary grip: a pen (dynamic tripod) grasp placed in the model's relaxed hand from the hand's
# geometry alone (tools/grip_geometry.py; docs/validation.md, "The ordinary-grip pose"), before any
# bite was solved with it. Its criteria, from the anatomy of the grasp, not from any joint angle:
#   1. the handle rests in the first web space: its axis passes through the midpoint of the index
#      knuckle (MCP) and the thumb's MCP joint, outside the palm solid;
#   2. it is held between the thumb pad and the index pad: its axis passes through the midpoint of
#      the thumb tip and the index fingertip;
#   3. its free end reaches just past the web space (10 mm);
#   4. the bowl lies beyond the index and middle fingertips;
#   5. the bowl's open side faces away from the palm, halfway between the thumb and the back of the
#      hand (where the index pad rests on the handle);
#   6. no part of the spoon passes into the palm or the thumb's metacarpal, which do not move round a
#      handle. A rigid relaxed hand cannot close its fingers on the handle, so overlaps with finger
#      segments beyond the knuckles would be accepted; this pose has none.
# Rounded to whole millimetres and degrees from (58.8, 11.0, 52.7, 73.8, -43.9, -46.4).
ORDINARY_GRIP = Pose(59, 11, 53, 74, -44, -46)
# The first grip tried, Pose(40, 10, 35, 90, -30, -45), put the handle's end inside the palm's thumb-side
# edge and the handle through the index finger, not in the web space; no movement was found with it.


@pytest.fixture(autouse=True)
def no_worker_is_left_running():
    yield
    assert multiprocessing.active_children() == []


# --- saving what was measured ---------------------------------------------------------------------

def _folder(name: str) -> Path:
    folder = RESULTS / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_pose(name: str, cfg: RunConfig, rows: list[tuple[str, PoseResult]]) -> None:
    write_result_json(_folder(name) / "result.json", cfg, rows)


def _tried(r: PoseResult) -> dict:
    return {"pose": [getattr(r.pose, f) for f in POSE_FIELDS], "status": r.status, "score": r.score,
            "rula": r.rula, "worst": None if r.worst is None else as_dict(r.worst), "reason": r.reason}


def save_search(name: str, cfg: RunConfig, result: SearchResult) -> None:
    """The short list (labelled A, B, …) with its pose-error checks, and every tried pose in brief."""
    rows = [(chr(ord("A") + i), r) for i, r in enumerate(result.shortlist)]
    data = {"caveat": result.caveat, "counts": result.counts, "cancelled": result.cancelled,
            "pose_error_checks": [as_dict(c) for c in result.robustness],
            "tried": [_tried(r) for r in result.all_results]}
    write_result_json(_folder(name) / "result.json", cfg, rows, data)


# --- published ranges -----------------------------------------------------------------------------

def published_measures() -> list[dict]:
    """Every ``[[measure]]`` of ``tests/data/eating_rom.toml``."""
    return tomllib.loads(EATING_ROM.read_text(encoding="utf-8"))["measure"]


def _key(m: dict) -> str:
    return f"{m['study']}: {m['motion']} {m['quantity']}"


def _checked() -> dict[str, dict]:
    return {_key(m): m for m in published_measures() if m.get("check")}


def published_peak_or_range() -> dict[str, tuple[float, float]]:
    """The published whole-task values the healthy check compares (``check = true``), keyed ``study: motion quantity``."""
    return {key: (m["mean"], m["sd"]) for key, m in _checked().items()}


def _published_scale(r: PoseResult, joint: str, m: dict) -> np.ndarray:
    """``joint``'s angle over the bite in the study's terms: ``model_sign * degrees + model_offset``."""
    deg = np.degrees(np.asarray(r.points[0].bite.Q)[:, JOINTS.index(joint)])
    return m.get("model_sign", 1.0) * deg + m.get("model_offset", 0.0)


def _in_phase(r: PoseResult, phase: str) -> np.ndarray:
    bite = r.points[0].bite
    times = np.asarray(bite.times)
    keep = np.zeros(len(times), dtype=bool)
    for seg in bite.timeline.segments:
        if seg.phase == phase:
            keep |= (times >= seg.t0 - 1e-9) & (times <= seg.t1 + 1e-9)
    return keep


def model_value(r: PoseResult, m: dict) -> float:
    """The model's value of measure ``m``, in the study's terms, over the bite or over ``m``'s model phase.

    ``max``, ``min``, ``range`` and ``mean`` of the mapped joint's angle;
    ``at_peak``: its angle at the instant ``peak_of`` is largest.
    """
    values = _published_scale(r, m["model_joint"], m)
    if m["quantity"] == "at_peak":
        return float(values[int(np.argmax(np.asarray(r.points[0].bite.Q)[:, JOINTS.index(m["peak_of"])]))])
    if m.get("model_phase"):
        values = values[_in_phase(r, m["model_phase"])]
    return float({"max": np.max, "min": np.min, "range": np.ptp, "mean": np.mean}[m["quantity"]](values))


# --- the acceptance checks ------------------------------------------------------------------------

def test_healthy_eating_ranges_fall_inside_published_ranges():             # acceptance 1
    cfg = RunConfig(scene=S0, check_hand=False)
    r = evaluate_pose(cfg, ORDINARY_GRIP)
    save_pose("acceptance-1-ordinary-grip", cfg, [("ordinary grip", r)])
    if r.status != "feasible":      # say by how much: the solver's first stage, rule by rule
        stage_a_diagnosis.write(stage_a_diagnosis.diagnose(cfg, ORDINARY_GRIP),
                                _folder("acceptance-1-ordinary-grip") / "stage-a-diagnosis.txt")
    assert r.status == "feasible", r.reason
    measures = _checked()
    compared = {key: (model_value(r, measures[key]), mean, sd)
                for key, (mean, sd) in published_peak_or_range().items()}
    # Every other measure that maps onto a model joint, for docs/validation.md (not asserted).
    others = [{**m, "model": model_value(r, m)} for m in published_measures()
              if m.get("model_joint") and not m.get("check")]
    (_folder("acceptance-1-ordinary-grip") / "comparison.json").write_text(json.dumps(
        {"checked": {k: {"model": v, "mean": mean, "sd": sd, "inside": abs(v - mean) <= 2 * sd}
                     for k, (v, mean, sd) in compared.items()},
         "not_checked": others}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    outside = {k: f"model {v:.1f}, published {mean:.1f} ± {sd:.1f}"
               for k, (v, mean, sd) in compared.items() if abs(v - mean) > 2 * sd}
    assert compared and not outside, outside


def travel(r: PoseResult, joint: str) -> float:
    return r.points[0].measures.joints[joint].travel_deg


def test_fixing_the_wrist_increases_other_movement():                      # acceptance 2
    h_cfg = RunConfig(scene=S0)
    w_cfg = RunConfig(conditions=("wrist-fixed-straight",), scene=S0)
    h = evaluate_pose(h_cfg, TEST_POSE)
    w = evaluate_pose(w_cfg, TEST_POSE)
    save_pose("acceptance-2-healthy", h_cfg, [("test pose", h)])
    save_pose("acceptance-2-wrist-fixed", w_cfg, [("test pose", w)])
    assert h.status == "feasible", h.reason
    if w.status == "feasible":
        assert (w.worst.shoulder_lift_deg > h.worst.shoulder_lift_deg or w.worst.trunk_lean_deg > h.worst.trunk_lean_deg
                or travel(w, "elbow_bend") > travel(h, "elbow_bend"))
        # docs/validation.md compares the direction of each change with the orthosis study's findings


def test_the_scoop_is_real_and_the_cheaper_style_is_used():               # acceptance 2a
    cfg = RunConfig(scene=S0)
    both = evaluate_pose(cfg, TEST_POSE)
    assert both.status == "feasible", both.reason
    used = both.scoops_used[0]
    other = "roll" if used == "pitch" else "pitch"
    alt_cfg = RunConfig(scene=S0, scoop_styles=(other,))
    alt = evaluate_pose(alt_cfg, TEST_POSE)
    save_pose("acceptance-2a-both-styles", cfg, [("test pose", both)])
    save_pose(f"acceptance-2a-{other}-only", alt_cfg, [("test pose", alt)])
    assert alt.status != "feasible" or alt.score >= both.score - 1e-6


FIXED_WRIST = RunConfig(conditions=("wrist-fixed-straight",))


def score_ordinary_grip_for_a_fixed_wrist() -> PoseResult:
    """The ordinary grip scored in full for a fixed wrist, at the search's dish positions, hand check off.

    The hand check is off as in check 1 (a grip held in the fingers is not judged by a palm-fixed
    holder's hand check); it is scored on its own rather than as the search's baseline so that the
    check never compares against a rejected pose.
    """
    cfg = dataclasses.replace(FIXED_WRIST, check_hand=False)
    baseline = evaluate_pose(cfg, ORDINARY_GRIP)
    save_pose("acceptance-3-ordinary-grip", cfg, [("ordinary grip", baseline)])
    return baseline


def beaten_by(baseline: PoseResult, shortlist_worst: list[Headline]) -> list[int]:
    """The indices of the short-listed headlines that dominate the baseline's (none unless it is feasible)."""
    if baseline.status != "feasible":
        return []
    return [i for i, w in enumerate(shortlist_worst) if dominates(w, baseline.worst)]


def test_search_beats_the_ordinary_grip_for_a_fixed_wrist():              # acceptance 3
    baseline = score_ordinary_grip_for_a_fixed_wrist()
    r = search(FIXED_WRIST)
    save_search("acceptance-3-wrist-fixed-search", FIXED_WRIST, r)
    assert r.shortlist and (baseline.status != "feasible" or beaten_by(baseline, [p.worst for p in r.shortlist]))


def test_impossible_bite_is_reported_honestly():                           # acceptance 4
    locked_cfg = RunConfig(scene=S0, overrides=(("joint.elbow_bend.locked_at", 0.0),))
    r = evaluate_pose(locked_cfg, TEST_POSE)
    save_pose("acceptance-4-elbow-locked-straight", locked_cfg, [("test pose", r)])
    b = r.points[0].bite.blocker
    assert r.status == "infeasible" and r.score is None and (b.kind, b.subject) == ("range", "elbow_bend"), b
    weak = tuple((f"joint.{j}.strength_scale", 0.01) for j in ("shoulder_plane", "shoulder_lift", "shoulder_rotation"))
    weak_cfg = RunConfig(scene=S0, overrides=weak)
    r = evaluate_pose(weak_cfg, TEST_POSE)
    save_pose("acceptance-4-weak-shoulder", weak_cfg, [("test pose", r)])
    assert r.status == "infeasible" and r.points[0].bite.blocker.kind == "strength", r.points[0].bite.blocker


def test_a_healthy_person_can_eat_from_the_bowl():                         # added by the Task 18 rulings
    cfg = RunConfig(scene=SceneSetup(dishes=("bowl",), radius_cm=0))
    r = search(cfg)
    save_search("bowl-search", cfg, r)
    assert r.tried >= 60 and r.counts["feasible"] > 0, r.counts


def test_search_speed():                                                   # acceptance 6
    cfg = RunConfig()
    folder = _folder("search-speed")
    t = time.perf_counter()
    with (folder / "progress.txt").open("w", encoding="utf-8") as log:      # seconds, poses scored, total
        r = search(cfg, progress=lambda p: print(f"{time.perf_counter() - t:.1f} {p.done} {p.total}",
                                                 file=log, flush=True))
    elapsed = time.perf_counter() - t
    save_search("search-speed", cfg, r)
    (folder / "elapsed_s.txt").write_text(f"{elapsed:.1f}\n", encoding="utf-8")
    assert elapsed < 900, f"the default search took {elapsed:.0f} s"
