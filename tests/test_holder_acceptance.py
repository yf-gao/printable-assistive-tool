"""The holder generator's acceptance checks 1 to 8, run for real.

Checks 9 (the whole flow by hand), 10 (the print test) and 11 (the worn test) need a person and are not here;
``docs/holder-validation.md`` records them. These tests solve one real bite at the checkpoint's pose A (about a
minute) and build several holders; they take a few minutes in all. They are left out of the default run; run them
with

    OMP_NUM_THREADS=1 uv run pytest -m validation -k holder -v

Each test writes what it measured under ``results/holder-validation/`` (git-ignored), from which
``docs/holder-validation.md`` quotes its numbers. No default is changed to make a check pass: a check that fails
is recorded as failed.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tomllib
from types import SimpleNamespace
from functools import lru_cache
from pathlib import Path

import manifold3d as m3
import numpy as np
import pytest
import trimesh
from nicegui import ui
from nicegui.elements.upload_files import SmallFileUpload

from conftest import holder_object_count
from easybite.evaluate import RunConfig, _utensil, build, evaluate_pose, run_defaults
from easybite.holder.assemble import BUILT, Holder, HolderRequest, generate_holder
from easybite.holder.band import BandPlacement, place_band, prefill_scale
from easybite.holder.checks import BAND_CUT_IN_TWO, ON_THE_ARM
from easybite.holder.clip import load_clip
from easybite.holder.output import holder_report, holder_zip, write_holder
from easybite.holder.pocket import handle_axes
from easybite.holder.replay import (AGAINST, convex_pieces, movements_from_file, movements_from_result, replay)
from easybite.holder.settings import holder_settings
from easybite.holder.solid import canonical, closed_solid, to_manifold, to_trimesh
from easybite.person import Person, body_dims
from easybite.pose import Pose
from easybite.report import pose_entry, write_result_json
from easybite.scene import SceneSetup
from easybite.symbolic import params_of
from easybite.utensil import UNITS_TO_M
from easybite.values import load_defaults

from holder_poses import BACK_OF_HAND, ON_SKIN, POSE_A, SCREW_UNREACHABLE, THROUGH_BAND
from test_holder_assemble import (LEVEL_1_REJECTS, _first, _hole_radius, _on_axis, _pose_mm, exact_wall_gap, filled,
                                  handle_direction_mm, mirror_z, placed_utensil_mm, stl)
from test_holder_screw import _turn, crest_angle_deg

pytestmark = pytest.mark.validation

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "holder-validation"
MODELS = ROOT / "models"
MAINTAINER_CLIPS = [MODELS / "hand-support-for-fork-and-spoon.stl", MODELS / "hand-support-for-fork-and-spoon-toast.stl"]
SETTINGS = holder_settings(load_defaults())
UTENSILS = ("spoon", "fork")
ONE_FOOD_POSITION = SceneSetup(radius_cm=0)
_SOLID_MM3 = 1e-3                      # two solids sharing less volume than this do not meet (as in the unit tests)


def record(name: str, data: dict) -> None:
    """Write what a check measured to ``results/holder-validation/<name>.json``."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + "\n",
                                          encoding="utf-8")


def pose_dict(pose: Pose) -> dict:
    return {k: float(v) for k, v in vars(pose).items()}


def slicer_ready(mesh: trimesh.Trimesh) -> dict:
    """What a slicer needs: one closed, consistently wound solid with no empty faces, which reads back as written."""
    solid = to_manifold(mesh)
    again = trimesh.load_mesh(trimesh.util.wrap_as_stream(stl(mesh)), file_type="stl")
    areas = trimesh.triangles.area(mesh.triangles)
    found = {"faces": int(len(mesh.faces)), "volume_mm3": float(mesh.volume), "watertight": bool(mesh.is_watertight),
             "winding_consistent": bool(mesh.is_winding_consistent), "is_volume": bool(mesh.is_volume),
             "smallest_face_area_mm2": float(areas.min()), "manifold_status": solid.status().name,
             "pieces": len(solid.decompose()), "reads_back_closed": bool(again.is_watertight),
             "reads_back_faces": int(len(again.faces))}
    found["ok"] = (found["watertight"] and found["winding_consistent"] and found["is_volume"]
                   and found["volume_mm3"] > 0 and found["smallest_face_area_mm2"] > 0
                   and found["manifold_status"] == "NoError" and found["pieces"] == 1
                   and found["reads_back_closed"] and found["reads_back_faces"] == found["faces"])
    return found


# --- check 1: the maintainer's clips ---------------------------------------------------------------------------

def _maintainer_clip(stl_path: Path) -> Path:
    if not stl_path.is_file() or not stl_path.with_suffix(".toml").is_file():
        pytest.skip(f"{stl_path.name}: the maintainer's clip files are not in models/")
    return stl_path


@pytest.mark.parametrize("stl_path", MAINTAINER_CLIPS, ids=lambda p: p.stem)
def test_check_1_the_maintainers_clips_load_lose_their_holder_and_scale(stl_path):
    _maintainer_clip(stl_path)
    description = tomllib.loads(stl_path.with_suffix(".toml").read_text(encoding="utf-8"))
    to_mm = UNITS_TO_M[description["units"]] * 1000.0
    raw = trimesh.load_mesh(stl_path, file_type="stl")
    whole = closed_solid(trimesh.Trimesh(np.asarray(raw.vertices) * to_mm, raw.faces, process=False))
    clip = load_clip(stl_path)

    # a closed solid, one piece, and smaller than the file's: the utensil holder is gone
    assert clip.band.status() == m3.Error.NoError and len(clip.band.decompose()) == 1
    removed = whole.volume() - clip.band.volume()
    assert removed > 0.01 * whole.volume()
    for name, part in clip.parts.items():
        assert part.volume() > 0, name
    # what was removed is what the description's cut boxes hold of the file's solid (in the file's own frame)
    boxes = [m3.Manifold.cube(tuple((np.array(b["max"], float) - np.array(b["min"], float)) * to_mm))
             .translate(tuple(np.array(b["min"], float) * to_mm)) for b in description["cut"]]
    in_the_boxes = (whole ^ m3.Manifold.batch_boolean(boxes, m3.OpType.Add)).volume()
    assert removed == pytest.approx(in_the_boxes, rel=1e-3)

    # scaled by a typed factor, on the model hand
    cfg = RunConfig()
    sim = build(cfg)
    placements = {}
    for factor in (0.8, 1.0, 1.25):
        placed = place_band(clip, BandPlacement(factor), sim, SETTINGS)
        placements[factor] = placed
    base = np.array(placements[1.0].solid.bounding_box()[3:]) - np.array(placements[1.0].solid.bounding_box()[:3])
    ratios = {}
    for factor, placed in placements.items():
        extent = np.array(placed.solid.bounding_box()[3:]) - np.array(placed.solid.bounding_box()[:3])
        ratios[factor] = (extent / base).tolist()
        assert np.allclose(extent / base, factor, rtol=1e-6), (factor, extent / base)   # every extent scales by the factor
        assert placed.solid.volume() == pytest.approx(placements[1.0].solid.volume() * factor ** 3, rel=1e-3)
        assert placed.solid.status() == m3.Error.NoError and len(placed.solid.decompose()) == 1
    prefill = prefill_scale(clip, body_dims(cfg.person, run_defaults(cfg)).hand_length)

    # a holder with this clip at pose A: recorded, and pinned not to end in an error (it once did)
    held = {}
    for factor in (None, 0.8, 1.25, 1.5):
        h = generate_holder(cfg, POSE_A, HolderRequest(clip=str(stl_path), scale=factor))
        held["prefilled" if factor is None else f"{factor:g}"] = {
            "scale": h.band.placement.scale, "outcome": h.outcome, "reason": h.reason, "warnings": list(h.warnings),
            "attaches_to": list(h.attaches_to)}
        assert h.outcome != "error", (factor, h.reason)
    raw_band = to_trimesh(clip.band)
    record(f"check-1-{stl_path.stem}", {
        "clip": stl_path.name,
        "band_mesh_watertight_as_manifold3d_gives_it": bool(raw_band.is_watertight),
        "band_mesh_watertight_after_canonical": bool(canonical(raw_band).is_watertight),
        "band_vertices_that_repeat_another": int(len(raw_band.vertices) - len(np.unique(raw_band.vertices, axis=0))),
        "units": description["units"], "file_volume_mm3": whole.volume(),
        "band_volume_mm3": clip.band.volume(), "removed_mm3": removed,
        "parts_mm3": {n: p.volume() for n, p in clip.parts.items()},
        "prefilled_scale": prefill, "extent_ratio_by_factor": ratios,
        "fit_by_factor": {str(f): vars(p.fit) for f, p in placements.items()},
        "holder_at_pose_A_by_scale": held})


def _band_args(user) -> tuple:
    (scene,) = user.find(kind=ui.scene).elements
    (band,) = [o for o in scene.objects.values() if o.name == "holder"]
    return tuple(band.args)


async def _until(check, seconds: float = 30.0) -> None:
    for _ in range(int(seconds / 0.1)):
        if check():
            return
        await asyncio.sleep(0.1)
    assert check()


@pytest.mark.parametrize("stl_path", MAINTAINER_CLIPS, ids=lambda p: p.stem)
async def test_check_1_the_maintainers_clips_are_drawn_on_the_hand_in_the_interface(user, stl_path, tmp_path, monkeypatch):
    _maintainer_clip(stl_path)
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    await user.open("/")
    (upload,) = user.find(kind=ui.upload, marker="clip-upload").elements
    with user:
        await upload.handle_uploads([SmallFileUpload(stl_path.name, "model/stl", stl_path.read_bytes()),
                                     SmallFileUpload(stl_path.with_suffix(".toml").name, "text/plain",
                                                     stl_path.with_suffix(".toml").read_bytes())])
    await user.should_see("gap ", retries=300)                     # the fit line: the band was placed on the hand
    await _until(lambda: holder_object_count(user) == 1)
    before = _band_args(user)
    user.find("Scale factor").type("1.2").trigger("change")        # a typed scale factor: the band is drawn again, changed
    await _until(lambda: _band_args(user) != before)
    assert holder_object_count(user) == 1
    record(f"check-1-{stl_path.stem}-interface", {
        "clip": stl_path.name, "band objects drawn": holder_object_count(user),
        "drawn again, changed, after typing a scale factor of 1.2": _band_args(user) != before})


# --- check 2 (and the pose the checks that follow use) -------------------------------------------------------

POST_CHANGE_SEARCH_A = ROOT / "results" / "maintainer-checkpoint" / "new-pose-A" / "result.json"


def _fallback_poses() -> list[tuple[str, Pose]]:
    """The short-listed poses of the post-change search of docs/validation.md that were saved, best-ranked first."""
    if not POST_CHANGE_SEARCH_A.is_file():
        return []
    data = json.loads(POST_CHANGE_SEARCH_A.read_text(encoding="utf-8"))
    return [(f"{entry['label']} of {POST_CHANGE_SEARCH_A.parent.name}",
             Pose(**{k: float(v) for k, v in entry["pose"].items()})) for entry in data["poses"]]


@lru_cache(maxsize=None)
def acceptance_holder(utensil: str) -> tuple[Pose, Holder, dict]:
    """Pose A's holder for the example ``utensil``; when pose A is refused, the first saved short-listed pose that builds.

    Nothing is changed to make pose A build: the refusal is returned in the third item, with the pose used.
    """
    cfg = RunConfig(utensil=utensil)
    first = generate_holder(cfg, POSE_A)
    note = {"pose A built": first.outcome == "built", "pose A outcome": first.outcome, "pose A reason": first.reason}
    if first.outcome == "built":
        note["pose used"] = "pose A"
        return POSE_A, first, note
    for label, pose in _fallback_poses():
        held = generate_holder(cfg, pose)
        note.setdefault("tried instead", []).append({"pose": label, "outcome": held.outcome, "reason": held.reason})
        if held.outcome == "built":
            note["pose used"] = label
            return pose, held, note
    note["pose used"] = None
    return POSE_A, first, note


@pytest.mark.parametrize("utensil", UTENSILS)
def test_check_2_a_holder_is_built_that_a_slicer_opens(utensil):
    pose, held, note = acceptance_holder(utensil)
    parts = {}
    if held.outcome == "built":
        parts = {"holder": slicer_ready(held.holder), "screw": slicer_ready(held.screw),
                 "pocket test piece": slicer_ready(held.test_piece)}
    record(f"check-2-{utensil}", {**note, "pose": pose_dict(pose), "outcome": held.outcome, "reason": held.reason,
                                  "warnings": list(held.warnings), "mass_g": held.mass_g,
                                  "attaches_to": list(held.attaches_to), "screw_side": held.screw_side,
                                  "band_to_seat_mm": held.band_to_seat_mm, "parts": parts})
    assert held.outcome == "built" and held.reason == BUILT, (held.outcome, held.reason)
    for name, found in parts.items():
        assert found["ok"], (name, found)


# --- check 3: the utensil at the pose ------------------------------------------------------------------------

@pytest.mark.parametrize("utensil", UTENSILS)
def test_check_3_the_utensil_is_at_the_pose(utensil):
    pose, held, _ = acceptance_holder(utensil)
    assert held.outcome == "built", held.reason
    cfg = RunConfig(utensil=utensil)
    u = placed_utensil_mm(cfg, pose)
    h = to_manifold(held.holder)
    along = handle_direction_mm(pose)
    T = _pose_mm(pose)
    axes = handle_axes(_utensil(utensil))
    thick, across = T[:3, :3] @ axes[:, 2], T[:3, :3] @ axes[:, 1]
    seat = T[:3, 3]

    overlap = (h ^ u).volume()
    wall_gap = exact_wall_gap(held, u, cfg, pose)
    side_gaps = [_first(h, seat, s * across, True) - _first(u, seat, s * across, False) for s in (1, -1)]
    stop_gap = _first(h, seat, -along, True) - _first(u, seat, -along, False)
    # drawn straight out along the handle, 1 mm at a time, far enough to leave the pocket
    out_to = 150
    blocked = [s for s in range(1, out_to + 1) if (h ^ u.translate((s * along).tolist())).volume() >= _SOLID_MM3]
    # touching: pressed 0.1 mm into the wall, or 0.1 mm into the closed end, it intersects the holder; moved 0.1 mm
    # the other way it does not
    wall_side = 1.0 if _first(h, seat, thick, True) < float("inf") else -1.0
    into_wall = (h ^ u.translate((0.1 * wall_side * thick).tolist())).volume()
    away_from_wall = (h ^ u.translate((-0.1 * wall_side * thick).tolist())).volume()
    into_stop = (h ^ u.translate((-0.1 * along).tolist())).volume()
    away_from_stop = (h ^ u.translate((0.1 * along).tolist())).volume()
    record(f"check-3-{utensil}", {
        "pose": pose_dict(pose), "overlap_mm3": overlap, "exact_wall_gap_mm": wall_gap,
        "gap_across_the_width_mm": side_gaps, "clearance_setting_mm": SETTINGS.clearance_mm,
        "gap_at_the_closed_end_mm": stop_gap, "blocked_when_drawn_out_at_mm": blocked, "drawn_out_to_mm": out_to,
        "pressed_0.1_mm_into_the_wall_mm3": into_wall, "moved_0.1_mm_from_the_wall_mm3": away_from_wall,
        "pressed_0.1_mm_into_the_closed_end_mm3": into_stop, "moved_0.1_mm_from_the_closed_end_mm3": away_from_stop})
    assert overlap < _SOLID_MM3
    assert wall_gap == pytest.approx(0, abs=0.05)
    assert side_gaps == pytest.approx([SETTINGS.clearance_mm] * 2, abs=0.05)
    assert stop_gap == pytest.approx(0, abs=0.05)
    assert not blocked
    assert into_wall > _SOLID_MM3 and away_from_wall < _SOLID_MM3
    assert into_stop > _SOLID_MM3 and away_from_stop < _SOLID_MM3


# --- check 4: honest refusal ---------------------------------------------------------------------------------

def test_check_4_poses_that_cannot_be_held_are_refused_with_their_own_reasons_and_write_nothing(tmp_path):
    cases = {"the handle on the skin": (ON_SKIN, "No room for the pocket between the utensil and the hand"),
             "the utensil through the band": (THROUGH_BAND, BAND_CUT_IN_TWO),
             "the screw cannot be reached": (SCREW_UNREACHABLE, "The screw cannot be reached"),
             "the utensil through the fingers (level 1 rejects it)": (LEVEL_1_REJECTS, "The utensil passes through ")}
    found, written = {}, {}
    for name, (pose, start) in cases.items():
        held = generate_holder(RunConfig(), pose)
        folder = tmp_path / name.replace(" ", "-").replace("(", "").replace(")", "")
        paths = write_holder(folder, held, None)
        found[name] = {"pose": pose_dict(pose), "outcome": held.outcome, "reason": held.reason,
                       "files written": [p.name for p in paths], "folder made": folder.exists(),
                       "holder": held.holder is not None}
        written[name] = (held, paths, folder, start)
    record("check-4", found)
    reasons = [held.reason for held, *_ in written.values()]
    for name, (held, paths, folder, start) in written.items():
        assert held.outcome == "refused" and held.reason.startswith(start), (name, held.reason)
        assert held.holder is None and held.screw is None and held.test_piece is None
        assert paths == [] and not folder.exists(), name
    assert len(set(reasons)) == len(reasons)                  # each its own reason


# --- check 5: the back of the hand -----------------------------------------------------------------------------

def test_check_5_a_pose_behind_the_hand_builds_attaches_to_the_arm_and_is_warned():
    held = generate_holder(RunConfig(), BACK_OF_HAND)
    record("check-5", {"pose": pose_dict(BACK_OF_HAND), "outcome": held.outcome, "reason": held.reason,
                       "warnings": list(held.warnings), "attaches_to": list(held.attaches_to),
                       "mass_g": held.mass_g, "band_overlap_mm": held.band.fit.overlap_mm,
                       "closed": slicer_ready(held.holder) if held.holder is not None else None})
    assert BACK_OF_HAND.out_of_palm_mm < 0                    # the handle is behind the palm
    assert held.outcome == "built" and held.attaches_to == ("arm",)
    assert any(w.startswith(ON_THE_ARM) for w in held.warnings)
    assert slicer_ready(held.holder)["ok"]


# --- check 6: the replay -----------------------------------------------------------------------------------------

def _closest_approach(cfg: RunConfig, holder: Holder, movements, cell_mm: float) -> dict:
    """The smallest distance (mm) from the holder, as convex pieces on a ``cell_mm`` grid, to each thing, over every instant."""
    sim = build(cfg, convex_pieces(holder.right_solid, cell_mm))
    sim.set_pose(holder.pose)
    margin = params_of(sim, run_defaults(cfg)).collision_margin_m
    pairs = [("holder", a) for a in AGAINST]
    closest = {a: float("inf") for a in AGAINST}
    for m in movements:
        sim.set_dish(m.dish, m.from_edge_m, m.sideways_m)
        for q in m.Q:
            for a, d in zip(AGAINST, sim.distances(q, pairs)):
                closest[a] = min(closest[a], float(d))
    return {"cell_mm": cell_mm, "collision_margin_mm": 1000 * margin,
            "closest_mm": {a: 1000 * d for a, d in closest.items()},
            "hits": sorted(a for a, d in closest.items() if d < margin)}


@pytest.fixture(scope="module")
def pose_a_bite():
    """Pose A's real bite (one food position) and its holder, solved fresh."""
    cfg = RunConfig(scene=ONE_FOOD_POSITION)
    result = evaluate_pose(cfg, POSE_A)
    assert result.status == "feasible", result.reason
    held = generate_holder(cfg, POSE_A)
    assert held.outcome == "built", held.reason
    return cfg, result, held


def holder_through_the_rim(cfg: RunConfig, result, held: Holder) -> tuple[Holder, dict]:
    """Pose A's holder with a 20 mm bar added from the palm out through the dish's rim, as it stands mid-load.

    The bite's instant is the middle of the first found point's loading phase; the rim point is the one on the
    dish's rim circle nearest the palm then, at the rim's height, and the bar ends 10 mm beyond it. The bar is a
    stand-in for a holder known to pass through the rim; it is not a printable holder.
    """
    movement = movements_from_result(result)[0]
    loading = [i for i, phase in enumerate(movement.phases) if phase == "load"]
    i = loading[len(loading) // 2]
    sim = build(cfg)
    sim.set_pose(held.pose)
    sim.set_dish(movement.dish, movement.from_edge_m, movement.sideways_m)
    sim.set_q(movement.Q[i])
    palm, axes = sim.site_pos("palm"), sim.site_mat("palm")
    centre, dish = sim.dish_centre(), sim.dish_shape()
    outward = palm[:2] - centre[:2]
    outward /= np.linalg.norm(outward)
    rim = np.array([*(centre[:2] + dish.radius_m * outward), sim.rim_height_z()])
    reach = axes.T @ (rim - palm) * 1000.0 + 10.0 * (axes.T @ (np.array([*outward, 0.0])))
    corners = np.array([[x, y, z] for x in (-10, 10) for y in (-10, 10) for z in (-10, 10)], dtype=float)
    bar = m3.Manifold.hull_points(np.vstack([corners, corners + reach]).tolist())
    made = type(held)(**{**held.__dict__, "right_solid": held.right_solid + bar})
    return made, {"instant_s": float(movement.times[i]), "phase": movement.phases[i],
                  "rim_point_in_the_palm_frame_mm": reach.round(1).tolist()}


def test_check_6_a_holder_through_the_dish_rim_is_a_hit(pose_a_bite):
    cfg, result, held = pose_a_bite
    big, where = holder_through_the_rim(cfg, result, held)
    r = replay(cfg, big, movements_from_result(result))
    record("check-6-known-hit", {
        "how": "pose A's holder with a 20 mm bar added from the palm out through the rim of the plate as it stands "
               "mid-load (holder_through_the_rim); not a printable holder", "bar": where,
        "outcome": r.outcome, "reason": r.reason, "hits": [vars(h) for h in r.hits]})
    assert r.outcome == "hits"
    rim = [h for h in r.hits if h.against == "rim"]
    assert rim, [h.against for h in r.hits]
    for h in rim:           # a hit names the dish, the position, the phase and the depth
        assert h.dish == "plate" and h.from_edge_cm == pytest.approx(20.0) and h.sideways_cm == pytest.approx(5.0)
        assert h.phase and h.depth_mm > 0 and h.time_s >= 0


def test_check_6_pose_a_is_reported_clear_or_as_a_hit_and_saved_for_the_playback(pose_a_bite):
    cfg, result, held = pose_a_bite
    movements = movements_from_result(result)
    r = replay(cfg, held, movements)
    coarse = _closest_approach(cfg, held, movements, 15.0)
    fine = _closest_approach(cfg, held, movements, 5.0)
    # saved so that the playback can be looked at: easybite holder --result <this>/result.json --label A --out DIR
    folder = RESULTS / "check-6-pose-A"
    folder.mkdir(parents=True, exist_ok=True)
    write_result_json(folder / "result.json", cfg, [("A", result)])
    files = [p.name for p in write_holder(folder / "holder", held, r)]
    # what the interface and `easybite holder --result` replay: the samples result.json keeps, one every 0.1 s
    stored = replay(cfg, held, movements_from_file(pose_entry(cfg, "A", result)))
    record("check-6-pose-A", {
        "replay_from_the_saved_samples": {"outcome": stored.outcome, "reason": stored.reason,
                                          "hits": [vars(h) for h in stored.hits]},
        "pose": pose_dict(POSE_A), "outcome": r.outcome, "reason": r.reason, "hits": [vars(h) for h in r.hits],
        "movements": [{"dish": m.dish, "from_edge_m": m.from_edge_m, "sideways_m": m.sideways_m,
                       "instants": len(m.times), "last_s": float(m.times[-1])} for m in movements],
        "closest_approach_15mm_pieces": coarse, "closest_approach_5mm_pieces": fine,
        "saved": {"result": "check-6-pose-A/result.json", "holder files": files}})
    assert r.outcome in ("clear", "hits") and r.reason
    assert stored.outcome in ("clear", "hits") and stored.reason
    # the 15 mm pieces contain the holder and the 5 mm pieces are closer to it, so they cannot hit what the 15 mm clear
    if r.outcome == "clear":
        assert not fine["hits"]
    assert set(fine["hits"]) <= set(coarse["hits"])


# --- check 7: the left arm -----------------------------------------------------------------------------------------

def thread_turns(h: Holder) -> list[float]:
    """How far the threaded hole's crest turns (degrees, counter-clockwise seen from outside the boss, toward the
    handle) over six quarter pitches from the hole's first pitch on: about +90 each for a right-handed thread.

    The unit tests' ``thread_handedness`` takes one quarter pitch and requires 90 ± 8°; at pose A that one reading
    is 99.4°, which is the measuring's resolution (48 rings of points a pitch, 7.5° each), so many quarter pitches
    are taken here and their sign and mean are what is judged.
    """
    void = _on_axis(h, _hole_radius() + 0.01, 1.0, SETTINGS.boss_length_mm - 1.0) - to_manifold(h.holder)
    local = void.transform(np.linalg.inv(np.asarray(h.thread_placement))[:3])
    pitch = SETTINGS.screw_pitch_mm
    heights = [pitch + k * pitch / 4 for k in range(0, 7)]
    angles = [crest_angle_deg(local, z) for z in heights]
    return [_turn(b - a) for a, b in zip(angles, angles[1:])]


@pytest.mark.parametrize("closed_end", ("thumb", "little_finger"))
def test_check_7_the_left_arm_holder_is_the_mirror_with_a_right_handed_thread(closed_end):
    pose, _, _ = acceptance_holder("spoon")
    request = HolderRequest(closed_end=closed_end)
    right = generate_holder(RunConfig(), pose, request)
    left = generate_holder(RunConfig(person=Person(arm="left")), pose, request)
    found = {"pose": pose_dict(pose), "closed_end": closed_end, "right": [right.outcome, right.reason],
             "left": [left.outcome, left.reason]}
    assert right.outcome == "built" and left.outcome == "built", found
    a, b = filled(left), mirror_z(filled(right))
    differ = ((a - b) + (b - a)).volume()
    left_turns, right_turns = thread_turns(left), thread_turns(right)
    # the right arm's holder mirrored as a whole, thread and all: its thread turns the other way (the measure can tell)
    mirrored = SimpleNamespace(holder=to_trimesh(mirror_z(to_manifold(right.holder))),
                               thread_placement=left.thread_placement)
    mirrored_turns = thread_turns(mirrored)
    found.update({"holder_volume_mm3": a.volume(), "symmetric_difference_mm3": differ,
                  "symmetric_difference_share": differ / a.volume(),
                  "left_thread_turn_per_quarter_pitch_deg": left_turns,
                  "right_thread_turn_per_quarter_pitch_deg": right_turns,
                  "the right holder plainly mirrored, thread turn per quarter pitch (control)": mirrored_turns,
                  "screw_bytes_equal": stl(left.screw) == stl(right.screw),
                  "warnings_equal": left.warnings == right.warnings})
    record(f"check-7-{closed_end}", found)
    assert differ < 1e-3 * a.volume()
    for turns in (left_turns, right_turns):
        assert all(t > 0 for t in turns) and np.mean(turns) == pytest.approx(90, abs=10), turns   # right-handed
    assert all(t < 0 for t in mirrored_turns), mirrored_turns                                       # the control is left-handed
    assert stl(left.screw) == stl(right.screw) and left.warnings == right.warnings


# --- check 8: repeatable --------------------------------------------------------------------------------------------

def _cli_holder(out: Path) -> subprocess.CompletedProcess:
    pose = ",".join(f"{v:g}" for v in (POSE_A.toward_fingers_mm, POSE_A.out_of_palm_mm, POSE_A.toward_thumb_mm,
                                       POSE_A.swing_toward_fingers_deg, POSE_A.tilt_up_deg, POSE_A.roll_deg))
    code = "import sys; from easybite.cli import main; sys.exit(main(sys.argv[1:]))"
    return subprocess.run([sys.executable, "-c", code, "holder", f"--pose={pose}", "--out", str(out)],
                          capture_output=True, text=True, timeout=600)


def test_check_8_the_same_input_gives_the_same_report_and_shape(tmp_path):
    cfg = RunConfig()
    first, second = generate_holder(cfg, POSE_A), generate_holder(cfg, POSE_A)
    assert first.outcome == "built"
    same = {"holder.stl": stl(first.holder) == stl(second.holder), "screw.stl": stl(first.screw) == stl(second.screw),
            "pocket-test.stl": stl(first.test_piece) == stl(second.test_piece),
            "reason and warnings": (first.reason, first.warnings) == (second.reason, second.warnings),
            "report": json.dumps(holder_report(first, None), sort_keys=True)
            == json.dumps(holder_report(second, None), sort_keys=True),
            "zip": holder_zip(first, None) == holder_zip(second, None) != b""}
    a, b = tmp_path / "in-process-1", tmp_path / "in-process-2"
    write_holder(a, first, None), write_holder(b, second, None)
    files = sorted(p.name for p in a.iterdir())
    same["files written twice in this process"] = all((a / n).read_bytes() == (b / n).read_bytes() for n in files)
    # and in two other processes, through the command line (so a different hash seed, a fresh import order)
    c, d = tmp_path / "cli-1", tmp_path / "cli-2"
    runs = [_cli_holder(c), _cli_holder(d)]
    same["the command line ran"] = all(r.returncode == 0 for r in runs)
    same["files written by two command line runs"] = same["the command line ran"] and all(
        (c / n).read_bytes() == (d / n).read_bytes() for n in files)
    same["command line files equal this process's"] = same["the command line ran"] and all(
        (c / n).read_bytes() == (a / n).read_bytes() for n in files)
    record("check-8", {"pose": pose_dict(POSE_A), "files": files, "same": same,
                       "command line stderr": [r.stderr[-300:] for r in runs]})
    assert all(same.values()), same
