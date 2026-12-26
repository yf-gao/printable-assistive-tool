"""Regression tests for critical and high-severity findings from the codebase review."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import manifold3d as m3
import numpy as np
import pytest
import trimesh
from nicegui import ui
from scipy.spatial.transform import Rotation

import standins
from conftest import (SMALL, button, click, edit, open_expansion, runs, stand_ins, table, tick)  # noqa: F401
from easybite.bite import ANGLE_SCALE_RAD, ScoopChoice, _angle_form, rule_values, timeline
from easybite.evaluate import RunConfig, build
from easybite.gui import app as gui_app
from easybite.gui.results import ResultsTable
from easybite.gui.state import GuiState, save_uploaded_utensil
from easybite.hand import hand_mesh, hand_shape, palm_mesh
from easybite.holder.assemble import Holder, HolderRequest, generate_holder
from easybite.holder.band import BandFit, BandPlacement, _Body, model_hand, place_band
from easybite.holder.checks import bridge_narrowest, depth_into, pocket_wall
from easybite.holder.clip import example_clip, load_clip
from easybite.holder.output import _readme, _stored_utensil, holder_report
from easybite.holder.pocket import build_pocket
from easybite.holder.screw import check_screw_settings, screw_parts
from easybite.holder.settings import holder_settings
from easybite.holder.solid import to_manifold
from easybite.holder.strap import STRAP_IN_THE_WAY
from easybite.person import Person, body_dims
from easybite.pose import Pose
from easybite.problems import SLOT_OFF_M, SLOT_PAIRS, StageB
from easybite.solver import _settings as solver_settings
from easybite.symbolic import sym_of
from easybite.utensil import Utensil
from easybite.values import ConfigError, Sourced, load_defaults, with_overrides
from easybite.video import backend, frames, retarget, sam3d, setup
from easybite.video.report import MODE, TRACK_COPY, video_result_run
from easybite.video.types import RawTrack


def _box(lo, hi) -> m3.Manifold:
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    return m3.Manifold.cube((hi - lo).tolist()).translate(lo.tolist())


# --- Core -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", [
    "spoon_level_tolerance_deg",
    "fork_carry_tolerance_deg",
    "scoop_tilt_tolerance_deg",
    "fork_press_tolerance_deg",
    "mouth_cone_half_angle_deg",
])
@pytest.mark.parametrize("deg", [177.5, 178.0, 180.0])
def test_h5_large_angle_tolerances_refused(key, deg):
    d = with_overrides(load_defaults(), {f"bite.{key}": deg})
    kind = "fork" if "fork" in key else "spoon"
    style = None if kind == "fork" else "pitch"
    sim = build(RunConfig(utensil=kind))
    with pytest.raises(ConfigError, match=r"must be at most 175 degrees"):
        tl = timeline(kind, style, d)
        q = sim.neutral_q()
        for t in tl.key_instants():
            rule_values(sim, tl, ScoopChoice(), t, q, d)


def test_h5_angle_form_boundary_and_monotone():
    assert _angle_form(1.0, math.radians(175.0)) < 0.0
    assert _angle_form(-1.0, math.radians(175.0)) > 0.0
    with pytest.raises(ConfigError, match="angle tolerance"):
        _angle_form(1.0, math.radians(178.0))
    assert math.isclose(math.degrees(math.pi - ANGLE_SCALE_RAD), 175.0)


def test_h6_stage_b_unused_slots_use_slot_off():
    d = load_defaults()
    sim = build(RunConfig(utensil="fork"))
    tl = timeline("fork", None, d)
    sb = StageB(sim, sym_of(sim, d), tl, dt=0.2, control_spacing=0.3, n_slots=4, defaults=d,
                ipopt=solver_settings(d).ipopt)
    vec, _ = sb._slot_vector([])
    width = sb.n + len(SLOT_PAIRS)
    for k in range(sb.n_slots):
        extras = vec[k * width + sb.n:(k + 1) * width]
        np.testing.assert_allclose(extras, SLOT_OFF_M)


@pytest.mark.parametrize("overrides", [
    {"body.upper_arm": -0.5},
    {"body.upper_arm": 0.0},
    {"body.trunk_mass": -1.0},
    {"body.head_radius": 0.0},
    {"body.trunk_length": 0.05},          # <= trunk_half_depth (0.06)
    {"body.forearm": 0.022},              # <= forearm_radius (0.022)
    {"body.upper_arm_com": 1.2},
])
def test_h7_body_dims_validation(overrides):
    d = with_overrides(load_defaults(), overrides)
    with pytest.raises(ConfigError):
        body_dims(Person(), d)


@pytest.mark.parametrize("overrides", [
    {"hand.palm_thickness": 0.0},
    {"hand.palm_thickness": 0.08},        # <= 2 * finger_radius (0.09)
    {"hand.palm_length": 0.08},
    {"hand.palm_breadth": 0.08},
    {"hand.finger_radius": -0.1},
    {"hand.index": (0.0, 0.14, 0.09)},
])
def test_h7_hand_shape_validation(overrides):
    d = with_overrides(load_defaults(), overrides)
    with pytest.raises(ConfigError):
        hand_shape(0.18, "relaxed", d)


# --- Holder ---------------------------------------------------------------------------------------------

def test_c1_stored_utensil_rejects_path_traversal_and_missing_description(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path / "cfg"))
    utensils = tmp_path / "cfg" / "utensils"
    utensils.mkdir(parents=True)
    outside_stl = tmp_path / "outside.stl"
    outside_toml = tmp_path / "outside.toml"
    outside_stl.write_bytes(b"secret stl")
    outside_toml.write_text("kind = 'spoon'", encoding="utf-8")
    data = {"utensil_files": {"stl_sha256": hashlib.sha256(b"secret stl").hexdigest(),
                              "description": "kind = 'spoon'"}}

    # Absolute path and parent traversal must be refused.
    for bad in (str(outside_stl), "../outside.stl", "../../outside.stl", "", ".", ".."):
        with pytest.raises(ConfigError, match="not a file name"):
            _stored_utensil(data, bad, tmp_path / "result.json")

    # Symlink escaping utensils folder must be refused.
    link = utensils / "escape.stl"
    link.symlink_to(outside_stl)
    with pytest.raises(ConfigError, match="not in your utensils folder"):
        _stored_utensil(data, "escape.stl", tmp_path / "result.json")

    # Missing description in utensil_files must be refused.
    (utensils / "ok.stl").write_bytes(b"secret stl")
    (utensils / "ok.toml").write_text("kind = 'spoon'", encoding="utf-8")
    no_desc = {"utensil_files": {"stl_sha256": hashlib.sha256(b"secret stl").hexdigest()}}
    with pytest.raises(ConfigError, match="SHA-256 and description"):
        _stored_utensil(no_desc, "ok.stl", tmp_path / "result.json")

    # video_result_run must reject traversal in run.utensil too.
    track_copy = tmp_path / TRACK_COPY
    track_copy.write_text("{}", encoding="utf-8")
    res_path = tmp_path / "result.json"
    res_path.write_text(json.dumps({
        "mode": MODE,
        "track": {"sha256": hashlib.sha256(b"{}").hexdigest()},
        "hand_posture": "clip",
        "instants": {"mouth_time_s": None, "load_time_s": None},
        "run": {"utensil": str(outside_stl), "check_hand": True, "overrides": []},
        "poses": [{"label": "A", "pose": {k: 0.0 for k in ("toward_fingers_mm", "out_of_palm_mm", "toward_thumb_mm",
                                                           "swing_toward_fingers_deg", "tilt_up_deg", "roll_deg")}}],
        **data,
    }), encoding="utf-8")
    with pytest.raises(ConfigError, match="not a file name"):
        video_result_run(res_path, "A")


def test_c2_pocket_wall_detects_thin_spot_directly_behind_screw():
    way_in = _box([0, -2, -5], [100, 2, 5])
    block = _box([-2.4, -4.4, -7.4], [50, 4.4, 7.4])
    # Punch a 5.5 mm radius sphere straight through the wall OPPOSITE the screw (at y = -2, x = 25, z = 0).
    hole_opposite = m3.Manifold.sphere(5.5, 32).translate((25.0, -3.5, 0.0))
    solid = (block - way_in) - hole_opposite
    near_hand = _box([-50, -40, -50], [150, -1.5, 50])
    # Directed screw axis points +y (away from the damaged -y wall).
    t = pocket_wall(solid, way_in, np.eye(4), 50.0, np.array([25.0, 2.0, 0.0]), np.array([0.0, 1.0, 0.0]),
                    10.0, 2.4, lambda: near_hand)
    assert t is not None and t < 0.5

    # By contrast, a hole on the screw's OWN side (+y) within screw_diameter/2 + 1 is excluded.
    hole_screw_side = m3.Manifold.cylinder(10.0, 5.0, quality=32).rotate((-90.0, 0.0, 0.0)).translate((25.0, 1.5, 0.0))
    solid_ok = (block - way_in) - hole_screw_side
    near_top = _box([-50, 2.0, -50], [150, 40.0, 50])
    assert pocket_wall(solid_ok, way_in, np.eye(4), 50.0, np.array([25.0, 2.0, 0.0]), np.array([0.0, 1.0, 0.0]),
                       10.0, 2.4, lambda: near_top) is None


def test_c3_band_body_depth_catches_face_penetration():
    sim = build(RunConfig(overrides=(("hand_posture", "gripping"),)))
    s = holder_settings(load_defaults())
    # Wide flat box whose corners sit completely outside the palm while its face slices 5 mm deep through y = 0.
    pm = palm_mesh(sim.hand)
    palm_mm = trimesh.Trimesh(pm.vertices * 1000.0, pm.faces, process=False)
    slab = _box([-200, -5.0, -200], [200, 10.0, 200])
    assert _Body(palm_mm).depth(slab) == pytest.approx(5.0, abs=0.1)

    # Low-poly example-band slicing gripping fingers at scale 1.4, toward_fingers 65 matches depth_into.
    b = place_band(example_clip(), BandPlacement(1.4, "thumb", 65.0), sim, s)
    exact = depth_into(model_hand(sim), b.solid)
    assert exact > 5.0
    assert b.fit.overlap_mm == pytest.approx(exact, abs=0.05)


def test_h13_boss_wall_and_narrow_handle():
    d = load_defaults()
    with pytest.raises(ConfigError, match="holder.thread_clearance_mm"):
        check_screw_settings(holder_settings(d, {"holder.thread_clearance_mm": 2.5}))

    # Narrow 4.5 mm wide handle: boss must contain the threaded hole with zero side-wall breakout.
    s = holder_settings(d)
    mesh = trimesh.creation.box(extents=[0.14, 0.0045, 0.003])
    mesh.apply_translation([0.07, 0.0, 0.0])
    narrow = Utensil(
        name="narrow",
        kind="spoon",
        mesh=mesh,
        working_point=np.array([0.14, 0.0, 0.0]),
        working_axes=np.eye(3),
        press_direction=np.array([0.0, 0.0, -1.0]),
        mass_kg=0.03,
        com=np.array([0.07, 0.0, 0.0]),
        hulls=(mesh,),
    )
    pocket = build_pocket(narrow, 1, s)
    parts = screw_parts(pocket, s)
    # Hole must not protrude outside block + boss + way_in (except above boss outer face z < 0).
    body = pocket.block + parts.boss + pocket.way_in
    inside_body = parts.hole_local.trim_by_plane((0.0, 0.0, 1.0), 0.0).transform(parts.placement[:3])
    assert (inside_body - body).volume() < 1e-2


def test_h14_strap_openings_do_not_error_when_way_in_cuts_near_slot(tmp_path):
    from test_holder_strap import strap_clip

    clip_path = strap_clip(tmp_path, plain=True)
    req = HolderRequest(clip=str(clip_path), strap_openings=True)
    for x in (45.2, 45.8):
        h = generate_holder(RunConfig(), Pose(x, 1.5, -65.0, 0.0, 0.0, 90.0), req)
        assert h.outcome != "error", h.reason
        if h.outcome == "built":
            assert h.strap_openings == 0 and STRAP_IN_THE_WAY in h.warnings


def test_h15_place_band_works_at_scale_min():
    sim = build(RunConfig())
    s = holder_settings(load_defaults())
    placed = place_band(example_clip(), BandPlacement(s.scale_min), sim, s)
    assert placed.fit.gap_mm == pytest.approx(12.0, abs=0.2)


def test_h16_output_guards_and_bridge_narrowest():
    cfg = RunConfig()
    # holder_report with band=None (pre-placement error) must not crash.
    err = Holder("error", "boom", (), Pose(0, 15, 20, 20, 0, 0), cfg, HolderRequest(),
                 holder_settings(load_defaults()), None, None, None, None, None, None, None, (), None)
    rep = holder_report(err, None)
    assert rep["band_fit"] is None and rep["request"]["scale"] is None
    assert "EASYBITE HOLDER" in _readme(rep)

    # _readme with gap_mm=None (from math.inf) must not crash.
    rep_open = dict(rep)
    rep_open["band_fit"] = {"gap_mm": None, "palm_thickness_mm": 27.5, "inner_length_mm": 90.0,
                            "palm_breadth_mm": 80.8, "overlap_mm": 0.0, "thinnest_mm": 2.5}
    assert "open between the plate and the arm" in _readme(rep_open)

    # U-shaped band with a wing extending behind block along d must still check the bridge.
    block = _box([0, -5, -5], [10, 5, 5])
    plate = _box([30, -10, -10], [34, 10, 10])
    far_wing = _box([-20, -40, -10], [34, -36, 10])
    u_band = plate + far_wing
    thin_rod = _box([5, -1.5, -2.0], [31, 1.5, 2.0])   # 3 × 4 = 12 mm²
    assert bridge_narrowest(block + u_band + thin_rod, block, u_band,
                            np.array([5.0, 0, 0]), np.array([30.0, 0, 0])) == pytest.approx(12.0, rel=1e-5)

    # Two disconnected 12 mm² struts must report 12 mm², not their sum 24 mm².
    strut_a = _box([5, -1.5, -6.0], [31, 1.5, -2.0])   # 3 × 4 = 12 mm²
    strut_b = _box([5, -1.5, 2.0], [31, 1.5, 6.0])     # 3 × 4 = 12 mm²
    assert bridge_narrowest(block + plate + strut_a + strut_b, block, plate,
                            np.array([5.0, 0, 0]), np.array([30.0, 0, 0])) == pytest.approx(12.0, rel=1e-5)


# --- Video ----------------------------------------------------------------------------------------------

def test_h8_verify_models_detects_tampering(tmp_path, monkeypatch):
    sources = dict(setup.SOURCES)
    code_root = tmp_path / "models" / "code" / "sam-3d-body"
    (code_root / "sam_3d_body").mkdir(parents=True)
    (code_root / "sam_3d_body" / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    (code_root / "LICENSE").write_text("SAM\n", encoding="utf-8")
    dinov3 = tmp_path / "models" / "code" / "dinov3"
    dinov3.mkdir(parents=True)
    (dinov3 / "hubconf.py").write_text("y = 1\n", encoding="utf-8")
    (dinov3 / "LICENSE.md").write_text("DINO\n", encoding="utf-8")
    weights = tmp_path / "models" / "weights" / "sam-3d-body-dinov3"
    (weights / "assets").mkdir(parents=True)
    files = {
        weights / "model.ckpt": b"ckpt-bytes",
        weights / "model_config.yaml": b"cfg-bytes",
        weights / "LICENSE": b"lic",
        weights / "assets" / "mhr_model.pt": b"mhr-bytes",
        tmp_path / "models" / "weights" / "yolox_humanart.onnx": b"onnx-bytes",
    }
    for p, data in files.items():
        p.write_bytes(data)

    sha = lambda b: hashlib.sha256(b).hexdigest()
    sources["sam3d_code"] = dataclasses.replace(sources["sam3d_code"], digest=setup.source_digest(code_root))
    sources["dinov3_code"] = dataclasses.replace(sources["dinov3_code"], digest=setup.source_digest(dinov3))
    sources["weights_dinov3"] = dataclasses.replace(
        sources["weights_dinov3"],
        sha256=(("model.ckpt", sha(b"ckpt-bytes")), ("model_config.yaml", sha(b"cfg-bytes"))),
    )
    sources["body_model_dinov3"] = dataclasses.replace(
        sources["body_model_dinov3"], sha256=(("assets/mhr_model.pt", sha(b"mhr-bytes")),))
    sources["yolox"] = dataclasses.replace(sources["yolox"], digest=sha(b"onnx-bytes"))
    monkeypatch.setattr(setup, "SOURCES", sources)

    setup.verify_models(tmp_path / "models", "dinov3")

    # Tamper with code -> refused.
    (code_root / "sam_3d_body" / "__init__.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="does not match its pinned commit"):
        setup.verify_models(tmp_path / "models", "dinov3")
    (code_root / "sam_3d_body" / "__init__.py").write_text("x = 1\n", encoding="utf-8")

    # Tamper with detector -> refused.
    (tmp_path / "models" / "weights" / "yolox_humanart.onnx").write_bytes(b"bad-onnx")
    with pytest.raises(ConfigError, match="does not match its pinned SHA-256"):
        setup.verify_models(tmp_path / "models", "dinov3")
    (tmp_path / "models" / "weights" / "yolox_humanart.onnx").write_bytes(b"onnx-bytes")

    # Tamper with checkpoint -> refused.
    (weights / "model.ckpt").write_bytes(b"tampered")
    with pytest.raises(ConfigError, match="does not match its pinned SHA-256"):
        setup.verify_models(tmp_path / "models", "dinov3")


def test_h9_hf_offline_restored_and_quiet_safe_in_worker_thread(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with sam3d._hf_offline():
        assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert "HF_HUB_OFFLINE" not in os.environ

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    with sam3d._hf_offline():
        assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["HF_HUB_OFFLINE"] == "0"

    original_stdout = sys.stdout
    seen = []

    def worker():
        with sam3d._quiet():
            seen.append(sys.stdout is original_stdout)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert seen == [True]


def test_h10_orthonormal_and_slerp_stay_in_so3():
    rng = np.random.default_rng(0)
    # 180-degree midpoint matrices (where U @ Vt frequently has det = -1).
    R0 = Rotation.random(200, random_state=rng).as_matrix()
    axes = rng.normal(size=(200, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    R1 = Rotation.from_rotvec(axes * math.pi).as_matrix() @ R0
    mid = 0.5 * (R0 + R1)
    proj = retarget._orthonormal(mid)
    assert np.all(np.linalg.det(proj) > 0.999)
    Rotation.from_matrix(proj)  # must not raise ValueError

    # Slerp interpolation across a ~180° rotation gap.
    t_fit = np.array([0.0, 1.0])
    grid = np.linspace(0.0, 1.0, 11)
    interp = retarget._interp_rotations(t_fit, np.stack([R0[0], R1[0]]), grid)
    assert np.all(np.linalg.det(interp) > 0.999)
    Rotation.from_matrix(interp)


def test_h11_short_clip_without_jumps_keeps_all_frames():
    times = np.array([0.0, 0.033, 0.066, 0.099])   # 0.1 s < min_run_s (0.2 s)
    zeros = np.zeros((4, 3), dtype=float)
    raw = RawTrack(
        times_s=times,
        detected=np.ones(4, dtype=bool),
        joints={"wrist_right": zeros, "mouth": zeros},
        stature_m=1.70,
        camera_drift_deg={"roll": 0.0, "tilt": 0.0, "pan": 0.0},
        metadata={},
    )
    jumped = retarget._jumps(raw, np.ones(4, dtype=bool), times, 1.70, load_defaults())
    assert not jumped.any()


def test_h12_streaming_drift_matches_batch_and_precancel(tmp_path, monkeypatch):
    # Verify streaming DriftTracker matches batch camera_drift without requiring optional cv2.
    turns = iter([(1.0, 0.5, -0.5), (-2.0, 0.2, 1.5), (0.5, -1.0, 0.0), None])
    monkeypatch.setattr(frames, "_grey", lambda f: f)
    monkeypatch.setattr(frames, "_turn", lambda *a: next(turns))
    imgs = [np.zeros((120, 160), dtype=np.uint8) for _ in range(5)]
    boxes = [None] * 5
    tracker = frames.DriftTracker()
    for img, box in zip(imgs, boxes):
        tracker.update(img, box)
    turns = iter([(1.0, 0.5, -0.5), (-2.0, 0.2, 1.5), (0.5, -1.0, 0.0), None])
    assert tracker.result() == frames.camera_drift(imgs, boxes)

    # Pre-set cancel raises Cancelled before _load_model is called.
    folder = tmp_path / "models"
    for name in setup.required_files("dinov3"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"")
    monkeypatch.setenv("EASYBITE_MODELS_DIR", str(folder))
    called = []
    monkeypatch.setattr(sam3d, "_load_model", lambda *a: called.append(a))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(backend.Cancelled):
        sam3d.Sam3dBackend().track_video(tmp_path / "any.mp4", sample_fps=30.0, start_s=None, end_s=None,
                                         cancel=cancel)
    assert called == []


# --- GUI ------------------------------------------------------------------------------------------------

async def test_h1_editing_holder_settings_after_ticking_condition(user):
    await user.open("/")
    tick(user, "Stiff elbow")
    open_expansion(user, "edit holder settings")
    edit(user, "holder.wall_mm", 3.0)
    await asyncio.sleep(0.05)
    # Source label beside holder.wall_mm should update cleanly without KeyError.
    (field,) = user.find(kind=ui.number, marker="holder.wall_mm").elements
    assert field.value == 3.0


async def test_h2_two_tabs_keep_independent_watching_state(user, stand_ins, monkeypatch):
    opened: list[gui_app._Page] = []
    real_page = gui_app._Page

    class Recording(real_page):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            opened.append(self)

    monkeypatch.setattr(gui_app, "_Page", Recording)
    await user.open("/")
    click(user, "Search for best poses")
    page_a = opened[0]
    deadline = time.monotonic() + 120.0
    while runs().state.running or not runs().state.rows or page_a.watching is None:
        assert time.monotonic() < deadline
        await asyncio.sleep(0.05)
    initial = page_a.watching
    assert initial is not None
    other = next(label for label, _ in runs().state.rows if label != initial)

    with user:
        # Open a second page on the same server sharing the same Runs instance.
        page_b = Recording(GuiState(), runs(), gui_app._tracking, gui_app._holders)
    assert page_b.watching == initial

    with user:
        page_a.watch(other)
    assert page_a.watching == other
    assert page_b.watching == initial
    assert runs().state.watching == initial   # shared RunState default never mutated by Tab A


async def test_h3_holder_jobs_serializes_and_stops():
    jobs = gui_app._HolderJobs()
    active = 0
    max_active = 0

    def slow():
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        time.sleep(0.08)
        active -= 1
        return "ok"

    res = await asyncio.gather(jobs.run(slow), jobs.run(slow))
    assert res == ["ok", "ok"] and max_active == 1


async def test_h4_upload_limit_middleware_and_atomic_save(tmp_path):
    called = []

    async def inner(scope, receive, send):
        while True:
            msg = await receive()
            if not msg.get("more_body", False):
                break
        called.append(scope["path"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = gui_app._UploadLimitMiddleware(inner, max_bytes=100)

    # 1. Oversized Content-Length -> 413 without calling inner app.
    sent = []

    async def send(msg):
        sent.append(msg)

    async def recv_empty():
        return {"type": "http.request", "body": b"", "more_body": False}

    scope_big_cl = {"type": "http", "method": "POST", "path": "/_nicegui/client/x/upload/1",
                    "headers": [(b"content-length", b"200")]}
    await mw(scope_big_cl, recv_empty, send)
    assert sent[0]["status"] == 413 and called == []

    # 2. Oversized chunked body (no Content-Length) -> 413.
    sent.clear()
    chunks = iter([
        {"type": "http.request", "body": b"a" * 60, "more_body": True},
        {"type": "http.request", "body": b"b" * 60, "more_body": False},
    ])
    scope_chunked = {"type": "http", "method": "POST", "path": "/_nicegui/client/x/upload/1", "headers": []}
    await mw(scope_chunked, lambda: asyncio.sleep(0, result=next(chunks)), send)
    assert sent[0]["status"] == 413 and called == []

    # 3. Normal-sized upload passes through.
    sent.clear()
    scope_ok = {"type": "http", "method": "POST", "path": "/_nicegui/client/x/upload/1",
                "headers": [(b"content-length", b"10")]}
    await mw(scope_ok, lambda: asyncio.sleep(0, result={"type": "http.request", "body": b"0123456789", "more_body": False}), send)
    assert sent[0]["status"] == 200 and called == ["/_nicegui/client/x/upload/1"]

    # 4. Atomic upload leaves no .tmp files behind.
    from importlib import resources
    data = resources.files("easybite").joinpath("data/utensils")
    stl = data.joinpath("spoon.stl").read_bytes()
    toml = data.joinpath("spoon.toml").read_bytes()
    dest = tmp_path / "utensils"
    saved = save_uploaded_utensil("my-spoon.stl", stl, toml, dest)
    assert saved.is_file() and saved.with_suffix(".toml").is_file()
    assert not list(dest.glob("*.tmp"))
