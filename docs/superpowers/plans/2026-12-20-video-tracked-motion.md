# Video-Tracked Motion (core and commands) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** From a handheld phone clip of a person eating one bite, `easybite` writes a track file, searches utensil poses along the recorded movement, and builds and replays a holder, all from the command line, with level 1 unchanged.

**Architecture:** A new subpackage `src/easybite/video/`. The tracker (GPU, optional extra) only produces landmarks; everything after it is CPU code on `numpy`, `scipy` and `mujoco`: world frame, body proportions, a joint fit that matches hand-to-mouth position, the bite's instants and table plane, a two-stage pose search, and a bridge that turns a track into an ordinary `RunConfig` for the existing holder generator and replay. Level 1 is touched only for per-finger hand postures and for scenes without a dish.

**Tech Stack:** Python 3.12, uv, MuJoCo, SciPy (`least_squares`, `minimize`, `qmc`, `savgol_filter`, `CubicSpline`), pytest; in the `video` extra only: PyTorch (CUDA), `rtmlib`, `onnxruntime`, `opencv-python-headless`, `huggingface_hub`.

**Spec:** `docs/superpowers/specs/2026-12-20-video-tracked-motion-design.md` (read it first; section numbers below are its). The owner's spike is in `external/motion-spike/` (local, not in the repository): `retarget_sam3d_to_easybite.py`, `optimize_pose_from_trajectory.py`, `run_sam3d_body.py`, and `outputs/Eating-test/`.

**Not in this plan:** the interface (spec 5.12). It gets its own plan after Tasks 1 and 8 here have passed their gates, because either gate can send the design back to the owner.

## Global Constraints

- Without `--track`, `easybite score`, `search` and `holder` give the same numbers and files as today, key for key; every existing test passes untouched. Run the whole existing suite (`uv run pytest -q`) at the end of every task that touches a level 1 file.
- Plain `uv sync` installs no PyTorch, CUDA, OpenCV or `rtmlib`. Only `video/sam3d.py`, `video/setup.py` and `video/frames.py` may import them, inside functions.
- Every number that is a setting lives in `[video]` or `[video.cost]` of `src/easybite/data/defaults.toml` as `{ value, source }`, with a row in `docs/sources.md` (`tests/test_sources.py` enforces it). No magic numbers in the modules.
- Units: postures in radians in `JOINTS` order; positions in metres in the world frame (x forward, y to the person's left, z up); files and messages in centimetres, millimetres and degrees as their names say.
- Camera frame: x right, y down, z away from the camera. A camera pitched down by θ has world up at `(0, −cos θ, −sin θ)` in camera coordinates.
- Messages are one plain sentence; mistakes in what the user gave raise `ConfigError` (exit code 2).
- A track file with a `format` other than `1` is refused; nothing is converted.
- Same track file, same output, byte for byte; no timing assertions in tests.
- Nothing under `external/`, `models/` or `results/` is committed. The landmarks fixture of `Eating-test.mp4` is committed (the owner agreed).
- Commit after each task with the message given; never commit on behalf of a gate that failed.

## Review Focus

1. **A clip with no bite in it** (the hand never nears the mouth, or the clip was trimmed wrongly). Expected: `easybite track` refuses with a sentence saying no bite was found and to trim with `--start`/`--end`. Pinned in Task 7.
2. **Instants typed out of order or outside the clip** (`--load-time` after `--mouth-time`, a time beyond the end). Expected: a refusal naming the clip's length and the rule, not a crash or a silent swap. Pinned in Task 7.
3. **The person is not detected in the first or last frames.** A gap at an end cannot be filled from both sides. Expected: the movement starts at the first and ends at the last detected frame, and the trimmed time is reported. Pinned in Task 6.
4. **Every pose passes through the hand** (fingers wrapped round today's utensil). Expected: the search ends with an empty short list and a sentence suggesting `--hand-posture default`, not an exception or a list of rejected poses. Pinned in Task 10.
5. **A phone clip stored sideways with a rotation flag.** "The phone is upright" only holds for frames as they are displayed. Expected: frames are read as displayed. Pinned in Task 13.

---

## File map

| File | Responsibility |
|---|---|
| `src/easybite/hand.py`, `condition.py`, `reference.py` | per-finger postures (Task 2) |
| `src/easybite/scene.py`, `model.py`, `evaluate.py`, `holder/replay.py`, `holder/output.py` | scenes and movements without a dish (Task 3) |
| `src/easybite/video/types.py` | `RawTrack`, `Retarget`, `Bite`, `Track`, landmark names |
| `src/easybite/video/io.py` | the track file |
| `src/easybite/video/mhr.py` | the tracker's skeleton as landmarks (CPU, numpy only) |
| `src/easybite/video/camera.py` | which way is up |
| `src/easybite/video/proportions.py` | `[body]` fractions from landmarks |
| `src/easybite/video/retarget.py` | mirroring, palm frame, finger angles, the joint fit, smoothing |
| `src/easybite/video/bite.py` | instants, food point, scoop point, table plane, the carry's finger posture |
| `src/easybite/video/track.py` | landmarks to a complete `Track` |
| `src/easybite/video/run.py` | a track as a `RunConfig`; the prepared model |
| `src/easybite/video/optimize.py` | stage 1, stage 2, statuses |
| `src/easybite/video/report.py` | terminal table, `result.json`, `report.html`, reading a saved video result |
| `src/easybite/video/backend.py`, `frames.py`, `sam3d.py`, `setup.py` | the tracker, frame reading and camera drift, setup |
| `tests/video_standins.py` | synthetic movements and landmarks made from the model |
| `tests/data/video/` | `eating_test_landmarks.json` |
| `tools/video_gate.py` | the packaging gate's script |

---

### Task 1: The packaging gate

Spec 5.3 and 7.2.1. **If Step 4 fails, stop and report to the owner; do not start Task 2.**

**Files:**
- Modify: `pyproject.toml`, `uv.lock`
- Create: `tools/video_gate.py`, `src/easybite/video/__init__.py` (empty)

**Interfaces:**
- Consumes: the spike's checkpoint folder `external/motion-spike/sam-3d-body/checkpoints/sam-3d-body-dinov3/` (`model.ckpt`, `assets/mhr_model.pt`), `external/motion-spike/GEM-X/weights/yolox_humanart.onnx`, the tracker's source `external/motion-spike/sam-3d-body/`, the DINOv3 source in `~/.cache/torch/hub/facebookresearch_dinov3_main/`, and `external/motion-spike/outputs/Eating-test/sam3d_body/sam3d_body_results.npz`.
- Produces: `results/video-gate/eating_test_raw.npz` (local, not committed) with `joint_coords (222, 127, 3)`, `joint_names (127,)`, `stature_m ()`, `fps ()`, `detected (222,)`; and a pinned commit hash for each of the two source trees, printed.

- [ ] **Step 1: Add the extra.** In `pyproject.toml`, `[project.optional-dependencies] video = [...]` with `torch` (the CUDA build through a `[tool.uv.index]` entry and `[tool.uv.sources] torch = { index = ..., extra = "video" }`), `rtmlib`, `onnxruntime`, `opencv-python-headless`, `huggingface_hub`, and the tracker's import-time dependencies. Find those by importing `sam_3d_body` in the new environment and adding what is missing; `pyrender` and `detectron2` must not be among them (`run_sam3d_body.py` shows the tracker runs with `human_detector=None`; do not import its `visualization` package). Add `"gpu: needs the video extra, the models and a GPU; run only with -m gpu"` to the pytest markers.

- [ ] **Step 2: Check the plain install.** Run: `uv sync && uv run python -c "import importlib.util as u; print([m for m in ('torch','cv2','rtmlib') if u.find_spec(m)])"`. Expected: `[]`. Run: `uv run pytest -q`. Expected: the existing suite passes.

- [ ] **Step 3: Write `tools/video_gate.py`.** `python tools/video_gate.py CLIP --spike DIR --out FILE.npz`: loads the model as `run_sam3d_body.py` does (same YOLOX boxes, every frame, no rendering), with `sys.path` and `torch.hub` pointed at the local source trees and `HF_HUB_OFFLINE=1`; saves the arrays named above. `joint_names` comes from `mhr_model.pt` (the spike's comment says `character_torch.skeleton.joint_names`). `stature_m` is the standing height of the fitted body: run the body model in its rest pose with the clip's median shape and scale parameters and take the vertices' extent along the body's long axis; if the model does not allow that, sum the skeleton's segments from ankle to head and say so in the printed summary.

- [ ] **Step 4: Run the gate.**
Run: `uv sync --extra video && uv run python tools/video_gate.py external/motion-spike/videos/Eating-test.mp4 --spike external/motion-spike --out results/video-gate/eating_test_raw.npz`
Expected: it finishes; it prints the median and largest distance between its `joint_coords` and the spike's `pred_joint_coords` over all frames and joints, and the median is at most 2 mm. It prints peak GPU memory under 8 GB, the 127 joint names, and `stature_m`.
If the environment cannot be resolved, or the tracker cannot run in it, or the joints differ: stop here and report what happened.

- [ ] **Step 5: Commit** (`pyproject.toml`, `uv.lock`, `tools/video_gate.py`, `src/easybite/video/__init__.py`): `build: the video extra, and the packaging gate's script`

---

### Task 2: Per-finger hand postures

Spec 5.2.

**Files:**
- Modify: `src/easybite/hand.py`, `src/easybite/condition.py`, `src/easybite/reference.py`
- Test: `tests/test_hand.py`, `tests/test_condition.py`, `tests/test_reference.py` (add to each)

**Interfaces:**
- Produces:
  ```python
  # hand.py
  FINGER_ANGLE_RANGE_DEG = (-45.0, 135.0)     # per-finger form only
  def _posture(posture, defaults) -> tuple[dict[str, tuple[float, float, float]], tuple[float, float, float, float]]
  def is_per_finger(table: Mapping) -> bool    # True when the table has any of FINGERS as a key
  # a posture table is {"fingers": [3], "thumb": [4]}  or  {"index": [3], "middle": [3], "ring": [3], "little": [3], "thumb": [4]}
  # reference.py: _posture_dict gives "fingers_deg" for the shared form (as today) or
  #   "index_deg", "middle_deg", "ring_deg", "little_deg" for the per-finger form; "thumb_deg" in both
  ```

- [ ] **Step 1: Write the failing tests.**

```python
PER = {"index": [38.8, 37.1, 13.2], "middle": [41.9, 60.7, 19.8], "ring": [25.9, 67.9, 23.9],
       "little": [4.0, 56.7, 31.5], "thumb": [14.1, 27.4, -3.8, 7.2]}

def test_four_equal_fingers_equal_the_shared_form(defaults):
    shared = {"fingers": [30, 40, 20], "thumb": [30, 10, 15, 10]}
    per = {**{f: [30, 40, 20] for f in FINGERS}, "thumb": [30, 10, 15, 10]}
    a, b = hand_shape(0.18, shared, defaults), hand_shape(0.18, per, defaults)
    assert all(np.array_equal(x.p1, y.p1) and x.name == y.name for x, y in zip(a.capsules, b.capsules))
    assert hand_mesh(a).vertices.tobytes() == hand_mesh(b).vertices.tobytes()

def test_each_finger_takes_its_own_angles(defaults):
    shape = hand_shape(0.18, PER, defaults)
    tips = {c.name: c.p1 for c in shape.capsules}
    assert tips["little_proximal"][1] < tips["index_proximal"][1]     # 4 deg of MCP bend against 38.8
    assert hand_mesh(shape).is_watertight

@pytest.mark.parametrize("table, words", [
    ({**PER, "fingers": [30, 40, 20]}, "fingers"),                    # both forms
    ({k: v for k, v in PER.items() if k != "ring"}, "ring"),          # a finger missing
    ({**PER, "index": [140, 0, 0]}, "135"),                           # out of range
])
def test_bad_per_finger_tables_are_refused(defaults, table, words):
    with pytest.raises(ConfigError, match=words):
        hand_shape(0.18, table, defaults)

def test_the_shared_form_has_no_new_range_check(defaults):
    hand_shape(0.18, {"fingers": [150, 0, 0], "thumb": [0, 0, 0, 0]}, defaults)   # accepted today, so still accepted
```

In `tests/test_condition.py`: a `Condition` whose `hand_posture` is `PER` as `Sourced` values round-trips through `condition_text` and `load_condition`, and `apply_conditions(defaults, [], {"hand_posture": PER}).hand_posture` has the five keys. In `tests/test_reference.py`: `export_reference` on a config with `("hand_posture", PER)` writes `pose.json` with `index_deg == [38.8, 37.1, 13.2]` and no `fingers_deg`; with a named posture the file is byte-identical to today's.

- [ ] **Step 2: Run them.** `uv run pytest tests/test_hand.py tests/test_condition.py tests/test_reference.py -q`. Expected: the new tests fail.

- [ ] **Step 3: Implement.** `_posture` validates either form and returns a dict over `FINGERS` (the shared tuple repeated four times) and the thumb; `hand_shape` passes `per_finger[finger]` to `_chain`. Refusal sentences name the key (`hand_posture.ring: missing`; `hand_posture: give either fingers or the four fingers by name, not both`; `hand_posture.index: each angle must be from -45 to 135 degrees, got 140`). Update `hand.py`'s module docstring. `condition.py` already carries any keys of a posture table; only its error wording and `_parse_overrides` need the per-finger keys allowed.

- [ ] **Step 4: Run.** `uv run pytest -q`. Expected: all pass.

- [ ] **Step 5: Commit:** `feat: per-finger hand postures; the shared form unchanged`

---

### Task 3: Scenes and movements without a dish

Spec 5.1 (table), 5.9.

**Files:**
- Modify: `src/easybite/scene.py`, `src/easybite/model.py`, `src/easybite/evaluate.py`, `src/easybite/holder/replay.py`, `src/easybite/holder/output.py`
- Test: `tests/test_scene.py`, `tests/test_model.py`, `tests/test_evaluate.py`, `tests/test_holder_replay.py`, `tests/test_holder_output.py` (add to each)

**Interfaces:**
- Produces:
  ```python
  # scene.py
  class SceneSetup: ...; no_dish: bool = False     # last field
  # validate_scene: with no_dish, the dish-on-table checks are skipped; add_scene leaves both dishes parked
  # model.py
  SimModel.active_dish: str | None                 # None when the scene has no dish
  # with no dish: distances() refuses a pair naming "rim" or "dish_floor" (ValueError "this scene has no dish");
  #   dish_centre, dish_shape, dish_inner_radius, rim_height_z raise the same; set_dish(kind, ...) raises it too;
  #   visual_geoms() and frame() list no dish geom
  # evaluate.py: config_to_dict leaves "no_dish" out of "scene" when it is False; config_from_dict reads it when present
  # holder/replay.py
  class Movement: dish: str | None; ...            # None: from_edge_m and sideways_m are 0.0 and unused
  class Hit: dish: str | None; ...
  # replay(): for a movement with dish None, set_dish is not called and the pairs leave out "rim" and "dish_floor";
  #   the reason sentence then says "in N of M replayed movements" instead of "food positions"
  # holder/output.py
  TABLE_ESTIMATED = "The table's height was estimated from the clip, not measured."
  # _readme: a hit with dish None is written without the dish words; holder_report gains "table_estimated": bool
  #   (True when holder.cfg.scene.no_dish), and the README then carries TABLE_ESTIMATED
  ```

- [ ] **Step 1: Write the failing tests.**

```python
def test_a_scene_without_a_dish_has_no_dish_to_hit(defaults):
    cfg = RunConfig(scene=SceneSetup(no_dish=True))
    sim = build(cfg)
    assert sim.active_dish is None
    assert not any(g.name.startswith(("rim/", "dish_floor/")) for g in sim.visual_geoms())
    sim.distances(sim.neutral_q(), [("utensil", "table"), ("utensil", "trunk")])        # still measured
    with pytest.raises(ValueError, match="no dish"):
        sim.distances(sim.neutral_q(), [("utensil", "rim")])

def test_a_saved_level_1_config_is_unchanged():
    assert "no_dish" not in config_to_dict(RunConfig())["scene"]
    cfg = RunConfig(scene=SceneSetup(no_dish=True))
    assert config_from_dict(config_to_dict(cfg)) == cfg

def test_no_dish_skips_the_dish_on_table_check(defaults):
    validate_scene(SceneSetup(from_edge_cm=500.0, no_dish=True), defaults)     # would be off the table with a dish
```

In `tests/test_holder_replay.py`, reuse that file's built holder and a movement of its existing fixtures with `dish=None` on a `no_dish` config: `replay(...)` returns `clear` or `hits`, and no hit has `against` in `("rim", "dish_floor")`. In `tests/test_holder_output.py`: a `Replay` with a `Hit(dish=None, ...)` gives a README line without the word "plate" or "bowl", and `TABLE_ESTIMATED` is in the README exactly when `cfg.scene.no_dish`.

- [ ] **Step 2: Run them.** `uv run pytest tests/test_scene.py tests/test_model.py tests/test_evaluate.py tests/test_holder_replay.py tests/test_holder_output.py -q`. Expected: the new tests fail.

- [ ] **Step 3: Implement** as the Interfaces block says. `SimModel.__init__` sets `active_dish = None if setup.no_dish else setup.dishes[0]`.

- [ ] **Step 4: Run.** `uv run pytest -q`. Expected: all pass.

- [ ] **Step 5: Commit:** `feat: scenes and replayed movements without a dish`

---

### Task 4: Types, settings, the track file, and the tracker's skeleton as landmarks

Spec 5.3 (`RawTrack`), 5.10, 5.13.

**Files:**
- Create: `src/easybite/video/types.py`, `src/easybite/video/io.py`, `src/easybite/video/mhr.py`, `tests/test_video_io.py`, `tests/test_video_mhr.py`, `tests/data/video/eating_test_landmarks.json`
- Modify: `src/easybite/data/defaults.toml`, `docs/sources.md`

**Interfaces:**
- Consumes: `results/video-gate/eating_test_raw.npz` (Task 1).
- Produces:
  ```python
  # types.py
  SIDES = ("right", "left")
  FINGER_POINTS = ("mcp", "pip", "dip", "tip")
  THUMB_POINTS = ("cmc", "mcp", "ip", "tip")
  BODY_LANDMARKS = ("spine_base", "spine_top", "neck", "head", "mouth", "shoulder_right", "shoulder_left")
  ARM_LANDMARKS = ("elbow", "wrist", *[f"{f}_{p}" for f in FINGERS for p in FINGER_POINTS],
                   *[f"thumb_{p}" for p in THUMB_POINTS])
  LANDMARKS = BODY_LANDMARKS + tuple(f"{name}_{side}" for side in SIDES for name in ARM_LANDMARKS)   # 7 + 2*22

  @dataclass(frozen=True, eq=False)
  class RawTrack:
      times_s: np.ndarray            # (T,) seconds from the clip's start
      detected: np.ndarray           # (T,) bool
      joints: dict[str, np.ndarray]  # LANDMARKS -> (T, 3), camera frame, tracker's scale; NaN where not detected
      stature_m: float               # the standing height of the tracker's fitted body
      camera_drift_deg: dict[str, float] | None      # {"roll", "tilt", "pan"}; None when not measured
      metadata: dict                 # backend, backbone, revision, source_fps, duration_s, sample_fps, coverage, device, filename

  @dataclass(frozen=True, eq=False)
  class Retarget:
      times_s: np.ndarray            # (N,) even grid at [video] retarget_fps, from the first to the last detected frame
      Q: np.ndarray                  # (N, 11) radians, smoothed
      finger_deg: dict[str, np.ndarray]   # on the raw frames: FINGERS -> (T, 3), "thumb" -> (T, 4); NaN where not detected
      error_series: dict[str, np.ndarray] # (N,) each: "palm_orientation_deg", "wrist_to_mouth_mm", "trunk_deg", "upper_arm_deg", "forearm_deg"
      observed_range_deg: dict[str, tuple[float, float]]   # JOINTS -> (min, max)
      trimmed_s: tuple[float, float] # time dropped before the first and after the last detected frame

  @dataclass(frozen=True, eq=False)
  class Bite:
      mouth_time_s: float
      load_time_s: float
      mouth_window_s: tuple[float, float]
      load_window_s: tuple[float, float]
      phases: tuple[str, ...]        # (N,): "load" up to the end of the load window, then "carry", "mouth", "return"
      food_point_palm_m: np.ndarray  # (3,) palm frame
      scoop_point_m: np.ndarray      # (3,) world
      table_height_m: float          # world z of the table plane
      edge_distance_m: float
      hand_posture: dict[str, list[float]]     # per-finger table from the carry, degrees
      posture_spread_deg: dict[str, list[float]]
      warnings: tuple[str, ...]

  @dataclass(frozen=True, eq=False)
  class Track:
      height_cm: float
      arm: str
      camera_pitch_deg: float
      camera_pitch_from: Literal["person", "typed"]
      raw: RawTrack
      body: dict[str, float]         # the [body] fractions the model is built with, beyond the defaults
      body_fell_back: tuple[str, ...]
      body_typed: tuple[str, ...]    # keys the user set with `track --set`
      retarget: Retarget
      bite: Bite

  # io.py
  FORMAT = 1
  def write_track(path: Path, track: Track) -> None      # JSON as spec 5.10; arrays as nested lists, NaN as null, numbers rounded to 6 decimals
  def read_track(path: Path) -> Track                    # ConfigError for an unreadable file, a wrong format, a missing or misshapen key
  def write_landmarks(path: Path, raw: RawTrack) -> None # the file is {"format": 1, "landmarks": {...}}: a track file's landmarks alone
  def read_landmarks(path: Path) -> RawTrack             # reads that file, or the landmarks of a whole track file
  def track_sha256(path: Path) -> str
  # mhr.py
  MHR_JOINTS: dict[str, int]         # the names this module uses -> index, checked against Task 1's joint_names
  def rawtrack_from_mhr(joint_coords: np.ndarray, times_s, detected, stature_m: float, metadata: dict,
                        camera_drift_deg: dict | None = None) -> RawTrack
  ```

`mhr.py`'s mapping: `spine_base` = `c_spine0`, `spine_top` = `c_spine3`, `neck` = `c_neck`, `head` = `c_head`, `mouth` = `c_teeth`, `shoulder_*` = `*_uparm`, `elbow_*` = `*_lowarm`, `wrist_*` = `*_wrist`; fingers `index`, `middle`, `ring`, `little` (the tracker's `pinky`) by their four joints in order; `thumb_cmc`, `thumb_mcp`, `thumb_ip`, `thumb_tip` = the thumb's second to fifth joints, as the spike's `extract_hand_posture` uses them. The right side's indices are in the spike's `MHR` table; take the left side's from Task 1's joint names.

- [ ] **Step 1: Add `[video]` and `[video.cost]` to `defaults.toml`** with the keys and values of spec 5.13 plus the ones below, and a row for each in `docs/sources.md`.

```toml
[video]            # beyond spec 5.13
bite_max_wrist_mouth     = { value = 0.30, source = "estimate" }   # of stature: farther than this at the closest, and there is no bite
ik_max_evaluations       = { value = 60, source = "benchmark" }

[video.cost]       # stage 1 (the spike's geometry_score and refinement), then stage 2 (its tracked_tube_verification)
mouth_gap_scale_mm   = { value = 15, source = "estimate" }
scoop_gap_scale_mm   = { value = 15, source = "estimate" }
cone_weight          = { value = 2.0, source = "estimate" }
cone_scale_deg       = { value = 10, source = "estimate" }
spill_weight         = { value = 1.8, source = "estimate" }
spill_scale_deg      = { value = 10, source = "estimate" }
carry_rms_weight     = { value = 0.4, source = "estimate" }
carry_rms_scale_deg  = { value = 20, source = "estimate" }
mouth_tilt_weight    = { value = 0.8, source = "estimate" }
mouth_tilt_scale_deg = { value = 10, source = "estimate" }
load_tilt_weight     = { value = 1.5, source = "estimate" }
load_tilt_scale_deg  = { value = 15, source = "estimate" }
below_table_weight   = { value = 4.0, source = "estimate" }
below_table_scale_mm = { value = 10, source = "estimate" }
offset_weight        = { value = 0.12, source = "estimate" }
offset_scale_mm      = { value = 40, source = "estimate" }
bridge_weight        = { value = 0.35, source = "estimate" }
bridge_out_scale_mm  = { value = 15, source = "estimate" }
bridge_thumb_scale_mm = { value = 20, source = "estimate" }
hand_weight          = { value = 8.0, source = "estimate" }
hand_target_mm       = { value = 2, source = "estimate" }
body_weight          = { value = 3.0, source = "estimate" }
body_target_mm       = { value = 3, source = "estimate" }
body_scale_mm        = { value = 4, source = "estimate" }
bounds_weight        = { value = 50, source = "estimate" }
refine_max_iterations = { value = 60, source = "benchmark" }
tube_track_weight    = { value = 2.0, source = "estimate" }
tube_mouth_weight    = { value = 40, source = "estimate" }
tube_scoop_weight    = { value = 25, source = "estimate" }
tube_level_weight    = { value = 8, source = "estimate" }
tube_cone_weight     = { value = 6, source = "estimate" }
tube_table_weight    = { value = 30, source = "estimate" }
tube_key_step        = { value = 3, source = "benchmark" }
```

- [ ] **Step 2: Write the failing tests.**

```python
# tests/test_video_io.py
def test_a_track_reads_back_the_same(tmp_path, small_track):          # small_track: a hand-built Track, T = 4, N = 5
    write_track(tmp_path / "t.json", small_track)
    back = read_track(tmp_path / "t.json")
    assert back.height_cm == small_track.height_cm and back.arm == small_track.arm
    np.testing.assert_allclose(back.retarget.Q, small_track.retarget.Q, atol=1e-6)
    assert np.isnan(back.raw.joints["wrist_right"][1]).all()           # a frame that was not detected
    write_track(tmp_path / "u.json", back)
    assert (tmp_path / "u.json").read_bytes() == (tmp_path / "t.json").read_bytes()

@pytest.mark.parametrize("change, words", [
    (lambda d: d.update(format=2), "track the clip again"),
    (lambda d: d.pop("bite"), "bite"),
    (lambda d: d["landmarks"]["joints"].pop("wrist_right"), "wrist_right"),
])
def test_a_bad_track_file_is_refused(tmp_path, small_track, change, words): ...   # ConfigError matching words

def test_a_track_file_holds_no_path(tmp_path, small_track):
    write_track(tmp_path / "t.json", small_track)
    assert str(tmp_path) not in (tmp_path / "t.json").read_text()

# tests/test_video_mhr.py
def test_landmarks_take_the_named_joints():
    jc = np.arange(2 * 127 * 3, dtype=float).reshape(2, 127, 3)
    raw = rawtrack_from_mhr(jc, np.array([0.0, 1 / 30]), np.array([True, True]), 1.5, {})
    assert set(raw.joints) == set(LANDMARKS)
    np.testing.assert_array_equal(raw.joints["wrist_right"], jc[:, MHR_JOINTS["r_wrist"]])
    np.testing.assert_array_equal(raw.joints["mouth"], jc[:, MHR_JOINTS["c_teeth"]])

def test_the_committed_landmarks_of_the_test_clip():
    raw = read_landmarks(DATA / "eating_test_landmarks.json")
    assert raw.times_s.shape == (222,) and raw.detected.all() and raw.stature_m > 1.0
```

- [ ] **Step 3: Run them.** `uv run pytest tests/test_video_io.py tests/test_video_mhr.py -q`. Expected: fail (no module).

- [ ] **Step 4: Implement** the three modules. Then make the fixture: `uv run python -c "..."` that loads `results/video-gate/eating_test_raw.npz`, calls `rawtrack_from_mhr` with `metadata={"filename": "Eating-test.mp4", ...}` and `write_landmarks` to `tests/data/video/eating_test_landmarks.json`.

- [ ] **Step 5: Run.** `uv run pytest tests/test_video_io.py tests/test_video_mhr.py tests/test_sources.py -q`. Expected: pass.

- [ ] **Step 6: Commit:** `feat: video types, the track file, landmarks from the tracker's skeleton`

---

### Task 5: Synthetic clips, which way is up, and body proportions

Spec 5.4, 5.5; tests 7.1.3 and 7.1.4.

**Files:**
- Create: `tests/video_standins.py`, `src/easybite/video/camera.py`, `src/easybite/video/proportions.py`, `tests/test_video_camera.py`, `tests/test_video_proportions.py`

**Interfaces:**
- Produces:
  ```python
  # tests/video_standins.py
  KNOWN_POSE = Pose(10.0, 20.0, 15.0, 20.0, -10.0, 15.0)
  def synthetic_movement(sim: SimModel, pose: Pose = KNOWN_POSE, fps: float = 30.0) -> tuple[np.ndarray, np.ndarray, dict]
      # times (N,), Q (N, 11), facts {"load_time_s", "mouth_time_s", "scoop_point_m"}
  def synthetic_raw(sim: SimModel, times, Q, *, camera_pitch_deg: float = 15.0, tracker_scale: float = 1.25,
                    open_hand_outside: tuple[float, float] | None = None) -> RawTrack
  def synthetic_config(height_cm: float = 170.0, body: Mapping[str, float] = {}, posture=PER) -> RunConfig   # no_dish scene
  # camera.py
  def world_rotation(raw: RawTrack, camera_pitch_deg: float | None = None) -> tuple[np.ndarray, float]
      # R (3, 3) with p_world = R @ p_camera, for a raw track whose eating arm is the right one; and the pitch in degrees
  # proportions.py
  BODY_KEYS = ("upper_arm", "forearm", "shoulder_half_width", "hand_length", "mouth_up", "mouth_forward")
  def trunk_frames(raw: RawTrack, R: np.ndarray) -> np.ndarray     # (T, 3, 3) columns x forward, y left, z up the spine, world
  def head_frames(raw: RawTrack, R: np.ndarray) -> np.ndarray      # (T, 3, 3): y the trunk's, z along neck -> head made perpendicular to y
  def body_fractions(raw: RawTrack, R: np.ndarray, defaults: dict,
                     typed: Mapping[str, float] = {}) -> tuple[dict[str, float], tuple[str, ...]]   # fractions, keys that fell back
  ```

How the stand-ins are made (the test oracle for Tasks 5 to 10; nothing else determines it):

- `synthetic_movement`: with `sim.set_pose(pose)`, solve a posture by `scipy.optimize.least_squares` (bounds `sim.lo`, `sim.hi`, start from the previous posture) for each waypoint, every 0.1 s: the working end's world position (weight 100 per metre), its up axis along world z (weight 5 per radian), and closeness to the previous posture (weight 0.05). Waypoints: 0.5 s held 6 cm above the scoop; down to the scoop at 1.0 s (the lowest point); a straight line to the mouth site of the current posture, reached at 3.0 s (solve the mouth waypoint with the residual `working_point − mouth`, both moving with q); straight back to above the scoop by 4.5 s. The scoop is at world `(dims.trunk_half_depth + 0.25, −0.12, 0.80)`. Interpolate with `CubicSpline` to `fps`.
- `synthetic_raw`: world positions of every landmark at every instant, then into the camera frame and multiplied by `tracker_scale` (a tracker's scale is not the person's); `stature_m = tracker_scale × height`. Landmarks: `spine_base` the trunk body's origin; `spine_top` and `neck` the head body's origin (the shoulder line's midpoint); `head` 0.10 m up the head body's z; `mouth` the mouth site; `shoulder_right` the shoulder site, `shoulder_left` its mirror in the trunk frame; `elbow`, `wrist` the sites; finger points from `sim.hand.capsules` through the palm site's pose (`mcp` = proximal `p0`, `pip` = proximal `p1`, `dip` = middle `p1`, `tip` = distal `p1`; thumb `cmc` = metacarpal `p0`, `mcp` = metacarpal `p1`, `ip` = proximal `p1`, `tip` = distal `p1`). The left arm's landmarks are the right arm's mirrored in the trunk frame. Camera: level axes are x = world y, y = −world z, z = −world x (in front of the person, looking back at them), then pitched down by `camera_pitch_deg`. `open_hand_outside=(t0, t1)` rebuilds the finger points with a flat hand outside that time span.

`world_rotation` (spec 5.5): take the quarter of detected frames whose spine (`spine_base` to `spine_top`) is closest to camera up `(0, −1, 0)`; z = their median spine direction with its x component set to 0, normalised; pitch = the angle from camera up to z, positive when z has a negative camera-z part; with `camera_pitch_deg` given, z = `(0, −cos θ, −sin θ)` instead. y = the median `shoulder_right → shoulder_left` of the same frames made perpendicular to z; x = y × z. `R` has x, y, z as rows.

`body_fractions` (spec 5.4): medians over detected frames of the segment lengths, divided by `raw.stature_m`; `hand_length` is wrist to middle `mcp` plus the middle finger's three segments, divided by `[hand] palm_length` plus the sum of `[hand] middle`; `mouth_forward`, `mouth_up` are the x and z of `mouth − (shoulder midpoint)` in the head frame. A fraction farther than `[video] proportion_max_change` from the packaged `[body]` value is replaced by it and named. `typed` replaces last and is never a fallback.

- [ ] **Step 1: Write the failing tests.**

```python
def test_a_known_camera_pitch_comes_back(sim, clip):                  # clip: synthetic_raw(..., camera_pitch_deg=15.0)
    R, pitch = world_rotation(clip)
    assert abs(pitch - 15.0) < 1.0
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) > 0

def test_a_typed_pitch_replaces_it(clip):
    assert world_rotation(clip, camera_pitch_deg=30.0)[1] == 30.0

def test_a_sideways_lean_is_kept(sim):                                # every posture leaning 12 deg to the side
    ...  # the median trunk z from trunk_frames makes 12 +/- 1 deg with world z

def test_known_proportions_come_back(defaults):
    body = {"upper_arm": 0.170, "forearm": 0.160, "shoulder_half_width": 0.120, "hand_length": 0.100}
    clip = clip_of(synthetic_config(body=body))
    got, fell_back = body_fractions(clip, world_rotation(clip)[0], defaults)
    assert fell_back == ()
    for key, value in body.items():
        assert abs(got[key] / value - 1) < 0.01
    packaged = defaults["body"]
    assert abs(got["mouth_up"] / packaged["mouth_up"].value - 1) < 0.01

def test_a_wild_fraction_falls_back_and_is_named(defaults, clip):
    clip.joints["elbow_right"][:] = clip.joints["wrist_right"]         # a forearm of no length
    got, fell_back = body_fractions(clip, world_rotation(clip)[0], defaults)
    assert "forearm" in fell_back and got["forearm"] == defaults["body"]["forearm"].value

def test_a_typed_fraction_wins(defaults, clip):
    got, _ = body_fractions(clip, world_rotation(clip)[0], defaults, typed={"forearm": 0.2})
    assert got["forearm"] == 0.2
```

- [ ] **Step 2: Run them.** `uv run pytest tests/test_video_camera.py tests/test_video_proportions.py -q`. Expected: fail.
- [ ] **Step 3: Implement** the stand-ins, `camera.py` and `proportions.py`.
- [ ] **Step 4: Run.** Same command. Expected: pass.
- [ ] **Step 5: Commit:** `feat: up from an upright phone, body proportions from landmarks, synthetic clips for tests`

---

### Task 6: Retargeting

Spec 5.6; test 7.1.5.

**Files:**
- Create: `src/easybite/video/retarget.py`, `tests/test_video_retarget.py`

**Interfaces:**
- Consumes: `world_rotation`, `trunk_frames`, `head_frames` (Task 5); `SimModel` sites `shoulder`, `elbow`, `wrist`, `palm`, `mouth`.
- Produces:
  ```python
  def mirrored(raw: RawTrack) -> RawTrack              # camera x negated on every point, "_right" and "_left" swapped
  def model_palm_correction(sim: SimModel) -> np.ndarray   # C (3, 3): the landmark construction applied to the model's own hand, in its palm frame
  def palm_frames(raw: RawTrack, R: np.ndarray, C: np.ndarray) -> np.ndarray       # (T, 3, 3) the model's palm frame in world
  def finger_angles(raw: RawTrack, R: np.ndarray, C: np.ndarray) -> dict[str, np.ndarray]   # degrees, Retarget.finger_deg
  def retarget(raw: RawTrack, R: np.ndarray, sim: SimModel, height_m: float, defaults: dict) -> Retarget
  ```

What the signatures do not determine:

- **Palm frame from landmarks** (the spike's `_palm_frame`): x from the wrist toward the mean of the index, middle and ring `mcp`; z = index `mcp` − little `mcp`, made perpendicular to x; y = z × x. The model's own knuckles are not centred on its palm x axis, so the same construction on `sim.hand` (wrist at `wrist_in_palm`, each finger's proximal `p0`) gives a constant rotation `C`; the model's palm frame is `landmark_frame @ C.T`. Use it for the fit and for the finger angles.
- **Finger angles** (the spike's `extract_hand_posture`, per frame, no medians): each finger's three segments, each angle the signed turn toward +y in the palm's x–y plane from the previous segment (the first from palm x). Thumb: abduction = `atan2(z, x)` of the first segment in the palm frame; then the three bends toward +y in the plane of the thumb's axis and palm y.
- **The fit**, per detected frame, `least_squares(method="trf", max_nfev=[video] ik_max_evaluations)` from the previous frame's answer, bounds = each joint's healthy range widened by `condition.RANGE_ALLOWANCE_DEG` and held within ±`ANGLE_LIMIT_DEG`. Residuals, in the spec's order of importance (start from these weights and change them only to meet Task 8's numbers): palm orientation `3.0 × rotvec(R_model.T @ R_target)`; wrist to mouth `60 × (model (mouth − wrist) − target)` per metre, the target being the tracker's `mouth − wrist_right` in world times `height_m / raw.stature_m`; trunk orientation `2.0 × rotvec`; head nod `2.0 × (q_neck − nod)` with the nod the angle of `neck → head` from the trunk's z about its y; upper arm and forearm unit directions `1.0 ×` their differences; `0.12 × (q − q_previous)` (0.02 on the first frame).
- **Ends and gaps:** frames before the first and after the last detected frame are dropped (`trimmed_s`); a run of undetected frames inside lasting more than `[video] max_gap_s` raises `ConfigError("The person is lost for {s:.1f} s at {t:.1f} s; trim the clip with --start and --end.")`; coverage (detected over all frames) under `min_detection_coverage` raises `ConfigError("The person was found in only {p:.0f}% of the frames; at least {m:.0f}% are needed.")`.
- **Smoothing:** `CubicSpline` of the fitted frames onto the even grid, then `savgol_filter` with the odd window nearest `savgol_window_s × retarget_fps`, order 3; the result clipped to the bounds. Errors and ranges are measured after smoothing.

- [ ] **Step 1: Write the failing tests.**

```python
def test_the_known_movement_comes_back(sim, times, Q, clip, defaults):
    R, _ = world_rotation(clip)
    got = retarget(clip, R, sim, 1.70, defaults)
    Qk = CubicSpline(times, Q)(got.times_s)
    assert np.degrees(np.abs(got.Q - Qk)).max() < 2.0
    assert np.median(got.error_series["wrist_to_mouth_mm"]) < 2.0
    assert set(got.observed_range_deg) == set(JOINTS)

def test_mirroring_swaps_the_sides_and_the_camera_x(clip):
    left = mirrored(clip)                                   # a left-arm clip: the eating arm's points are named "_left"
    np.testing.assert_array_equal(left.joints["wrist_left"], clip.joints["wrist_right"] * [-1, 1, 1])
    np.testing.assert_array_equal(left.joints["shoulder_right"], clip.joints["shoulder_left"] * [-1, 1, 1])
    np.testing.assert_array_equal(left.joints["mouth"], clip.joints["mouth"] * [-1, 1, 1])
    np.testing.assert_array_equal(mirrored(left).joints["thumb_tip_right"], clip.joints["thumb_tip_right"])

def test_finger_angles_are_the_models(sim, clip):           # the stand-in hand is PER
    C = model_palm_correction(sim)
    got = finger_angles(clip, world_rotation(clip)[0], C)
    np.testing.assert_allclose(np.nanmedian(got["ring"], axis=0), [25.9, 67.9, 23.9], atol=0.5)
    np.testing.assert_allclose(np.nanmedian(got["thumb"], axis=0), [14.1, 27.4, -3.8, 7.2], atol=0.5)

def test_undetected_ends_are_trimmed_and_reported(sim, clip, defaults):       # Review Focus 3
    clip.detected[:6] = False; clip.detected[-3:] = False
    got = retarget(clip, world_rotation(clip)[0], sim, 1.70, defaults)
    assert got.trimmed_s == pytest.approx((0.2, 0.1), abs=1e-6)
    assert got.times_s[0] == pytest.approx(0.2)

def test_low_coverage_is_refused_with_the_percentage(sim, clip, defaults):
    clip.detected[::2] = False                              # 50%
    with pytest.raises(ConfigError, match="50%"):
        retarget(clip, world_rotation(clip)[0], sim, 1.70, defaults)
```

- [ ] **Step 2: Run them.** `uv run pytest tests/test_video_retarget.py -q`. Expected: fail.
- [ ] **Step 3: Implement `retarget.py`.**
- [ ] **Step 4: Run.** Same command. Expected: pass.
- [ ] **Step 5: Commit:** `feat: retargeting that matches the hand's position relative to the mouth`

---

### Task 7: The bite

Spec 5.7 and the carry's finger posture (5.6 step 3); test 7.1.6.

**Files:**
- Create: `src/easybite/video/bite.py`, `tests/test_video_bite.py`

**Interfaces:**
- Consumes: `Retarget` (Task 6), a `SimModel` built with the clip's proportions and any table.
- Produces:
  ```python
  NO_BITE = "No bite was found in the clip: the hand never comes near the mouth. Trim it with --start and --end."
  def find_bite(sim: SimModel, retarget: Retarget, raw: RawTrack, defaults: dict, *,
                mouth_time_s: float | None = None, load_time_s: float | None = None) -> Bite
  ```

Rules beyond the spec's text:

- Mouth instant: among grid instants where the palm is at or above the 40th percentile of its height (the spike's rule), the one with the smallest wrist-to-mouth distance. If that distance exceeds `[video] bite_max_wrist_mouth × stature`, raise `ConfigError(NO_BITE)`.
- Load instant: the grid instant before the mouth window with the lowest carried food point; a tie goes to the latest.
- A typed instant is moved to the nearest grid instant. Refusals: outside the movement, `"--mouth-time must be between {a:.2f} and {b:.2f} s, the tracked part of the clip; got {t:g}"` (the same for `--load-time`); and `"--load-time ({l:g} s) must be before the mouth window, which starts at {m:.2f} s"`.
- Table edge: `[scene] edge_distance_cm` of the defaults, increased until no instant has the wrist site or the palm site both below the table plane and beyond the edge (x greater than `dims.trunk_half_depth + edge_distance`).
- Hand posture: each angle's median over raw frames that are detected and whose time is after the load window and before the mouth window; clipped to `hand.FINGER_ANGLE_RANGE_DEG` for the fingers. Spread: the 75th minus the 25th percentile over the same frames. If any spread exceeds `finger_iqr_warn_deg`, the warning `"The hand changed shape while carrying (up to {d:.0f} degrees); the finger posture is its middle value."`. If the carry holds fewer than 3 detected frames, the medians are over the whole clip and the warning says so: `"The carry is too short to measure the fingers; the finger posture is taken over the whole clip."`

- [ ] **Step 1: Write the failing tests.**

```python
def test_the_known_bite_is_found(sim, track_parts, facts, defaults):          # facts from synthetic_movement
    b = find_bite(sim, *track_parts, defaults)
    assert abs(b.mouth_time_s - facts["mouth_time_s"]) <= 1 / 30 + 1e-9
    assert abs(b.load_time_s - facts["load_time_s"]) <= 1 / 30 + 1e-9
    np.testing.assert_allclose(b.scoop_point_m, facts["scoop_point_m"], atol=0.003)
    assert b.table_height_m == pytest.approx(b.scoop_point_m[2] - 0.010)
    sim.set_pose(KNOWN_POSE)
    known = pose_matrix(KNOWN_POSE)[:3, :3] @ sim.utensil.working_point + pose_matrix(KNOWN_POSE)[:3, 3]
    np.testing.assert_allclose(b.food_point_palm_m, known, atol=0.003)
    assert b.phases[0] == "load" and b.phases[-1] == "return" and set(b.phases) == {"load", "carry", "mouth", "return"}

def test_moving_an_instant_moves_the_bite(sim, track_parts, defaults):
    a = find_bite(sim, *track_parts, defaults)
    b = find_bite(sim, *track_parts, defaults, mouth_time_s=a.mouth_time_s - 0.3)
    assert not np.allclose(a.food_point_palm_m, b.food_point_palm_m) and a.table_height_m != b.table_height_m

def test_fingers_are_taken_over_the_carry_only(sim, defaults):
    parts = parts_of(synthetic_raw(..., open_hand_outside=(1.3, 2.8)))        # flat hand except between scoop and mouth
    b = find_bite(sim, *parts, defaults)
    np.testing.assert_allclose(b.hand_posture["ring"], [25.9, 67.9, 23.9], atol=1.0)

def test_a_clip_without_a_bite_is_refused(sim, defaults):                     # Review Focus 1
    parts = parts_of_resting_arm(sim)                                         # every posture the neutral one
    with pytest.raises(ConfigError, match="No bite was found"):
        find_bite(sim, *parts, defaults)

@pytest.mark.parametrize("kw, words", [                                       # Review Focus 2
    ({"mouth_time_s": 99.0}, "must be between"),
    ({"load_time_s": 4.0}, "before the mouth window"),
])
def test_bad_instants_are_refused(sim, track_parts, defaults, kw, words): ...
```

- [ ] **Step 2: Run them.** `uv run pytest tests/test_video_bite.py -q`. Expected: fail.
- [ ] **Step 3: Implement `bite.py`.**
- [ ] **Step 4: Run.** Same command. Expected: pass.
- [ ] **Step 5: Commit:** `feat: the bite's instants, food point, table plane and the carry's finger posture`

---

### Task 8: A complete track, and the retargeting gate on the test clip

Spec 5.9 (first half), 7.2.2. **If Step 5's numbers cannot be met, stop and report what can be met; do not start Task 9.**

**Files:**
- Create: `src/easybite/video/track.py`, `src/easybite/video/run.py`, `tests/test_video_track.py`

**Interfaces:**
- Produces:
  ```python
  # run.py
  def kinematic_config(height_cm: float, body: Mapping[str, float]) -> RunConfig
      # Person(height_cm, arm="right"), conditions ("healthy",), body.* overrides, SceneSetup(no_dish=True); for fitting only
  def tracked_config(track: Track, utensil: str = "spoon", hand_posture: Literal["clip", "default"] = "clip",
                     overrides: tuple[tuple[str, float], ...] = (), check_hand: bool = True) -> RunConfig
      # Person(track.height_cm, arm=track.arm); overrides = body.* from track.body, then ("hand_posture", track.bite.hand_posture)
      # when "clip", then `overrides`; SceneSetup(table_height_cm, edge_distance_cm from the bite, no_dish=True)
      # ConfigError if `overrides` has a hand_posture, body.* or joint.* key (the sentences of Task 12)
  # track.py
  def make_track(raw: RawTrack, height_cm: float, arm: str, defaults: dict, *, camera_pitch_deg: float | None = None,
                 typed_body: Mapping[str, float] = {}) -> Track
      # mirrored(raw) when arm == "left"; world_rotation; body_fractions; build(kinematic_config(...)); retarget; find_bite
  def with_instants(track: Track, defaults: dict, *, mouth_time_s: float | None, load_time_s: float | None) -> Track
      # the same track with its bite found again; the track itself when both are None
  def track_lines(track: Track) -> list[str]     # what `easybite track` prints (spec 5.11), one fact a line, warnings last
  ```
  `track_lines` includes, when the pitch came from the person, exactly: `A lean toward or away from the camera is measured from the person's most upright moment.`; and for camera drift beyond `camera_drift_warn_deg` in roll or tilt: `Warning: the camera turned {d:.0f} degrees during the clip; the spill check is less sure.`

- [ ] **Step 1: Write the failing tests.**

```python
def test_a_synthetic_clip_becomes_a_track(defaults, clip, facts):
    t = make_track(clip, 170.0, "right", defaults)
    assert abs(t.camera_pitch_deg - 15.0) < 1.0 and t.camera_pitch_from == "person"
    assert abs(t.bite.mouth_time_s - facts["mouth_time_s"]) < 0.05
    cfg = tracked_config(t)
    assert cfg.scene.no_dish and cfg.scene.table_height_cm == pytest.approx(100 * t.bite.table_height_m)
    assert dict(cfg.overrides)["hand_posture"] == t.bite.hand_posture
    assert "hand_posture" not in dict(tracked_config(t, hand_posture="default").overrides)
    build(cfg)                                              # an ordinary level 1 model

def test_a_left_arm_clip(defaults, clip):
    t = make_track(mirrored(clip), 170.0, "left", defaults)
    np.testing.assert_allclose(t.retarget.Q, make_track(clip, 170.0, "right", defaults).retarget.Q, atol=1e-9)
    assert tracked_config(t).person.arm == "left"

def test_body_cannot_be_changed_after_tracking(defaults, clip):
    with pytest.raises(ConfigError, match="easybite track"):
        tracked_config(make_track(clip, 170.0, "right", defaults), overrides=(("body.forearm", 0.2),))

def test_the_test_clip_meets_the_retargeting_gate(defaults):                  # spec 7.2.2
    raw = read_landmarks(DATA / "eating_test_landmarks.json")
    t = make_track(raw, 115.0, "right", defaults)
    e, i = t.retarget.error_series, int(np.argmin(np.abs(t.retarget.times_s - t.bite.mouth_time_s)))
    assert np.median(e["wrist_to_mouth_mm"]) <= 10.0
    assert e["wrist_to_mouth_mm"][i] <= 15.0
    assert np.median(e["palm_orientation_deg"]) <= 3.0
```

- [ ] **Step 2: Run them.** `uv run pytest tests/test_video_track.py -q`. Expected: fail.
- [ ] **Step 3: Implement `run.py` and `track.py`.**
- [ ] **Step 4: Run the synthetic tests.** `uv run pytest tests/test_video_track.py -q -k "not gate"`. Expected: pass.
- [ ] **Step 5: The gate.** `uv run pytest tests/test_video_track.py -q -k gate`. If it fails, adjust the fit's weights in `retarget.py` (palm and wrist-to-mouth first) and try again, keeping Task 6's tests passing. If no weights meet all three numbers, stop: report the best median and at-the-mouth wrist-to-mouth errors with the palm error, and which proportions fell back.
- [ ] **Step 6: Record the test clip's numbers** in `docs/validation.md` under a new heading "Video: the test clip": the three gate numbers, the proportions with any fallbacks, the camera pitch, the two instants, and the table plane above the hips.
- [ ] **Step 7: Commit:** `feat: a complete track from landmarks; the test clip's retargeting numbers`

---

### Task 9: Scoring one pose along the recorded movement (stage 1's cost, stage 2, status)

Spec 5.8.

**Files:**
- Create: `src/easybite/video/optimize.py`, `tests/test_video_optimize.py`

**Interfaces:**
- Consumes: `tracked_config`, `Track` (Task 8); `SimModel.working_point`, `mouth`, `distances`, `hand_clearance`; `symbolic.params_of(sim, defaults).collision_margin_m`; `evaluate.REJECTED_REASON`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class PathMetrics:
      mouth_gap_mm: float; scoop_gap_mm: float; mouth_cone_deg: float; mouth_tilt_deg: float
      carry_max_tilt_deg: float; carry_rms_tilt_deg: float
      clearance_mm: dict[str, float]            # "hand", "trunk", "head", "table"; head outside the mouth window only

  @dataclass(frozen=True)
  class Change:
      rms_deg: float; max_deg: float; max_joint: str; max_time_s: float

  @dataclass(frozen=True, eq=False)
  class TrackedPoseResult:
      pose: Pose
      status: Literal["feasible", "needs_adjustment", "infeasible", "rejected"]
      reason: str
      recorded: PathMetrics | None              # None only when rejected
      adjusted: PathMetrics | None
      change: Change | None
      warnings: tuple[str, ...]                 # table-plane hits and the track's bite warnings
      cost: float | None                        # stage 1's cost on the recorded movement; a sort order only
      times_s: np.ndarray; phases: tuple[str, ...]; Q_recorded: np.ndarray; Q_adjusted: np.ndarray | None
      def to_movement(self, variant: Literal["recorded", "adjusted"]) -> Movement    # 0.01 s grid, dish=None

  @dataclass(eq=False)
  class Prepared:                               # one model and the per-instant kinematics of one track
      cfg: RunConfig; sim: SimModel; defaults: dict; track: Track
      p_palm: np.ndarray; R_palm: np.ndarray; p_mouth: np.ndarray; f_mouth: np.ndarray    # (N, 3), (N, 3, 3), (N, 3), (N, 3)

  def prepare(track: Track, cfg: RunConfig) -> Prepared
  def path_cost(prepared: Prepared, x: np.ndarray) -> float          # x: the six pose numbers; no MuJoCo calls
  def score_pose(prepared: Prepared, pose: Pose) -> TrackedPoseResult
  FEASIBLE = "The recorded movement works with this pose."
  ```

What the signatures do not determine:

- **`path_cost`** is the spike's `geometry_score` with its dish terms replaced: with `g` the settings of `[video.cost]`,
  `(mouth_gap/g.mouth_gap_scale)² + (scoop_gap/g.scoop_gap_scale)² + cone_weight·(cone_excess/cone_scale)² + spill_weight·(rms of tilt beyond the tolerance over carry and mouth window / spill_scale)² + carry_rms_weight·(rms tilt/carry_rms_scale)² + mouth_tilt_weight·(mouth tilt beyond tolerance/mouth_tilt_scale)² + load_tilt_weight·(load tilt beyond [video] load_tilt_max_deg / load_tilt_scale)² + below_table_weight·(deepest the working end goes under the table plane/below_table_scale)² + offset_weight·(‖offsets‖/offset_scale)² + bridge_weight·(max(0, out_of_palm − bridge_out_target)/bridge_out_scale + max(0, |toward_thumb| − bridge_thumb_target)/bridge_thumb_scale)²`.
  Mouth gap: the smallest distance from the working end to the mouth in the mouth window. Scoop gap: the distance from the working end to the bite's scoop point at the load instant. Tolerance: `bite.spoon_level_tolerance_deg` for a spoon, `bite.fork_carry_tolerance_deg` for a fork. Load tilt for a fork: the angle between its `press_direction` and world down, beyond `bite.fork_press_tolerance_deg`.
- **Stage 2** is the spike's `tracked_tube_verification`: key instants every `tube_key_step` grid instants plus the load and mouth instants; at each key instant inside the load window, carry or mouth window, `least_squares` from the recorded posture with residuals `tube_track_weight·(q − q_recorded)`, at the mouth instant `tube_mouth_weight·(working end − mouth)`, the cone and level excesses times `tube_cone_weight` and `tube_level_weight`; at the load instant `tube_scoop_weight·(working end − scoop point)`; through carry the level excess; everywhere `tube_table_weight·` the depth of the working end under the table plane. Bounds per joint: `[observed min − tube_rom_margin_deg, observed max + tube_rom_margin_deg]` held within the model's fitting bounds. The change at key instants is interpolated linearly over the instants between and is zero at the first and last instant. No collision term.
- **Clearances** are exact (`sim.distances`) at every instant of the movement being measured: utensil to trunk, to table, and to head outside the mouth window; hand clearance from `sim.hand_clearance()`.
- **Status** (spec 5.8), `margin = collision_margin_mm`: `rejected` with `REJECTED_REASON` when the hand clearance is under `−[search] hand_overlap_mm` and `cfg.check_hand`; otherwise after stage 2: gaps both under `tube_max_reach_mm` and trunk and head clearances at least `margin` → `feasible` (`FEASIBLE`) when the change is within `tube_max_rms_deg` and `tube_max_joint_deg`, else `needs_adjustment` with `"The movement must change: {joint words} by {d:.0f} degrees at {t:.1f} s."`; otherwise `infeasible` with `"The working end stays {g:.0f} mm from the {mouth|scoop} however the movement is adjusted."` or `"The utensil hits the {trunk|head} at {t:.1f} s."`. A table clearance under `margin`, recorded or adjusted, adds the warning `"The utensil comes within {d:.1f} mm of the estimated table (or {d:.1f} mm into it) at {t:.1f} s."` and never changes the status.

- [ ] **Step 1: Write the failing tests.**

```python
def test_the_known_pose_is_feasible_with_no_change(prepared):                 # prepared from the synthetic track
    r = score_pose(prepared, KNOWN_POSE)
    assert r.status == "feasible" and r.reason == FEASIBLE
    assert r.recorded.mouth_gap_mm < 5.0 and r.recorded.scoop_gap_mm < 5.0
    assert r.change.max_deg < 1.0
    assert r.recorded.carry_max_tilt_deg < 15.0

def test_recorded_and_adjusted_numbers_are_separate(prepared):
    r = score_pose(prepared, shifted(KNOWN_POSE, "toward_thumb_mm", 25.0))
    assert r.recorded.mouth_gap_mm > 15.0 and r.adjusted.mouth_gap_mm < 5.0
    assert r.change.max_deg > 1.0 and r.change.max_joint in JOINTS

def test_a_pose_through_the_hand_is_rejected(prepared):
    r = score_pose(prepared, Pose(0, 0, 0, 0, 0, 0))
    assert r.status == "rejected" and r.recorded is None

def test_a_far_pose_names_what_fails(prepared):
    r = score_pose(prepared, Pose(60, 50, -40, 90, 60, -90))
    assert r.status in ("needs_adjustment", "infeasible") and r.reason != FEASIBLE

def test_the_adjustment_stays_in_the_range_the_clip_shows(prepared):
    r = score_pose(prepared, shifted(KNOWN_POSE, "toward_fingers_mm", 40.0))
    rng = prepared.track.retarget.observed_range_deg
    for j, name in enumerate(JOINTS):
        assert np.degrees(r.Q_adjusted[:, j]).max() <= rng[name][1] + 10.0 + 1e-6

def test_a_table_hit_is_a_warning_only(prepared_low_table):                   # the same track with the table plane raised 5 cm
    r = score_pose(prepared_low_table, KNOWN_POSE)
    assert any("estimated table" in w for w in r.warnings) and r.status == "feasible"

def test_a_movement_for_the_replay(prepared):
    m = score_pose(prepared, KNOWN_POSE).to_movement("adjusted")
    assert m.dish is None and m.Q.shape[1] == 11 and len(m.phases) == len(m.times)
    assert np.allclose(np.diff(m.times)[:-1], 0.01)

def test_scoring_twice_gives_the_same(prepared):
    a, b = score_pose(prepared, KNOWN_POSE), score_pose(prepared, KNOWN_POSE)
    assert a.cost == b.cost and np.array_equal(a.Q_adjusted, b.Q_adjusted)
```

- [ ] **Step 2: Run them.** `uv run pytest tests/test_video_optimize.py -q`. Expected: fail.
- [ ] **Step 3: Implement** `prepare`, `path_cost`, `score_pose`, `to_movement`.
- [ ] **Step 4: Run.** Same command. Expected: pass.
- [ ] **Step 5: Commit:** `feat: a pose scored along a recorded movement, recorded and adjusted numbers side by side`

---

### Task 10: The search

Spec 5.8 (stage 1 steps 2 to 5); test 7.1.7.

**Files:**
- Modify: `src/easybite/video/optimize.py`
- Test: `tests/test_video_optimize.py` (add)

**Interfaces:**
- Consumes: `search.sample_poses(n, defaults)` and `search._bounds`, `search._per_field` (make the last two public as `pose_bounds`, `per_field`, keeping the old names as aliases so no level 1 line changes meaning).
- Produces:
  ```python
  NOTHING_CLEARS_THE_HAND = ("Every pose tried passes through the hand. If the fingers were wrapped round a utensil "
                             "in the clip, try the default hand posture (--hand-posture default).")
  @dataclass(frozen=True, eq=False)
  class TrackedSearchResult:
      shortlist: tuple[TrackedPoseResult, ...]      # best first; never a rejected pose
      baseline: TrackedPoseResult | None
      n_sampled: int; n_hand_rejected: int
      message: str                                   # "" or NOTHING_CLEARS_THE_HAND
  def search(prepared: Prepared, *, baseline: Pose | None = None,
             progress: Callable[[int, int, str], None] | None = None,
             cancel: threading.Event | None = None) -> TrackedSearchResult | None     # None when cancelled
  ```

Order of work: `path_cost` on `sample_poses([video] n_sobol)`; the best `n_hand_screen` by cost tested with `hand_clearance` (skipped when `not cfg.check_hand`); the survivors thinned to `n_refine_starts` by the rule of `search.thin` (lowest cost first, then farthest from those chosen, distances in `thin_unit_mm` and `thin_unit_deg`); each start refined with `scipy.optimize.minimize(method="Powell", options={"maxiter": refine_max_iterations, "ftol": 1e-3, "xtol": 1e-2})` on `path_cost` plus `hand_weight·(max(0, hand_target − hand clearance)/hand_target)²`, plus `body_weight·((body_target − d)/body_scale)²` for each utensil-to-trunk, -head (outside the mouth window) and -table distance `d` under `body_target` at `collision_sample_frames` evenly spaced instants and the two bite instants, plus `bounds_weight·` the squared fraction by which `x` leaves the `[search]` bounds; refined poses clipped to the bounds; poses within 0.08 of each other in thinning units merged (the cheaper kept); every survivor given `score_pose`; sorted by status (`feasible`, `needs_adjustment`, `infeasible`), then by the adjusted change's RMS, then by cost; thinned to `[search] shortlist`. `progress(done, total, words)` is called after the sweep, after the hand screen and after each refinement; `cancel` is checked at the same points.

- [ ] **Step 1: Write the failing tests.**

```python
def test_the_search_finds_the_known_working_end(prepared):
    out = search(prepared)
    best = out.shortlist[0]
    assert best.status == "feasible" and best.change.max_deg < 1.0
    wp = lambda p: pose_matrix(p)[:3, :3] @ prepared.sim.utensil.working_point + pose_matrix(p)[:3, 3]
    assert np.linalg.norm(wp(best.pose) - wp(KNOWN_POSE)) < 0.005
    assert 1 <= len(out.shortlist) <= 5 and all(r.status != "rejected" for r in out.shortlist)

def test_two_searches_are_identical(prepared):
    a, b = search(prepared), search(prepared)
    assert [r.pose for r in a.shortlist] == [r.pose for r in b.shortlist]

def test_the_baseline_is_scored_beside_the_list(prepared):
    assert search(prepared, baseline=KNOWN_POSE).baseline.status == "feasible"

def test_nothing_clears_a_fist(prepared_fist):                # Review Focus 4: the stand-in hand in the "gripping" posture, hand_overlap_mm = -50
    out = search(prepared_fist)
    assert out.shortlist == () and out.message == NOTHING_CLEARS_THE_HAND

def test_a_cancelled_search_returns_none(prepared):
    stop = threading.Event(); stop.set()
    assert search(prepared, cancel=stop) is None
```

- [ ] **Step 2: Run them.** `uv run pytest tests/test_video_optimize.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement `search`.**
- [ ] **Step 4: Run.** `uv run pytest tests/test_video_optimize.py tests/test_search.py -q`. Expected: pass.
- [ ] **Step 5: Time it by hand.** Run the search once on the test clip's track (`make_track(read_landmarks(...), 115.0, "right", defaults)`, spoon) and note the seconds and the short list's statuses in `docs/solver-benchmark.md` under "Video search". No assertion.
- [ ] **Step 6: Commit:** `feat: the video pose search`

---

### Task 11: The video result: table, files, and the holder with its replay

Spec 5.9 (second half), 5.11 (result files), 6; test 7.1.8.

**Files:**
- Create: `src/easybite/video/report.py`, `tests/test_video_report.py`
- Modify: `src/easybite/video/run.py`

**Interfaces:**
- Consumes: `TrackedPoseResult`, `TrackedSearchResult`, `Prepared` (Tasks 9, 10); `generate_holder`, `HolderRequest`; `holder.replay.replay`; `report.short_list_label`, `report.YOUR_POSE`, `report.pose_option`; `evaluate.saved_config`.
- Produces:
  ```python
  # report.py
  CLAIMS = ("The numbers say how well the pose fits the tracked movement, not the person: a phone tracker places "
            "the hand to within centimetres.",
            "The table's height is estimated from the clip and is on the cautious side.",
            "Up is estimated; a constant stoop toward the camera is partly straightened.")
  TRACK_COPY = "track.json"
  def tracked_rows(result: TrackedSearchResult) -> list[tuple[str, TrackedPoseResult]]   # "your pose" first if a baseline, then short_list_label(i)
  def terminal_table(rows: Sequence[tuple[str, TrackedPoseResult]]) -> str
      # columns: pose label | mouth gap mm (recorded / adjusted) | carry tilt deg (RMS / largest) | change deg (RMS / largest) | hand clearance mm | status
      # then each pose's six numbers and its --pose option, each row's reason and warnings, and CLAIMS
  def result_dict(prepared: Prepared, rows, *, track_sha256: str, hand_posture: str,
                  mouth_time_s: float | None, load_time_s: float | None) -> dict
      # {"mode": "video", "easybite_version", "notice", "claims", "config": saved_config(cfg), "hand_posture",
      #  "instants": {"mouth_time_s", "load_time_s"} (the typed ones or null), "track": {"file": TRACK_COPY, "sha256"},
      #  "poses": [{"label", "pose": {six fields}, "status", "reason", "warnings", "recorded": {...}, "adjusted": {...}, "change": {...}}]}
  def write_result(folder: Path, prepared: Prepared, rows, *, track_path: Path, hand_posture: str,
                   mouth_time_s: float | None, load_time_s: float | None) -> list[Path]
      # result.json, report.html (the table, reasons, warnings and CLAIMS as plain HTML) and a copy of the track file as TRACK_COPY
  def is_video_result(path: Path) -> bool
  def pose_from_video_result(path: Path, label: str) -> tuple[Prepared, Pose]
      # reads TRACK_COPY beside `path` (ConfigError if missing or its SHA-256 differs), rebuilds the track with the saved
      # instants, the config and the hand posture; ConfigError naming the labels the file has when `label` is not one
  # run.py
  def tracked_holder(prepared: Prepared, pose: Pose, request: HolderRequest) -> tuple[Holder, Replay | None, TrackedPoseResult]
      # score_pose; generate_holder(prepared.cfg, pose, request); when built and the pose is not rejected,
      # replay(prepared.cfg, holder, [result.to_movement("adjusted")]); otherwise no replay
  ```

The replay uses the adjusted movement: it is the one that completes the bite with this pose, and for a feasible pose it differs from the recorded one by at most `tube_max_rms_deg`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_the_table_shows_both_sets_of_numbers(prepared):
    r = score_pose(prepared, shifted(KNOWN_POSE, "toward_thumb_mm", 25.0))
    text = terminal_table([("your pose", r)])
    assert f"{r.recorded.mouth_gap_mm:.0f} / {r.adjusted.mouth_gap_mm:.0f}" in text
    assert all(c in text for c in CLAIMS)

def test_a_saved_result_is_read_back(tmp_path, prepared, track_file):
    out = search(prepared)
    write_result(tmp_path, prepared, tracked_rows(out), track_path=track_file, hand_posture="clip",
                 mouth_time_s=None, load_time_s=None)
    data = json.loads((tmp_path / "result.json").read_text())
    assert data["mode"] == "video" and data["track"]["file"] == "track.json" and (tmp_path / "track.json").exists()
    assert str(tmp_path) not in (tmp_path / "result.json").read_text()
    again, pose = pose_from_video_result(tmp_path / "result.json", data["poses"][0]["label"])
    assert pose == out.shortlist[0].pose and again.cfg == prepared.cfg
    with pytest.raises(ConfigError, match=data["poses"][0]["label"]):
        pose_from_video_result(tmp_path / "result.json", "no such label")

def test_a_changed_track_copy_is_refused(tmp_path, prepared, track_file): ...   # edit track.json after writing -> ConfigError "track"

def test_a_holder_is_built_and_replayed_on_the_bite(prepared):
    holder, run, result = tracked_holder(prepared, KNOWN_POSE, HolderRequest())
    assert holder.outcome in ("built", "refused")
    if holder.outcome == "built":
        assert holder.holder.is_watertight and run is not None and run.outcome in ("clear", "hits")
        assert all(h.dish is None and h.against not in ("rim", "dish_floor") for h in run.hits)

def test_level_1_results_are_not_video_results(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"config": {}}))
    assert not is_video_result(tmp_path / "result.json")
```

- [ ] **Step 2: Run them.** `uv run pytest tests/test_video_report.py -q`. Expected: fail.
- [ ] **Step 3: Implement.** If `KNOWN_POSE`'s holder is refused by the bridge checks, pick the stand-in pose from `tests/holder_poses.py` and regenerate the synthetic movement with it, so the built branch is exercised.
- [ ] **Step 4: Run.** `uv run pytest tests/test_video_report.py -q`. Expected: pass.
- [ ] **Step 5: Commit:** `feat: video results as a table and files; a holder replayed on the recorded bite`

---

### Task 12: Commands

Spec 5.11; test 7.1.9 (commands).

**Files:**
- Modify: `src/easybite/cli.py`
- Create: `src/easybite/video/backend.py`, `tests/test_video_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  ```python
  # backend.py
  NEEDS_EXTRA = "Video tracking needs the video extra: run 'uv sync --extra video', then 'easybite track-setup'."
  class TrackerBackend(Protocol): ...            # spec 5.3
  def models_dir() -> Path                       # EASYBITE_MODELS_DIR, or config_folder() / "models"
  def extra_installed() -> bool                  # torch, cv2 and rtmlib can all be found (importlib.util.find_spec), nothing imported
  def get_backend(name: str = "sam3d_body", backbone: str = "dinov3") -> TrackerBackend    # ConfigError(NEEDS_EXTRA) without the extra
  ```
  Commands, as spec 5.11:
  - `easybite track CLIP_OR_TRACK --out FILE [--height CM] [--arm right|left] [--camera-pitch DEG] [--start S] [--end S] [--sample-fps N] [--backbone dinov3|vith] [--set body.KEY=VALUE]`. An input ending `.json` is a track or landmarks file: its landmarks are used and nothing else of it; `--height` and `--arm` then default to the file's, and `--start`, `--end`, `--sample-fps`, `--backbone` are refused (`"{option} needs the clip; a track file is already tracked"`). For a clip `--height` is required (`"--height is needed: the person's height in centimetres"`). `--set` takes only the six `body.` keys of `BODY_KEYS`. Prints `track_lines(track)` then `Wrote {path}`.
  - `--track FILE`, `--hand-posture clip|default`, `--mouth-time S`, `--load-time S` on `score`, `search`, `holder`. The last three without `--track`: `"{option} goes with --track"`.
  - With `--track`, each of these given is refused, all named in one sentence: `--height`, `--weight`, `--arm`, `--condition`, `--dish`, the dish position options, `--seat-height`, `--table-height`, `--edge-distance`, `--scoop` → `"{options} cannot be given with --track: the clip already says it"`; `--poses`, `--workers`, `--export-reference` → `"{options} cannot be given with --track: the video search does not use it"`; `--set hand_posture=…` → `"with --track, choose the hand with --hand-posture clip or --hand-posture default"`; `--set body.…` → `"body proportions are part of the track: run 'easybite track {file} --set {key}=VALUE --out FILE' to change one"`; `--set joint.…` → `"joint settings cannot be given with --track: the clip is the condition"`.
  - `score --track` prints `terminal_table` for the typed pose; `search --track` prints progress on stderr as level 1 does, then the table, then `result.message` if any; both write with `write_result` when `--out` is given. Exit code 0, or 1 only for an internal error.
  - `holder --track FILE --pose POSE` and `holder --result DIR/result.json --label LABEL` where the file is a video result: `tracked_holder`, then the same printing and `write_holder` as today.
  - `easybite track-setup [--backbone dinov3|vith]` calls `video.setup.run_setup` (Task 13); until then it raises `ConfigError(NEEDS_EXTRA)` without the extra.

- [ ] **Step 1: Write the failing tests** (each through `cli.main([...])` with `capsys`, on a track file written from the synthetic track in a module-scoped fixture `track_file`).

```python
def test_track_without_the_extra_says_how_to_get_it(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("easybite.video.backend.extra_installed", lambda: False)
    assert main(["track", "clip.mp4", "--height", "170", "--out", str(tmp_path / "t.json")]) == 2
    assert "uv sync --extra video" in capsys.readouterr().err

def test_a_track_file_is_tracked_again_on_cpu(tmp_path, track_file, capsys):
    assert main(["track", str(track_file), "--camera-pitch", "20", "--out", str(tmp_path / "t.json")]) == 0
    assert read_track(tmp_path / "t.json").camera_pitch_from == "typed"
    assert "Wrote" in capsys.readouterr().out

def test_score_search_and_holder_on_a_track(tmp_path, track_file, capsys):
    pose = "10,20,15,20,-10,15"
    assert main(["score", "--track", str(track_file), "--pose", pose]) == 0
    assert "feasible" in capsys.readouterr().out
    assert main(["search", "--track", str(track_file), "--out", str(tmp_path / "s")]) == 0
    label = json.loads((tmp_path / "s" / "result.json").read_text())["poses"][0]["label"]
    assert main(["holder", "--result", str(tmp_path / "s" / "result.json"), "--label", label, "--out", str(tmp_path / "h")]) == 0
    assert main(["holder", "--track", str(track_file), "--pose", pose, "--out", str(tmp_path / "h2")]) == 0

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

def test_the_default_hand_can_be_chosen(track_file, capsys):
    assert main(["score", "--track", str(track_file), "--pose", "10,20,15,20,-10,15", "--hand-posture", "default"]) == 0

def test_level_1_commands_are_as_before(capsys):
    assert main(["score", "--pose", "0,0,0,0,0,0", "--mouth-time", "1"]) == 2
    assert "--mouth-time goes with --track" in capsys.readouterr().err
```

- [ ] **Step 2: Run them.** `uv run pytest tests/test_video_cli.py -q`. Expected: fail.
- [ ] **Step 3: Implement.** Keep the video imports inside the command functions, as `_holder` does for the holder. Branch to the video path at the top of `_score`, `_search` and `_holder` when `args.track` is set; the level 1 bodies stay as they are.
- [ ] **Step 4: Run.** `uv run pytest -q`. Expected: all pass, including the untouched `tests/test_cli.py`.
- [ ] **Step 5: Commit:** `feat: easybite track, and --track on score, search and holder`

---

### Task 13: The tracker backend and setup

Spec 5.3, 5.5 (camera movement), 7.2.1; Review Focus 5.

**Files:**
- Create: `src/easybite/video/frames.py`, `src/easybite/video/sam3d.py`, `src/easybite/video/setup.py`, `tests/test_video_backend.py`
- Modify: `src/easybite/video/backend.py`, `src/easybite/cli.py` (`track-setup`), `tools/video_gate.py` (use the backend, or delete it if nothing is left)

**Interfaces:**
- Consumes: Task 1's findings (the two pinned commits, how stature is computed, the import-time dependencies), `rawtrack_from_mhr`.
- Produces:
  ```python
  # frames.py   (imports cv2 inside its functions)
  def read_frames(path: Path, sample_fps: float, start_s: float | None, end_s: float | None) -> Iterator[tuple[float, np.ndarray]]
      # (time from the clip's start, frame as displayed: the file's rotation flag applied), every frame when sample_fps >= the clip's
  def camera_drift(frames: Sequence[np.ndarray], boxes: Sequence[np.ndarray | None]) -> dict[str, float]
      # {"roll", "tilt", "pan"} in degrees: the range over the clip of the camera's turn, from points tracked outside the
      # person's box, chained from frame to frame (goodFeaturesToTrack, calcOpticalFlowPyrLK, estimateAffinePartial2D with RANSAC),
      # the focal length taken as 0.72 x the frame's height
  # sam3d.py
  class Sam3dBackend:        # TrackerBackend; name = "sam3d_body"
      def __init__(self, backbone: str = "dinov3") -> None
  # setup.py
  SOURCES: dict              # each download: repository, pinned revision, licence name, licence URL, files
  def run_setup(backbone: str, *, ask: Callable[[str], bool] = ..., out: TextIO = sys.stdout) -> None
  ```
  `check_ready` raises `ConfigError("The tracker's files are missing from {dir}: {names}. Run 'easybite track-setup'.")`. `track_video` sets `HF_HUB_OFFLINE=1`, loads code and weights from `models_dir()` only, follows the largest person box by its centre from frame to frame, calls `progress(i, n, "Tracking frame {i} of {n}")`, stops with `None`-free cleanup when `cancel` is set (raising `KeyboardInterrupt` is not allowed; return through a `Cancelled` exception the command turns into exit code 130), and returns `rawtrack_from_mhr(...)` with `camera_drift_deg` and the metadata of spec 5.3 (the clip by file name only).
  `run_setup` prints each licence's name and URL (SAM License for the weights and the tracker's code, DINOv3 License for the backbone's code, Apache-2.0 for the body model and YOLOX), asks once per licence, checks the Hugging Face login, and downloads into `models_dir()`; a licence refused or a login missing is a `ConfigError` saying which.

- [ ] **Step 1: Write the tests.**

```python
cv2 = pytest.importorskip("cv2")                    # this file runs only with the extra

def test_frames_come_as_displayed(tmp_path):        # Review Focus 5
    path = write_clip(tmp_path, width=64, height=36, rotate_flag=90)     # ffmpeg -metadata:s:v rotate=90, a bright top-left corner
    _, frame = next(read_frames(path, 30.0, None, None))
    assert frame.shape[:2] == (64, 36) and frame[:8, -8:].mean() > 200   # the corner is now top-right

def test_frames_are_trimmed_and_thinned(tmp_path):
    times = [t for t, _ in read_frames(write_clip(tmp_path, seconds=2, fps=30), 10.0, 0.5, 1.5)]
    assert times[0] == pytest.approx(0.5, abs=0.04) and len(times) == pytest.approx(10, abs=1)

def test_a_still_camera_does_not_drift(tmp_path):
    frames = [textured_image()] * 10
    assert max(camera_drift(frames, [None] * 10).values()) < 0.2

def test_a_rolled_camera_is_measured():
    frames = [rotate(textured_image(), d) for d in np.linspace(0, 6, 13)]
    assert camera_drift(frames, [None] * 13)["roll"] == pytest.approx(6.0, abs=1.0)

@pytest.mark.gpu
def test_the_test_clip_end_to_end(tmp_path):         # needs the models and external/motion-spike/videos/Eating-test.mp4
    assert main(["track", CLIP, "--height", "115", "--out", str(tmp_path / "t.json")]) == 0
    t = read_track(tmp_path / "t.json")
    assert t.raw.metadata["coverage"] == 1.0 and t.raw.camera_drift_deg is not None
    assert main(["search", "--track", str(tmp_path / "t.json"), "--out", str(tmp_path / "s")]) == 0
```

`tests/test_video_cli.py` gains, without the extra: `main(["track-setup"])` exits 2 with `NEEDS_EXTRA`; and with `extra_installed` patched true and an empty `EASYBITE_MODELS_DIR`: `main(["track", "clip.mp4", ...])` exits 2 naming `track-setup`.

- [ ] **Step 2: Run them.** `uv sync --extra video && uv run pytest tests/test_video_backend.py -q`. Expected: fail.
- [ ] **Step 3: Implement** `frames.py`, `sam3d.py`, `setup.py`; wire `get_backend` and the `track-setup` command.
- [ ] **Step 4: Run.** `uv run pytest tests/test_video_backend.py tests/test_video_cli.py -q`, then `uv run easybite track-setup` once and `uv run pytest tests/test_video_backend.py -q -m gpu`. Expected: pass; peak GPU memory, printed by `track`, under 8 GB.
- [ ] **Step 5: Check the plain install again.** `uv sync && uv run pytest -q`. Expected: the suite passes and `tests/test_video_backend.py` is skipped. Then `uv sync --extra video` to restore the working environment.
- [ ] **Step 6: Commit:** `feat: the SAM 3D Body backend, frame reading, camera movement and track-setup`

---

### Task 14: Fewer frames, documentation, and the owner's test sheet

Spec 7.2.3 to 7.2.6, 6.

**Files:**
- Modify: `README.md`, `docs/files.md`, `docs/validation.md`, `NOTICE`, `src/easybite/data/defaults.toml` and `docs/sources.md` (only if Step 1 passes), `docs/superpowers/specs/2026-12-20-video-tracked-motion-design.md` (a final note)
- Create: `docs/video.md`

- [ ] **Step 1: Fewer frames (spec 7.2.3).** Track `Eating-test.mp4` at `--sample-fps 30` and `--sample-fps 12`. With both movements on the 30 Hz grid, compute at every instant the angle between the two palm orientations and the difference of the two wrist-to-mouth vectors. If the largest are under 2° and 5 mm, set `[video] sample_fps = 12` (source `"benchmark"`) and its `docs/sources.md` row. Write both numbers and the two tracking times into `docs/validation.md`, whichever way it goes.

- [ ] **Step 2: `docs/video.md`**, for a user: how to film (one bite, the person seated at a table eating with their own utensil, the phone upright, the whole upper body and the hand in view, start before the scoop and stop after the mouth); `uv sync --extra video` and `track-setup` with the licences named; the four commands with one example each; what each printed line of `track` means; the three sentences of `report.CLAIMS` explained; the hand posture choice; treating a track file as personal data. Link it from `README.md` and list the track file and the video result in `docs/files.md` with every key.

- [ ] **Step 3: The owner's test sheet**, a section "Tests with people" in `docs/video.md`, one numbered procedure each with what to record and the pass line:
  1. Tape measure (spec 7.2.4): upper arm, forearm, shoulder width and hand length of one adult against `track`'s printed proportions times height; pass within 5%; otherwise the fallback scaling of spec 5.4 is to be built.
  2. Known pose (7.2.5): an adult eats one bite wearing a printed holder of known pose; `score --track --pose` of that pose should be `feasible`, and `search --track`'s first pose should put the working end within 20 mm of it (the sheet gives the one-line Python that compares two poses' working ends).
  3. Worn test (7.2.6): two or three people, their own utensil, the first pose of each printed and tried.
  Results go into `docs/validation.md`.

- [ ] **Step 4: `NOTICE`** gains a paragraph: the video extra can download and run third-party models that are not part of `easybite` and carry their own licences, naming the four.

- [ ] **Step 5: Run everything.** `uv run pytest -q` and `uv run pytest -q -m gpu`. Expected: pass.

- [ ] **Step 6: A final note in the spec**, as the earlier specs have ("Final review changes"): anything built differently from the spec, with the reason; the gate numbers of Tasks 1 and 8; the fewer-frames result.

- [ ] **Step 7: Commit:** `docs: video tracking for users, the owner's test sheet, the fewer-frames result`
