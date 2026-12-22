# Custom Hand Models and Contoured Bands Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let users upload a 3D hand mesh (phone scan or AI-generated mesh such as Meshy, in `.stl`, `.obj` or `.glb`), align and calibrate it once in the interface (pure-geometry auto-align with 1-click flip/reverse, plus a 2-click palm fallback, saved as `.stl` + `.toml`), and generate a custom contoured slide-on open C-band (or fit an existing clip STL) around that real hand in level 2, with level 1 completely untouched.

**Architecture:** Two new modules under `src/easybite/holder/` — `hand_mesh.py` (mesh loading, cleanup, open-wrist capping, auto-align & 2-click alignment, breadth/thickness scaling, smoothed SDF + `manifold3d.Manifold.level_set` solid and `keep_out`) and `contoured.py` (palm-component slicing, slide-on swept inner cavity, rounded outer C-shell split into `plate`, `closed_end` and `arm`) — produce the exact `PlacedBand` and `keep_out` / `hand_solid` shapes that `assemble.py`, `strap.py`, `checks.py`, `replay.py` and `output.py` already consume. The GUI gains a hand selector, a dedicated alignment dialog (`gui/hand_dialog.py`), a `"contoured"` band mode, and custom-hand rendering in `SceneView`.

**Tech Stack:** Python 3.12, `manifold3d` (`Manifold.level_set`, `CrossSection`), `trimesh` (`.stl`/`.obj`/`.glb`), `scipy` (`ndimage.distance_transform_edt`, `gaussian_filter`, `cKDTree`), `numpy`, NiceGUI (`ui.scene`), `pytest`. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-22-custom-hand-band-design.md` (approved 2026-12-22).

## Global Constraints

- **Level 1 untouched:** No edits to `bite.py`, `body.py`, `condition.py`, `cost.py`, `curve.py`, `evaluate.py`, `hand.py`, `model.py`, `person.py`, `pose.py`, `rula.py`, `scene.py`, `search.py`, `solver.py`, `symbolic.py`, or `video/` tracking/retargeting/search.
- **Default Level 2 byte-for-byte unchanged:** With `HolderRequest.hand is None`, every existing holder test passes without modification and `generate_holder` / `holder_report` / `write_holder` emit identical bytes.
- **Settings (`[holder]` in `src/easybite/data/defaults.toml`, with rows in `docs/sources.md`):**
  - `band_width_mm = 25.0`, `band_thickness_mm = 3.5`, `band_clearance_mm = 0.5`, `band_hand_smooth_mm = 1.0`, `band_edge_round_mm = 1.0`, `warn_thickness_scale = 0.25` (all `source = "estimate"`).
- **Local storage:** `~/.config/easybite/hands/` (via `values.hands_folder()`, respecting `EASYBITE_CONFIG_DIR`). Reports store only the file basename, never folder paths.
- **Determinism & closed solids:** Same input gives identical STL bytes and `holder.json`. Every exported mesh passes `reads_back_closed`; a refused holder writes nothing.
- **Handedness safety:** Left-hand mesh on right-arm run (or vice versa) is refused with a `ConfigError` naming both sides.

## Review Focus

1. **Zero-regression default path.** Default hand + `example-band` produces byte-identical `holder.stl` and `holder.json` before and after this change. Pinned in Task 3.
2. **Slide-on clearance on a concave palm.** Translating the hand solid out along `-side * z` through the contoured band's open end never intersects the band (volume `<= 1e-3 mm³`), even when the palm has a hollow concavity. Pinned in Task 2.
3. **Open-wrist & Meshy-like unitless `.glb`/`.obj`/`.stl`.** Open wrist caps cleanly; single-sided open sheet refuses cleanly; `units = "unknown"` requires `palm_breadth_mm`; optional `palm_thickness_mm` scales only `y` about `y = 0`, warns past `±25%`, and refuses outside `0.5–2.0×`. Pinned in Task 1.
4. **Left-arm custom hand.** Left-hand mesh mirrors cleanly into the internal right-arm working frame, builds the contoured band and holder, mirrors back for the left arm, and cuts a right-handed screw thread; right-hand mesh on left-arm run is refused. Pinned in Task 3.
5. **Strap openings & real-hand collisions.** Contoured band gets two `18 × 3 mm` strap openings by default (or 0 with `--no-strap-openings`); a pose whose utensil or screw hits the uploaded hand's thumb/curled finger is refused even if level 1's capsule hand would have cleared it. Pinned in Tasks 2 & 3.
6. **GUI alignment & playback.** Uploading a hand runs auto-align immediately, supports Flip palm/back, Reverse wrist/fingers, and 2-point palm picking, saves `.stl` + `.toml`, previews the uploaded hand + contoured band, and generates & downloads a valid holder zip. Pinned in Task 6.

---

### Task 1: Settings and custom hand loader (`holder/hand_mesh.py`)

**Files:**
- Modify: `src/easybite/data/defaults.toml`, `docs/sources.md`, `src/easybite/holder/settings.py`
- Create: `src/easybite/holder/hand_mesh.py`, `tests/test_holder_hand_mesh.py`

**Interfaces:**
- Consumes: `holder/solid.py` (`closed_solid`, `to_manifold`, `to_trimesh`, `_fill_cracks`), `utensil.UNITS_TO_M`, `values.ConfigError`, `holder/settings.HolderSettings`, `model.SimModel` (only for optional forearm capsules behind the wrist).
- Produces:
  ```python
  # settings.py: HolderSettings gains:
  #   band_width_mm, band_thickness_mm, band_clearance_mm,
  #   band_hand_smooth_mm, band_edge_round_mm, warn_thickness_scale

  # hand_mesh.py
  HAND_EXTENSIONS = (".stl", ".obj", ".glb")
  HAND_UNITS = (*UNITS_TO_M, "unknown")

  @dataclass(frozen=True)
  class HandFrame:
      hand: Literal["right", "left"]
      palm_point: np.ndarray          # (3,) file units
      out_of_palm: np.ndarray         # (3,) unit vector, file coords
      toward_fingers: np.ndarray      # (3,) unit vector perpendicular to out_of_palm, file coords

  @dataclass(frozen=True, eq=False)
  class CustomHand:
      name: str
      hand: Literal["right", "left"]
      units: str
      solid: m3.Manifold              # smoothed watertight hand in internal right-arm palm frame, mm
      mesh_mm: trimesh.Trimesh        # to_trimesh(solid), cached for preview and depth checks
      palm_breadth_mm: float          # measured on palm component at band_toward_fingers_mm
      palm_thickness_mm: float        # measured on palm component at band_toward_fingers_mm
      thickness_scale_ratio: float    # 1.0 unless palm_thickness_mm was given
      wrist_x_mm: float               # minimum x of the hand mesh (palm frame, mm)
      warnings: tuple[str, ...]
      _sdf_grid: ...                  # internal cached grid for fast keep_out / near_hand extraction

      def keep_out(self, grown_mm: float, sim: SimModel | None = None) -> m3.Manifold: ...
      def palm_component_slices(self, x_values: Sequence[float]) -> list[m3.CrossSection]: ...

  def load_raw_hand(path: Path) -> tuple[trimesh.Trimesh, tuple[str, ...]]
  def auto_align_hand(mesh: trimesh.Trimesh, hand: Literal["right", "left"]) -> HandFrame
  def flip_palm(mesh: trimesh.Trimesh, frame: HandFrame) -> HandFrame
  def reverse_fingers(mesh: trimesh.Trimesh, frame: HandFrame) -> HandFrame
  def align_from_two_points(mesh: trimesh.Trimesh, palm_point: Sequence[float],
                            toward_point: Sequence[float], hand: Literal["right", "left"],
                            clicked_face: int | None = None) -> HandFrame
  def measure_palm_at_band(mesh: trimesh.Trimesh, frame: HandFrame, units: str,
                           palm_breadth_mm: float | None, palm_thickness_mm: float | None,
                           settings: HolderSettings) -> tuple[float, float, float, tuple[str, ...]]
  def format_hand_toml(frame: HandFrame, units: str, palm_breadth_mm: float | None = None,
                       palm_thickness_mm: float | None = None) -> str
  def load_hand(mesh_path: Path, description_path: Path | None = None,
                settings: HolderSettings | None = None) -> CustomHand
  ```

Key implementation notes for `hand_mesh.py`:
- **Debris removal:** split faces into connected components; keep the largest by surface area; warn if dropped area > 5%.
- **Open-wrist closing:** transform to palm frame first so wrist is at `-x`. If not watertight, fill small loops with `_fill_cracks`; if a remaining boundary loop sits at the wrist end (`max_x` of loop vertices `< -15%` of extent or `< 0`), trim perpendicular to `x` just past the loop's furthest-inward `x` and cap the planar cross-section (warn if cut intrudes into `x > -20 mm`). If still uncloseable (e.g. single-sided sheet), raise `ConfigError`.
- **Scaling:** when `palm_breadth_mm` is given, iterate 2–3 steps to converge the band plane `x = settings.band_toward_fingers_mm` (starting from proportional position) and scale uniformly so palm breadth equals `palm_breadth_mm`. Refuse breadth outside `[40, 140] mm` or thickness outside `[10, 60] mm`. When `palm_thickness_mm` is given, compute `y_ratio = palm_thickness_mm / measured_thickness`; refuse outside `[0.5, 2.0]`; warn if `abs(y_ratio - 1.0) > settings.warn_thickness_scale`; scale `y` about `y = 0`.
- **Smoothed SDF + level set:** voxelize the closed scaled hand on a `~1.2 mm` grid (padded by `skin_clearance_mm + 6 mm`), compute exact signed Euclidean distance via `scipy.ndimage.distance_transform_edt`, smooth with `scipy.ndimage.gaussian_filter(sigma=band_hand_smooth_mm / spacing)`, and extract `solid` (`level=0`) and `keep_out` (`level=grown_mm`) via `m3.Manifold.level_set`. For `keep_out`, if `sim` is given and `wrist_x_mm > mm(sim.hand.wrist_in_palm[0]) - 30.0`, union level 1's forearm capsules (grown by `grown_mm`) trimmed to `x <= wrist_x_mm + 5.0`.
- **Auto-align (`auto_align_hand`):** PCA on vertex coordinates -> longest axis is `±x`, second `±z`, third `±y`. Slice near both ends along `±x` (`±60–80%` of extent) and count cross-section components: the end with more components (fingers) sets `+x`. Walk from the multi-island split toward `-x` to place `palm_point` on the single-island palm centre. Check finger centroid offset along `±y` to guess palm side `+y`. Ensure `out_of_palm` matches the outward normal at `palm_point`.

- [ ] **Step 1:** Add the 6 new `[holder]` settings to `src/easybite/data/defaults.toml`, matching rows to `docs/sources.md`, and fields to `HolderSettings` in `src/easybite/holder/settings.py`.
- [ ] **Step 2:** Write failing unit tests in `tests/test_holder_hand_mesh.py` covering:
  - synthetic hand mesh (palm + 4 fingers + abducted thumb, with optional palm hollow and open wrist) exported to `.stl`, `.obj` and `.glb`,
  - `load_hand` with known units (`mm`, `m`) and `units = "unknown"` + `palm_breadth_mm` (and refusal when `palm_breadth_mm` omitted),
  - `palm_thickness_mm` scaling (`y = 0` preserved, warning above `±25%`, refusal outside `0.5–2.0×`),
  - open-wrist capping succeeds + single-sided open sheet refuses,
  - `auto_align_hand`, `flip_palm`, `reverse_fingers`, and `align_from_two_points` (including outward-normal sanity check),
  - `keep_out(2.0, sim)` grows surface by ~2 mm and appends forearm when scan stops at wrist,
  - `format_hand_toml` round-trips cleanly through `load_hand`.
- [ ] **Step 3:** Run `uv run pytest tests/test_holder_hand_mesh.py -v` (expected FAIL).
- [ ] **Step 4:** Implement `src/easybite/holder/hand_mesh.py`.
- [ ] **Step 5:** Run `uv run pytest tests/test_holder_hand_mesh.py tests/test_holder_settings.py tests/test_sources.py -q` (expected PASS).
- [ ] **Step 6:** Commit `feat: custom hand mesh loader, alignment and smoothed SDF keep-out`.

---

### Task 2: Contoured open C-band generator (`holder/contoured.py`)

**Files:**
- Create: `src/easybite/holder/contoured.py`, `tests/test_holder_contoured.py`

**Interfaces:**
- Consumes: `hand_mesh.CustomHand`, `band.BandPlacement`, `band.BandFit`, `band.PlacedBand`, `band._thinnest`, `band._Body`, `settings.HolderSettings`, `strap.strap_openings`.
- Produces:
  ```python
  # contoured.py
  NO_PALM_AT_POSITION = ("No continuous palm cross-section at {x:.0f} mm toward the fingers; "
                         "move the band position onto the palm.")

  def build_contoured_band(hand: CustomHand, closed_end: Literal["thumb", "little_finger"],
                           toward_fingers_mm: float, settings: HolderSettings) -> PlacedBand
  ```

Key implementation notes for `contoured.py`:
- Span `[x_lo, x_hi] = [toward_fingers_mm - band_width_mm / 2, toward_fingers_mm + band_width_mm / 2]`, sampled at stations every `~1.5–2.0 mm` (at least 11 stations).
- At each station `x`, extract the palm component 2D `CrossSection` in `(y, z)` (the polygon containing or nearest `(y_mid, 0)` with area above a palm threshold; excludes any separate thumb island). If any station lacks a palm component, raise `ConfigError(NO_PALM_AT_POSITION.format(x=toward_fingers_mm))`.
- Build the slide-on inner cavity per station:
  - Offset the 2D palm contour outward by `band_clearance_mm` (round join).
  - Sweep each station's `(y, z)` contour toward the open side (`-side * z`) out past the open edge: discretize in `z` or union translated copies / upper-and-lower monotone envelopes `y_top(z) = max_{side*z' >= side*z} y_top(z')` and `y_bot(z) = min_{side*z' >= side*z} y_bot(z')` so the inner profile is smooth, exact, and mathematically undercut-free along `-side * z`!
- Build the outer C-profile at each station by offsetting the swept inner profile outward by `band_thickness_mm`, subtracting the swept inner profile, and cutting open at the palm's open-side edge `z_open` (extending slightly past `z_open` if needed so both free ends extend cleanly to the same open plane for `strap_openings`).
- Loft/extrude stations cleanly across `[x_lo, x_hi]` into a closed `m3.Manifold`, applying `band_edge_round_mm` edge chamfer/rounding on the `x = x_lo` and `x = x_hi` ends (clamped to `< band_thickness_mm / 2` and `< band_width_mm / 4` so walls stay intact).
- Split into `parts = {"plate", "closed_end", "arm"}`:
  - `z_split`: inner closed-end palm boundary (where the curve wraps the edge of the palm, e.g. `z_closed_inner - band_thickness_mm * 0.25` along `side`),
  - `y_mid`: palm mid-thickness at `toward_fingers_mm`,
  - `closed_end = band ∩ {side * z >= side * z_split}`, `plate = (band - closed_end) ∩ {y >= y_mid}`, `arm = (band - closed_end) ∩ {y < y_mid}`. Verify every part is non-empty and `band` is 1 closed piece.
- Compute `BandFit`: `gap_mm` (inner `y` span at centre), `palm_thickness_mm`, `inner_length_mm`, `palm_breadth_mm`, `overlap_mm` (measured into full `hand.solid` via `_Body(hand.mesh_mm, hand.solid).depth(solid)`), `thinnest_mm`.

- [ ] **Step 1:** Write failing unit tests in `tests/test_holder_contoured.py` covering:
  - synthetic hand with curved palm arch, concave palm hollow, and abducted thumb,
  - both `closed_end = "thumb"` and `"little_finger"`,
  - output is 1 closed watertight solid with non-empty `plate`, `closed_end`, `arm` whose volumes sum to `solid.volume()`,
  - **Review Focus 2 (slide-on test):** translating the palm body incrementally along `-side * z` from `0` to `120 mm` intersects the band with volume `<= 1e-3 mm³` at every step,
  - `fit.overlap_mm == 0` when clear of thumb; nonzero overlap reported if thumb sits in the band path,
  - `strap_openings(placed, settings, enabled=True)` succeeds with `count == 2` and cutting them leaves 1 closed solid,
  - band position off the palm raises `ConfigError`.
- [ ] **Step 2:** Run `uv run pytest tests/test_holder_contoured.py -v` (expected FAIL).
- [ ] **Step 3:** Implement `src/easybite/holder/contoured.py`.
- [ ] **Step 4:** Run `uv run pytest tests/test_holder_contoured.py tests/test_holder_strap.py -q` (expected PASS).
- [ ] **Step 5:** Commit `feat: contoured slide-on C-band generator from custom hand mesh`.

---

### Task 3: Integration into `band.py`, `checks.py`, `assemble.py` and `output.py`

**Files:**
- Modify: `src/easybite/holder/band.py`, `src/easybite/holder/checks.py`, `src/easybite/holder/assemble.py`, `src/easybite/holder/output.py`
- Create: `tests/test_holder_custom_hand.py`

**Interfaces:**
- `band.py`:
  - `prefill_scale(clip, hand_length_m, custom_hand: CustomHand | None = None) -> float` (when `custom_hand` is given, ratio uses `custom_hand.palm_breadth_mm / default_palm_breadth_mm`, where `default_palm_breadth_mm` is the default hand's palm breadth at `clip.hand_length_mm`).
  - `place_band(clip, placement, sim, settings, custom_hand: CustomHand | None = None) -> PlacedBand`: when `custom_hand` is set, uses `custom_hand`'s palm thickness/breadth, clears `closed_end` against `custom_hand`'s palm cross-section around `toward_fingers_mm`, and measures `overlap_mm` into `custom_hand.solid`.
  - `keep_out(sim, grown_mm, custom_hand: CustomHand | None = None) -> m3.Manifold` and `model_hand(sim, custom_hand: CustomHand | None = None) -> m3.Manifold`.
- `assemble.py`:
  - `CONTOURED_CLIP = "contoured"`.
  - `HolderRequest` gains `hand: str | None = None` (default `None`).
  - `Holder` gains `hand_info: dict | None = None` (lightweight summary for `output.py`: name, side, units, palm_breadth_mm, palm_thickness_mm, thickness_scale_ratio; `None` when using model hand).
  - Validation:
    - `request.clip == "contoured"` with `request.hand is None` -> `ConfigError`.
    - `request.clip == "contoured"` with `request.scale is not None` -> `ConfigError`.
    - `custom_hand.hand != cfg.person.arm` -> `ConfigError("This hand model is a {hand} hand, but the run is for the {arm} arm.")`.
  - When `request.hand` is set:
    - `band` is built with `build_contoured_band` (when `clip == "contoured"`) or `place_band(..., custom_hand=custom_hand)` (when clip STL).
    - `attach = PARTS` for `"contoured"`, `clip.attach` otherwise; `strap_enabled = request.strap_openings` for `"contoured"`, `request.strap_openings and clip.strap_openings` otherwise.
    - Step 1 utensil-vs-hand check uses `depth_into(custom_hand.keep_out(0.0, sim), utensil_solid) > hand_overlap_mm` instead of level 1's capsule `passes_through_hand` (respecting `cfg.check_hand`).
    - `skin`, `near_hand`, and `model_hand` all come from `custom_hand`.
    - `custom_hand.warnings` are included in `Holder.warnings`.
- `output.py`:
  - When `holder.hand_info is None` (default model hand): `holder_report` and `_readme` produce the **exact same dict and text** as before (no extra keys).
  - When `holder.hand_info is not None`: `holder.json` adds `"hand": saved_name(request.hand, "hand")` inside `"request"` and `"custom_hand": holder.hand_info` at top level; `README.txt` adds a short line naming the uploaded hand file and its breadth/thickness calibration.

- [ ] **Step 1:** Write failing tests in `tests/test_holder_custom_hand.py` covering:
  - **Review Focus 1:** default hand (`hand=None`) `holder_report` and `holder.stl` bytes match baseline before/after,
  - **Review Focus 4:** right-arm and left-arm contoured holders build cleanly (1 closed solid, right-handed thread on left arm); handedness mismatch raises `ConfigError`,
  - **Review Focus 5:** pose clear of uploaded hand builds with 2 strap openings (and 0 with `strap_openings=False`); pose colliding with uploaded hand's thumb or curled finger is refused with `REJECTED_REASON`; pose clear of uploaded hand (e.g. missing/curled finger) builds even where capsule hand would collide,
  - uploaded hand + `example-band` places cleanly and builds a valid holder,
  - `--clip contoured` without `hand` or with `scale` raises `ConfigError`,
  - repeatability: two runs produce identical STL bytes and `holder.json`,
  - `write_holder` writes all 5 files with custom-hand metadata in `holder.json` and `README.txt`.
- [ ] **Step 2:** Run `uv run pytest tests/test_holder_custom_hand.py -v` (expected FAIL).
- [ ] **Step 3:** Implement edits in `band.py`, `checks.py`, `assemble.py` and `output.py`.
- [ ] **Step 4:** Run `uv run pytest tests/test_holder_*.py -q` (expected PASS — zero edits to existing tests).
- [ ] **Step 5:** Commit `feat: integrate custom hand and contoured band into holder assembly and output`.

---

### Task 4: Command-line interface (`cli.py`, `video/commands.py`)

**Files:**
- Modify: `src/easybite/cli.py`
- Test: `tests/test_cli.py`, `tests/test_video_cli.py`

**Interfaces:**
- `easybite holder` gains `--hand PATH` (default `None`).
- `--clip` default changes from `"example"` to `None` in argparse, resolved in `_holder_request`: `"contoured"` if `args.hand is not None` and `args.clip is None`, else `args.clip or "example"`.
- Passing `--clip contoured` without `--hand`, or `--scale` with `--clip contoured`, raises `ConfigError` (exit code 2).
- `video/commands.py` calls the shared `_holder_request`, so `easybite holder --track ... --hand ...` works automatically.

- [ ] **Step 1:** Write failing CLI tests in `tests/test_cli.py` (and a quick video-holder `--hand` test in `tests/test_video_cli.py`) for:
  - `easybite holder --hand <mesh> --pose ... --out <dir>` builds a contoured holder (exit 0, writes 5 files),
  - `easybite holder --hand <mesh> --clip example --pose ... --out <dir>` fits `example-band` onto the uploaded hand,
  - `easybite holder --clip contoured --pose ... --out <dir>` fails with exit code 2,
  - `easybite holder --hand <mesh> --scale 1.1 --pose ... --out <dir>` fails with exit code 2,
  - existing `easybite holder --pose ...` without `--hand` still defaults to `example` unchanged.
- [ ] **Step 2:** Run `uv run pytest tests/test_cli.py -k holder -v` (expected FAIL).
- [ ] **Step 3:** Update `_parser` and `_holder_request` in `src/easybite/cli.py`.
- [ ] **Step 4:** Run `uv run pytest tests/test_cli.py tests/test_video_cli.py -q` (expected PASS).
- [ ] **Step 5:** Commit `feat: add --hand and --clip contoured options to easybite holder CLI`.

---

### Task 5: GUI state, hand storage and 3D scene (`values.py`, `gui/state.py`, `gui/scene3d.py`)

**Files:**
- Modify: `src/easybite/values.py`, `src/easybite/gui/state.py`, `src/easybite/gui/scene3d.py`
- Test: `tests/test_gui_state.py`, `tests/test_gui_scene3d.py`

**Interfaces:**
- `values.py`: `hands_folder() -> Path` (`config_folder() / "hands"`).
- `gui/state.py`:
  - `GuiState` gains `holder_hand: str | None = None` (`None` = model hand, else path to saved `.stl` in `hands_folder()`).
  - `uploaded_hands() -> list[Path]` (`.stl` files in `hands_folder()` with `.toml` beside them).
  - `save_uploaded_hand(name: str, mesh: trimesh.Trimesh, toml_text: str, folder: Path) -> Path` (canonical `.stl` + `.toml`, validated with `load_hand` in temp dir before atomic write, size-checked).
  - `to_holder_request(state)`: passes `hand=state.holder_hand`, skips scale check when `holder_clip == "contoured"`, sets `scale=None` when `"contoured"`.
  - `BandView` gains `hand_mesh: trimesh.Trimesh | None = None` (the uploaded hand mesh in palm frame metres, or `None` when using model hand).
  - `band_preview` / `band_view`: caches loaded `CustomHand` by `(path, mtimes, smooth_mm)`, builds contoured band when `holder_clip == "contoured"` (with `prefill = None`) or places clip STL on `CustomHand` when clip STL is chosen, returns `hand_mesh` (metres) alongside band mesh, `BandFit`, and warnings (including `CustomHand.warnings`).
  - `holder_values(state)`: lists the new `[holder]` settings cleanly (formatting `warn_thickness_scale` as fraction/percent or plain ratio).
- `gui/scene3d.py`:
  - `SceneView.set_custom_hand_shape(mesh: trimesh.Trimesh | None)`: draws the custom hand STL at `SimModel.palm_pose` (mirrored for left arm, kept across rebuilds just like `_holder`), and sets visibility of capsule `hand/*` visual geoms to `False` while a custom hand mesh is shown (restoring them to `True` when `mesh is None`).

- [ ] **Step 1:** Write failing unit tests in `tests/test_gui_state.py` and `tests/test_gui_scene3d.py` covering `hands_folder`, `save_uploaded_hand`, `uploaded_hands`, `to_holder_request` with `holder_hand` + `"contoured"`, `band_view` returning contoured band + `hand_mesh`, and `SceneView.set_custom_hand_shape` hiding/restoring capsule hand geoms.
- [ ] **Step 2:** Run `uv run pytest tests/test_gui_state.py tests/test_gui_scene3d.py -v` (expected FAIL).
- [ ] **Step 3:** Implement edits in `values.py`, `gui/state.py`, `gui/scene3d.py`.
- [ ] **Step 4:** Run `uv run pytest tests/test_gui_state.py tests/test_gui_scene3d.py -q` (expected PASS).
- [ ] **Step 5:** Commit `feat: GUI state, hand storage and 3D custom-hand rendering`.

---

### Task 6: GUI "Add a hand" alignment dialog and Holder panel (`gui/hand_dialog.py`, `gui/panels.py`, `gui/app.py`)

**Files:**
- Create: `src/easybite/gui/hand_dialog.py`, `tests/test_gui_custom_hand.py`
- Modify: `src/easybite/gui/panels.py`, `src/easybite/gui/app.py`

**Interfaces:**
- `gui/hand_dialog.py`:
  - `HandDialog(on_saved: Callable[[Path], None])`:
    - Upload control accepting `.stl,.obj,.glb` (max `MAX_UPLOAD_BYTES`, 1 file), hand name input, `right` / `left` radio (defaulting to current `state.arm`).
    - Embedded `ui.scene` (`on_click` handler) rendering the uploaded mesh, 3 coloured palm axes arrows (`toward fingers`, `out of palm`, `toward thumb`), and the band-position slice ring.
    - On upload: runs `load_raw_hand` + `auto_align_hand` in a background thread (`threads.io_bound`), updates preview immediately.
    - Alignment buttons: **Flip palm / back**, **Reverse wrist / fingers**, **Pick 2 points on palm** (toggles interactive click mode: click 1 = palm centre -> local surface normal; click 2 = toward middle finger -> `+x`; draws markers; **Reset to auto**).
    - Scale & calibration controls: radio **Use file units** (`mm`/`cm`/`m`/`inch`) vs **Scale to palm breadth** (default when uploaded as `.glb`/`.obj` or if auto-detected extent looks unitless; numeric palm-breadth mm input), live readout of **Measured palm breadth** and **Measured palm thickness** at the band position, optional **Palm thickness (mm)** override field, and any warning/error message.
    - **Save** button validates via `save_uploaded_hand` (running `load_hand`), closes dialog, and calls `on_saved(saved_path)`.
- `gui/panels.py`:
  - At the top of `HOLDER` group: `Hand` select (`model hand (default)` + `uploaded_hands()`) + `+ add` button opening `HandDialog`.
  - When a custom hand is selected: add `"contoured": "contoured to hand"` to `Clip` options; when a new hand is saved or selected from `model hand`, default `Clip` to `"contoured"`; when `model hand` is selected, remove `"contoured"` (falling back to `"example"`).
  - Hide `Scale factor` input when `holder_clip == "contoured"`; show it otherwise.
- `gui/app.py`:
  - Wire `BandView.hand_mesh` to `self.view.set_custom_hand_shape(...)` in `_show_band` and playback (keeping the custom hand visible during playback when generating/previewing with a custom hand).
  - Keep existing GUI flows and tests completely untouched.

- [ ] **Step 1:** Write failing NiceGUI tests in `tests/test_gui_custom_hand.py` covering **Review Focus 6**:
  - Hand selector appears in `HOLDER` group defaulting to `model hand (default)`,
  - Uploading a synthetic hand mesh in the dialog runs auto-align, shows measured breadth & thickness, supports Flip palm/back, Reverse wrist/fingers, and 2-point palm picking, calibrates breadth & optional thickness, and saves `.stl` + `.toml` into `hands_folder()`,
  - Selecting the saved hand switches Clip to `contoured to hand`, hides `Scale factor`, shows fit line, generates a holder for a scored pose, and downloads a valid zip containing `holder.stl`, `screw.stl`, `pocket-test.stl`, `holder.json` and `README.txt`,
  - Switching back to `model hand (default)` restores `example band` and `Scale factor`.
- [ ] **Step 2:** Run `uv run pytest tests/test_gui_custom_hand.py -v` (expected FAIL).
- [ ] **Step 3:** Implement `gui/hand_dialog.py` and wire `gui/panels.py` and `gui/app.py`.
- [ ] **Step 4:** Run `uv run pytest tests/test_gui_*.py -q` (expected PASS — zero edits to existing GUI tests).
- [ ] **Step 5:** Commit `feat: interactive hand upload, alignment dialog and contoured band GUI`.

---

### Task 7: Documentation and full verification

**Files:**
- Modify: `README.md`, `docs/files.md`, `docs/sources.md`

- [ ] **Step 1:** Update `README.md` under "Make a holder" to document uploading a hand mesh (`.stl`/`.obj`/`.glb`, phone scan or Meshy), auto-align + flip / 2-point fallback, breadth/thickness calibration, contoured bands, and `easybite holder --hand`.
- [ ] **Step 2:** Update `docs/files.md` with the hand `.toml` format, `~/.config/easybite/hands/`, the 6 new `[holder]` settings, and the optional custom-hand fields in `holder.json` and `README.txt`.
- [ ] **Step 3:** Verify `docs/sources.md` matches `defaults.toml` (`uv run pytest tests/test_sources.py`).
- [ ] **Step 4:** Run full verification suite:
  - `uv run pytest tests/test_holder_*.py tests/test_gui_*.py tests/test_cli.py tests/test_video_cli.py tests/test_sources.py -q`
  - `uv run pytest -m "not slow" -q`
  - Verify `git status` has no stray files or untracked artifacts.
- [ ] **Step 5:** Commit `docs: document custom hand models and contoured bands`.
