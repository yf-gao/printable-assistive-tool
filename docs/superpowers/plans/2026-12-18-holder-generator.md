# Holder Generator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** From a palm clip STL, a utensil and a pose that level 1 scored, produce one printable holder that holds the utensil at exactly that pose, plus its screw and a pocket test piece, refusing poses that cannot be built and replaying the solved bite to report what the holder would hit.

**Architecture:** A new package `src/easybite/holder/` builds closed solids with `manifold3d` in the palm frame, in millimetres. The clip's band is repaired, cut and scaled; a pocket is swept from the utensil's own handle; a bridge is the hull between the pocket and a patch of the band, carved clear of the hand. The level 1 model gains an optional set of convex holder pieces used only by a replay of saved movements; the solver and search are untouched. The command line and the interface call one function, `generate_holder`.

**Tech Stack:** Python 3.12, `manifold3d` 4.0 (booleans, hulls, extrude with twist, ray casts), `trimesh` 5.2 (loading, sampling, signed distance), MuJoCo 4.1 (replay distances), NiceGUI 4.2, pytest. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-18-holder-generator-design.md` (read it first). Level 1's design and code are the base: `docs/superpowers/specs/2026-12-16-eating-movement-simulation-design.md`, `docs/palm-frame.md`, `src/easybite/`.

## Plan decisions for the owner to check

These are choices this plan makes that the design left open.

1. **Holder settings are kept apart from the run.** They live in a new `[holder]` table in `defaults.toml`, but a holder's own overrides travel in a `HolderRequest`, not in `RunConfig`, so changing a pocket setting never makes a scored result look stale. On the command line they are given as `--set holder.KEY=VALUE`.
2. **The exact wall.** The utensil's way in is its shape grown by the clearance and then shifted by the clearance toward the screw. The wall on the hand side therefore touches the handle; the screw side has twice the clearance and the edges have the clearance.
3. **The cavity and the way in are one shape.** The utensil swept outward along its handle (free end first going in) is removed from the whole holder, band included. This gives a pocket that never narrows toward its mouth.
4. **The threaded hole is cut last,** after any mirroring for a left arm, from a right-handed thread placed on the mirrored axis. The screw is never mirrored.
5. **The band's default position** is 25 mm toward the fingers from the palm's centre. On the 1.70 m model hand this keeps the closed end about 2 mm clear of the thumb's base. Estimate.
6. **One footprint size, 25 mm across,** limits where the bridge meets the band, on every part of the band and not only on the arm.
7. **The knob is 28 mm across and 10 mm tall.** Estimates.
8. **Thickness is measured with rays** cast from sampled surface points. The thinnest wall reported is the 5th percentile over the samples, because single rays at sharp edges read too thin.
9. **The replay runs every 0.01 s.** From a result in memory the joint curves are sampled exactly. From a saved `result.json` the stored angles, one every 0.1 s, are interpolated linearly.
10. **The convex pieces for the replay** are the holder cut on a 15 mm grid, each cell split into its connected parts, each part replaced by its convex hull.
11. **Every output mesh is put in a canonical order** (vertices sorted, faces sorted) before export, so the same input gives the same bytes whatever order the mesh library produced.
12. **A refused holder writes no file.** It prints the reason and is a result (exit code 0), as "no movement found" is in level 1.
13. **The owner's clip description files stay in `models/`,** which is git-ignored. Tests that need the owner's clips are skipped when those files are absent.

## Global Constraints

- Units: every holder shape is in **millimetres**, in the **palm frame** of `docs/palm-frame.md` (x toward fingers, y out of palm, z toward thumb) for a right arm. Level 1 shapes are in metres: convert at the boundary with `values.mm` / `values.from_mm` or ×1000.
- Left arm: built as a right arm, then mirrored in z, as `reference.py` does (`_MIRROR_Z`), except the thread (constraint above).
- Dependencies: `manifold3d` and `trimesh` only, already in `pyproject.toml`. No CAD kernel, no new package.
- Every number in `defaults.toml` is `{ value = ..., source = "..." }` and has a row in `docs/sources.md` (`tests/test_sources.py` enforces this).
- Exact refusal and warning sentences are in Task 8 and must be used verbatim.
- The holder is built at exactly the pose given and is never moved to make it buildable (spec anti-goal).
- Any exported STL is one closed solid (`trimesh.Trimesh.is_watertight` and `manifold3d` status `NoError`), or nothing is exported.
- The same input gives the same output bytes (decision 11).
- Every holder report carries `values.NOTICE` and the sentence `Nothing here is checked for strength.`
- The level 1 solver, bite rules, search and their tests do not change.
- Linux, `uv`, Python `>=3.12,<3.14`, Apache-2.0.
- The owner's clip files in `models/` are never added to git.

## Review Focus

1. **A clip description that is wrong.** For example `out_of_palm` not perpendicular to `toward_closed_end`, cut boxes that remove nothing or everything, or units off by 1000. Expected: a `ConfigError` naming the field, before anything is built. Pinned in Task 2.
2. **A typed scale factor out of bounds.** For example 0, −1, 2.5, NaN, or text. Expected: a `ConfigError` naming the scale factor and the limits 0.5 to 2.0, and nothing is built. Pinned in Task 3 (library) and Task 11 (interface field error).
3. **A utensil whose handle seat sits so far from the free end** that the pocket would reach the bowl or tines. Expected: a `ConfigError` saying the seat is too far from the handle's free end, not a holder that swallows the bowl. Pinned in Task 4.
4. **A holder generated in the interface after the setup panel was changed.** For example the height is changed after scoring. Expected: the holder is built for the run that produced the watched pose (`RunState.cfg`), not the setup shown now. Pinned in Task 12.
5. **A left arm with the closed end on the little-finger side,** both mirrors at once. Expected: the exact mirror of the right-arm holder, with a right-handed thread. Pinned in Task 8.

---

## File structure

| File | Responsibility |
|---|---|
| `src/easybite/data/defaults.toml` (modify) | New `[holder]` table |
| `docs/sources.md` (modify) | A row per `[holder]` number |
| `src/easybite/holder/__init__.py` | Package marker, one-line docstring |
| `src/easybite/holder/settings.py` | `HolderSettings`, `holder_settings` |
| `src/easybite/holder/solid.py` | Mesh ↔ manifold, crack repair, canonical order, thickness by rays |
| `src/easybite/holder/clip.py` | Clip description, loading, repair, cut; `example_clip` |
| `src/easybite/holder/band.py` | Band placed on the hand, keep-out, fit numbers, prefilled scale |
| `src/easybite/holder/pocket.py` | Handle axes, the way in, the pocket block |
| `src/easybite/holder/screw.py` | Thread, boss, hole, knob room, screw part, test piece |
| `src/easybite/holder/assemble.py` | `HolderRequest`, `Holder`, `generate_holder`: bridge, carving, checks |
| `src/easybite/holder/replay.py` | Convex pieces, movements, replay |
| `src/easybite/holder/output.py` | STL files, `holder.json`, `README.txt`, zip |
| `src/easybite/data/clips/example-band.{stl,toml}` | The shipped example band |
| `tools/make_example_band.py` | Builds the example band |
| `models/hand-support-for-fork-and-spoon{,-toast}.toml` | The owner's clip descriptions (local, git-ignored) |
| `src/easybite/model.py` (modify) | Optional holder pieces: group `holder` |
| `src/easybite/evaluate.py` (modify) | `build(cfg, holder_pieces=None)` |
| `src/easybite/cli.py` (modify) | `pocket-test` and `holder` commands |
| `src/easybite/gui/state.py`, `panels.py`, `scene3d.py`, `results.py`, `app.py` (modify) | Holder group, band preview, generate button, download |
| `tests/test_holder_*.py` | One test file per holder module |
| `docs/files.md`, `README.md` (modify), `docs/holder-validation.md` (new) | Clip description format, how to use, acceptance record |

---

### Task 1: Holder settings and solid helpers

**Files:**
- Modify: `src/easybite/data/defaults.toml`, `docs/sources.md`
- Create: `src/easybite/holder/__init__.py`, `src/easybite/holder/settings.py`, `src/easybite/holder/solid.py`
- Test: `tests/test_holder_settings.py`, `tests/test_holder_solid.py`

**Interfaces:**
- Consumes: `values.load_defaults`, `values.with_overrides`, `values.number`, `values.ConfigError`.
- Produces:
  ```python
  # settings.py
  @dataclass(frozen=True)
  class HolderSettings:
      clearance_mm: float; wall_mm: float; depth_beyond_seat_mm: float
      screw_diameter_mm: float; screw_pitch_mm: float; thread_clearance_mm: float; boss_length_mm: float
      knob_diameter_mm: float; knob_height_mm: float; knob_room_mm: float
      skin_clearance_mm: float; bridge_min_area_mm2: float; footprint_mm: float
      band_toward_fingers_mm: float; scale_min: float; scale_max: float
      warn_overlap_mm: float; warn_bridge_mm: float; density_g_cm3: float
  def holder_settings(defaults: dict, overrides: Mapping[str, float] = {}) -> HolderSettings
  # solid.py
  def to_manifold(mesh: trimesh.Trimesh) -> m3.Manifold
  def to_trimesh(solid: m3.Manifold) -> trimesh.Trimesh
  def closed_solid(mesh: trimesh.Trimesh) -> m3.Manifold          # cracks filled, shells unioned
  def canonical(mesh: trimesh.Trimesh) -> trimesh.Trimesh
  def thickness(solid: m3.Manifold, points: np.ndarray, directions: np.ndarray) -> np.ndarray
  def surface_points(solid: m3.Manifold, count: int) -> tuple[np.ndarray, np.ndarray]   # points, outward normals; seed 0
  ```

`[holder]` values (`source`: `estimate` unless marked `definition`): `clearance_mm = 0.3`, `wall_mm = 2.4`, `depth_beyond_seat_mm = 15`, `screw_diameter_mm = 10`, `screw_pitch_mm = 2.5`, `thread_clearance_mm = 0.3`, `boss_length_mm = 8`, `knob_diameter_mm = 28`, `knob_height_mm = 10`, `knob_room_mm = 10`, `skin_clearance_mm = 2`, `bridge_min_area_mm2 = 40`, `footprint_mm = 25`, `band_toward_fingers_mm = 25`, `scale_min = 0.5` (definition), `scale_max = 2.0` (definition), `warn_overlap_mm = 3` (definition), `warn_bridge_mm = 40` (definition), `density_g_cm3 = 1.24` (estimate: solid PLA).

- [ ] **Step 1: Write the failing tests.**

  ```python
  def test_defaults_read():
      s = holder_settings(load_defaults())
      assert (s.clearance_mm, s.wall_mm, s.screw_diameter_mm, s.screw_pitch_mm) == (0.3, 2.4, 10.0, 2.5)
      assert (s.scale_min, s.scale_max, s.footprint_mm, s.band_toward_fingers_mm) == (0.5, 2.0, 25.0, 25.0)
  def test_overrides_only_holder_keys():
      assert holder_settings(load_defaults(), {"holder.wall_mm": 3.0}).wall_mm == 3.0
      with pytest.raises(ConfigError, match="bite.food_mass_g: only holder settings"):
          holder_settings(load_defaults(), {"bite.food_mass_g": 20})
      with pytest.raises(ConfigError, match="unknown setting holder.nope"):
          holder_settings(load_defaults(), {"holder.nope": 1})
  def test_lengths_must_be_positive():
      with pytest.raises(ConfigError, match="holder.wall_mm must be greater than 0"):
          holder_settings(load_defaults(), {"holder.wall_mm": 0})
  # test_holder_solid.py
  def test_closed_solid_fills_cracks():
      box = trimesh.creation.box((10, 10, 10)); cracked = trimesh.Trimesh(box.vertices, box.faces[2:], process=False)
      assert closed_solid(cracked).volume() == pytest.approx(1000.0, rel=1e-6)
  def test_closed_solid_unions_overlapping_shells_and_drops_flat_bits():
      a = trimesh.creation.box((10, 10, 10)); b = a.copy(); b.apply_translation((5, 0, 0))
      flat = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 2], [1, 3, 2], [2, 1, 0], [2, 3, 1]])
      s = closed_solid(trimesh.util.concatenate([a, b, flat]))
      assert s.volume() == pytest.approx(1500.0, rel=1e-6) and len(s.decompose()) == 1
  def test_canonical_is_order_independent():
      m = trimesh.creation.icosphere(); shuffled = trimesh.Trimesh(m.vertices, m.faces[::-1], process=False)
      assert trimesh.exchange.stl.export_stl(canonical(m)) == trimesh.exchange.stl.export_stl(canonical(shuffled))
  def test_thickness_through_a_slab():
      slab = m3.Manifold.cube([20, 20, 3]).translate([-10, -10, 0])
      t = thickness(slab, np.array([[0, 0, 3.0]]), np.array([[0, 0, -1.0]]))
      assert t[0] == pytest.approx(3.0, abs=1e-6)
  def test_surface_points_are_repeatable_and_outward():
      s = m3.Manifold.sphere(10, 64); p, n = surface_points(s, 200)
      assert np.array_equal(p, surface_points(s, 200)[0]) and np.all(np.einsum("ij,ij->i", p, n) > 0)
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_holder_settings.py tests/test_holder_solid.py -v`. Expected: FAIL (no module `easybite.holder`).
- [ ] **Step 3: Implement.** Add the `[holder]` table to `defaults.toml`, with a comment block in the file's style. Add a row per number to the table in `docs/sources.md`. Use `Not checked.` for estimates and `Chosen for the method; nothing to look up.` for definitions; for `density_g_cm3` add `Solid PLA, a typical datasheet figure; not checked against one.` `holder_settings` refuses any key not starting `holder.` with `ConfigError(f"{key}: only holder settings (holder.*) can be set here")`, applies `with_overrides`, and reads each field with `number(..., least="positive")`. `closed_solid`:
  - merges vertices (`process=True`) and splits into connected components;
  - drops components of 4 or fewer faces or with zero volume;
  - fills each component's boundary loops with a triangle fan whose faces run opposite to the loop's half-edges;
  - unions the components with `m3.Manifold.batch_boolean(..., m3.OpType.Add)`;
  - raises `ConfigError("the mesh cannot be made into a closed solid: ...")` if a component is still refused.
  `thickness` casts from each point along its direction with `Manifold.ray_cast`, starting 1e-4 mm inside, and returns the distance to the first exit (`inf` if none). `surface_points` uses `trimesh.sample.sample_surface(..., seed=0)` with face normals.
- [ ] **Step 4: Run the tests.** Then run `uv run pytest tests/test_sources.py -v`. Expected: all PASS.
- [ ] **Step 5: Commit** `feat: holder settings and solid helpers`.

---

### Task 2: Clips

**Files:**
- Create: `src/easybite/holder/clip.py`, `tools/make_example_band.py`, `src/easybite/data/clips/example-band.stl`, `src/easybite/data/clips/example-band.toml`, `tests/test_holder_clip.py`
- Create locally, never commit: `models/hand-support-for-fork-and-spoon.toml`, `models/hand-support-for-fork-and-spoon-toast.toml`

**Interfaces:**
- Consumes: `solid.closed_solid`, `utensil.UNITS_TO_M`.
- Produces:
  ```python
  PARTS = ("plate", "closed_end", "arm")
  @dataclass(frozen=True, eq=False)
  class Clip:
      name: str
      band: m3.Manifold                   # clip frame, mm, unscaled, holder cut away
      parts: dict[str, m3.Manifold]       # band split into PARTS, clip frame
      attach: tuple[str, ...]             # parts a bridge may join
      hand_length_mm: float
  def load_clip(stl_path: Path, description_path: Path | None = None) -> Clip
  def example_clip() -> Clip
  ```
  **Clip frame:** origin on the plate's inner face at the band's centre; x toward the fingers; y out of the palm (the plate is at y ≥ 0, the arm at y < 0); z toward the closed end. When worn with the closed end on the thumb side, it lines up with the palm frame.

Description file (TOML beside the STL; every point and length in `units`):

```toml
units = "mm"
hand_length = 183.6                    # the hand length this clip suits (level 1's default hand)
palm_point = [27.5, 42.5, 12.5]        # on the plate's inner face, at the band's centre
out_of_palm = [1, 0, 0]                # the plate's inner face's normal, pointing away from the hand
toward_closed_end = [0, 1, 0]
cut = [{ min = [31, -10, -1], max = [50, 100, 30] }]     # boxes removed: the utensil holder
attach = ["plate", "closed_end", "arm"]
[parts]                                 # boxes, in the file's coordinates, that split the band into its parts
plate = { min = [20, -10, -1], max = [40, 70, 30] }
closed_end = { min = [-5, 70, -1], max = [40, 100, 30] }
arm = { min = [-5, -10, -1], max = [20, 70, 30] }
```

The toast file is the same except `cut = [{ min = [31, 6, -1], max = [50, 100, 30] }]`. Its strap-slot block below y = 6 is band and stays. Measure `palm_point` on each file before writing it: the smallest x of material at y = 42.5, z = 12.5 (about 27.5).

- [ ] **Step 1: Write the failing tests.**

  ```python
  def test_example_band():
      c = example_clip()
      assert c.hand_length_mm == 183.6 and c.attach == PARTS and len(c.band.decompose()) == 1
      assert set(c.parts) == set(PARTS) and sum(p.volume() for p in c.parts.values()) == pytest.approx(c.band.volume(), rel=1e-6)
      lo, hi = np.array(c.band.bounding_box()[:3]), np.array(c.band.bounding_box()[3:])
      assert lo[1] < -20 and hi[1] > 0 and hi[2] > 0          # arm behind the palm, plate in front, closed end at +z
  @OWNER_CLIPS
  @pytest.mark.parametrize("name", ["hand-support-for-fork-and-spoon", "hand-support-for-fork-and-spoon-toast"])
  def test_owner_clips_load(name):
      c = load_clip(MODELS / f"{name}.stl")
      assert len(c.band.decompose()) == 1 and c.band.status() == m3.Error.NoError
      assert np.array(c.band.bounding_box())[4] < 3.6         # nothing left beyond the plate's outer face (holder cut)
  def test_cut_removing_everything_is_refused(tmp_path):
      write_clip(tmp_path, cut=[{"min": [-100] * 3, "max": [100] * 3}])
      with pytest.raises(ConfigError, match="cut: removes the whole clip"):
          load_clip(tmp_path / "c.stl")
  def test_cut_removing_nothing_is_refused(tmp_path):
      write_clip(tmp_path, cut=[{"min": [500] * 3, "max": [600] * 3}])
      with pytest.raises(ConfigError, match="cut: removes nothing"):
          load_clip(tmp_path / "c.stl")
  def test_directions_must_be_perpendicular(tmp_path):
      write_clip(tmp_path, out_of_palm=[1, 1, 0])
      with pytest.raises(ConfigError, match="out_of_palm .* toward_closed_end"):
          load_clip(tmp_path / "c.stl")
  def test_units_sanity(tmp_path):
      write_clip(tmp_path, units="m")
      with pytest.raises(ConfigError, match='units = "m" makes the clip'):
          load_clip(tmp_path / "c.stl")
  def test_unknown_attach_part(tmp_path):
      write_clip(tmp_path, attach=["strap"])
      with pytest.raises(ConfigError, match="attach: unknown part 'strap'"):
          load_clip(tmp_path / "c.stl")
  ```
  `write_clip` writes the example band's STL and a description with one field replaced. `OWNER_CLIPS = pytest.mark.skipif(not (MODELS / "hand-support-for-fork-and-spoon.toml").exists(), reason="the owner's clip files are not in this checkout")`.

- [ ] **Step 2: Run** `uv run pytest tests/test_holder_clip.py -v`. Expected: FAIL.
- [ ] **Step 3: Write `tools/make_example_band.py` and run it.** It writes the example band, already in the clip frame:
  - band 25 mm wide in x;
  - plate 3.5 mm thick (y from 0 to 3.5), 78 mm long in z;
  - gap 24 mm;
  - arm 2.5 mm thick;
  - closed end a half-ring with an inner radius of 12 mm, at +z;
  - a 3 × 18 mm strap slot through the plate's free end and another through the arm's free end;
  - a description with `hand_length = 183.6`, its own boxes, `cut = []`, and a comment that it has no utensil holder.

  `cut = []` is allowed, and only an empty list skips the "removes nothing" check. The STL is one closed solid in mm.
- [ ] **Step 4: Implement `load_clip`.** Steps in order:
  - read and check the description, with the same message style as `utensil.py`;
  - check the clip's longest side is 30 to 300 mm after units are applied;
  - repair the mesh with `closed_solid`;
  - subtract the cut boxes, and refuse if the volume falls to 0 or does not change;
  - transform into the clip frame;
  - split into parts by intersecting with the part boxes (transformed the same way);
  - refuse if the parts' volumes do not add up to the band's within 0.1%, with `ConfigError("parts: the boxes leave {v:.0f} mm³ of the band in no part or in two")`.
- [ ] **Step 5: Write the two owner description files** in `models/`, measured as above. Do not `git add` them.
- [ ] **Step 6: Run the tests.** Expected: PASS, with the owner-clip test running when the files are present.
- [ ] **Step 7: Commit** `feat: clip loading, repair and the example band` (the tool, the package data and the tests only).

---

### Task 3: The band on the hand

**Files:**
- Create: `src/easybite/holder/band.py`, `tests/test_holder_band.py`

**Interfaces:**
- Consumes: `Clip`, `HolderSettings`, `hand.HandShape`, `hand.hand_mesh`, `model.SimModel` (`visual_geoms`, `frame`, `palm_pose`, `neutral_q`), `solid.*`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class BandPlacement:
      scale: float
      closed_end: Literal["thumb", "little_finger"] = "thumb"
      toward_fingers_mm: float = 25.0
  @dataclass(frozen=True)
  class BandFit:
      gap_mm: float; palm_thickness_mm: float; inner_length_mm: float; palm_breadth_mm: float
      overlap_mm: float              # deepest band vertex inside the model hand; 0 if none
      thinnest_mm: float             # 5th percentile of the band's thickness
  @dataclass(frozen=True, eq=False)
  class PlacedBand:
      solid: m3.Manifold; parts: dict[str, m3.Manifold]; fit: BandFit; placement: BandPlacement
  def prefill_scale(clip: Clip, hand_length_m: float) -> float          # rounded to 0.01
  def check_scale(scale: object, settings: HolderSettings) -> float
  def keep_out(sim: SimModel, grown_mm: float) -> m3.Manifold          # hand and forearm at sim.neutral_q(), palm frame mm, grown
  def place_band(clip: Clip, placement: BandPlacement, sim: SimModel, settings: HolderSettings) -> PlacedBand
  ```

Placement:
- Scale the band about the clip frame's origin.
- For `"little_finger"`, turn it 180° about y.
- Translate it so that:
  - the plate's inner face is on the palm skin (y = 0);
  - the band's centre is `toward_fingers_mm` along x;
  - the inside of the closed end touches the palm's edge at z = ± palm breadth / 2.
- The inside of the closed end is found with a ray cast along +z, from y = −palm thickness / 2 in the band's centre plane.

Fit numbers:
- `gap_mm`: a ray along −y from the plate's inner face at the band's centre, to the first band surface.
- `inner_length_mm`: from the inside of the closed end to the plate's far end.
- `palm_thickness_mm` and `palm_breadth_mm`: from `defaults["hand"]` × hand length.

`keep_out`:
- the palm built as in `hand.palm_mesh`, with every sphere radius increased by `grown_mm`;
- each finger and thumb capsule with its radius increased by `grown_mm`;
- the forearm geoms of `sim` at the neutral posture, also grown;
- all moved into the palm frame with `sim.palm_pose`, converted to millimetres, and unioned.

- [ ] **Step 1: Write the failing tests.**

  ```python
  def test_prefilled_scale_is_one_for_the_default_person():
      assert prefill_scale(example_clip(), body_dims(Person(), D).hand_length) == 1.0
      assert prefill_scale(example_clip(), 0.2) == pytest.approx(round(200 / 183.6, 2))
  @pytest.mark.parametrize("bad", [0, -1, 2.5, float("nan"), "1.1", True])
  def test_scale_out_of_bounds_is_refused(bad):
      with pytest.raises(ConfigError, match=r"scale factor: must be a number from 0.5 to 2"):
          check_scale(bad, S)
  def test_band_sits_on_the_palm(sim):
      b = place_band(example_clip(), BandPlacement(1.0), sim, S)
      lo, hi = np.array(b.solid.bounding_box()[:3]), np.array(b.solid.bounding_box()[3:])
      assert lo[0] == pytest.approx(12.5, abs=0.2) and hi[0] == pytest.approx(37.5, abs=0.2)
      assert b.fit.gap_mm == pytest.approx(24.0, abs=0.1) and b.fit.palm_thickness_mm == pytest.approx(27.5, abs=0.1)
      assert b.fit.overlap_mm > 0                               # a 24 mm gap on a 27.5 mm palm
  def test_scaling_scales_the_gap(sim):
      assert place_band(example_clip(), BandPlacement(1.2), sim, S).fit.gap_mm == pytest.approx(28.8, abs=0.1)
  def test_little_finger_side_mirrors_the_closed_end(sim):
      t = place_band(example_clip(), BandPlacement(1.0, "thumb"), sim, S)
      l = place_band(example_clip(), BandPlacement(1.0, "little_finger"), sim, S)
      assert np.array(t.solid.bounding_box())[5] > 40 and np.array(l.solid.bounding_box())[2] < -40
  def test_keep_out_contains_the_hand(sim):
      k = keep_out(sim, 2.0); hand = to_manifold(mm_mesh(hand_mesh(sim.hand)))
      assert (hand - k).volume() == pytest.approx(0.0, abs=1.0)
  ```
  `sim` is a module fixture: `build(RunConfig())`. `S = holder_settings(load_defaults())`. `mm_mesh` scales a mesh by 1000.

- [ ] **Step 2: Run** `uv run pytest tests/test_holder_band.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the functions above. `check_scale` refuses a bool, a non-number, a non-finite number, or a value outside `[scale_min, scale_max]`, with `ConfigError(f"scale factor: must be a number from {lo:g} to {hi:g}, got {x!r}")`. `overlap_mm` is the largest `trimesh.proximity.signed_distance` (positive inside) of the band's vertices against the hand mesh, or 0.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: the band placed on the hand, with its fit`.

---

### Task 4: The pocket

**Files:**
- Create: `src/easybite/holder/pocket.py`, `tests/test_holder_pocket.py`

**Interfaces:**
- Consumes: `utensil.Utensil` (mesh in metres, utensil frame; `working_point`), `HolderSettings`, `solid.*`.
- Produces:
  ```python
  @dataclass(frozen=True, eq=False)
  class Pocket:                                  # utensil frame, mm
      block: m3.Manifold                         # the way in, within the pocket's length, grown by wall_mm; closed at the free end
      way_in: m3.Manifold                        # the whole utensil swept outward, grown and shifted (decision 2)
      axes: np.ndarray                           # 3x3 columns: along the handle, across its width, through its thickness
      side: int                                  # +1 or -1: the screw presses from +side·axes[:, 2]
      pressed_point: np.ndarray                  # (3,) on the handle's face on the screw's side, at the seat's x
      free_end_x: float; mouth_x: float
  def handle_axes(utensil: Utensil) -> np.ndarray
  def build_pocket(utensil: Utensil, side: int, settings: HolderSettings) -> Pocket
  ```

Construction:
- **Handle axes:** x is the utensil frame's x. The other two are the principal axes of the handle's cross-section at the seat: the mesh sliced at x = 0, then the eigenvectors of the section's second moments, wide first.
- **The way in:**
  - cut the utensil into slabs 2 mm long along x (`split_by_plane`);
  - grow each slab's convex hull by `clearance_mm` and sweep it toward +x by (pocket length + 10 mm). Each result is the convex hull of the hull's vertices summed with a capsule's from 0 to that length, of radius `clearance_mm`;
  - union all of them;
  - translate by `clearance_mm · side · axes[:, 2]`.
- **Pocket length:** from `free_end_x`, the mesh's smallest x, to `mouth_x = depth_beyond_seat_mm`.
- **Block:**
  - the way in, intersected with the slab `free_end_x ≤ x ≤ mouth_x`;
  - grown by `wall_mm` with `minkowski_sum` (per convex piece, as above);
  - extended at the free end by `wall_mm` (the closed end);
  - intersected again with `x ≤ mouth_x`.

- [ ] **Step 1: Write the failing tests.**

  ```python
  def test_example_handle_axes():
      a = handle_axes(example_utensil("spoon"))
      assert abs(a[:, 1] @ [0, 1, 0]) == pytest.approx(1, abs=1e-6) and abs(a[:, 2] @ [0, 0, 1]) == pytest.approx(1, abs=1e-6)
  @pytest.mark.parametrize("side", [1, -1])
  def test_exact_wall_and_clearances(side):
      u = example_utensil("spoon"); p = build_pocket(u, side, S); handle = to_manifold(mm_mesh(u.mesh))
      inside = p.block - p.way_in                              # the pocket's material
      assert (inside ^ handle).volume() == pytest.approx(0, abs=1e-3)
      gaps = face_gaps(inside, handle, p.axes, side)           # rays from the handle's faces at x = -20 mm
      assert gaps["away_from_screw"] == pytest.approx(0, abs=0.05)
      assert gaps["toward_screw"] == pytest.approx(0.6, abs=0.05) and gaps["edges"] == pytest.approx(0.3, abs=0.05)
  def test_pocket_never_narrows_toward_its_mouth():
      u = example_utensil("spoon"); p = build_pocket(u, 1, S); handle = to_manifold(mm_mesh(u.mesh))
      for s in np.arange(0, 60, 1.0):
          assert ((p.block - p.way_in) ^ handle.translate([s, 0, 0])).volume() < 1e-3
  def test_closed_at_the_free_end():
      u = example_utensil("spoon"); p = build_pocket(u, 1, S)
      assert ((p.block - p.way_in) ^ to_manifold(mm_mesh(u.mesh)).translate([-1.0, 0, 0])).volume() > 1.0
  def test_seat_too_far_from_the_free_end_is_refused(tmp_path):
      u = utensil_with_seat_at(tmp_path, x_mm=130)             # the example spoon, seat moved toward the bowl
      with pytest.raises(ConfigError, match="handle seat is 170 mm from the handle's free end"):
          build_pocket(u, 1, S)
  ```
  Refuse when `mouth_x` reaches within 20 mm of `working_point`'s x, with `ConfigError(f"the handle seat is {seat_from_free_end:.0f} mm from the handle's free end; the pocket would reach the {'bowl' if spoon else 'tines'}. Put handle_seat nearer the handle's free end.")`. `face_gaps` and `utensil_with_seat_at` are test helpers in the test file.

- [ ] **Step 2: Run** `uv run pytest tests/test_holder_pocket.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `handle_axes` and `build_pocket` as described.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: the pocket and the utensil's way in, shaped from the utensil`.

---

### Task 5: Screw, thread and the pocket test piece

**Files:**
- Create: `src/easybite/holder/screw.py`, `tests/test_holder_screw.py`
- Create: `src/easybite/holder/output.py` (`write_pocket_test` only in this task)
- Modify: `src/easybite/cli.py` (command `pocket-test`), `tests/test_cli.py`

**Interfaces:**
- Consumes: `Pocket`, `HolderSettings`, `solid.canonical`, `solid.to_trimesh`.
- Produces:
  ```python
  @dataclass(frozen=True, eq=False)
  class ScrewParts:                         # utensil frame, mm, except screw
      boss: m3.Manifold                     # solid boss on the pocket wall, around the screw's axis
      hole: m3.Manifold                     # right-handed threaded hole tool, cut last
      knob_room: m3.Manifold                # where the knob and a finger go, from the boss outward
      screw: m3.Manifold                    # printable screw, its own frame: axis +z, knob from z = 0
      length_mm: float                      # threaded length
  def thread_rod(diameter_mm: float, pitch_mm: float, length_mm: float) -> m3.Manifold   # right-handed, axis +z from z = 0
  def screw_parts(pocket: Pocket, settings: HolderSettings) -> ScrewParts
  def pocket_test_piece(pocket: Pocket, parts: ScrewParts) -> m3.Manifold
  # output.py
  TEST_FILE, SCREW_FILE, UTENSIL_FILE = "pocket-test.stl", "screw.stl", "utensil.stl"
  def write_pocket_test(folder: Path, utensil: str, overrides: Mapping[str, float] = {}) -> list[Path]
  ```

Construction:
- **Thread:** `m3.CrossSection` of the radial profile, extruded with `twist_degrees = +360 · length / pitch`. Positive twist turns counter-clockwise going up, which is right-handed (checked: an extruded off-centre square with +90° ends at +y). Thread depth 0.54 × pitch. Profile with 48 points per turn.
- **Hole:** `thread_rod(d + 2·thread_clearance, ...)`, long enough to pass through the boss and the pocket wall.
- **Screw axis:** through `pressed_point` along `side·axes[:, 2]`.
- **Boss:** a cylinder of diameter `d + 2·wall_mm` and length `boss_length_mm`, starting on the block's outer surface.
- **Screw:** the threaded length reaches from the boss's outer face to 2 mm past the handle's pressed face, plus a knob of `knob_diameter_mm` and `knob_height_mm`.
- **Knob room:** a cylinder of diameter `knob_diameter_mm + 2·knob_room_mm`, from the boss's outer face outward by `knob_height_mm + knob_room_mm` plus the screw's travel.
- **Test piece:** `(block ∪ boss) − way_in − hole`.

`write_pocket_test`:
- writes the test piece and the screw, in canonical order;
- writes `utensil.stl`: the utensil in mm in the utensil frame, for printing the example spoon;
- uses `side = +1`.

`easybite pocket-test [--utensil spoon|fork|PATH] [--set holder.KEY=VALUE ...] --out DIR` writes those three files and prints their paths.

- [ ] **Step 1: Write the failing tests.**

  ```python
  def test_thread_is_right_handed():
      rod = thread_rod(10, 2.5, 10)
      assert crest_angle_deg(rod, z=0.625) - crest_angle_deg(rod, z=0.0) == pytest.approx(90, abs=8)
  def test_screw_goes_into_its_hole():
      p = build_pocket(example_utensil("spoon"), 1, S); sp = screw_parts(p, S)
      threaded = sp.screw.translate([0, 0, -S.knob_height_mm])        # the threaded part only, above z = 0
      assert (threaded_part(sp) - sp.hole_in_screw_frame()).volume() == pytest.approx(0, abs=1e-2)
  def test_test_piece_is_one_closed_solid_and_holds_the_utensil():
      p = build_pocket(example_utensil("spoon"), 1, S); piece = pocket_test_piece(p, screw_parts(p, S))
      assert len(piece.decompose()) == 1 and piece.status() == m3.Error.NoError
      assert (piece ^ to_manifold(mm_mesh(example_utensil("spoon").mesh))).volume() < 1e-3
  def test_pocket_test_files(tmp_path):
      paths = write_pocket_test(tmp_path, "spoon")
      assert [p.name for p in paths] == ["pocket-test.stl", "screw.stl", "utensil.stl"]
      assert all(trimesh.load(p).is_watertight for p in paths)
      assert [p.read_bytes() for p in paths] == [p.read_bytes() for p in write_pocket_test(tmp_path / "again", "spoon")]
  # test_cli.py
  def test_pocket_test_command(tmp_path, capsys):
      assert cli.main(["pocket-test", "--out", str(tmp_path), "--set", "holder.clearance_mm=0.4"]) == 0
      assert (tmp_path / "pocket-test.stl").exists() and "pocket-test.stl" in capsys.readouterr().out
  def test_pocket_test_refuses_other_settings(tmp_path):
      assert cli.main(["pocket-test", "--out", str(tmp_path), "--set", "bite.food_mass_g=20"]) == 2
  ```
  `crest_angle_deg` slices the rod at height z and returns the angle of the section's farthest point from the axis. `ScrewParts.hole_in_screw_frame()` is a method that returns the hole tool moved into the screw's frame. `threaded_part` is a test helper.

- [ ] **Step 2: Run** `uv run pytest tests/test_holder_screw.py tests/test_cli.py -k "pocket or thread or screw" -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `screw.py`, `write_pocket_test`, and the `pocket-test` command in `cli.py` (a `ConfigError` gives exit code 2, as for the other commands).
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: printed screw, threaded boss and the pocket test piece`.

---

### Task 6: Owner checkpoint: print test (acceptance check 10)

- [ ] **Step 1:** Run `uv run easybite pocket-test --out results/print-test` and give the owner the three files.
- [ ] **Step 2:** Ask the owner to print them and report three things:
  - does the spoon go in?
  - does the screw thread in and hold the spoon against a pull by hand?
  - is the printed spoon stiff enough to eat with?
- [ ] **Step 3:** Record the report in `docs/holder-validation.md`, in a section "Print test". Then:
  - **If the fit is tight or loose,** change `clearance_mm` or `thread_clearance_mm` in `defaults.toml` to the value the owner found works. Set its `source` to `"estimate (owner's print test, 2026-12-..)"` and update its `docs/sources.md` row.
  - **If the spoon is too weak,** add a sturdier spoon as a new example utensil, `sturdy-spoon`, built by `tools/make_example_utensils.py`, leaving `spoon` unchanged. Note that the two worn-test poses must be scored again with it (Task 14).
- [ ] **Step 4: Commit** `docs: print test` with any value changes. **Work pauses here until the owner reports.**

---

### Task 7: The holder at a pose

**Files:**
- Create: `src/easybite/holder/assemble.py`, `tests/test_holder_assemble.py`

**Interfaces:**
- Consumes: `evaluate.RunConfig`, `evaluate.build`, `evaluate._utensil`, `evaluate.run_defaults`, `pose.pose_matrix`, `Clip`, `load_clip`, `example_clip`, `place_band`, `keep_out`, `prefill_scale`, `check_scale`, `build_pocket`, `screw_parts`, `holder_settings`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class HolderRequest:
      clip: str = "example"                     # "example", or the path of a clip STL with its .toml beside it
      scale: float | None = None                # None: prefill_scale
      closed_end: Literal["thumb", "little_finger"] = "thumb"
      toward_fingers_mm: float | None = None    # None: settings.band_toward_fingers_mm
      overrides: tuple[tuple[str, float], ...] = ()     # holder.* keys only
  @dataclass(frozen=True, eq=False)
  class Holder:
      outcome: Literal["built", "refused", "error"]
      reason: str                               # one sentence
      warnings: tuple[str, ...]
      pose: Pose; cfg: RunConfig; request: HolderRequest; settings: HolderSettings
      band: PlacedBand
      holder: trimesh.Trimesh | None            # palm frame mm, mirrored for a left arm, canonical
      screw: trimesh.Trimesh | None             # canonical
      test_piece: trimesh.Trimesh | None        # canonical
      right_solid: m3.Manifold | None           # the holder for the right arm before the thread is cut (replay, drawing)
      mass_g: float | None; band_to_seat_mm: float | None
      attaches_to: tuple[str, ...]              # band parts the bridge's footprint lies on
      screw_side: Literal["away from the hand", "toward the hand"] | None
  BUILT = "The holder was built."
  def load_request_clip(request: HolderRequest) -> Clip
  def generate_holder(cfg: RunConfig, pose: Pose, request: HolderRequest = HolderRequest()) -> Holder
  ```

Order of work in `generate_holder`, all in the right-arm palm frame, mm:

1. **Inputs.** Settings come from `holder_settings(run_defaults(cfg), dict(request.overrides))`. `sim = build(cfg)`. The band from `place_band`. `T = pose_matrix(pose)`, with the translation ×1000.
2. **Screw side.** For `side` in `(+1, −1)`, take the side whose screw points away from the hand first. That is the side whose point `pressed_point + 30 mm · direction`, in the palm frame, has the larger signed distance outside the keep-out. Build the pocket and screw parts and move them into the palm frame. A side is usable when the knob room does not meet `keep_out(sim, skin_clearance_mm)` or the band. If neither side is usable, the outcome is `refused` (Task 8 gives the sentence). `screw_side` records which side was used.
3. **Footprint.**
   - For each part in the clip's `attach`, find the point of the placed part nearest the block's centroid.
   - Choose the nearest part.
   - The footprint is that part intersected with a ball of diameter `footprint_mm` around that point.
   - `attaches_to` lists every part that the footprint ball meets.
4. **Bridge.** `hull(block ∪ footprint ∪ boss) − keep_out(sim, skin_clearance_mm) − way_in − knob_room`.
5. **Solid.**
   - `right_solid = (band ∪ ((block ∪ boss ∪ bridge) − keep_out)) − way_in − knob_room`.
   - If it is more than one piece, the outcome is `refused` ("No solid path", Task 8). An object the library refuses is outcome `error`.
6. **Thread.** For a right arm: `right_solid − hole`. For a left arm: mirror `right_solid` in z, then subtract the hole tool, built right-handed on the mirrored axis.
7. **Mass and distance.** `mass_g` is the volume × `density_g_cm3` / 1000. `band_to_seat_mm` is the distance from the handle seat, `T`'s origin in mm, to the band.
8. **Test piece and screw,** as in Task 5, for the side used.

- [ ] **Step 1: Write the failing tests.** Use a pose that builds on the example band. Find it once while writing the tests by scanning `toward_fingers_mm` and `out_of_palm_mm` near `(20, 12, 0, 70, 0, 0)` with the example spoon. Record it as `BUILDS` in the test file with a comment saying how it was found.

  ```python
  @pytest.fixture(scope="module")
  def built(): return generate_holder(RunConfig(), BUILDS)
  def test_built_is_one_closed_solid(built):
      assert built.outcome == "built" and built.reason == BUILT and built.holder.is_watertight
      assert to_manifold(built.holder).status() == m3.Error.NoError and len(to_manifold(built.holder).decompose()) == 1
  def test_utensil_at_the_pose(built):                         # acceptance check 3
      u = placed_utensil_mm(RunConfig(), BUILDS); h = to_manifold(built.holder)
      assert (h ^ u).volume() < 1e-3
      assert exact_wall_gap(built, u) == pytest.approx(0, abs=0.05)
      along = handle_direction_mm(BUILDS)
      for s in np.arange(1.0, 80.0, 1.0):
          assert (h ^ u.translate((s * along).tolist())).volume() < 1e-3
  def test_holder_keeps_clear_of_the_hand_except_the_band(built):
      k = keep_out(build(RunConfig()), S.skin_clearance_mm)
      assert ((to_manifold(built.holder) - built.band.solid) ^ k).volume() == pytest.approx(0, abs=1e-2)
  def test_report_numbers(built):
      assert built.mass_g > 0 and built.band_to_seat_mm > 0 and built.attaches_to and built.screw_side == "away from the hand"
  def test_fork_builds_too():
      assert generate_holder(RunConfig(utensil="fork"), BUILDS).outcome in ("built", "refused")   # recorded, never an error
  def test_clip_by_path(tmp_path):
      copy_example_clip(tmp_path)
      assert generate_holder(RunConfig(), BUILDS, HolderRequest(clip=str(tmp_path / "band.stl"))).outcome == "built"
  ```
  `placed_utensil_mm`, `exact_wall_gap`, `handle_direction_mm` and `copy_example_clip` are test helpers.

- [ ] **Step 2: Run** `uv run pytest tests/test_holder_assemble.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `assemble.py` as described. Refusals in this task carry the placeholder reason `"refused"`; Task 8 replaces them with the exact sentences.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: the holder generated at a pose`.

---

### Task 8: Checks at the pose, warnings, left arm, repeatability

**Files:**
- Modify: `src/easybite/holder/assemble.py`, `tests/test_holder_assemble.py`

**Interfaces:**
- Consumes: Task 7's `Holder`, `solid.thickness`, `solid.surface_points`.
- Produces: the refusal and warning sentences below, as module constants or format strings in `assemble.py`; `Holder.reason` and `Holder.warnings` filled with them.

Refusals, checked in this order. The first that applies is the reason, and every sentence must be used exactly as written:

| Check | Reason |
|---|---|
| Neither screw side usable | `The screw cannot be reached: on both sides of the handle the knob's room meets {what} (by {mm:.1f} mm on the nearer side).` where `{what}` is `the hand`, `the band` or `the hand and the band` |
| The way in cuts the band in two | `The utensil passes through the clip's band: it would cut the band in two.` |
| The band is left thinner than `wall_mm` where the way in, the knob room or the hole cut it | `The utensil passes through the clip's band: the band is left {t:.1f} mm thick where {wall:g} mm is needed.` |
| A pocket wall thinner than `wall_mm`, and the thin spot ends within `skin_clearance_mm + 0.5` of the hand | `No room for the pocket between the utensil and the hand: its wall is {t:.1f} mm thick there, where {wall:g} mm is needed.` |
| More than one piece after the union | `No solid path from the clip to the pocket: the pocket and the band do not meet.` |
| The bridge's narrowest cross-section is below `bridge_min_area_mm2` | `No solid path from the clip to the pocket: the bridge is {a:.0f} mm² at its narrowest, where {min:g} mm² is needed.` |
| The final solid is not closed, or the library raises | `Error: the holder is not one closed solid ({detail}). This is a fault in easybite, not a property of the pose.` (outcome `error`) |

How the checks measure:
- **Pocket wall:** up to 600 points sampled on the way in's surface inside the pocket's length. Leave out points within 1 mm of the mouth plane and points within `screw_diameter/2 + 1` of the screw's axis. Measure the material of `right_solid` along the outward normal with `thickness`. A thin spot's exit point is the ray's last hit.
- **Band:** points sampled on the faces of `band − (way_in ∪ knob_room ∪ hole)` that lie within 0.2 mm of a cut surface, measured with `thickness`.
- **Bridge:** slices perpendicular to the line from the block's centroid to the footprint's centre, every 1 mm, over the stretch where the slice meets neither the block nor the band. If that stretch is empty, the pocket sits on the band and the check passes.

Warnings, in this order, each exactly:
- `The band is {t:.1f} mm thick in places after scaling; {wall:g} mm is the minimum wall.` when `fit.thinnest_mm < wall_mm`.
- `The band overlaps the model hand by {o:.1f} mm: a real clip would spring open by about that much. Raising the scale factor removes it.` when `fit.overlap_mm > warn_overlap_mm`.
- `The pocket is fused to the clip's springy arm: the clip will open less easily, and a strap is recommended.` when `"arm" in attaches_to`. Followed in the same string, when `fit.overlap_mm > 0`, by ` The utensil may sit up to {o:.1f} mm from the scored pose, because the arm springs open by that much on the hand.`
- `The handle seat is {d:.0f} mm from the band: a long bridge twists the clip harder on the hand.` when `band_to_seat_mm > warn_bridge_mm`.
- `The screw is on the handle's side toward the hand, because there was no room on the other side.` when `screw_side == "toward the hand"`.

Warnings are computed for refused holders too, wherever the numbers exist.

- [ ] **Step 1: Write the failing tests.** Each refusal pose is found once while writing the tests, starting from the hint given, and recorded with that comment.

  ```python
  def test_handle_on_the_skin_is_refused():          # hint: BUILDS with out_of_palm_mm = 3, swing 70, away from the plate
      h = generate_holder(RunConfig(), ON_SKIN)
      assert h.outcome == "refused" and h.reason.startswith("No room for the pocket between the utensil and the hand: its wall is ")
      assert h.holder is None and h.screw is None
  def test_utensil_through_the_band_is_refused():    # hint: handle seat inside the band's gap, handle across the arm
      h = generate_holder(RunConfig(), THROUGH_BAND)
      assert h.outcome == "refused" and h.reason.startswith("The utensil passes through the clip's band")
  def test_screw_unreachable_is_refused():            # hint: wide knob room override: holder.knob_room_mm = 60
      h = generate_holder(RunConfig(), BUILDS, HolderRequest(overrides=(("holder.knob_room_mm", 60.0),)))
      assert h.outcome == "refused" and h.reason.startswith("The screw cannot be reached: on both sides of the handle")
  def test_back_of_the_hand_builds_on_the_arm():      # acceptance check 5; hint: out_of_palm_mm = -40, swing 70
      h = generate_holder(RunConfig(), BACK_OF_HAND)
      assert h.outcome == "built" and "arm" in h.attaches_to
      assert any(w.startswith("The pocket is fused to the clip's springy arm") for w in h.warnings)
  def test_overlap_warning_at_scale_one():
      h = generate_holder(RunConfig(), BUILDS)
      assert any(w.startswith("The band overlaps the model hand by ") for w in h.warnings) == (h.band.fit.overlap_mm > S.warn_overlap_mm)
  def test_left_arm_is_the_mirror_with_a_right_handed_thread():     # Review Focus 5 and acceptance check 7
      for closed_end in ("thumb", "little_finger"):
          r = generate_holder(RunConfig(), BUILDS, HolderRequest(closed_end=closed_end))
          l = generate_holder(RunConfig(person=Person(arm="left")), BUILDS, HolderRequest(closed_end=closed_end))
          a, b = filled(l), mirror_z(filled(r))                   # threaded hole filled with a plain cylinder
          assert ((a - b) + (b - a)).volume() < 1e-3 * a.volume()
          assert thread_handedness(l) == "right" and thread_handedness(r) == "right"
          assert stl(l.screw) == stl(r.screw)
  def test_repeatable_bytes():                        # acceptance check 8
      a = generate_holder(RunConfig(), BUILDS); b = generate_holder(RunConfig(), BUILDS)
      assert stl(a.holder) == stl(b.holder) and stl(a.screw) == stl(b.screw) and a.warnings == b.warnings
  ```
  `filled` (the holder unioned with a plain cylinder of the hole's outer diameter on the screw's axis, so the thread's handedness does not count), `mirror_z`, `thread_handedness` (the helix direction of the threaded hole's crest, as in Task 5) and `stl` are test helpers.

- [ ] **Step 2: Run** `uv run pytest tests/test_holder_assemble.py -v`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement** the checks and warnings in `assemble.py`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: holder refusals with reasons, warnings, left arm`.

---

### Task 9: Replay check

**Files:**
- Create: `src/easybite/holder/replay.py`, `tests/test_holder_replay.py`
- Modify: `src/easybite/model.py`, `src/easybite/evaluate.py`, `tests/test_model.py`

**Interfaces:**
- Consumes: `Holder.right_solid`, `evaluate.build`, `PoseResult`, `PointResult`, `solver.phase_at`, `symbolic.params_of` (its `collision_margin_m`), `model.SimModel.distances`, `scene.COLLISION_ONLY_GROUP`.
- Produces:
  ```python
  # model.py
  GROUPS gains "holder"
  def build_sim(person, settings, setup, utensil, defaults, holder_pieces: Sequence[np.ndarray] | None = None) -> SimModel
  # evaluate.py
  def build(cfg: RunConfig, holder_pieces: Sequence[np.ndarray] | None = None) -> SimModel
  # replay.py
  REPLAY_STEP_S = 0.01
  AGAINST = ("rim", "dish_floor", "table", "trunk", "head", "upper_arm", "forearm")
  @dataclass(frozen=True)
  class Movement: dish: str; from_edge_m: float; sideways_m: float; times: np.ndarray; Q: np.ndarray; phases: tuple[str, ...]
  @dataclass(frozen=True)
  class Hit: against: str; dish: str; from_edge_cm: float; sideways_cm: float; phase: str; time_s: float; depth_mm: float
  @dataclass(frozen=True)
  class Replay:
      outcome: Literal["clear", "hits", "not_done"]
      hits: tuple[Hit, ...]            # deepest per (food position, against), deepest first
      reason: str
  def convex_pieces(solid: m3.Manifold, cell_mm: float = 15.0) -> list[np.ndarray]   # vertex arrays, palm frame, metres
  def movements_from_result(r: PoseResult) -> list[Movement]
  def movements_from_file(pose_entry: Mapping) -> list[Movement]
  def replay(cfg: RunConfig, holder: Holder, movements: Sequence[Movement]) -> Replay
  ```

Model change:
- With `holder_pieces`, `build_sim` adds a body `holder` under `hand` at `_palm_in_hand` with identity orientation. The hand body's axes are the palm frame's, as `set_pose` relies on.
- Each piece becomes a mesh geom `holder/piece{k}` in geom group `COLLISION_ONLY_GROUP`, so it takes part in distances and is not drawn.
- Without `holder_pieces` the model is byte-for-byte what it was. A test compares `model.nbody`, `ngeom` and the `distances` of `bite.PAIRS` at the neutral posture.

Replay:
- At each instant, `sim.set_dish(...)` for the movement's dish, then `sim.distances(q, [("holder", a) for a in AGAINST])`. A hit is a distance below the run's collision margin (`params_of(sim, defaults).collision_margin_m`, as level 1 uses). Depth = margin − distance, in mm.
- `movements_from_result` samples `bite.curve.at` on a `REPLAY_STEP_S` grid for every point whose outcome is `found`, with `phase_at`.
- `movements_from_file` interpolates each joint's stored `joint_angles_deg` linearly onto that grid. Each instant takes the stored phase of the stored instant at or before it.
- `outcome` is `not_done` when the holder was not built or there is no movement, with reason `The replay was not done: no movement was found for this pose.` or `The replay was not done: the holder was not built.`
- Otherwise it is `clear`, with reason `The holder clears the dish, table and body through every replayed bite.`, or `hits`, with reason `The holder hits {against} at {n} of {m} food positions; the deepest is {d:.1f} mm, in the {phase} phase.` The check uses convex stand-ins slightly larger than the holder, so a hit is a warning to look at.

- [ ] **Step 1: Write the failing tests.**

  ```python
  def test_pieces_contain_the_holder(built):
      pieces = convex_pieces(built.right_solid)
      union = m3.Manifold.batch_boolean([m3.Manifold.hull_points((p * 1000).tolist()) for p in pieces], m3.OpType.Add)
      assert (built.right_solid - union).volume() == pytest.approx(0, abs=1e-2)
      assert union.volume() < 2.5 * built.right_solid.volume()
  def test_model_without_holder_unchanged():
      a, b = build(RunConfig()), build(RunConfig(), holder_pieces=None)
      assert (a.model.ngeom, a.model.nbody) == (b.model.ngeom, b.model.nbody)
  def test_model_with_holder_measures_it(built):
      sim = build(RunConfig(), holder_pieces=convex_pieces(built.right_solid))
      assert sim.distances(sim.neutral_q(), [("holder", "trunk")])[0] > 0
  def test_not_done_without_movement(built):
      assert replay(RunConfig(), built, []).outcome == "not_done"
  @pytest.mark.slow
  def test_a_holder_in_the_dish_is_a_hit(found_bite):        # acceptance check 6, first half
      big = holder_with_extra_block(found_bite.holder, below_palm_mm=60)    # reaches the dish while loading
      r = replay(found_bite.cfg, big, movements_from_result(found_bite.result))
      assert r.outcome == "hits" and r.hits[0].against in ("rim", "dish_floor", "table") and r.hits[0].phase == "load"
  @pytest.mark.slow
  def test_file_and_memory_agree(found_bite, tmp_path):
      write_result_json(tmp_path / "r.json", found_bite.cfg, [("A", found_bite.result)])
      entry = json.loads((tmp_path / "r.json").read_text())["poses"][0]
      a, b = movements_from_result(found_bite.result)[0], movements_from_file(entry)[0]
      assert np.max(np.abs(a.Q - b.Q)) < np.radians(1.0)
  ```
  `found_bite` is a module fixture: `evaluate_pose(RunConfig(scene=SceneSetup(radius_cm=0)), BUILDS)` and its holder. `holder_with_extra_block` is a test helper that unions a box into `right_solid`.

- [ ] **Step 2: Run** `uv run pytest tests/test_holder_replay.py tests/test_model.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the model change, `build(cfg, holder_pieces=None)` (passed through `_build`), and `replay.py`.
- [ ] **Step 4: Run the tests,** then `uv run pytest -m "not slow" -q`. Expected: PASS, with no level 1 test changed.
- [ ] **Step 5: Commit** `feat: replay a solved bite with the holder attached`.

---

### Task 10: Holder files and the `holder` command

**Files:**
- Modify: `src/easybite/holder/output.py`, `src/easybite/cli.py`, `tests/test_cli.py`
- Test: `tests/test_holder_output.py`

**Interfaces:**
- Consumes: `Holder`, `Replay`, `evaluate.config_from_dict`, `evaluate.saved_name`, `gui.state.utensils_folder` (move it to `values` or reuse it without a GUI import; it must not import NiceGUI), `values.NOTICE`.
- Produces:
  ```python
  HOLDER_FILE, REPORT_FILE, README_FILE, HOLDER_ZIP = "holder.stl", "holder.json", "README.txt", "easybite-holder.zip"
  def holder_report(holder: Holder, replay: Replay | None) -> dict
  def write_holder(folder: Path, holder: Holder, replay: Replay | None) -> list[Path]
  def holder_zip(holder: Holder, replay: Replay | None) -> bytes
  def pose_from_result_file(path: Path, label: str) -> tuple[RunConfig, Pose, Mapping]   # cfg, pose, the pose's entry
  ```

`write_holder`:
- For a built holder it writes `holder.stl`, `screw.stl`, `pocket-test.stl`, `holder.json` and `README.txt`.
- For a refused or errored holder it writes nothing and returns `[]`.

`holder.json` holds:
- the pose, `saved_config(cfg)`, the request, every setting with its source, and the band's fit;
- mass, distance to the seat, `attaches_to`, `screw_side`, outcome, reason and warnings;
- `mass_note`: exactly `The movement was solved without the holder's weight ({m:.0f} g).`;
- the replay's outcome, reason and hits;
- `notices`: `[NOTICE, "Nothing here is checked for strength.", "Tightening the screw may need a helper."]`, plus, for an example utensil, `"Printed plastic is not food-safe by default: the printed spoon is for testing, not everyday use."`;
- `"mirrored"`.

It is written with sorted keys and no time stamps. `README.txt` gives the same in plain sentences, with the hits first when there are any. The zip uses the fixed date of `gui.state.reference_zip`.

Command:
```
easybite holder (--pose TF,OP,TT,SW,TU,RO [common options] | --result FILE --label LABEL)
                [--clip example|PATH] [--scale S] [--closed-end thumb|little-finger] [--band-position MM]
                [--set holder.KEY=VALUE ...] --out DIR
```
- `--pose` gives a pose and runs no replay.
- `--result` and `--label` take the run and the pose from a saved result and replay its movements. Giving either together with `--pose` or a common option is a `ConfigError`.
- A saved utensil that is not an example is looked up by file name in the user's uploaded utensils folder.
- The command prints the outcome, the reason, each warning, and the replay's reason.
- Exit codes: 0 for built or refused; 1 for error; 2 for a `ConfigError`.

- [ ] **Step 1: Write the failing tests.**

  ```python
  def test_written_files(tmp_path, built):
      paths = write_holder(tmp_path, built, None)
      assert [p.name for p in paths] == ["holder.stl", "screw.stl", "pocket-test.stl", "holder.json", "README.txt"]
      data = json.loads((tmp_path / "holder.json").read_text())
      assert data["outcome"] == "built" and "Nothing here is checked for strength." in data["notices"]
      assert data["replay"] is None and data["settings"]["wall_mm"] == {"value": 2.4, "source": "estimate"}
  def test_refused_writes_nothing(tmp_path):
      assert write_holder(tmp_path, generate_holder(RunConfig(), ON_SKIN), None) == [] and not any(tmp_path.iterdir())
  def test_same_bytes(tmp_path, built):
      assert holder_zip(built, None) == holder_zip(built, None)
  # test_cli.py
  def test_holder_command_with_a_pose(tmp_path, capsys):
      assert cli.main(["holder", "--pose", pose_text(BUILDS), "--out", str(tmp_path)]) == 0
      out = capsys.readouterr().out
      assert "The holder was built." in out and "The replay was not done" in out and (tmp_path / "holder.stl").exists()
  def test_holder_command_refused(tmp_path, capsys):
      assert cli.main(["holder", "--pose", pose_text(ON_SKIN), "--out", str(tmp_path)]) == 0
      assert "No room for the pocket" in capsys.readouterr().out and not (tmp_path / "holder.stl").exists()
  def test_result_and_pose_together_refused(tmp_path):
      assert cli.main(["holder", "--pose", pose_text(BUILDS), "--result", "r.json", "--label", "A", "--out", str(tmp_path)]) == 2
  def test_unknown_label_names_the_labels(tmp_path, saved_result, capsys):
      assert cli.main(["holder", "--result", str(saved_result), "--label", "Z", "--out", str(tmp_path)]) == 2
      assert "no pose labelled 'Z'; the file has: your pose" in capsys.readouterr().err
  def test_bad_scale_refused(tmp_path, capsys):
      assert cli.main(["holder", "--pose", pose_text(BUILDS), "--scale", "3", "--out", str(tmp_path)]) == 2
      assert "scale factor: must be a number from 0.5 to 2" in capsys.readouterr().err
  ```
  `saved_result` is a fixture that writes a `result.json` from a hand-built `PoseResult` (`standins.played_pose`) labelled `your pose`. `pose_text` formats a pose for `--pose`.

- [ ] **Step 2: Run** `uv run pytest tests/test_holder_output.py tests/test_cli.py -k holder -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `output.py` and the `holder` command. Split `--set` keys: those starting `holder.` go to the request; the others go to the run, as `score` does.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: holder files, report and the holder command`.

---

### Task 11: Interface part 1: holder settings and the band on the hand

**Files:**
- Modify: `src/easybite/gui/state.py`, `src/easybite/gui/panels.py`, `src/easybite/gui/scene3d.py`, `src/easybite/gui/app.py`
- Test: `tests/test_gui_state.py`, `tests/test_gui_scene.py`

**Interfaces:**
- Consumes: `HolderRequest`, `load_request_clip`, `prefill_scale`, `check_scale`, `place_band`, `holder_settings`, `example_clip`, `load_clip`.
- Produces:
  ```python
  # state.py — GuiState gains
  holder_clip: str = "example"; holder_scale: float | None = None; holder_closed_end: str = "thumb"
  holder_toward_fingers_mm: float = 25.0; holder_edits: dict[str, float] = field(default_factory=dict)
  def to_holder_request(state: GuiState) -> HolderRequest        # raises FieldError(field="holder_scale") etc.
  def clips_folder() -> Path                                        # config_folder() / "clips"
  def uploaded_clips() -> list[Path]
  def save_uploaded_clip(filename: str, stl: bytes, description: bytes, folder: Path) -> Path
  def band_preview(state: GuiState, sim: SimModel) -> tuple[trimesh.Trimesh, BandFit, list[str]]   # palm frame metres
  def fit_words(fit: BandFit) -> str
  # scene3d.py — SceneView gains
  def set_holder_shape(self, mesh: trimesh.Trimesh | None) -> None   # palm frame, metres; drawn with the hand
  ```

The panel gains a "Holder" group under the utensil:
- **clip:** a select of "example band" plus the uploaded clips, and an upload of an STL with its TOML, saved like utensils;
- **scale factor:** a number whose placeholder shows the prefilled value; an empty box means prefilled;
- **closed end:** "thumb side" or "little-finger side";
- **band position toward fingers (mm)**;
- **"edit holder settings":** the `[holder]` values with their sources, as "edit values" shows them;
- **the fit line:** `fit_words` gives exactly `gap {g:.1f} mm for a palm {t:.1f} mm thick; inner length {l:.0f} mm for a palm {b:.0f} mm broad`, followed by the band's warnings, if any.

`set_holder_shape` draws the mesh as one STL object. `show(frame)` places it at `self._sim.palm_pose(frame)` on every frame, mirrored for a left arm like the rest. The page calls `band_preview` and `set_holder_shape` whenever the holder fields or the person change, so the band follows typing.

- [ ] **Step 1: Write the failing tests.**

  ```python
  def test_default_request():
      r = to_holder_request(GuiState())
      assert r == HolderRequest(clip="example", scale=None, closed_end="thumb", toward_fingers_mm=25.0, overrides=())
  def test_bad_scale_is_a_field_error():                   # Review Focus 2
      with pytest.raises(FieldError) as e:
          to_holder_request(GuiState(holder_scale=0.0))
      assert e.value.field == "holder_scale" and "from 0.5 to 2" in str(e.value)
  def test_fit_words():
      fit = BandFit(24.0, 27.5, 76.0, 80.8, 3.5, 2.5)
      assert fit_words(fit) == "gap 24.0 mm for a palm 27.5 mm thick; inner length 76 mm for a palm 81 mm broad"
  def test_band_preview_follows_the_scale(sim):
      small = band_preview(GuiState(holder_scale=1.0), sim)[0]; big = band_preview(GuiState(holder_scale=1.2), sim)[0]
      assert big.volume == pytest.approx(small.volume * 1.2 ** 3, rel=1e-3)
  def test_uploaded_clip_kept(tmp_path):
      stl, toml = example_clip_files()
      p = save_uploaded_clip("my clip.stl", stl, toml, tmp_path)
      assert p.name == "my_clip.stl" and load_clip(p).hand_length_mm == 183.6
  def test_bad_uploaded_clip_not_kept(tmp_path):
      with pytest.raises(ConfigError):
          save_uploaded_clip("x.stl", b"not an stl", b"units = 'mm'", tmp_path)
      assert not any(tmp_path.iterdir())
  # test_gui_scene.py
  async def test_band_drawn_on_the_hand(user):
      await user.open("/")
      user.find("Scale factor").type("1.2").trigger("change")
      await user.should_see("gap 28.8 mm")
      assert holder_object_count(user) == 1
  ```
  `example_clip_files` and `holder_object_count` are test helpers.

- [ ] **Step 2: Run** `uv run pytest tests/test_gui_state.py tests/test_gui_scene.py -k "holder or clip or band or fit" -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the state functions, the panel group and the scene method, then wire them in `app.py`.
- [ ] **Step 4: Run the tests,** then `uv run pytest tests/test_gui_*.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: interface holder settings and band preview`.

---

### Task 12: Interface part 2: generate, show, download

**Files:**
- Modify: `src/easybite/gui/results.py`, `src/easybite/gui/app.py`, `src/easybite/gui/state.py`
- Test: `tests/test_gui_run.py`, `tests/test_gui_results.py`

**Interfaces:**
- Consumes: `generate_holder`, `replay`, `movements_from_result`, `holder_zip`, `to_holder_request`, `RunState`.
- Produces:
  ```python
  # results.py
  GENERATE = "Generate holder"; DOWNLOAD_HOLDER = "Download holder files"
  # state.py
  @dataclass
  class HolderState: label: str | None = None; holder: Holder | None = None; replay: Replay | None = None; running: bool = False
  def holder_words(h: Holder, r: Replay | None) -> list[str]   # outcome line, reason, warnings, replay reason
  def can_generate(run: RunState, hs: HolderState) -> bool    # a watched pose, no run and no generation in progress
  ```

Behaviour:
- "Generate holder" sits beside "Export reference file". It is enabled by `can_generate` and labelled `Generate holder for {label}`.
- On click, a worker thread (as `_reference` does) runs `generate_holder(run_state.cfg, watched.pose, to_holder_request(state))`, then `replay` for a built holder with `movements_from_result(watched)`.
- It uses **`run_state.cfg`**, the run that produced the pose, never `to_config(state)`.
- While generating, both buttons are disabled and the label reads `Generating the holder…`.
- The outcome lines from `holder_words` appear under the buttons. A replay with hits is shown first, in the warning colour.
- For a built holder, `SceneView.set_holder_shape` draws the real holder (right arm, from `right_solid`, metres) in place of the band, in playback too. Watching another pose clears it back to the band preview.
- "Download holder files" downloads `holder_zip`. It is enabled only for a built holder of the watched pose.

- [ ] **Step 1: Write the failing tests.**

  ```python
  def test_holder_words_built(built):
      words = holder_words(built, Replay("clear", (), "The holder clears the dish, table and body through every replayed bite."))
      assert words[0] == "The holder was built." and words[-1].startswith("The holder clears")
  def test_holder_words_hits_first(built):
      hit = Hit("rim", "plate", 20.0, 5.0, "load", 0.8, 3.2)
      words = holder_words(built, Replay("hits", (hit,), "The holder hits rim at 1 of 1 food positions; the deepest is 3.2 mm, in the load phase."))
      assert words[0].startswith("The holder hits rim")
  def test_can_generate():
      assert not can_generate(RunState(), HolderState())
      assert not can_generate(RunState(rows=[("A", FEAS)], watching="A", running=True), HolderState())
      assert can_generate(RunState(rows=[("A", FEAS)], watching="A"), HolderState())
      assert not can_generate(RunState(rows=[("A", FEAS)], watching="A"), HolderState(running=True))
  # test_gui_run.py
  async def test_generate_uses_the_runs_setup(user, scored_page):      # Review Focus 4
      user.find("Height").type("190").trigger("change")                 # changed after scoring
      user.find("Generate holder for your pose").click()
      await user.should_see("The holder was built.")
      assert last_holder(user).cfg.person.height_cm == 170.0
  async def test_download_holder_files(user, scored_page):
      user.find("Generate holder for your pose").click(); await user.should_see("The holder was built.")
      user.find("Download holder files").click()
      assert downloaded_names(user) == ["easybite-holder.zip"]
  ```
  `scored_page` is a fixture that scores `BUILDS` through the page with the hand-built evaluator the existing GUI tests use (`standins.played_evaluate`). `FEAS` is a hand-built feasible `PoseResult`. `last_holder` and `downloaded_names` are test helpers.

- [ ] **Step 2: Run** `uv run pytest tests/test_gui_results.py tests/test_gui_run.py -k holder -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the buttons, `HolderState` on the page, the worker call, the drawing and the download.
- [ ] **Step 4: Run the tests,** then `uv run pytest -m "not slow" -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: interface generates, shows and downloads the holder`.

---

### Task 13: Documentation and the acceptance run

**Files:**
- Modify: `README.md`, `docs/files.md`
- Create: `docs/holder-validation.md`, `tests/test_holder_acceptance.py` (marked `validation`)

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Document the clip description** in `docs/files.md` under "The clip description", with the example band's file as the example, in the same style as "The utensil description". Add a "Holder files" section describing the files `write_holder` writes and every key of `holder.json`.
- [ ] **Step 2: Add a "Make a holder" section to the README.** Cover:
  - the clip, the scale factor and the fit line;
  - "Generate holder", the replay, the files, and `easybite holder` / `easybite pocket-test`;
  - the notices;
  - that refusals are not tuned away;
  - that the owner's clip files are not shipped until their licence is checked.

  Add the holder tests' running time to "Running the tests".
- [ ] **Step 3: Write `tests/test_holder_acceptance.py`,** marked `validation`, one test per acceptance check 1 to 8. The tests write what they measured under `results/holder-validation/`.
  - **Check 1** runs on the owner's clips when present.
  - **Check 2** generates holders for the example spoon and fork at the checkpoint's pose A `(60.0, 36.5, 37.7, 67.1, −49.7, −23.7)`. When pose A is refused, the test records the reason and runs check 2 on the best-ranked short-listed pose of `docs/validation.md`'s post-change search that builds. It never changes a default to make pose A pass.
  - **Check 6** replays pose A's movement from a fresh `evaluate_pose` and saves the result for checking by eye against the playback.
- [ ] **Step 4: Run** `OMP_NUM_THREADS=1 uv run pytest -m validation -k holder -v` and record every outcome in `docs/holder-validation.md`:
  - a summary table like `docs/validation.md`'s, with failures recorded as failures;
  - the command and the date;
  - for check 2, whether pose A built and, if not, its reason and the pose used instead;
  - for check 6, what the playback showed.
- [ ] **Step 5: Check 9 by hand.** In the interface, without the command line:
  - pick the example band;
  - type a scale factor and see the band change;
  - score and watch a pose;
  - generate its holder;
  - see it in playback;
  - download the files.

  Record each step's outcome in `docs/holder-validation.md`. If a step fails, file it as a fix before Task 14.
- [ ] **Step 6: Run** `uv run pytest -q` (all usual tests). Expected: PASS.
- [ ] **Step 7: Commit** `docs: holder files, README and acceptance record`.

---

### Task 14: Owner checkpoint: worn test (acceptance check 11)

- [ ] **Step 1: Choose two poses** that level 1 ranks far apart and that both build. Use pose A, or the pose used in its place in Task 13, and the worst-ranked buildable pose of the same short list. If Task 6 added a sturdier spoon, score both poses with it first (`easybite score --utensil sturdy-spoon`) and use those results.
- [ ] **Step 2: Generate both holders** from the saved results with `easybite holder --result ... --label ...`, so the replay runs. Give the owner the files and both replay results.
- [ ] **Step 3: Ask the owner** to print both holders, wear each with a wrist brace, eat with the printed spoon, and report:
  - which was easier;
  - whether that matches the ranking;
  - anything about fit, the strap or the screw.
- [ ] **Step 4: Record the report** in `docs/holder-validation.md` under "Worn test", and in `docs/validation.md`'s "Owner checkpoint", as the part it was waiting for. Say plainly that the owner does not have the condition and this is a stand-in. **Work pauses here until the owner reports.**
- [ ] **Step 5: Commit** `docs: worn test`.
