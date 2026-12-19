# Strap Openings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The holder generator cuts a hook-and-loop strap opening near the free end of the clip's plate and of its arm, keeps them clear of everything else in the holder, and lets the user turn them off.

**Architecture:** A new module `src/easybite/holder/strap.py` computes the two openings and the strap space around them from a placed band. `generate_holder` keeps the strap space out of the pocket, boss and bridge, and cuts the openings after the checks, just before the thread. A clip description field says whether a clip already has its own openings.

**Tech Stack:** Python 3.12, manifold3d, trimesh, NiceGUI, pytest (as the holder generator).

**Spec:** `docs/superpowers/specs/2026-12-19-strap-openings-design.md` (read it first); the holder generator's design `docs/superpowers/specs/2026-12-18-holder-generator-design.md` and code in `src/easybite/holder/` are the base.

## Global Constraints

- Openings: 18 mm across the band (palm x, the band's width), 3 mm along it, centred 6 mm from the part's free end, across the middle of the band's width; strap space 4 mm on each side of the part.
- Settings in `[holder]` of `src/easybite/data/defaults.toml`, each with a row in `docs/sources.md`: `strap_opening_length_mm = 18` (source `"estimate"`, note: the owner's toast clip), `strap_opening_width_mm = 3` (`"estimate"`, same note), `strap_opening_inset_mm = 6` (`"estimate"`), `strap_room_mm = 4` (`"estimate"`).
- Clip description field `strap_openings = true | false`, default `true`. The example band's description (`src/easybite/data/clips/example-band.toml`) and the owner's toast description (`models/hand-support-for-fork-and-spoon-toast.toml`, local, never committed) say `false`.
- Too narrow: when the placed band's width is less than `strap_opening_length_mm + 2 * wall_mm`, no openings are cut and this warning is added, exactly: `The band is too narrow for the strap openings ({w:.1f} mm wide); none were cut.`
- On by default: `HolderRequest.strap_openings = True`; `--no-strap-openings` on `easybite holder`; a "strap openings" tick box in the interface's Holder group; `holder.json` key `"strap_openings"` = the number of openings cut (0 or 2).
- Everything else of the holder generator's guarantees holds: one closed solid or nothing; same input gives the same bytes; the holder never moved; every refusal has a reason.
- The owner's files in `models/` and `results/` are never committed.

## Review Focus

1. **A clip whose closed end is on the little-finger side.** The free ends are then at +z, not −z. Expected: the openings still sit near the free ends. Pinned in Task 1.
2. **A bridge that would cover an opening.** Expected: the strap space stays empty, and if that cuts the bridge off, the existing "No solid path" or narrow-bridge refusal names it. Pinned in Task 2.
3. **A left arm.** Expected: the openings are mirrored with the rest of the holder, and the thread is still right-handed. Pinned in Task 2.
4. **A clip that already has openings.** Expected: no second set is cut, and its holder is byte-identical whether the request asks for openings or not. Pinned in Task 2.
5. **Turning the tick box off in the interface.** Expected: the generated holder has no openings, and `holder.json` says 0. Pinned in Task 3.

---

### Task 1: The openings

**Files:**
- Modify: `src/easybite/data/defaults.toml`, `docs/sources.md`, `src/easybite/holder/settings.py`, `src/easybite/holder/clip.py`, `src/easybite/data/clips/example-band.toml`, `models/hand-support-for-fork-and-spoon-toast.toml` (local only)
- Create: `src/easybite/holder/strap.py`, `tests/test_holder_strap.py`

**Interfaces:**
- Consumes: `band.PlacedBand(solid, parts, fit, placement)` (palm frame mm, right arm; `placement.closed_end` is `"thumb"` or `"little_finger"`), `settings.HolderSettings`, `clip.Clip`.
- Produces:
  ```python
  # settings.py: HolderSettings gains strap_opening_length_mm, strap_opening_width_mm, strap_opening_inset_mm, strap_room_mm
  # clip.py: Clip gains  strap_openings: bool  (from the description, default True); "strap_openings" joins _FIELDS
  # strap.py
  STRAP_TOO_NARROW = "The band is too narrow for the strap openings ({w:.1f} mm wide); none were cut."
  @dataclass(frozen=True, eq=False)
  class StrapOpenings:
      openings: m3.Manifold      # the material each opening removes (inside its part), palm frame mm; empty if none
      room: m3.Manifold          # each opening's footprint over its part's local thickness, plus strap_room_mm each side
      count: int                 # 0 or 2
      band_width_mm: float       # the placed band's extent along palm x
      too_narrow: bool
  def strap_openings(band: PlacedBand, settings: HolderSettings, enabled: bool) -> StrapOpenings
  ```

How each opening is placed (for `part` in `("plate", "arm")`):
- the closed end is toward +z for `"thumb"` and toward −z for `"little_finger"`; the part's free end is its smallest z (thumb) or largest z (little finger);
- the opening's centre is `strap_opening_inset_mm` from that end toward the closed end, at the band's centre in x;
- the cutting box is `strap_opening_length_mm` along x, `strap_opening_width_mm` along z, and reaches far along y; the opening is `box ∩ band.parts[part]`, so it removes material from that part only;
- the room is the box over y from the opening's y extent minus `strap_room_mm` to plus `strap_room_mm`.

- [ ] **Step 1: Write the failing tests.**

  ```python
  def strap_clip(tmp_path, **fields) -> Path:      # the example band copied, description fields replaced (None removes one)
  def test_settings_and_description_default(tmp_path):
      s = holder_settings(load_defaults())
      assert (s.strap_opening_length_mm, s.strap_opening_width_mm, s.strap_opening_inset_mm, s.strap_room_mm) == (18, 3, 6, 4)
      assert example_clip().strap_openings is False
      assert load_clip(strap_clip(tmp_path, strap_openings=None)).strap_openings is True      # field absent: True
  @pytest.mark.parametrize("side", ["thumb", "little_finger"])                                  # Review Focus 1
  def test_two_openings_near_the_free_ends(tmp_path, sim, side):
      band = place_band(example_clip(), BandPlacement(1.0, side), sim, S)
      o = strap_openings(band, S, enabled=True)
      pieces = sorted(o.openings.decompose(), key=lambda p: p.bounding_box()[1])         # arm (lower y) first
      assert o.count == 2 and len(pieces) == 2 and not o.too_narrow
      for piece, part in zip(pieces, ("arm", "plate")):
          lo, hi = np.array(piece.bounding_box()[:3]), np.array(piece.bounding_box()[3:])
          assert hi[0] - lo[0] == pytest.approx(18, abs=0.05) and hi[2] - lo[2] == pytest.approx(3, abs=0.05)
          assert (piece - band.parts[part]).volume() < 1e-6                              # only through its own part
          free = band_free_end_z(band.parts[part], side)                                 # test helper
          assert abs((lo[2] + hi[2]) / 2 - free) == pytest.approx(6, abs=0.05)
  def test_disabled_gives_none(sim):
      o = strap_openings(place_band(example_clip(), BandPlacement(1.0), sim, S), S, enabled=False)
      assert o.count == 0 and o.openings.is_empty() and o.room.is_empty()
  def test_too_narrow(sim):
      o = strap_openings(place_band(example_clip(), BandPlacement(0.6), sim, S), S, enabled=True)
      assert o.too_narrow and o.count == 0 and o.band_width_mm == pytest.approx(15.0, abs=0.1)
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_holder_strap.py -v`. Expected: FAIL (no module `easybite.holder.strap`).
- [ ] **Step 3: Implement.** Add the four settings and their `docs/sources.md` rows. Add `strap_openings` to the description: a boolean, refused with a `ConfigError` naming the field if not a boolean. Set `strap_openings = false` in the example band's description and in the owner's toast description; do not `git add` the latter. Write `strap.py` as specified.
- [ ] **Step 4: Run** `uv run pytest tests/test_holder_strap.py tests/test_holder_clip.py tests/test_holder_settings.py tests/test_sources.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: strap openings near the band's free ends`.

---

### Task 2: Openings in the holder, the report and the command line

**Files:**
- Modify: `src/easybite/holder/assemble.py`, `src/easybite/holder/checks.py`, `src/easybite/holder/output.py`, `src/easybite/cli.py`
- Test: `tests/test_holder_assemble.py`, `tests/test_holder_output.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: Task 1's `strap_openings`, `StrapOpenings`, `STRAP_TOO_NARROW`, `Clip.strap_openings`.
- Produces: `HolderRequest.strap_openings: bool = True`; `Holder.strap_openings: int = 0` (the number cut); `checks.warnings(..., strap_narrow_mm: float | None = None)` appends `STRAP_TOO_NARROW.format(w=...)` last when given; `holder.json` key `"strap_openings"`; README.txt line `Strap openings: 2 (18 × 3 mm, for a 16 mm strap).` or `Strap openings: none.`; `easybite holder --no-strap-openings`.

Changes in `generate_holder`:
- After the band is placed: `straps = strap_openings(band, s, request.strap_openings and clip.strap_openings)`. Record `too_narrow` for the warnings, whatever the outcome.
- The strap space stays empty: subtract `straps.room` from `pocket_side` and pass `cut + straps.room` to `_bridge`. The band itself is not cut here, so the band checks see the band as before.
- After every check passes and before step 6: `right_solid = right_solid - straps.openings`. Then mirror and thread as now. Return `right_solid` with the openings, so the replay and the drawing see them. `Holder.strap_openings = straps.count`.

- [ ] **Step 1: Write the failing tests.**

  ```python
  @OWNER_CLIPS
  def test_plain_clip_holder_has_two_strap_openings():
      h = generate_holder(RunConfig(), POSE_A, HolderRequest(clip=str(MODELS / "hand-support-for-fork-and-spoon.stl")))
      assert h.outcome == "built" and h.strap_openings == 2
      straps = strap_openings(h.band, h.settings, True)
      assert (to_manifold(h.holder) ^ straps.room).volume() < 1e-3              # Review Focus 2: nothing in the strap space
      assert stl(h.holder) == stl(generate_holder(RunConfig(), POSE_A, h.request).holder)
  def test_a_clip_with_its_own_openings_gets_none_and_ignores_the_request():  # Review Focus 4
      on, off = generate_holder(RunConfig(), BUILDS), generate_holder(RunConfig(), BUILDS, HolderRequest(strap_openings=False))
      assert on.strap_openings == off.strap_openings == 0 and stl(on.holder) == stl(off.holder)
  def test_forced_openings_on_the_example_band(tmp_path):
      h = generate_holder(RunConfig(), BUILDS, HolderRequest(clip=str(strap_clip(tmp_path, strap_openings=True))))
      assert h.outcome == "built" and h.strap_openings == 2 and len(to_manifold(h.holder).decompose()) == 1
  def test_left_arm_mirrors_the_openings(tmp_path):                            # Review Focus 3
      req = HolderRequest(clip=str(strap_clip(tmp_path, strap_openings=True)))
      r, l = generate_holder(RunConfig(), BUILDS, req), generate_holder(RunConfig(person=Person(arm="left")), BUILDS, req)
      a, b = filled(l), mirror_z(filled(r))
      assert ((a - b) + (b - a)).volume() < 1e-3 * a.volume() and thread_handedness(l) == "right"
  def test_too_narrow_band_warns(tmp_path):
      h = generate_holder(RunConfig(), BUILDS, HolderRequest(clip=str(strap_clip(tmp_path, strap_openings=True)), scale=0.6))
      assert any(w.startswith("The band is too narrow for the strap openings (") for w in h.warnings) and h.strap_openings == 0
  # test_holder_output.py
  def test_report_records_strap_openings(built): assert holder_report(built, None)["strap_openings"] == built.strap_openings
  # test_cli.py
  def test_no_strap_openings_flag(tmp_path, capsys):
      assert cli.main(["holder", "--pose", pose_text(BUILDS), "--no-strap-openings", "--out", str(tmp_path)]) == 0
      assert json.loads((tmp_path / "holder.json").read_text())["request"]["strap_openings"] is False
  ```
  `filled`, `mirror_z`, `thread_handedness`, `stl` and `strap_clip` are the existing test helpers or Task 1's; import them.

- [ ] **Step 2: Run** `uv run pytest tests/test_holder_assemble.py tests/test_holder_output.py tests/test_cli.py -k "strap" -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the changes above.
- [ ] **Step 4: Run** `uv run pytest tests/test_holder_*.py tests/test_cli.py -q`. Expected: PASS. The example band's existing outputs must be byte-identical (it has `strap_openings = false`).
- [ ] **Step 5: Commit** `feat: holders get strap openings, kept clear of the bridge`.

---

### Task 3: Interface, docs and the worn-test holders

**Files:**
- Modify: `src/easybite/gui/state.py`, `src/easybite/gui/panels.py`, `README.md`, `docs/files.md`, `docs/holder-validation.md`
- Test: `tests/test_gui_state.py`, `tests/test_gui_run.py`

**Interfaces:**
- Consumes: `HolderRequest.strap_openings`, `Holder.strap_openings`.
- Produces: `GuiState.holder_strap_openings: bool = True`; `to_holder_request` passes it through; a checkbox labelled exactly `strap openings` in the Holder group, under the closed-end choice.

- [ ] **Step 1: Write the failing tests.**

  ```python
  def test_request_carries_strap_openings():
      assert to_holder_request(GuiState()).strap_openings is True
      assert to_holder_request(GuiState(holder_strap_openings=False)).strap_openings is False
  async def test_unticking_strap_openings_generates_without_them(user, scored_page):    # Review Focus 5
      user.find("strap openings").click()
      user.find("Generate holder for your pose").click(); await user.should_see("The holder was built.", retries=50)
      assert last_holder(user).request.strap_openings is False and last_holder(user).strap_openings == 0
  ```

- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement** the field, the request and the checkbox.
- [ ] **Step 4: Docs.**
  - README holder section: what the openings are, the size, the tick box and the flag, and that clips with their own openings get none.
  - `docs/files.md`: the `strap_openings` description field, the four settings and the `holder.json` key.
  - `docs/holder-validation.md`: a dated line for the openings on the plain clip at pose A (count, mass, outcome).
- [ ] **Step 5: Regenerate the worn-test holders** A, D and B on the plain clip, exactly as before:
  `uv run easybite holder --result results/owner-checkpoint/pose-A/result.json --label "your pose" --clip models/hand-support-for-fork-and-spoon.stl --out results/worn-test/A`, and for D and B from `results/forward-holds/wrist-fixed-spoon/result.json`. Move the previous ones aside first. Check that each says "Strap openings: 2" in its README.txt.
- [ ] **Step 6: Run** `uv run pytest tests/test_gui_*.py -q`, the quick suite once and `OMP_NUM_THREADS=1 uv run pytest -m validation -k holder -q` once. Expected: PASS.
- [ ] **Step 7: Commit** `feat: strap openings in the interface; docs`.
