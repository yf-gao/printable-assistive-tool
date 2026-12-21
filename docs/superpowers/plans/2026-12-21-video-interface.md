# Video Mode in the Interface Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Put the video-tracked version into `easybite gui`: upload a clip or open a track file, see the recorded bite, score and search poses against it, and generate a holder, as section 5.12 of the design describes.

**Architecture:** The page gets a second mode. A loaded track turns the setup into a video setup (`VideoSetup`), from which the page builds the same `Prepared` run the command line builds (`video.run.tracked_prepared`); the server's one run at a time (`Runs`) learns to score and search it; the results table, the playback and the holder buttons branch on whether the run shown is a video run. Tracking a clip is a second server job (`Tracking`), one at a time, with the tracker reached through a module name so tests can stand in for it. All video logic lives in three new files; the level 1 files only gain branch points and small defaulted arguments.

**Tech Stack:** Python 3.12, NiceGUI 4.2 (`ui.upload`, `ui.range`, `ui.toggle`, `run.io_bound`, `background_tasks`), the existing `easybite.video` modules, pytest with NiceGUI's simulated `user`.

**Spec:** `docs/superpowers/specs/2026-12-20-video-tracked-motion-design.md`, section 5.12 ("The interface"), read together with its "Final notes" (what was built differently) and section 1's anti-goals. `docs/video.md` describes the commands this plan mirrors.

## Decisions this plan makes beyond section 5.12

The owner should read these; each is a choice the spec leaves open or that the build made necessary.

1. **Landmarks files open too.** "Open a track file" also takes a landmarks file (what `easybite track` writes beside its output). It asks for height and arm and is fitted in the background, with no GPU. Why: the track command's refusals tell the user to track the landmarks again; the page must offer that remedy.
2. **Start and end.** The clip dialog has two optional fields, start and end in seconds, because the refusal sentences tell the user to trim with `--start` and `--end`.
3. **Two downloads in the Video group:** the track file (so two minutes of tracking are not lost with the page) and, when the tracker ran, its landmarks.
4. **Warnings column.** It shows how many warnings a pose has; the sentences are in the opened row with the reason and both sets of numbers.
5. **Dragging a marker** finds the bite again and, if the results shown are a video run's and nothing is running, starts the same kind of run again (a video score or search takes seconds).
6. **Not offered in video mode:** "Export reference file", the ghost pose, and "edit values" (video settings stay a command-line matter in this version, as `--export-reference` is refused with `--track`).
7. **Whose it is.** The setup, a loaded track included, belongs to the page, as today. The tracking job belongs to the server, as the run does: a page opened during tracking shows its progress and opens its track when it finishes.
8. **Which movement plays.** A watched row plays its adjusted movement first (the one its status and its holder's replay are about); the caption always names which one is playing.
9. **Cancel.** A cancelled video search gives no rows (the video search returns nothing when cancelled), and the page says so.
10. **Before any run,** a loaded track is drawn as its recorded movement, paused at the mouth instant, with the utensil at the typed pose.
11. **Missing model files** are reported when "Track" is pressed, with the tracker's own sentence ("Run 'easybite track-setup'"), not by a standing notice: checking earlier would load the tracker's module into the page. A missing `video` extra is a standing notice, as 5.12 says.

## Global Constraints

- **Level 1 unchanged.** With no track loaded and no video run shown, the page behaves exactly as before. Every existing test in `tests/test_gui_*.py` passes without being edited (new tests are added; existing ones are not changed). `holder_zip(holder, replay)` gives the same bytes as before.
- **No heavy imports.** Importing `easybite.gui.app` imports none of `torch`, `cv2`, `rtmlib`, `onnxruntime`, with or without the `video` extra installed. Opening a track or landmarks file, scoring, searching and generating a holder work without the extra. Check: `uv run python -c "import sys, easybite.gui.app; print([m for m in ('torch','cv2','rtmlib','onnxruntime') if m in sys.modules])"` prints `[]`.
- **Anti-goals (spec section 1).** An adjusted movement is never passed off as the recorded one: wherever a movement is played or replayed, the page names which. Millimetres are not claimed for the person: `video.report.CLAIMS` is shown with every video result. Weak tracking is never hidden: `video.track.tracking_warnings` is shown once with every video result and with every holder. Footage does not leave the computer: an uploaded clip is kept only in the server's temporary folder, is deleted when its tracking ends (finished, refused or cancelled), and the folder is removed when the server stops.
- **The command line's sentences.** Every sentence the video modules already have (`FEASIBLE`, `CLAIMS`, `SEARCH_NOTE`, `REPLAY_ADJUSTED`, `REJECTED_NO_REPLAY`, `NEEDS_EXTRA`, `NOTHING_CLEARS_THE_HAND`, the refusals) is imported and shown as it is, never retyped. Numbers on the page come from the same functions the terminal table uses.
- **One model, one user.** A model a page draws is never the one a thread works on. A run thread and a holder thread each work on a `Prepared` no page draws from.
- **No new numbers in `defaults.toml`.** The upload limit and drawing sizes are code constants, as `MAX_UPLOAD_BYTES` and `DOT_RADIUS_M` are.
- **Not to be done by anyone running this plan:** `easybite track-setup`, any model download, accepting a licence, using a Hugging Face login, changing or committing anything under `external/`, `models/` or `results/`. Tracking from the page is tested with a stand-in tracker.
- **Tests.** Each task runs `uv run pytest tests/test_gui_*.py tests/test_video_*.py tests/test_holder_output.py tests/test_holder_replay.py -q` before its commit. The whole suite (`uv run pytest -q`, about 23 minutes) runs once, in Task 9.
- **Words.** Headings in capitals as the setup column has them; buttons in sentence case; plain sentences; no "level 1" or "stage 2" on the page.

## Review Focus

1. **A file that is not a track** (a level 1 `result.json`, text named `.json`, a track of another format): `read_track`'s sentence appears under the Video group, the page stays in level 1 mode, and a good file opened next works. (Task 4)
2. **A left-arm track:** the body, the scoop marker and the band are drawn mirrored, and the read-only arm shows "left". (Tasks 3, 4)
3. **Markers dragged to a refused place** (load inside or after the mouth window; mouth at the clip's first instant): the refusal's sentence appears under the time line, the drawing stays as it was, and "Score this pose" answers "Fix the setup first: …". (Task 6)
4. **A typed pose that passes through the hand:** its row has no numbers and cannot be watched, its reason is shown, "Save report" still gives the three files, and its holder is built without a replay and says `REJECTED_NO_REPLAY`. (Tasks 5, 7)
5. **Leaving video mode with video results on the screen:** after "Clear video" the video rows can still be watched (they use the run's own setup), the setup shows its own values again, and a level 1 run started next shows level 1's columns. (Task 5)

---

## File Structure

| File | Responsibility |
|---|---|
| Create `src/easybite/gui/video.py` | Plain functions and data for video mode, no NiceGUI: the video setup, the run it builds, rows, frames, files, holder |
| Create `src/easybite/gui/tracking.py` | The server's tracking job: one clip or landmarks file at a time, in a thread, with progress and cancel |
| Create `src/easybite/gui/videopanel.py` | The VIDEO group of the setup column (NiceGUI) |
| Create `src/easybite/gui/videopage.py` | What a page does in video mode (`VideoPage`), called from `_Page`'s branch points |
| Modify `src/easybite/gui/state.py` | `RunState.video`, `RunState.progress_words`, `HolderState.notes`, `holder_lines` |
| Modify `src/easybite/gui/scene3d.py` | no dish groups for a scene without a dish; the scoop marker; playback start position, variant switch |
| Modify `src/easybite/gui/panels.py` | the VIDEO group's place under CONDITIONS; `lock` |
| Modify `src/easybite/gui/results.py` | a video run's columns, rows, progress words, hidden actions |
| Modify `src/easybite/gui/app.py` | `Runs.start_video` and its work; `Tracking` on the server; `_Page`'s branch points |
| Modify `src/easybite/video/report.py` | public `COLUMNS`, `row_cells`, `pose_lines` |
| Modify `src/easybite/holder/output.py` | `holder_zip(..., video=None)` |
| Tests | `tests/test_gui_video_state.py`, `tests/test_gui_video_page.py`, `tests/test_gui_tracking.py`; additions to `tests/test_gui_scene.py`, `tests/video_fixtures.py`, `tests/conftest.py` |
| Docs | `docs/video.md`, `docs/files.md`, `README.md`, the spec's final notes |

Names used across tasks are fixed in each task's **Interfaces** block.

---

### Task 1: The video setup and the run it builds

**Files:**
- Create: `src/easybite/gui/video.py`
- Modify: `src/easybite/gui/state.py` (`RunState`, `HolderState`)
- Modify: `tests/video_fixtures.py`
- Test: `tests/test_gui_video_state.py`

**Interfaces:**
- Consumes: `video.run.tracked_prepared(track, *, utensil, hand_posture, overrides, check_hand, mouth_time_s, load_time_s) -> Prepared`; `video.io.read_track(path) -> Track`; `gui.state.FieldError`, `GuiState`, `_check_utensil`, `_UNSAFE`, `MAX_NAME_CHARS`.
- Produces, in `gui/video.py`:
  - `MAX_CLIP_BYTES = 150_000_000`; `CLIP_TYPES = (".mp4", ".mov")`; `TRACK_TYPES = (".json",)`; `HAND_POSTURES = {"clip": "From the clip", "default": "Default"}`
  - `@dataclass class VideoSetup: track: Track | None = None; track_path: Path | None = None; hand_posture: str = "clip"; mouth_time_s: float | None = None; load_time_s: float | None = None`
  - `@dataclass(frozen=True) class VideoRun: prepared: Prepared; track_path: Path; hand_posture: str; mouth_time_s: float | None; load_time_s: float | None`
  - `@dataclass(frozen=True) class VideoProgress: done: int; total: int; words: str`
  - `@dataclass(frozen=True) class Timeline: start_s: float; end_s: float; step_s: float; load_s: float; mouth_s: float`
  - `safe_name(filename: str, suffixes: tuple[str, ...], default: str) -> str`
  - `is_landmarks_file(path: Path) -> bool`
  - `open_track(path: Path) -> Track`
  - `video_prepared(setup: VideoSetup, state: GuiState) -> Prepared`
  - `video_run(setup: VideoSetup, state: GuiState) -> VideoRun`
  - `locked_values(prepared: Prepared) -> dict[str, object]`
  - `timeline(prepared: Prepared) -> Timeline`
- Produces, in `gui/state.py`: `RunState.video: object | None = None` (a `VideoRun`; typed loosely so `state.py` does not import `gui/video.py`), `RunState.progress_words: str = ""`, `HolderState.notes: dict | None = None`.
- Produces, in `tests/video_fixtures.py`: session fixture `synthetic_track_file` (the standard synthetic clip's track at 170 cm, right arm, written once to `synthetic-track.json`), `left_track_file` (the clip mirrored with `video.retarget.mirrored` and tracked as a left arm, as `tests/test_video_track.py` does), and `weak_track_file` (the synthetic track with `retarget.jump_frames` replaced by 3, written to a file, so that `tracking_warnings` gives `JUMPED.format(n=3)`).

- [ ] **Step 1: Write the failing tests**

```python
def test_a_video_setup_builds_the_command_lines_run(synthetic_track_file):
    setup = VideoSetup(track=open_track(synthetic_track_file), track_path=synthetic_track_file)
    ours = video_prepared(setup, GuiState())
    theirs = tracked_prepared(read_track(synthetic_track_file), utensil="spoon", hand_posture="clip", overrides=(),
                              check_hand=True, mouth_time_s=None, load_time_s=None)
    assert ours.cfg == theirs.cfg and np.array_equal(ours.p_palm, theirs.p_palm)

def test_the_setups_person_conditions_and_scene_do_not_reach_a_video_run(synthetic_track_file):
    state = GuiState(height_cm=150.0, ticked_conditions=["arthritis"], dishes=["bowl"], table_height_cm=60.0)
    # the run is the track's: 170 cm, healthy, no dish, the bite's table
    cfg = video_prepared(VideoSetup(track=open_track(synthetic_track_file)), state).cfg
    assert cfg.person.height_cm == 170.0 and cfg.conditions == ("healthy",) and cfg.scene.no_dish

def test_the_default_hand_posture_and_the_utensil_reach_the_run(synthetic_track_file): ...
    # hand_posture="default": no "hand_posture" key among cfg.overrides; state.utensil="fork": cfg.utensil == "fork"

def test_typed_instants_move_the_bite(synthetic_track_file): ...
    # mouth_time_s set 0.2 s later: prepared.track.bite.mouth_time_s differs from the kept one by about 0.2

def test_a_refused_instant_names_the_timeline(synthetic_track_file):
    with pytest.raises(FieldError) as e:
        video_prepared(VideoSetup(track=track, load_time_s=track.bite.mouth_time_s), GuiState())
    assert e.value.field == "timeline"

def test_a_missing_utensil_names_the_utensil(synthetic_track_file): ...        # field == "utensil", level 1's sentence
def test_any_other_refusal_names_the_video_group(...): ...                     # hand_posture="fist": field == "video"

def test_a_file_that_is_not_a_track_is_refused_with_read_tracks_sentence(tmp_path): ...
    # a level 1 result.json, b"hello" named x.json: FieldError, field "video", message == str of read_track's ConfigError

def test_a_landmarks_file_is_told_from_a_track(tmp_path, synthetic_track_file): ...
    # write_landmarks(...) -> is_landmarks_file True; the track file -> False; text -> False

def test_safe_name_keeps_no_part_of_a_path():
    assert safe_name("../../My clip (1).MOV", CLIP_TYPES, "clip") == "My_clip__1_.mov"
    with pytest.raises(ConfigError): safe_name("notes.txt", CLIP_TYPES, "clip")

def test_locked_values_are_the_tracks(synthetic_track_file): ...
    # {"height_cm": 170.0, "arm": "right", "seat_height_cm": ..., "table_height_cm": ..., "edge_distance_cm": ...}
    # table_height_cm == prepared.cfg.scene.table_height_cm

def test_the_timeline_spans_the_movement_and_holds_the_bites_instants(synthetic_track_file): ...
    # start_s, end_s == times[0], times[-1]; step_s == times[1] - times[0]; load_s, mouth_s == the bite's

def test_a_video_run_is_built_apart_from_the_setups_prepared(synthetic_track_file): ...
    # video_run(setup, state).prepared.sim is not video_prepared(setup, state).sim; run_files was checked
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/test_gui_video_state.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'easybite.gui.video'`

- [ ] **Step 3: Implement `gui/video.py` and the three new fields**

  - `video_prepared` checks the utensil as `to_config` does (`_check_utensil`), then calls `tracked_prepared` with `overrides=()` and `check_hand=True`. A `ConfigError` becomes a `FieldError` whose message is unchanged and whose field is `"timeline"` when the message names `--mouth-time` or `--load-time` or is one of `video.bite`'s refusals (`NO_BITE`, `NO_TIME_BEFORE_MOUTH`), else `"video"`.
  - `video_run` builds a fresh `Prepared` (never the one a page draws from), runs `evaluate.run_files(prepared.cfg)`, and requires `setup.track_path`.
  - `open_track` turns `read_track`'s `ConfigError` into a `FieldError` with field `"video"`.
  - `safe_name`: the name without its folder, its suffix lowercased and checked against `suffixes` (a `ConfigError` naming the allowed types otherwise), the stem cleaned as `_save_upload` cleans it.
  - `locked_values` reads `prepared.cfg.person` and `prepared.cfg.scene`.

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_gui_video_state.py tests/test_gui_state.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/easybite/gui/video.py src/easybite/gui/state.py tests/video_fixtures.py tests/test_gui_video_state.py
git commit -m "feat: the interface's video setup builds the command line's run"
```

---

### Task 2: A video run's rows, frames, files and holder, as plain functions

**Files:**
- Modify: `src/easybite/gui/video.py`
- Modify: `src/easybite/video/report.py` (`COLUMNS`, `row_cells`, `pose_lines`)
- Modify: `src/easybite/holder/output.py:holder_zip`
- Modify: `src/easybite/gui/state.py:holder_lines`
- Test: `tests/test_gui_video_state.py`, `tests/test_video_report.py`, `tests/test_holder_output.py`

**Interfaces:**
- Consumes: Task 1's `VideoRun`; `video.optimize.TrackedPoseResult` (`pose`, `status`, `reason`, `warnings`, `times_s`, `phases`, `Q_recorded`, `Q_adjusted`, `change`); `video.report.write_result`, `holder_notes`, `tracking_block`, `CLAIMS`, `SEARCH_NOTE`; `video.run.tracked_holder`; `video.optimize.prepare`; `gui.state.playback_times`, `holder_shape`, `holder_words`.
- Produces, in `video/report.py`:
  - `COLUMNS: tuple[tuple[str, str], ...]`, the keys `"pose", "mouth_gap", "carry_tilt", "change", "hand_clearance", "status"` paired with `HEADINGS` in order
  - `row_cells(label: str, r: TrackedPoseResult) -> dict[str, str]` (the cells of `_cells`, by key)
  - `pose_lines(label: str, r: TrackedPoseResult) -> list[str]` (the public name of `_pose_lines`; its callers updated)
- Produces, in `holder/output.py`: `holder_zip(holder: Holder, replay: Replay | None, video: Mapping | None = None) -> bytes`.
- Produces, in `gui/video.py`:
  - `VIDEO_COLUMNS: tuple[tuple[str, str], ...]` (`report.COLUMNS` with `("warnings", "warnings")` before `"status"`)
  - `VARIANTS = ("recorded", "adjusted")`; `CANCELLED = "The search was cancelled; a cancelled video search keeps no results."`
  - `video_playable(r: TrackedPoseResult) -> bool`
  - `video_first_to_watch(rows: Sequence[tuple[str, TrackedPoseResult]]) -> str | None`
  - `default_variant(r: TrackedPoseResult) -> str`
  - `video_table_rows(rows) -> list[dict]`
  - `movement_frames(sim: SimModel, times_s: np.ndarray, Q: np.ndarray, phases: Sequence[str], fps: int = PLAYBACK_FPS) -> tuple[list[dict], list[float], list[str]]`
  - `video_frames(sim: SimModel, r: TrackedPoseResult, variant: str) -> tuple[list[dict], list[float], list[str]]`
  - `variant_title(label: str, r: TrackedPoseResult, variant: str) -> str`
  - `video_notes(run: VideoRun, searched: bool) -> list[str]`
  - `video_report_files(run: VideoRun, rows, searched: bool) -> dict[str, bytes]`
  - `video_generate(run: VideoRun, pose: Pose, request: HolderRequest) -> tuple[Holder, Replay | None, object, dict]` (holder, replay, the mesh to draw, the notes)
- Produces, in `gui/state.py`: `holder_lines(hs)` puts `hs.notes["replay_line"]` (when there is one) directly after the replay's own sentence, or last when there was no replay.

- [ ] **Step 1: Write the failing tests**

Fixtures for this module: `searched` (the real `video.search.search` on the synthetic track, baseline `Pose(0, 0, 0, 0, 0, 0)`, which passes through the hand, once per module) and `run` (a `VideoRun` on that track).

```python
def test_row_cells_are_the_terminal_tables_cells(searched):                  # tests/test_video_report.py
    for label, r in tracked_rows(searched):
        assert list(row_cells(label, r).values()) == _cells(label, r)
    assert [h for _, h in COLUMNS] == list(HEADINGS)

def test_the_pages_rows_hold_the_terminals_numbers(searched):
    rows = video_table_rows(tracked_rows(searched))
    for row, (label, r) in zip(rows, tracked_rows(searched)):
        assert {k: row[k] for k, _ in COLUMNS} == row_cells(label, r)
        assert row["warnings"] == (str(len(r.warnings)) if r.warnings else "")
        assert row["playable"] is (r.status != "rejected") and row["exportable"] is False and row["points"] == []
        assert row["lines"][0] == r.reason and all(w in row["lines"] for w in r.warnings)

def test_a_rejected_pose_has_no_numbers_and_cannot_be_watched(searched): ...
    # the baseline's row: mouth_gap == "", playable False; video_first_to_watch skips it

def test_the_first_to_watch_is_the_first_feasible_else_the_first_playable(): ...

def test_frames_are_in_clip_time_at_the_playback_rate(run, searched):
    r = searched.shortlist[0]
    frames, times, phases = video_frames(run.prepared.sim, r, "adjusted")
    assert times[0] == pytest.approx(r.times_s[0]) and times[-1] == pytest.approx(r.times_s[-1])
    assert np.allclose(np.diff(times)[:-1], 1 / PLAYBACK_FPS) and len(frames) == len(times) == len(phases)
    assert phases[0] == r.phases[0] and set(phases) <= set(r.phases)

def test_the_two_variants_differ_where_the_movement_was_changed(run, searched): ...
    # recorded and adjusted frames differ at some instant for a pose whose change.max_deg > 0

def test_a_variant_without_a_movement_is_a_value_error(run, searched): ...   # the rejected baseline, "adjusted"

def test_the_title_names_the_movement_and_its_change(searched):
    r = searched.shortlist[0]
    assert variant_title("A", r, "recorded") == "A, recorded movement"
    assert variant_title("A", r, "adjusted") == f"A, adjusted movement (changed by {r.change.rms_deg:.1f} degrees RMS)"

def test_the_notes_are_the_tracking_warnings_the_search_note_and_the_claims(run): ...
    # video_notes(run, True) == [*tracking_warnings(...), SEARCH_NOTE, *CLAIMS]; without searched: no SEARCH_NOTE

def test_the_report_files_are_the_command_lines_three(run, searched, tmp_path):
    files = video_report_files(run, tracked_rows(searched), searched=True)
    paths = write_result(tmp_path, run.prepared, tracked_rows(searched), track_path=run.track_path,
                         hand_posture="clip", mouth_time_s=None, load_time_s=None, searched=True)
    assert files == {p.name: p.read_bytes() for p in paths}

def test_a_holder_is_generated_on_its_own_model_and_says_which_movement_was_replayed(run): ...
    # video_generate(run, KNOWN_POSE, HolderRequest()): notes["replay_line"] is REPLAY_ADJUSTED filled in;
    # run.prepared.sim's pose is unchanged afterwards (the work used a model of its own)

def test_holder_lines_put_the_replay_line_after_the_replays_sentence(): ...
    # hits: [replay.reason, replay_line, holder.reason, *warnings]; clear: [holder.reason, *warnings, replay.reason, replay_line]
    # no replay, notes with REJECTED_NO_REPLAY: [holder.reason, *warnings, REJECTED_NO_REPLAY]; notes None: as before

def test_a_video_holders_zip_holds_the_video_readme(run):                    # tests/test_holder_output.py
    holder, replay, _, notes = video_generate(run, KNOWN_POSE, HolderRequest())
    names = zipfile.ZipFile(io.BytesIO(holder_zip(holder, replay, notes))).namelist()
    # the same file names and bytes as write_holder(folder, holder, replay, notes)

def test_a_level_1_holders_zip_is_unchanged(...): ...                        # holder_zip(h, r) == holder_zip(h, r, None)
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/test_gui_video_state.py tests/test_video_report.py tests/test_holder_output.py -q`
Expected: FAIL, `ImportError` for the new names

- [ ] **Step 3: Implement**

  - `movement_frames`: the instants are `times_s[0] + playback_times(times_s[-1] - times_s[0], fps)`; each joint angle is interpolated linearly between grid instants; an instant's phase is that of the last grid instant at or before it.
  - `video_frames` raises `ValueError` when the variant has no movement (`Q_adjusted is None`, or a rejected pose).
  - `default_variant`: `"adjusted"` when the pose has an adjusted movement, else `"recorded"`.
  - `video_table_rows` keeps the order given (the search's own ranking); `pose_words` is level 1's exact `report.pose_words(r.pose)`; `lines` is the reason, then `pose_lines`' recorded, adjusted and change lines and the warnings, without their leading spaces and dashes.
  - `video_generate` works on `prepare(run.prepared.track, run.prepared.cfg)`, never on `run.prepared`; `track_name` is `run.track_path.name`.
  - `video_report_files` writes with `write_result` into a temporary folder.

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_gui_video_state.py tests/test_video_report.py tests/test_holder_output.py tests/test_gui_state.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git commit -am "feat: a video run's rows, frames, files and holder for the interface"
```

---

### Task 3: The 3D view and the playback for a recorded movement

**Files:**
- Modify: `src/easybite/gui/scene3d.py`
- Test: `tests/test_gui_scene.py` (new tests only)

**Interfaces:**
- Produces:
  - `SceneView.rebuild` draws no dish group for a model whose `setup.no_dish` is true (today it asks such a model for its dish and fails).
  - `MARKER_RADIUS_M = 0.008`, `MARKER_COLOUR = "#1565c0"`, `MARKER_NAME = "scoop point"`
  - `SceneView.show_marker(position_m: Sequence[float] | None) -> None`: one small sphere at a world position, mirrored for a left arm (`view_transform`), kept across rebuilds as the holder shape is; `None` removes it.
  - `Playback.__init__(view, on_point_chosen, on_variant_chosen: Callable[[str], None] | None = None)`
  - `Playback.load(title, frames, times, phases, scoop, ghost=None, pose="", start_at: int = 0, autoplay: bool = True)`
  - `Playback.variants(options: dict[str, str] | None, chosen: str | None = None) -> None`: a `ui.toggle` in the controls row, hidden unless options are given; choosing one calls `on_variant_chosen`.
  - `Playback.choices({}, 0)` hides the tested-point menu; `Playback.idle()` hides the variant toggle too.

- [ ] **Step 1: Write the failing tests**

```python
async def test_a_scene_without_a_dish_is_drawn_without_one(user):
    # SceneView.rebuild(build(replace(cfg, scene=SceneSetup(no_dish=True))), "right") raises nothing;
    # no object named "plate" or "bowl"; the table is drawn

async def test_the_scoop_marker_is_drawn_where_it_is_put_and_survives_a_rebuild(user): ...
    # show_marker((0.4, -0.1, 0.8)) -> one object named MARKER_NAME at that position; after rebuild with another model: still one
    # show_marker(None) -> none

async def test_the_scoop_marker_is_mirrored_for_a_left_arm(user): ...          # y is negated when arm == "left"

async def test_playback_can_start_paused_at_a_frame(user): ...
    # load(..., start_at=7, autoplay=False): not playing, slider.value == 7, caption shows times[7]

async def test_the_variant_switch_is_hidden_until_given_and_reports_the_choice(user): ...
    # variants({"recorded": "recorded", "adjusted": "adjusted"}, "adjusted") shows the toggle;
    # setting it to "recorded" calls on_variant_chosen("recorded"); variants(None) and idle() hide it

async def test_no_tested_points_hides_the_menu(user): ...                      # choices({}, 0): points not visible
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/test_gui_scene.py -q -k "without_a_dish or marker or paused or variant or no_tested"`
Expected: FAIL (`AttributeError: show_marker`, and the no-dish rebuild raising)

- [ ] **Step 3: Implement the changes in `scene3d.py`**

  The defaults keep every existing call as it is. Setting the toggle from `variants(...)` itself does not call `on_variant_chosen` (the `_quiet` pattern the class already uses).

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_gui_scene.py tests/test_gui_run.py -q`
Expected: PASS, every existing test included

- [ ] **Step 5: Commit**

```bash
git commit -am "feat: the 3D view draws a scene without a dish and a scoop marker; playback can start paused and switch movements"
```

---

### Task 4: The VIDEO group: open a track file, video mode, clear

**Files:**
- Create: `src/easybite/gui/videopanel.py`, `src/easybite/gui/videopage.py`
- Modify: `src/easybite/gui/panels.py` (the group's place; `lock`), `src/easybite/gui/app.py` (`_Page.__init__`, `refresh`, `play`)
- Modify: `tests/conftest.py` (`open_track_file`)
- Test: `tests/test_gui_video_page.py`

**Interfaces:**
- Consumes: Tasks 1 to 3.
- Produces, in `gui/videopanel.py`:
  - constants `HEADING = "VIDEO"`, `OPEN_TRACK = "Open a track file"`, `CLEAR_VIDEO = "Clear video"`, `BADGE = "VIDEO MODE"`, `HAND_POSTURE = "Hand posture"`, `TRACK_FILE_UPLOAD = "video-track-upload"` (a marker, for tests)
  - `class VideoGroup: __init__(self, setup: VideoSetup, *, on_change: Callable[[], None], on_track_file: Callable[[Path], None], on_clear: Callable[[], None])`, with `render(prepared: Prepared | None) -> None` (badge, file name, hand posture selection and Clear shown only with a track), `show_error(message: str) -> None`, `clear_error() -> None`
- Produces, in `gui/panels.py`:
  - `SetupPanel.__init__(..., video: Callable[[], None] | None = None)`: called where the VIDEO group goes, directly after the CONDITIONS group, to build it
  - `SetupPanel.lock(values: dict[str, object] | None) -> None`: with values, the PERSON, CONDITIONS and DISH groups (the table and chair numbers included) are disabled and show the values given (`height_cm`, `arm`, `seat_height_cm`, `table_height_cm`, `edge_distance_cm`), no condition and no dish ticked, "edit values" closed, the scoop tick boxes hidden; with `None`, they are enabled and show the `GuiState`'s own values again. `GuiState` itself is never changed by `lock`.
- Produces, in `gui/videopage.py`:
  - `IDLE_VIDEO_CAPTION = "The recorded movement with the utensil at the typed pose: not a result."`
  - `class VideoPage: __init__(self, page)`, with `setup: VideoSetup`, `prepared: Prepared | None`, `active -> bool` (a track is loaded), `open(path: Path) -> None`, `clear() -> None`, `refresh() -> bool`
- Produces, in `tests/conftest.py`: `async def open_track_file(user, path: Path) -> None` (the upload marked `TRACK_FILE_UPLOAD` given `SmallFileUpload(path.name, "application/json", path.read_bytes())`, as the clip upload tests do).
- `_Page.refresh()` begins `if self.video.active: return self.video.refresh()`; the level 1 path first calls `self.panel.lock(None)` and `self.view.show_marker(None)`. `_Page.play()` (level 1) calls `self.view.show_marker(None)`.

- [ ] **Step 1: Write the failing tests**

```python
async def test_the_video_group_is_under_conditions_and_the_page_starts_in_level_1_mode(user):
    await user.open("/")
    await user.should_see(HEADING); await user.should_see(OPEN_TRACK); await user.should_not_see(BADGE)

async def test_opening_a_track_file_enters_video_mode(user, synthetic_track_file):
    await user.open("/"); await open_track_file(user, synthetic_track_file)
    await user.should_see(BADGE); await user.should_see("synthetic-track.json"); await user.should_see(IDLE_VIDEO_CAPTION)
    # Height shows 170 and is disabled; no dish is drawn; one scoop marker object, at the bite's scoop point;
    # the playback is paused at the frame nearest the mouth instant

async def test_the_locked_groups_show_the_track_and_come_back_on_clear(user, synthetic_track_file):
    # set Height to 150 and tick bowl first; open the track: Height shows 170, disabled; bowl unticked, disabled;
    # the table height shows the bite's; click CLEAR_VIDEO: Height 150, enabled; bowl ticked; no badge; no marker; a dish is drawn

async def test_the_hand_posture_selection_changes_the_hand_and_the_band(user, synthetic_track_file):
    # "From the clip" selected at first; choosing "Default": the page's model has level 1's default fingers
    # (page.cfg.overrides holds no "hand_posture"), and the band is placed again (its key changed)

async def test_the_utensil_and_the_pose_still_follow_the_setup(user, synthetic_track_file): ...
    # choose "fork": the model drawn holds the fork; set "tilt up" to 30: the utensil is redrawn at that pose

async def test_a_file_that_is_not_a_track_says_why_and_the_page_stays_as_it_was(user, tmp_path, synthetic_track_file):
    # Review Focus 1: a level 1 result.json, then text named x.json: read_track's sentence under the group, no badge;
    # then the good file: badge, and the message is gone

async def test_a_left_arm_track_is_drawn_mirrored(user, left_track_file):       # Review Focus 2
    # arm shows "left", disabled; the marker's y is the negated scoop point's y

async def test_the_setup_is_the_pages_own(user, synthetic_track_file): ...
    # a second page opened afterwards has no badge (a setup is a page's, as today)
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/test_gui_video_page.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'easybite.gui.videopanel'`

- [ ] **Step 3: Implement**

  - `VideoGroup` builds the heading, the "Open a track file" upload (`ui.upload`, `accept=.json`, at most `MAX_UPLOAD_BYTES`, marked `TRACK_FILE_UPLOAD`), a message label, and the part shown only with a track: the badge, the file's name, a `ui.radio` of `HAND_POSTURES` labelled `HAND_POSTURE`, and "Clear video". The uploaded bytes are written under `safe_name(...)` in a new folder inside the server's temporary folder (made here with `tempfile.mkdtemp(prefix="easybite-video-")` and removed at exit as `scene3d.mesh_folder` is; Task 8 moves its ownership to `Tracking`), and the path is handed to `on_track_file`.
  - `VideoPage.open(path)`: `open_track(path)`; on a `FieldError`, the group shows the message and nothing else changes; otherwise a fresh `VideoSetup` with the track and its path, then `page.refresh()`. A landmarks file (`is_landmarks_file`) is refused here with "This is a landmarks file, not a whole track: track it with 'easybite track' first." until Task 8 replaces that with the fitting job.
  - `VideoPage.refresh()`: `video_prepared(setup, state)`; a `FieldError` with field `"utensil"` goes to `panel.show_error`, any other to the group; on success: set the pose on the model, `page.cfg, page.sim = prepared.cfg, prepared.sim`, `panel.lock(locked_values(prepared))`, `view.rebuild`, `view.show_dish({})`, `view.show_points([])`, `view.show_marker(prepared.track.bite.scoop_point_m)`, the playback loaded with `movement_frames` of the recorded movement (`retarget.times_s`, `retarget.Q`, `bite.phases`) titled `IDLE_VIDEO_CAPTION`, `autoplay=False`, `start_at` the frame nearest the mouth instant, no tested-point menu, no variant toggle; then `page.update_band()`.
  - `VideoPage.clear()`: a fresh `VideoSetup`, then `page.refresh()` (the level 1 path).

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_gui_video_page.py tests/test_gui_scene.py tests/test_gui_run.py tests/test_gui_results.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A src/easybite/gui tests
git commit -m "feat: the interface opens a track file and shows the recorded bite in video mode"
```

---

### Task 5: Score and search a track from the page; the results, the watching, the report

**Files:**
- Modify: `src/easybite/gui/app.py` (`Runs`, `_Page.start`, `_render`, `_notes`, `watch`, `play`, `_report`), `src/easybite/gui/videopage.py`, `src/easybite/gui/results.py`
- Test: `tests/test_gui_video_page.py`, `tests/test_gui_results.py` (new tests only)

**Interfaces:**
- Consumes: Tasks 1 to 4; `video.optimize.score_pose(prepared, pose)`; `video.search.search(prepared, *, baseline, progress, cancel) -> TrackedSearchResult | None` with `progress(done, total, words)`; `video.report.tracked_rows`.
- Produces, in `gui/app.py`:
  - module functions `_video_score(run: VideoRun, pose: Pose) -> TrackedPoseResult` and `_video_search(run: VideoRun, pose: Pose, progress, cancel) -> TrackedSearchResult | None`, reaching `score_pose` and the video `search` through this module's names (`score_pose`, `tracked_search`) so a test can put stand-ins there
  - `Runs.start_video(kind: str, run: VideoRun, pose: Pose) -> tuple[bool, str]`: as `start`, with `RunState(..., cfg=run.prepared.cfg, video=run)`
  - `Runs.drain` takes `VideoProgress` items too: `state.progress = (done, total)`, `state.progress_words = words`
  - `Runs._finish` for a video run: a search's rows are `tracked_rows(result)` and its caveat `result.message`; a cancelled search (`None`) gives no rows and the message `CANCELLED`; a score gives `[(YOUR_POSE, result)]`; `watching` is `video_first_to_watch(rows)`; `extra` stays `None`
- Produces, in `gui/videopage.py`: `VideoPage.start(kind: str) -> None`, `VideoPage.play() -> None`, `VideoPage.variant: str`, `SEARCH_HINT_VIDEO = "A video search takes seconds to a few minutes. Cancel keeps nothing."`
- Produces, in `gui/results.py`: `ResultsPanel.render` draws a run whose `run.video` is set with `VIDEO_COLUMNS` (not sortable) and `video_table_rows`; `tick` shows `f"Step {done} of {total}: {words} · {elapsed} elapsed"` for a video search; "Export reference file" and the ghost choice are hidden for a video run and shown again for a level 1 run. The opened row lists `props.row.lines`, one per line, under the pose's numbers (a level 1 row has none).
- Branch points in `_Page`: `start` (`if self.video.active: return self.video.start(kind)`); `watch` (playable by `video_playable` for a video run; no tested point); `play` (`if run_state.video is not None: return self.video.play()`); `_notes` (`video_notes(run_state.video, run_state.kind == "search")`); `_report` (`video_report_files`); `_reference` refuses a video run.

- [ ] **Step 1: Write the failing tests**

```python
async def test_scoring_a_track_shows_the_command_lines_numbers(user, synthetic_track_file):
    # open the track, type KNOWN_POSE into the POSE fields, click "Score this pose", wait for the run to end
    # the table's columns are VIDEO_COLUMNS' headings; its one row's cells == row_cells(YOUR_POSE, score_pose(theirs, KNOWN_POSE))
    # where `theirs` is tracked_prepared(...) of the same file: the screen equals `easybite score --track`

async def test_a_video_result_carries_its_claims_and_tracking_warnings(user, synthetic_track_file, weak_track_file): ...
    # every sentence of CLAIMS is on the page; with weak_track_file, JUMPED.format(n=3) is on the page exactly once

async def test_a_search_lists_the_short_list_and_plays_the_first_feasible_pose(user, synthetic_track_file):
    # click "Search for best poses": progress text starts "Step "; then rows A, B, … and "your pose";
    # SEARCH_NOTE is on the page; the caption starts variant_title(label, r, "adjusted")

async def test_the_switch_plays_the_recorded_movement_and_says_so(user, synthetic_track_file): ...
    # after a score: the toggle shows "adjusted"; choose "recorded": caption starts "your pose, recorded movement";
    # the frames drawn are video_frames(..., "recorded")

async def test_an_opened_row_gives_the_reason_both_sets_of_numbers_and_the_warnings(user, synthetic_track_file): ...
async def test_use_this_pose_copies_a_video_rows_pose(user, synthetic_track_file): ...

async def test_a_pose_through_the_hand_is_shown_without_numbers(user, synthetic_track_file):     # Review Focus 4
    # score Pose(0, 0, 0, 0, 0, 0): status "rejected", empty number cells, its reason shown, nothing plays,
    # and "Save report" still gives result.json, report.html and track.json

async def test_save_report_gives_the_three_files_the_command_line_writes(user, synthetic_track_file, downloaded):
    # names == ["result.json", "report.html", "track.json"]; bytes == write_result(...) for the same rows;
    # pose_from_video_result(folder / "result.json", "your pose") reads them back

async def test_export_and_the_ghost_are_not_offered_for_a_video_run(user, synthetic_track_file): ...

async def test_cancelling_a_video_search_says_it_keeps_nothing(user, synthetic_track_file, monkeypatch):
    # a stand-in at gui_app.tracked_search waits for the cancel event and returns None: CANCELLED is shown, no rows

async def test_a_second_start_is_refused_while_a_video_run_is_in_progress(user, synthetic_track_file, monkeypatch): ...

async def test_video_results_stay_watchable_after_clear_video_and_level_1_columns_return(user, synthetic_track_file, stand_ins):
    # Review Focus 5: score the track; click CLEAR_VIDEO; the video row still plays (caption names the adjusted movement);
    # the setup shows its own height again; score a level 1 pose (stand_ins): the columns are report.COLUMNS' headings,
    # the export button is shown again

async def test_a_page_opened_during_a_video_run_shows_it(user, synthetic_track_file, monkeypatch): ...
```

(`stand_ins` and `downloaded`-style fixtures are those of `tests/test_gui_run.py`; move the ones needed into `tests/conftest.py` rather than copying them.)

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/test_gui_video_page.py -q`
Expected: the new tests FAIL (the score starts a level 1 run of the video model and its results are not video rows)

- [ ] **Step 3: Implement**

  - `VideoPage.start(kind)`: `video_run(setup, state)` (a mistake is shown as `_Page.start` shows one, "Fix the setup first: …"), then `runs.start_video(kind, run, run_pose(state.pose))`.
  - `VideoPage.play()`: the run's own model (`page._model(run_state.cfg)`, a model built for the page, not `run.prepared.sim`) with the watched pose set; `view.rebuild`, no dish, no dots, the marker at the run's scoop point (`run_state.video.prepared.track.bite.scoop_point_m`); a row that cannot be played shows `playback.nothing(label, r.reason, pose_words(r.pose))`; otherwise `playback.load(variant_title(...), *video_frames(...), scoop="", pose=pose_words(r.pose))` with the variant toggle offering the movements the pose has. Watching another row starts at `default_variant(r)`.
  - The search hint under the buttons reads `SEARCH_HINT_VIDEO` in video mode and level 1's hint otherwise.
  - A video search's thread puts `VideoProgress` on the run's queue; nothing else of the page is touched from the thread.

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_gui_*.py -q`
Expected: PASS, every existing test included

- [ ] **Step 5: Commit**

```bash
git commit -am "feat: score and search a track from the page, watch the recorded and the adjusted movement, save the report"
```

---

### Task 6: The time line with its two markers

**Files:**
- Modify: `src/easybite/gui/videopanel.py`, `src/easybite/gui/videopage.py`
- Test: `tests/test_gui_video_page.py`

**Interfaces:**
- Consumes: Task 1's `Timeline`, `timeline(prepared)`; Task 5's `VideoPage.start`.
- Produces, in `gui/videopanel.py`: `TIMELINE = "video-timeline"` (marker), `RESET_INSTANTS = "Use the clip's own instants"`; `VideoGroup.render(prepared)` also draws the time line: a `ui.range` from `start_s` to `end_s` in steps of `step_s`, its lower thumb the load instant and its upper thumb the mouth instant, each labelled ("load 1.27 s", "mouth 4.77 s"), with a message label under it; releasing a thumb writes `setup.load_time_s` and `setup.mouth_time_s` and calls `on_change`; the reset button sets both to `None`. `VideoGroup.show_timeline_error(message: str) -> None`.
- Produces, in `gui/videopage.py`: after a marker change that the setup accepts, when the server's run shown is a finished video run with rows whose `track_path` is this page's and no run is in progress, the same kind of run is started again (`self.start(run_state.kind)`).

- [ ] **Step 1: Write the failing tests**

```python
async def test_the_time_line_shows_the_clips_length_and_the_bites_two_instants(user, synthetic_track_file):
    # the range's min, max == the movement's first and last instant; its value == {"min": bite.load_time_s, "max": bite.mouth_time_s}

async def test_moving_the_mouth_marker_finds_the_bite_again(user, synthetic_track_file):
    # set the range's max 0.2 s later and release: the page's prepared bite's mouth instant is the nearest grid instant;
    # the table shown in the locked group and the scoop marker are the new bite's; the idle view is paused at the new mouth instant

async def test_moving_a_marker_runs_the_shown_score_again(user, synthetic_track_file):
    # after a score, move the load marker: a new run starts by itself and its row is that of the new bite
    # (equal to score_pose on tracked_prepared(..., load_time_s=typed))

async def test_moving_a_marker_does_not_start_a_run_when_no_video_results_are_shown(user, synthetic_track_file): ...

async def test_a_refused_marker_says_why_and_nothing_is_redrawn(user, synthetic_track_file):       # Review Focus 3
    # load marker moved into the mouth window: the refusal's sentence under the time line; the marker object has not moved;
    # "Score this pose" answers "Fix the setup first: " + that sentence; RESET_INSTANTS clears the message and the bite is the track's own

async def test_the_mouth_marker_at_the_clips_first_instant_is_refused_with_its_sentence(user, synthetic_track_file): ...

async def test_saved_results_keep_the_typed_instants(user, synthetic_track_file, downloaded): ...
    # result.json's mouth_time_s / load_time_s are the typed ones, exactly; untyped ones are null
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/test_gui_video_page.py -q -k "time_line or marker or instants"`
Expected: FAIL (no element marked `TIMELINE`)

- [ ] **Step 3: Implement**

  The thumbs report on release (Quasar's `change` event), not on every step of a drag. A thumb that was not moved keeps its instant as it was (`None` stays `None`, so an untouched instant is still "the clip's own" in the saved result). The range's shown values always come from the prepared bite, so a typed instant shows as the grid instant it was moved to. `VideoPage.refresh` sends a `FieldError` with field `"timeline"` to `show_timeline_error`.

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_gui_video_page.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git commit -am "feat: the time line's load and mouth markers find the bite again and rerun the shown results"
```

---

### Task 7: Generate a holder for a video pose

**Files:**
- Modify: `src/easybite/gui/app.py` (`_Page.generate`, `_holder_files`), `src/easybite/gui/results.py` (`_show_holder_lines`)
- Test: `tests/test_gui_video_page.py`

**Interfaces:**
- Consumes: Task 2's `video_generate`, `HolderState.notes`, `holder_lines`, `holder_zip(..., video=)`.
- Produces: `_Page.generate` for a video run calls `video_generate(run_state.video, r.pose, request)` in a thread through the module name `_video_generate` and keeps the notes in `HolderState.notes`; `_holder_files` passes them to `holder_zip`. Under the buttons a video holder shows the pose's status and reason first, then `holder_lines(hs)`, then the tracking warnings as `tracking_block` gives them.

- [ ] **Step 1: Write the failing tests**

```python
async def test_a_video_holder_says_which_movement_was_replayed(user, synthetic_track_file):
    # score KNOWN_POSE, click "Generate holder for your pose": the page shows REPLAY_ADJUSTED filled in with the pose's change,
    # the holder's own sentence, and the replay's reason; the built holder is drawn on the hand during playback

async def test_the_downloaded_video_holder_is_the_command_lines(user, synthetic_track_file, downloaded, tmp_path):
    # the zip's files == write_holder(tmp_path, *tracked_holder(theirs, KNOWN_POSE, HolderRequest())[:2], notes) by name and bytes;
    # README.txt holds "To score it again on the track: easybite score --track synthetic-track.json"

async def test_a_rejected_poses_holder_is_built_without_a_replay(user, synthetic_track_file):     # Review Focus 4
    # score Pose(0, 0, 0, 0, 0, 0) (through the hand) and generate: REJECTED_NO_REPLAY is shown, no replay reason,
    # and the download is offered when the holder was built

async def test_generating_does_not_disturb_the_run_or_the_view(user, synthetic_track_file, monkeypatch):
    # a stand-in at gui_app._video_generate records the Prepared it would work on: video_generate is given the run,
    # and run.prepared.sim is never handed to tracked_holder (the real function builds its own)

async def test_the_holder_fields_and_the_runs_setup_are_used(user, synthetic_track_file): ...
    # untick "strap openings" then generate: the request has strap_openings False; change the hand posture selection after
    # the score and generate: the holder is for the run's hand posture (the run's setup, not the setup shown now)

async def test_a_new_run_or_another_watched_row_clears_a_video_holder(user, synthetic_track_file): ...
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/test_gui_video_page.py -q -k holder`
Expected: FAIL (level 1's `_generate` is given a `TrackedPoseResult` and fails on `pose_entry`)

- [ ] **Step 3: Implement the branch in `generate` and `_holder_files`, and the extra lines**

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_gui_video_page.py tests/test_gui_run.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git commit -am "feat: generate a holder for a video pose from the page, replayed on the adjusted movement and saying so"
```

---

### Task 8: Track a clip from the page

**Files:**
- Create: `src/easybite/gui/tracking.py`
- Modify: `src/easybite/gui/videopanel.py`, `src/easybite/gui/videopage.py`, `src/easybite/gui/app.py` (`run`, `_page`, `_Page.poll`)
- Test: `tests/test_gui_tracking.py`

**Interfaces:**
- Consumes: `video.backend.get_backend`, `models_dir`, `extra_installed`, `NEEDS_EXTRA`, `Cancelled`; `TrackerBackend.check_ready(models_dir)`, `track_video(path, *, sample_fps, start_s, end_s, progress, cancel)`; `video.track.make_track(raw, height_cm, arm, defaults)`, `frames_between`; `video.io.read_landmarks`, `write_landmarks`, `write_track`.
- Produces, in `gui/tracking.py`:
  - `FITTING = "Fitting the movement"`, `TRACKING_CANCELLED = "Tracking was cancelled."`, `TRACKING_IN_PROGRESS = "A clip is already being tracked. Cancel it or wait."`
  - `@dataclass class TrackJob: running: bool = False; stage: str = ""; progress: tuple[int, int] = (0, 0); words: str = ""; message: str = ""; name: str = ""; track_path: Path | None = None; landmarks_path: Path | None = None; serial: int = 0` (`stage` is `"tracking"` or `"fitting"`; `serial` goes up each time a job finishes with a track)
  - module functions `_track_clip(clip: Path, sample_fps: float, start_s, end_s, progress, cancel) -> RawTrack` and `_fit(raw: RawTrack, height_cm: float, arm: str) -> Track`, reached through this module's names
  - `class Tracking`, with `state: TrackJob`, `version: int`, `folder: Path` (the server's temporary folder for clips, tracks and landmarks), `new_folder() -> Path` (a fresh folder inside it, so a file keeps the user's own name), `start_clip(clip: Path, height_cm: float, arm: str, start_s: float | None, end_s: float | None) -> tuple[bool, str]`, `start_landmarks(path: Path, height_cm: float, arm: str, start_s: float | None, end_s: float | None) -> tuple[bool, str]`, `cancel() -> None`, `drain() -> None`, `async stop() -> None` (cancel, wait as `Runs.stop` waits, remove `folder`)
- Produces, in `gui/videopanel.py`: `UPLOAD_CLIP = "Upload a clip"`, `TRACK = "Track"`, `CANCEL_TRACKING = "Cancel tracking"`, `DOWNLOAD_TRACK = "Download track file"`, `DOWNLOAD_LANDMARKS = "Download the tracker's landmarks"`, `CLIP_FILE_UPLOAD = "video-clip-upload"`; `VideoGroup.__init__` gains `on_clip(path, height_cm, arm, start_s, end_s)`, `on_landmarks(path, height_cm, arm, start_s, end_s)`, `on_cancel_tracking`, `on_download_track`, `on_download_landmarks`; `VideoGroup.render_job(job: TrackJob) -> None`.
- `gui.app.run` makes one `Tracking` beside `Runs` and stops it on shutdown; `_Page.poll` drains it, calls `render_job` when its version changed, and opens `job.track_path` when `job.serial` is new to the page and the page has no track loaded.

- [ ] **Step 1: Write the failing tests**

The `tracker` fixture puts a stand-in at `tracking._track_clip`: it reports `progress(i, 5, f"Tracking frame {i} of 5")` for five frames, raises `Cancelled` when the cancel event is set, and returns `video_standins.standard_raw()`. `_fit` is the real one.

```python
async def test_without_the_extra_the_notice_gives_the_two_commands_and_a_track_file_still_opens(user, monkeypatch, synthetic_track_file):
    # backend.extra_installed -> False: NEEDS_EXTRA is on the page, UPLOAD_CLIP is disabled; open_track_file still enters video mode

async def test_a_clip_is_tracked_fitted_and_opened(user, tracker):
    # upload b"..." as "dinner.mp4" with Height 170, arm right; click TRACK: "Tracking frame" progress, then FITTING,
    # then the badge and "dinner.track.json"; the uploaded clip's file no longer exists; DOWNLOAD_TRACK gives a file read_track reads

async def test_height_is_asked_for_with_the_clip(user, tracker): ...            # TRACK without a height: HEIGHT_NEEDED's meaning, no job
async def test_start_and_end_reach_the_tracker(user, tracker): ...             # the stand-in is called with start_s=1.0, end_s=4.0
async def test_a_file_of_another_type_or_over_the_limit_is_refused(user): ...  # "notes.txt"; a size over MAX_CLIP_BYTES

async def test_cancel_stops_the_tracking_and_deletes_the_clip(user, tracker):
    # a stand-in that waits: click CANCEL_TRACKING: TRACKING_CANCELLED is shown, no badge, the clip's file is gone

async def test_a_refusal_after_tracking_keeps_the_landmarks(user, tracker, monkeypatch):
    # the stand-in returns the landmarks of a resting arm (video_standins.parts_of_resting_arm's clip): NO_BITE's sentence is shown,
    # DOWNLOAD_LANDMARKS gives a file read_landmarks reads, the clip's file is gone, no badge

async def test_missing_tracker_files_are_a_sentence_not_a_crash(user, monkeypatch): ...
    # _track_clip raises ConfigError("The tracker's files are missing …"): that sentence is shown, the page stays usable

async def test_a_landmarks_file_is_fitted_without_the_tracker(user, tmp_path):
    # a landmarks file opened through OPEN_TRACK asks for height and arm, then FITTING, then the badge; _track_clip is never called

async def test_one_clip_at_a_time(user, tracker): ...                           # a second start answers TRACKING_IN_PROGRESS
async def test_a_page_opened_during_tracking_shows_it_and_opens_its_track(user, tracker): ...
async def test_a_page_with_a_track_loaded_keeps_its_own_when_another_finishes(user, tracker, synthetic_track_file): ...
async def test_stopping_the_server_cancels_the_tracking_and_removes_its_folder(tracker, request): ...

def test_the_interface_imports_no_tracker():
    out = subprocess.run([sys.executable, "-c", "import sys, easybite.gui.app; "
                          "print([m for m in ('torch','cv2','rtmlib','onnxruntime') if m in sys.modules])"],
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/test_gui_tracking.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'easybite.gui.tracking'`

- [ ] **Step 3: Implement**

  - The clip upload: `ui.upload` with `accept=.mp4,.mov`, `max_file_size=MAX_CLIP_BYTES`, one file, saved with the upload's own `save(path)` (not read into memory) under `safe_name(...)` in `Tracking.new_folder()`. The dialog asks for the height (cm), the arm, and optionally start and end (s). Task 4's own temporary folder is replaced by `Tracking.new_folder()` for opened track files too.
  - `_track_clip`: `get_backend()`, `check_ready(models_dir())`, then `track_video` with the `[video] sample_fps` default. It is the only place the tracker is reached, and it is called only in the job's thread.
  - The job, in a thread (`run.io_bound`), with progress and outcome passed through a queue as `Runs` does: clip → landmarks → write the landmarks file (`<name>.landmarks.json`) → delete the clip → stage `"fitting"` → `_fit` → write the track file (`<name>.track.json`) → `track_path`, `serial + 1`. A `ConfigError` becomes `message` (the landmarks file stays offered); `Cancelled` becomes `TRACKING_CANCELLED`; any other failure becomes "Tracking failed: …" as a run's failure does. The clip is deleted on every path. "Cancel tracking" is offered only in the tracking stage.
  - `start_landmarks`: `read_landmarks`, `frames_between` when start or end is given, then the fitting half of the job.
  - Downloads give the files' bytes under their own names.

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/test_gui_tracking.py tests/test_gui_video_page.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A src/easybite/gui tests
git commit -m "feat: track a clip from the page in the background, with progress, cancel and the landmarks kept"
```

---

### Task 9: The documents, the test clip through the page, the whole suite

**Files:**
- Modify: `docs/video.md` (a section "In the interface"), `docs/files.md`, `README.md`, `docs/validation.md` ("Video: the interface on the test clip"), `docs/superpowers/specs/2026-12-20-video-tracked-motion-design.md` (final notes)
- Test: `tests/test_gui_video_page.py`

- [ ] **Step 1: Write the test of the real clip's landmarks through the page**

```python
@pytest.mark.slow
async def test_the_test_clips_landmarks_through_the_page(user):
    # tests/data/video/eating_test_landmarks.json opened as a landmarks file, Height 115, arm right; fitted; then "Search for best poses":
    # the rows' cells equal row_cells of video.search.search on tracked_prepared(make_track(read_landmarks(...), 115.0, "right", defaults), ...)
    # and every tracking warning of that track is on the page
```

- [ ] **Step 2: Run it**

Run: `uv run pytest tests/test_gui_video_page.py -q -m slow -k test_clips_landmarks`
Expected: PASS

- [ ] **Step 3: Write the documents**

  - `docs/video.md`, "In the interface": the VIDEO group step by step (upload a clip or open a file; what is read-only and why; the hand posture selection; the time line; score and search; the switch between the recorded and the adjusted movement; generating a holder; the three saved files and the two downloads), what is not offered there (settings, the reference file, `vith`), that a cancelled search keeps nothing, and that the clip is deleted from the temporary folder when tracking ends. Every quoted sentence and number is copied from the running page (Step 1's run on the test clip), not written by hand.
  - `docs/files.md`: the files the page gives in video mode are the command line's (name the functions' three and the holder zip with its video README).
  - `README.md`: one sentence under the interface's description and one under the video section.
  - `docs/validation.md`, "Video: the interface on the test clip": what Step 1's run showed (rows, statuses, time taken to fit and to search), and that tracking from the page was tested with a stand-in tracker only.
  - The spec's final notes: item 17 ("The interface (5.12) was not built") becomes what was built and the ten decisions listed at the top of this plan, each with its reason; anything built differently from this plan is added there.

- [ ] **Step 4: Run the whole suite and the import check**

Run: `uv run pytest -q`
Expected: all pass (1279 before this plan, plus the new tests; 23 or more deselected)

Run: `uv run python -c "import sys, easybite.gui.app; print([m for m in ('torch','cv2','rtmlib','onnxruntime') if m in sys.modules])"`
Expected: `[]`

- [ ] **Step 5: Look at the page once**

Run `uv run easybite gui --port 8090` (it opens the browser), open the test clip's landmarks file by hand or through a browser tool, and check against section 5.12 line by line. Record in the task report anything the tests cannot see (layout, the thumbs' labels, the badge's place). Tracking a real clip through the page needs the owner's models folder (`EASYBITE_MODELS_DIR=results/video-models`): try it once if a GPU is free, and say plainly in the report whether it was done.

- [ ] **Step 6: Commit**

```bash
git add -A docs README.md tests
git commit -m "docs: the interface's video mode, and the test clip through the page"
```
