# Video-tracked motion and hand posture: design

Date: 2026-12-20
Status: approved by the owner, 2026-12-20 (revised in the design review of the same day)
Built: 2026-12-20, without the interface (5.12); what was built differently, the gates' numbers and
what the test clip left unsolved are in "Final notes (2026-12-20, after building)" at the end. The
interface was built on 2026-12-21 by its own plan; its decisions are in the same notes ("The interface,
built 2026-12-21").
Builds on: `2026-12-16-eating-movement-simulation-design.md` (level 1),
`2026-12-18-holder-generator-design.md` (holder generator), and
`2026-12-19-strap-openings-design.md` (strap openings).
Size: a project (new `easybite.video` subpackage, per-finger hand postures,
new commands, and a video mode in the interface).

Unless a line is marked *(Owner's decision.)*, it is the reviewer's call and
the owner can change it. Section 9 records what the review changed in the
first draft and the measurements behind each change.

---

## 1. Intent

Level 1 invents an eating movement: it solves for the cheapest movement that
typical joint ranges and strengths allow. Real people rarely move that way.
They lean forward early, lift the shoulder out to the side, hold contracted
or uneven fingers, and work around pain, spasticity or tone in ways a general
cost does not predict.

This feature takes the movement from the person instead. A caregiver films a
short clip, with a phone held in the hand, of the person eating one bite with
whatever utensil they use today. `easybite` tracks the upper body and the hand
in 3D on the user's own computer, fits its body model to the person's
proportions, replays the movement on that model, and finds where the holder's
utensil must sit on the palm so that its working end goes where the food went
in the clip: to the scoop and to the mouth, level on the way. The pose then
goes to the existing holder generator and replay check.

The utensil in the clip is not the one the holder will carry *(Owner's
statement)*, and it is not tracked. The clip is used for how the hand and
body move, not for how the old utensil was held.

### Why now

1. **It fits the person.** A holder designed around a recorded movement and
   the person's own finger posture does not depend on a condition preset
   matching their diagnosis.
2. **It is fast.** Scoring poses along a recorded movement took 3.48 s in the
   spike (4,096 poses, hand clearance, refinement) against about 2 hours for
   a level 1 search.

### Who uses it

Occupational therapists, makers, caregivers and researchers with an NVIDIA
GPU (6 GB or more) on their own computer, who want a pose and a printable
holder for one person from one clip, without sending the footage anywhere.
Users without a GPU keep level 1 exactly as it is, and can still open a track
file someone else made.

### What success means

From one 5 to 15 s clip and the person's height, `easybite` produces a track
file, a short list of poses with a plain verdict for each, a replay of the
recorded bite with the new utensil in the 3D view, and a printable holder
checked against that movement. The user types no seat height, table height or
dish position.

---

## 2. Goals, non-goals, anti-goals

### Goals

- Track one handheld phone clip of a seated person eating one bite, entirely
  on the user's computer.
- Use Meta's SAM 3D Body as the tracker, behind a `TrackerBackend` interface
  so another tracker can replace it without touching anything after it.
  *(Owner's decision.)*
- Install the tracker's dependencies with `uv sync --extra video`; plain
  `uv sync` stays CPU-only and small. *(Owner's decision.)*
- Per-finger hand postures in `hand.py`, with the shared form level 1 uses
  unchanged. *(Owner's decision.)*
- Body proportions taken from the clip, overall size from the typed height.
  *(Owner's decision.)*
- Retargeting that matches where the hand is relative to the mouth, not only
  the directions of the limbs. *(Owner's decision.)*
- No seat height, table height or dish in video mode: the table surface is
  worked out from the bite and used only for collision checks and drawing.
  *(Owner's decision.)*
- "Up" from the phone being held upright, plus the person's most upright
  moment for the remaining angle. *(Owner's decision: the phone can be assumed
  upright and handheld.)*
- Two stages: a fast search along the recorded movement, then the smallest
  change to the movement that makes each short-listed pose work exactly.
  *(Owner's decision.)*
- A track file that holds everything after the tracker, so searching,
  scoring, holder building, the interface and the tests run on CPU.
- Both the command line and the interface.
- Left and right arms.

### Non-goals

- Live webcam tracking. Clips only.
- Tracking the utensil in the hand.
- Several cameras, depth cameras or markers on the table.
- Muscle strength in the video search. Holding torques may be reported, never
  enforced.
- Cutting a clip into bites. One bite per clip; `--start` and `--end` trim.
- Shipping any model's weights or code. The user fetches them once.
- Reading "down" from the room (GeoCalib or similar). *(Owner's decision: not
  in this version; see section 8.)*
- Plates, bowls and rim checks in video mode. *(Owner's decision.)*
- Old track files. A track file from another version of the format is
  refused, not converted. *(Owner's decision: only level 1 must keep working.)*

### Anti-goals

These make the feature a failure even if it prints poses:

- **Changing level 1.** Without `--track`, `easybite score`, `search` and
  `holder` give the same numbers and files as today, and every level 1 test
  passes unchanged.
- **Plain `uv sync` pulling PyTorch or CUDA.**
- **Passing off the adjusted movement as the recorded one.** Numbers on the
  recorded movement and numbers after stage 2's adjustment are always shown
  side by side and labelled.
- **Claiming millimetres.** The tracker places the hand relative to the face
  to within centimetres. The millimetre limits in this design test that the
  model agrees with itself, and the reports say so (section 6).
- **Hiding weak tracking.** Low coverage, a hand that changed shape, a camera
  that moved, a proportion that fell back to the default: each is a named
  warning or a refusal.
- **Footage leaving the computer.** After setup, tracking runs offline.

---

## 3. Constraints

- **Base:** Python `>=3.12,<3.13`, `uv`, Linux x86-64. `easybite`'s own code
  stays Apache-2.0.
- **The tracker's licences.** Three things come from Meta, and none of them is
  Apache-2.0 or part of this repository:
  - the SAM 3D Body weights (`facebook/sam-3d-body-dinov3`, gated on Hugging
    Face) and the `sam_3d_body` Python code: SAM License;
  - the DINOv3 backbone code, which `sam_3d_body` loads through `torch.hub`
    from GitHub: DINOv3 License;
  - the body model `mhr_model.pt`: Apache-2.0.
  SMPL-X and MANO are never used. YOLOX (person detection, through `rtmlib`
  and `onnxruntime`) is Apache-2.0.
- **GPU:** the spike peaked at 3.39 GB on an RTX 5070 Ti; the budget is 8 GB.
- **Privacy:** the clip is read where it is, or from a temporary folder that
  is deleted after tracking. A track file holds joint positions and angles,
  no pixels and no face shape. It is still a record of how one person moves:
  the documentation says to treat it as personal data. It names the clip by
  file name only, never by path, as level 1's saved results do.
- **Same input, same output.** Given one track file, everything after the
  tracker is deterministic and single-threaded.

---

## 4. Approaches considered

### 4.1 The tracker (the owner's spike, RTX 5070 Ti)

One clip, `Eating-test.mp4`: 7.4 s, 222 frames at 30 fps, 720 x 1280, a seated
child eating with a spoon, legs hidden by the table.

| Candidate | Time for 222 frames | Quality on the clip | Verdict |
|---|---|---|---|
| **A. SAM 3D Body (DINOv3 + MHR)** | 208 s, 3.39 GB | Best: body and hand in one skeleton (127 joints), no left/right swaps, 1.27° median step per frame | **Chosen.** *(Owner's decision.)* |
| B. NVIDIA GEM-X + EgoHand | 183 s body, 86 s hand | Smoothest body, but the seated trunk was shifted and the separate hand model swapped sides once and jumped in depth once | Later option (section 8) |
| C. RTMW3D | 58 s on CPU | Palm direction wobbles 20.5° per frame | Not used; its YOLOX detector is reused |

### 4.2 Choices

| Choice | Options | Chosen |
|---|---|---|
| Packaging | separate environment run as a subprocess; an optional extra in `pyproject.toml`; a separate tool | **Optional extra.** *(Owner's decision.)* It has a gate: section 5.3. |
| Search | two stages; recorded movement only; a CasADi solver guided by the clip | **Two stages.** *(Owner's decision.)* |
| Hand posture | per finger; one shared posture | **Per finger.** *(Owner's decision.)* |
| What is filmed | miming with an empty hand; eating with today's utensil | **Eating with today's utensil.** *(Owner's statement.)* |
| Body proportions | from height alone; from the clip | **From the clip, size from height.** *(Owner's decision.)* |
| Retargeting targets | limb directions only; directions and the hand's position relative to the mouth | **Both.** *(Owner's decision.)* |
| Table | typed seat and table heights; from the bite; clicks on a frame; a depth model | **From the bite, nothing typed.** *(Owner's decision.)* |
| Dish | placed under the scoop or typed; none | **None.** *(Owner's decision.)* |
| Hand posture in video mode | always the clip's; the clip's or any named posture; a choice of level 1's default or the clip's | **A choice of two: level 1's default or the clip's, the clip's taken over the carry only.** *(Owner's decision.)* |
| Up | the person's most upright frames alone; the phone's upright edge plus the person; a model that reads the room | **The phone plus the person.** GeoCalib is later work. *(Owner's decision.)* |

---

## 5. Design

### 5.1 Layout, and what level 1 must not notice

New code lives in `src/easybite/video/`:

```text
src/easybite/video/
├── types.py         # RawTrack, Track, Phases, TrackedPoseResult, TrackedSearchResult
├── backend.py       # TrackerBackend, the list of backends, the check for the extra
├── sam3d.py         # the SAM 3D Body backend; the only module that imports torch
├── setup.py         # `easybite track-setup`: licences, downloads
├── camera.py        # which way is up; how much the camera moved
├── proportions.py   # body proportions from the tracked skeleton
├── retarget.py      # the tracked skeleton onto the 11 joints; finger postures; left arm
├── bite.py          # mouth and load instants, food point, scoop point, table plane
├── optimize.py      # stage 1 and stage 2
├── run.py           # a track as an ordinary RunConfig; movements for the replay
└── io.py            # the track file
```

Everything except `sam3d.py` and `setup.py` imports only what level 1 already
uses (`numpy`, `scipy`, `mujoco`, `trimesh`). `camera.py`'s measure of camera
movement needs frames, so it is called from the backend. Without the extra,
`easybite track VIDEO` stops with exit code 2 and says: `Video tracking needs
the video extra: run 'uv sync --extra video', then 'easybite track-setup'.`

Level 1 code changes in exactly these places, each with today's behaviour as
the default:

| File | Change |
|---|---|
| `hand.py`, `condition.py` | per-finger postures (5.2) |
| `reference.py` | the exported reference writes a per-finger posture as it writes the shared one |
| `scene.py` | `SceneSetup` gains `no_dish: bool = False`; when set, both dishes stay parked |
| `model.py` | with `no_dish` there is no active dish: nothing is drawn or measured for `rim` and `dish_floor`, and asking for the dish's centre or shape is an error |
| `holder/replay.py` | `Movement.dish` and `Hit.dish` may be `None`; such a movement is not tested against `rim` or `dish_floor` |
| `holder/output.py` | a hit without a dish is written without dish words; the sentence of 5.9 |
| `cli.py` | `track-setup`, `track`, and `--track` on `score`, `search`, `holder` |
| `gui/` | the video group and video mode (5.12) |
| `data/defaults.toml` | a `[video]` section |
| `pyproject.toml` | the `video` extra |

`evaluate.py`, `search.py`, the solver and the result files of level 1 are
not changed. A saved level 1 configuration does not gain a `no_dish` key:
it is written only when true.

**The spike.** The owner's spike is in `external/motion-spike/`, which is not
in the repository. Where this design says "the spike", the reference is:
`retarget_sam3d_to_easybite.py` for the tracker's joint numbers, the palm
frame and the finger angles; `optimize_pose_from_trajectory.py` for stage 1's
cost and stage 2's fit (its dish and rim terms are dropped);
`outputs/Eating-test/sam3d_body/sam3d_body_results.npz` for the joints the
packaging gate must reproduce. The spike has no stature, no proportions, no
position target and no table plane: those are new.

### 5.2 Per-finger hand postures

A posture table takes either form:

```toml
[hand_posture]                 # shared: as today
fingers = [32.4, 58.7, 21.8]
thumb   = [14.1, 27.4, -3.8, 7.2]

[hand_posture]                 # per finger: new
index  = [38.8, 37.1, 13.2]
middle = [41.9, 60.7, 19.8]
ring   = [25.9, 67.9, 23.9]
little = [4.0, 56.7, 31.5]
thumb  = [14.1, 27.4, -3.8, 7.2]
```

`fingers` together with any finger name is refused. Per-finger needs all four
fingers, and each of its finger angles must be from −45° to 135°. The shared
form and the thumb are checked as today and no more, so every posture level 1
accepts now is still accepted.
`hand._posture` returns the angles per finger; `hand_shape` gives each finger
its own. A per-finger table with four equal fingers gives the same
`HandShape` and mesh, byte for byte, as the shared table. `condition.py`
reads and writes both forms. The presets, `hand_mesh`, `hand_clearance` and
the holder generator need no change.

### 5.3 The tracker, its packaging and setup

```python
class TrackerBackend(Protocol):
    name: str
    def check_ready(self, models_dir: Path) -> None: ...
    def track_video(self, video_path: Path, *, sample_fps: float, start_s: float | None,
                    end_s: float | None, progress=None, cancel=None) -> RawTrack: ...
```

`RawTrack` is what every later step reads, in camera coordinates (x right,
y down, z away from the camera) at the tracker's own scale:

- `times_s (T,)`, `detected (T,)`;
- `joints`: `(T, 3)` arrays for `spine_base`, `spine_top`, `neck`, `head`,
  `mouth` (the tracker's teeth), both shoulders, and for **both** arms
  `elbow`, `wrist`, the four fingers' `mcp`, `pip`, `dip`, `tip` and the
  thumb's `cmc`, `mcp`, `ip`, `tip`; the eating arm is chosen later, so a
  track file can be re-read for the other arm;
- `stature_m`: the standing height of the tracker's fitted body, however the
  backend gets it (5.4);
- `camera_drift_deg`: how far the camera turned during the clip (5.5);
- `metadata`: backend, backbone, checkpoint revision, source fps and
  duration, sample fps, coverage, GPU.

**Packaging gate, before anything else is built.** The spike ran the tracker
in its own environment on Python 3.11, with the tracker's repository on
`sys.path`; that repository cannot be installed as a package. The owner's
choice is one environment. So the first task is to show that
`uv sync --extra video` resolves on Python 3.12 beside `easybite`'s pinned
dependencies and that the tracker gives the spike's joints on
`Eating-test.mp4` from inside it. If it cannot, stop and return to the owner
with the separate-environment option.

- The extra installs from package indexes only: `torch` (CUDA build, through
  a `[tool.uv.sources]` index entry), `rtmlib`, `onnxruntime`,
  `opencv-python-headless`, `huggingface_hub`, and the tracker's own run-time
  dependencies. No `pyrender` and no `detectron2`.
- `easybite track-setup` shows each licence of section 3 and asks the user to
  accept it, checks the Hugging Face login, and downloads into
  `config_folder() / "models"` (or `EASYBITE_MODELS_DIR`): the weights, the
  body model, the YOLOX file, the `sam_3d_body` source at a pinned commit and
  the DINOv3 source at a pinned commit. `sam3d.py` loads the code from there
  and points `torch.hub` at the local copy.
- Tracking sets `HF_HUB_OFFLINE=1` and never downloads.

**Running it.**

- No rendering while tracking (it took more than half the spike's time).
- YOLOX finds the person; the largest box is followed from frame to frame by
  its centre, so someone walking behind does not take over.
- A frame without a detection is filled from its neighbours when the gap is
  at most `max_gap_s`; coverage under `min_detection_coverage` refuses the
  clip and names the percentage.
- `sample_fps` defaults to 30, every frame, as the spike ran. Tracking fewer
  frames is the obvious saving and is not yet tried: section 7 has the test
  that decides whether the default can drop to 12.
- The tracker uses its default lens assumption, as in the spike (section 8).

### 5.4 Body proportions from the clip

`proportions.py` turns the tracked skeleton into `[body]` fractions of
stature, each the median segment length over detected frames divided by
`RawTrack.stature_m`:

| `[body]` key | From |
|---|---|
| `upper_arm` | shoulder to elbow |
| `forearm` | elbow to wrist |
| `shoulder_half_width` | half the distance between the shoulders |
| `hand_length` | wrist to middle-finger `mcp` plus the middle finger's three segments, divided by `[hand] palm_length` plus the sum of `[hand] middle` (1.104 with the packaged values), because that is the same path in `hand.py` |
| `mouth_up`, `mouth_forward` | the mouth relative to the midpoint of the shoulders, in the head's frame, median over the clip |

Trunk length, radii, masses and the hand's inner proportions stay as level 1
computes them from height. A fraction more than `proportion_max_change` (35%)
from the packaged default falls back to the default and is named in a
warning. `easybite track --set body.forearm=...` replaces a fraction with the
user's own. The fractions are stored in the track file and reach the model as
ordinary `body.*` overrides. The movement, the food point and the table plane
are fitted on those proportions, so they cannot be changed afterwards:
`body.*` with `--track` is refused, with a sentence saying to run `easybite
track` again on the track file.

Dividing by the tracker's stature means the typed height sets the size and
the clip sets the shape. It trusts the tracker's guess of the hidden legs.
Section 7 has the tape-measure test of this; if it fails, the fallback is to
scale so that the tracked upper body (trunk, shoulder, upper arm, forearm)
has the total length level 1 gives it for that height.

### 5.5 Which way is up, and how much the camera moved

The world frame of level 1 is x forward, y to the person's left, z up. One
rotation from camera to world is found per clip:

1. **Roll from the phone.** The phone is held upright, so the camera's x axis
   is taken as horizontal.
2. **The remaining tilt from the person.** Take the quarter of frames where
   the spine is closest to the camera's up. Their median spine direction,
   with its part along the camera's x axis removed, is world z.
   `--camera-pitch DEG` (positive pointing down) replaces this step.
3. **Heading from the shoulders.** World y is the median shoulder line of the
   same frames, made perpendicular to z; x completes the frame.

What this keeps and loses: a lean to the side, as the camera sees it, is
measured truly. A lean toward or away from the camera is measured from the
person's most upright moment, so a constant stoop filmed from the front is
partly straightened. The track command says so in one line, and section 8
has the remedy.

**Camera movement.** The backend follows background points outside the
person's box from frame to frame and reports how far the camera rolled,
tilted and panned over the clip. It is a rough number and is not used to
correct anything. Roll or tilt beyond `camera_drift_warn_deg` (5°) is a
warning: the spill check leans on "up", and its tolerance is 15°. (Measured
roughly on the test clip: about 1° of roll and 2° of tilt after the first
half second.)

### 5.6 Retargeting

Given a `RawTrack`, the arm and the height:

1. **Left arm.** The points are mirrored left to right (camera x negated, the
   sides swapped) so the eating arm is a right arm, as the model always is.
   Everything after this is the same for both arms, and the views and exports
   mirror back as level 1 does.
2. **World frame** (5.5) and **proportions** (5.4). The model is then built
   with those proportions.
3. **Finger postures.** In the palm frame (x toward the fingers, y out of the
   palm, z toward the thumb), each finger's MCP, PIP and DIP bend and the
   thumb's four angles are measured per frame. The clip's posture is each
   angle's median over the detected frames of the carry only: after the food
   is scooped and until it reaches the mouth (5.7), when the hand is doing
   the job the holder will do. *(Owner's decision.)* It is held within the
   limits of 5.2. The spread of each angle over the same frames (the middle
   half of its values) is recorded, and a spread above `finger_iqr_warn_deg`
   warns that the hand changed shape while carrying. Because the carry is
   found from the fitted movement, the posture is computed after step 6; the
   fit itself does not depend on the fingers.
4. **The 11 joint angles, per frame.** A bounded least-squares fit, started
   from the previous frame, to these targets, in this order of importance:
   1. the palm's orientation;
   2. the wrist's position relative to the mouth, the tracker's vector scaled
      by typed height over tracker stature;
   3. the trunk's orientation and the head's nod;
   4. the directions of the upper arm and the forearm;
   5. a small pull toward the previous frame.
   The model cannot do everything a body does (its shoulder does not move on
   the trunk and its neck only nods), so targets 1 and 2 are met at the cost
   of 4. The weights are the builder's, within the acceptance numbers of
   section 7.
5. **Bounds.** The healthy ranges widened by `RANGE_ALLOWANCE_DEG`, the
   widest a condition may set. Conditions are not applied: the clip is the
   condition.
6. **Smoothing.** The angles are put on an even 30 Hz grid by a cubic spline
   and smoothed with a Savitzky–Golay filter (`savgol_window_s`, order 3).

Reported and stored: for each target the median and 95th-percentile error
(degrees, and millimetres for the wrist-to-mouth vector, also at the mouth
instant), and each joint's observed range.

### 5.7 The bite: instants, food point, scoop point, table plane

All of this is computed from the retargeted movement alone, before any pose
is considered, and recomputed in well under a second when the user moves an
instant.

- **Mouth instant:** the wrist's closest approach to the mouth while the hand
  is raised. **Mouth window:** ±`mouth_window_s` around it.
- **Food point:** the mouth's position in the palm frame at the mouth
  instant. This is where the food-carrying end of the old utensil sat
  relative to the palm, and where the new utensil's working end must sit.
- **Load instant:** the instant before the mouth window at which the food
  point, carried along with the palm, is lowest. The clip may start with the
  utensil already in the food. **Load window:** ±`load_window_s` around it,
  ending before the mouth window. **Carry:** between the two windows.
  **Return:** after the mouth window.
- **Scoop point:** the food point's world position at the load instant.
- **Table plane:** a horizontal surface `table_below_scoop_mm` (10 mm) under
  the scoop point. The real table is at or below it.
- **Table edge:** level 1's default distance in front of the trunk, pushed
  further out as far as needed so that no instant has the wrist or the palm
  below the table plane behind the edge.

`--mouth-time` and `--load-time` (and the markers in the interface) replace
the two instants. Moving one moves the carry, so the clip's finger posture
(5.6) is computed again with everything else here.

### 5.8 The search

A candidate pose is scored along the recorded movement, which stays fixed.

**Stage 1.**

1. The palm's position and orientation, the mouth's position and the face's
   forward direction are computed once for every instant.
2. `n_sobol` poses are drawn over the `[search]` bounds with
   `ROUND1_SEED`, and each is given a cost from:
   - the working end's distance from the mouth in the mouth window, and from
     the scoop point at the load instant;
   - how far the working end's approach is outside the mouth cone
     (`bite.mouth_cone_half_angle_deg`);
   - spill: how far the spoon's up side is from world up, beyond
     `bite.spoon_level_tolerance_deg`, through carry and the mouth window
     (`bite.fork_carry_tolerance_deg` for a fork);
   - loading: a spoon's up side within `load_tilt_max_deg` of world up at the
     load instant; a fork pointing down within
     `bite.fork_press_tolerance_deg`;
   - the working end below the table plane at any instant;
   - a preference for a handle close to the palm (`bridge_out_target_mm`,
     `bridge_thumb_target_mm`), so the holder's bridge stays short.
   Every weight and scale of this cost is a `[video.cost]` setting with
   `source = "estimate"`, starting from the spike's values.
3. The best `n_hand_screen` poses are tested with `SimModel.hand_clearance`
   (unless `--no-hand-check`); those that pass are thinned to
   `n_refine_starts` different starts, by the thinning rule of `search.py`.
4. Each start is refined (Powell) with the cost above plus penalties for the
   hand clearance and for the utensil's exact distances to the trunk, the
   head (outside the mouth window) and the table plane at
   `collision_sample_frames` instants and the two bite instants.
5. Equal results are merged and the rest thinned to `[search] shortlist`.

Scoring one typed pose is steps 1, 2 and the exact distances for that pose.

**Stage 2**, for each short-listed or scored pose: the smallest change to the
movement that makes the bite exact. At key instants through load, carry and
mouth, a bounded least-squares fit stays as close to the recorded posture as
it can while bringing the working end to the mouth at the mouth instant and
to the scoop point at the load instant (`bite.position_tolerance_mm`),
inside the mouth cone, level within tolerance through carry, and above the
table plane. The change is interpolated over the instants between. A joint
may not leave the range it showed in the clip by more than
`tube_rom_margin_deg` (10°): the clip is the only evidence of what this
person can do. Stage 2 does not steer away from the trunk or the head; it
only measures them afterwards. Stage 1's refinement is what keeps a pose
clear of the body.

**What is reported, always both:**

- on the recorded movement: mouth gap, scoop gap, mouth cone angle, tilt at
  the mouth, largest and RMS carry tilt, and exact clearances to the hand,
  trunk, head and table plane;
- after stage 2: the same, plus the RMS change over all joints and the
  largest change of any joint, with its name and instant.

**Status, one sentence each, in level 1's words where they fit:**

- `rejected`: the utensil passes through the hand by more than
  `[search] hand_overlap_mm`.
- `feasible`: after stage 2 the gaps are under `tube_max_reach_mm`, the
  utensil stays at least `bite.collision_margin_mm` from the trunk and the
  head (outside the mouth window), and the change is at most
  `tube_max_rms_deg` RMS and `tube_max_joint_deg` at any joint. A hit is a
  distance below the margin, the rule level 1 and the holder replay use, so
  the search and the replay agree.
- `needs_adjustment`: the same, but with a larger change; the sentence names
  the joint and the angle ("needs 24° more elbow bend at the mouth").
- `infeasible`: stage 2 cannot close the gaps, or the utensil hits the trunk
  or the head; the sentence names which and when.

Hits on the table plane are warnings with their depth and never change the
status: the plane is a cautious stand-in for a table nobody measured.

### 5.9 The bridge to level 1: one RunConfig, the holder, the replay

`run.tracked_config(track, utensil, overrides)` returns an ordinary
`RunConfig`:

- the person's height and arm from the track; default weight;
- `conditions = ("healthy",)`;
- overrides: the track's `body.*` fractions, the hand posture the user
  selected (the clip's, or none, which leaves level 1's default,
  `condition.DEFAULT_HAND_POSTURE`), then the user's other `--set` values;
- a `SceneSetup` with the default seat height, the table height and edge
  distance that put level 1's table at the table plane, and `no_dish` set.

`evaluate.build`, the holder generator and `holder.replay.replay` take that
config as they take any other. A `TrackedPoseResult` gives
`to_movement("recorded" | "adjusted")`: a `Movement` on the 0.01 s replay
grid with a phase for every instant (`load`, `carry`, `mouth`, `return`) and
`dish=None`. The replay then tests the holder against the table, trunk, head,
upper arm and forearm through the person's own movement. Its table hits are
reported as it reports them today; the holder report adds the sentence that
the table's height was estimated from the clip.

### 5.10 The track file

`easybite track` writes one JSON file. It can be read back by `easybite
track` itself in place of a clip, which redoes everything after the tracker
on CPU (for another arm, a typed camera pitch, or a test).

```json
{
  "format": 1,
  "easybite_version": "0.1.0",
  "person": {"height_cm": 115.0, "arm": "right"},
  "source": {"filename": "Eating-test.mp4", "duration_s": 7.40, "fps": 30.0},
  "tracker": {"backend": "sam3d_body", "backbone": "dinov3", "sample_fps": 30.0,
              "frames": 222, "detection_coverage": 1.0, "device": "..."},
  "camera": {"pitch_deg": 14.2, "pitch_from": "person", "drift_deg": {"roll": 1.1, "tilt": 2.0, "pan": 4.4}},
  "landmarks": {"stature_m": 1.46, "times_s": [], "detected": [], "joints": {"wrist_right": [[0, 0, 0]]}},
  "body": {"upper_arm": 0.169, "forearm": 0.163, "fell_back": []},
  "hand_posture": {"index": [38.8, 37.1, 13.2], "middle": [], "ring": [], "little": [],
                   "thumb": [], "spread_deg": {}},
  "retarget": {"fps": 30.0, "joints": [], "times_s": [], "q_deg": [],
               "errors": {"palm_orientation_deg": {}, "wrist_to_mouth_mm": {}, "trunk_deg": {},
                          "upper_arm_deg": {}, "forearm_deg": {}},
               "observed_range_deg": {}},
  "bite": {"mouth_time_s": 4.60, "load_time_s": 0.93, "food_point_in_palm_mm": [],
           "scoop_point_cm": [], "table_top_above_hips_cm": 11.7, "edge_distance_cm": 10.0}
}
```

(The numbers are placeholders.) `format` is checked on reading; any other
value is refused with a sentence saying to track the clip again.

### 5.11 Commands

Exit codes and table style are level 1's.

```bash
uv run easybite track-setup [--backbone dinov3|vith]

uv run easybite track CLIP_OR_TRACK --out FILE --height CM [--arm right|left]
    [--camera-pitch DEG] [--start S] [--end S] [--sample-fps N] [--backbone dinov3|vith]
    [--set body.KEY=VALUE]

uv run easybite search --track FILE [--utensil spoon|fork|PATH] [--baseline POSE]
    [--hand-posture clip|default] [--mouth-time S] [--load-time S] [--no-hand-check]
    [--set KEY=VALUE] [--out DIR]

uv run easybite score --track FILE --pose POSE [the same options]

uv run easybite holder --track FILE --pose POSE [the holder's own options] --out DIR
uv run easybite holder --result DIR/result.json --label LABEL --out DIR
```

- `track` prints coverage, camera pitch and drift, the proportions with any
  that fell back, the finger postures and their spread, the retargeting
  errors, each joint's range, the two instants and the table plane's height
  above the hips.
- With `--track`, the options that describe what the clip already shows are
  refused with a sentence each: `--height`, `--weight`, `--arm`,
  `--condition`, `--dish` and the dish position options, `--seat-height`,
  `--table-height`, `--edge-distance`, `--scoop`, `--poses`, `--workers`,
  and `--set` of `hand_posture` or of any `body.*` or `joint.*` key.
- `--hand-posture` selects the hand the search and the holder use: `clip`
  (the per-finger posture of the carry; selected unless the user says
  otherwise) or `default` (level 1's default posture). *(Owner's decision:
  a selection between these two.)* `score` and `holder` take it too.
- A video search writes `result.json` and the report as level 1 does, with
  `"mode": "video"`, the track file's name and SHA-256, and both sets of
  numbers for every pose. `holder --result` reads it. The layout of these two
  files is the builder's.

### 5.12 The interface

A "Video" group in the setup panel, under Conditions:

- **Upload a clip** (`.mp4`, `.mov`, up to 150 MB, kept in a temporary folder
  until tracked) or **Open a track file**. Height and arm are asked for with
  the clip.
- Without the extra or the models, a notice gives the two commands; opening a
  track file still works.
- **Track** runs in the background with progress ("Tracking frame 42 of
  222", "Fitting the movement") and **Cancel**.

With a track loaded the run is in video mode, shown by a badge, until
**Clear video**:

- the person, conditions and scene groups are read-only and show what the
  track gives;
- the Video group has a hand posture selection with two entries, "From the
  clip" (selected at first) and "Default"; the 3D hand and the holder preview
  follow it;
- a time line shows the clip's length with the load and mouth markers, which
  can be dragged; the bite and the results update;
- **Score this pose** and **Search** use the video search;
- the 3D view shows the body, the table plane as a table, a small marker at
  the scoop point, and no dish;
- the results table has the pose, mouth gap (recorded / adjusted), carry tilt
  (RMS / largest), change (RMS / largest), hand clearance, warnings and
  status; choosing a row plays the bite, with a switch between the recorded
  and the adjusted movement;
- **Generate holder** works as in level 1 and replays the holder on the bite.

### 5.13 Settings

In `[video]` of `defaults.toml`, each with a `source` and a row in
`docs/sources.md`. Values marked * come from the spike.

```toml
[video]
sample_fps               = { value = 30.0, source = "benchmark" }
retarget_fps             = { value = 30.0, source = "definition" }
min_detection_coverage   = { value = 0.80, source = "estimate" }
max_gap_s                = { value = 0.50, source = "estimate" }
savgol_window_s          = { value = 0.37, source = "estimate" }    # *
proportion_max_change    = { value = 0.35, source = "estimate" }
camera_drift_warn_deg    = { value = 5.0, source = "estimate" }
finger_iqr_warn_deg      = { value = 35.0, source = "estimate" }
mouth_window_s           = { value = 0.15, source = "estimate" }    # *
load_window_s            = { value = 0.30, source = "estimate" }    # *
table_below_scoop_mm     = { value = 10.0, source = "estimate" }
load_tilt_max_deg        = { value = 45.0, source = "estimate" }    # *
n_sobol                  = { value = 4096, source = "benchmark" }   # *
n_hand_screen            = { value = 250, source = "benchmark" }    # *
n_refine_starts          = { value = 8, source = "benchmark" }      # *
collision_sample_frames  = { value = 16, source = "estimate" }
bridge_out_target_mm     = { value = 25.0, source = "estimate" }    # *
bridge_thumb_target_mm   = { value = 35.0, source = "estimate" }    # *
tube_rom_margin_deg      = { value = 10.0, source = "estimate" }
tube_max_rms_deg         = { value = 8.0, source = "estimate" }
tube_max_joint_deg       = { value = 20.0, source = "estimate" }
tube_max_reach_mm        = { value = 5.0, source = "estimate" }

[video.cost]             # stage 1's weights and scales; the builder lists them from the spike
```

---

## 6. What the numbers can and cannot claim

- The retargeting errors say how well the model follows the tracker, not how
  well the tracker follows the person. A phone tracker places a hand relative
  to a face to within centimetres.
- So the millimetre limits (`position_tolerance_mm`, `tube_max_reach_mm`)
  check that a pose and a movement agree inside the model. They are not a
  claim about the printed holder on the person.
- The table plane is an estimate that sits on the cautious side; "up" is an
  estimate that can straighten a stoop.
- Every report of a video run carries these three sentences, shortened, and
  the real test is the worn test of section 7.2.

---

## 7. Verification

### 7.1 On CPU, in the ordinary test run

No GPU and no weights. Two small track files are committed as fixtures: a
synthetic movement made from the model itself (so the right answer is known)
and the landmarks of `Eating-test.mp4`, which the owner has agreed to commit
(joint positions only, no pixels).

1. **Hand:** per-finger postures build a closed hand mesh; four equal fingers
   equal the shared form byte for byte; mixing forms is refused; a condition
   file with a per-finger posture reads back the same.
2. **Level 1 unchanged:** the existing tests pass untouched; a level 1 score
   of one pose gives the same `result.json` before and after this work, key
   for key.
3. **Proportions:** landmarks made from a model with known fractions give
   those fractions back within 1%; a wild fraction falls back and is named.
4. **Up:** landmarks made with a known camera pitch and no roll give that
   pitch back within 1°; `--camera-pitch` replaces it.
5. **Retargeting:** on the synthetic movement, the joint angles come back
   within 2° and the wrist-to-mouth vector within 2 mm; a mirrored left-arm
   track gives the same angles and finger postures as the right-arm one;
   coverage under the limit is refused with the percentage; fingers that are
   open outside the carry and bent within it give the bent posture.
6. **Bite:** the instants, food point, scoop point and table plane of the
   synthetic movement are the known ones; moving an instant moves them.
7. **Search:** on the synthetic movement, made with a known pose, stage 1's
   best pose puts the working end within 5 mm of the known one and is
   `feasible` with a change under 1°; two runs give identical results; a
   pose through the hand is `rejected`; a movement whose mouth is out of
   reach of any pose in the bounds gives `needs_adjustment` or `infeasible`
   with the joint named.
8. **Replay:** a movement with `dish=None` is replayed without the rim and
   dish floor; `easybite holder --track` builds a closed holder on the
   fixture.
9. **Commands and interface:** `track` without the extra exits 2 with the
   sentence; `search`, `score` and `holder` with `--track` run on the
   fixture; a refused option is named; the interface's state goes into video
   mode, follows a dragged marker, and returns to level 1 on **Clear video**.

Times are not asserted in tests; the 3 to 5 s figure is checked by hand and
noted in `docs/solver-benchmark.md`.

### 7.2 With the GPU and with people (`-m gpu`, and the owner)

The owner has agreed to do the three tests marked *(owner)*.

1. **Packaging gate** (5.3), first.
2. **Retargeting on `Eating-test.mp4`:** the wrist-to-mouth error is at most
   10 mm median and 15 mm at the mouth instant, with the palm's orientation
   at most 3° median. (Limb directions alone left 67 mm and 71 mm.) If these
   cannot be met, report what can before building the search.
3. **Fewer frames:** track the clip at 30 and at 12 frames a second; if the
   palm's orientation differs by under 2° and the wrist-to-mouth vector by
   under 5 mm at every instant, the default `sample_fps` becomes 12.
4. **Tape measure** *(owner)*: for one adult, measure upper arm, forearm,
   shoulder width and hand length, and compare with the clip's. Within 5%
   passes; otherwise switch to the fallback scaling of 5.4 and measure again.
5. **Known pose** *(owner)*: film an adult eating a bite while wearing a
   printed holder whose pose is known, with the same utensil. Track and
   search. The known pose should score `feasible`, and the best pose's
   working end should be within 20 mm of the known one. This is the one test
   of the whole chain against something real.
6. **Worn test** *(owner, before release)*: two or three clips of people
   eating with their own utensil; track, search, build, print the first
   holder of each and try it.

---

## 8. Open items and later work

- **Reading "down" from the room** with GeoCalib or a similar model, frame by
  frame: it would keep a constant stoop and correct a moving camera, and it
  also estimates the lens, which the tracker currently assumes. Its licence
  and accuracy are unchecked. *(Owner's decision: later.)*
- **The lens.** Whether giving the tracker a typical phone lens instead of
  its default moves the hand relative to the face by more than a centimetre.
- **GEM-X as a second backend**, for users who cannot accept Meta's licences.
- **A dish**, as an optional "what if" placed under the scoop point, to see
  whether a holder would clear a bowl's rim.
- **Several bites in one clip**, combined so one holder serves several food
  positions.
- **Checking that a holder can be built** for each short-listed pose inside
  the search.

---

## 9. What the review changed, and why

Measured on the spike's own files for `Eating-test.mp4`.

| First draft | Finding | Now |
|---|---|---|
| The person mimes with an empty hand | The test clip has a spoon in the hand, and the owner confirmed people will be filmed eating | Eating with today's utensil; the food point comes from the bite |
| Limb directions only; proportions from height | The model's wrist-to-mouth vector was off by 67 mm median, 71 mm at the mouth, against a pose search range of ±40 to 60 mm; the best pose sat on two search bounds. Proportions from the clip brought it to about 35 mm, not further | Proportions from the clip and a position target (5.4, 5.6) |
| Seat and table heights typed; a dish placed under the scoop | Nothing in the upper body depends on the seat; the bite itself gives the table within about 2 cm of what the spike assumed; the dish's size and rim were a guess, and four of the five short-listed poses "hit" it by more than 2 mm | No heights, no dish; a table plane from the bite (5.7) |
| Up from the most upright frames alone | It straightens anyone who always leans, and cannot tell a tilted phone from a leaning body; the clip carries no orientation data | Roll from the upright phone, the rest from the person; drift measured (5.5) |
| Stage 2 may move any joint within healthy limits | Healthy limits are not this person's | Within the range the clip shows, plus a margin (5.8) |
| Table and rim hits decide the status | The surfaces are estimates | Body hits decide; table-plane hits are warnings (5.8) |
| One environment, taken as given | The spike used a separate Python 3.11 environment, and the tracker's code cannot be installed as a package and has its own licences | A gate before building; code fetched by `track-setup` (5.3) |
| Tracking at 12 frames a second by default; times of 55 to 110 s | Only 30 was run; the times were projections | 30 until the test of 7.2 passes |
| Limits in millimetres, validated by retargeting error | Those errors are against the tracker, not the person | Section 6, and the known-pose test (7.2) |
| Holder replay "with zero changes" | The replay always tests against a dish | A movement without a dish (5.1) |

---

## Final notes (2026-12-20, after building)

The sections above are kept as they were approved. This note records what
was built, where it differs from them and why, the gates' numbers, and what
the one real test clip showed. The numbers are from `Eating-test.mp4` (a
child, 115 cm, right arm): from the committed landmarks unless a fresh track
is named. All of them are recorded in `docs/validation.md`: those measured
while building that have no section of their own (the packaging gate's
joint distances, the smoothing figures, the first table rule's 42%, the food
point) under "Video: numbers from the build".

### What the test clip showed that is not solved

- **Holders.** No pose that fits the test clip's movement gives a holder
  that builds and clears the body. On the committed landmarks the search
  (about 2 s) finds one feasible pose for each hand posture (the two 1.9 mm
  apart at the working end); of the seven short-listed poses (both hand
  postures), six holders are refused because the bridge would pass 2.7 to
  4.6 mm into the model hand, and the one that builds belongs to an
  infeasible pose and hits the forearm by 3.1 mm in the load phase, at
  0.53 s, on its adjusted movement ("Video: holders on the test clip"). On a
  fresh 30-frame track (made again after the final review) two poses are
  feasible, and all four of their holders (both hand postures) are refused
  for the bridge (2.6 to 4.7 mm) ("Video: tracking fewer frames"; the first
  fresh track had three feasible poses, one of whose holders built and hit
  the forearm). The child's hand is 10.5 cm long and the food point lies
  15.6 cm toward the thumb from the palm's centre, so the handle's seat is
  beyond the thumb, 58 to 71 mm from the band, and the example band, scaled
  to 0.57 for that
  hand, is 1.4 mm thick in places. The search does not check that a holder
  can be built (section 8 lists it as later work); on this clip that check
  is what stands between a feasible pose and a usable holder.
- **Status at the clip's first instant.** Which short-listed poses "come
  within" the 2 mm margin of the trunk at 0.13 s turns on fractions of a
  millimetre at the clip's first usable instant, where the child is bent
  over the bowl: the committed landmarks' poses B to D keep 1.50 to 1.96 mm
  from the trunk there (infeasible), the fresh track's B 2.43 mm (feasible)
  and its C 1.78 mm (infeasible), with landmarks that agree to 0.59 mm. The
  sentences now give the distance, so a shortfall of hundredths reads as
  one.
- **The clip itself.** It starts with a camera cut (the first 0.10 s, four
  frames) and a first mouthful taken bent over the bowl before the tracked
  bite. Most remaining "comes within ... of the trunk at 0.13 s" results
  come from that opening second. Trimming a clip to one bite
  (`--start`, `--end`) is the user's job, as section 2 says; `docs/video.md`
  says so where a user films and tracks.
- **Smoothing.** Retargeting's smoothing rounds off a sharp turn: on a
  synthetic movement that turned round at the scoop at constant speed, the
  scoop point came out 5.7 mm too high. Real movements slow into a turn;
  the effect is then under 0.5 mm.
- **Up.** A lean toward or away from the camera is still measured from the
  person's most upright moment (5.5); GeoCalib is later work.
- **Nothing tried on people.** The tape-measure, known-pose and worn tests
  (7.2.4 to 7.2.6) are written as a test sheet in `docs/video.md` ("Tests
  with people"), with empty tables in `docs/validation.md`.

### The gates

- **Packaging gate (Task 1, 5.3): passed.** The tracker runs in easybite's
  own Python 3.12 environment through the `video` extra (torch
  2.11.0+cu128); its joints against the spike's: median 0.0049 mm, largest
  0.71 mm; peak GPU memory 3.39 GiB (allocated tensors); with every network
  connection refused. The package's backend (Task 13) reproduces the
  committed landmarks to 0.027 mm median, 0.59 mm largest, in 139 s.
- **Retargeting gate (Task 8, 7.2.2): passed, with the fit's weights as
  first set.** Wrist to mouth 2.0 mm median (10 allowed), 8.2 mm at the
  mouth instant, 4.77 s (15 allowed); palm orientation 1.1° median (3
  allowed). Limb directions about 5° to 6° median; no proportion falls back;
  no joint within 1° of a bound. (The spike, with limb directions only:
  67 mm median, 71 mm at the mouth.)
- **Fewer frames (Task 14, 7.2.3): fails; `sample_fps` stays 30.** Between
  the clip tracked at 30 and at 12 frames a second, over the 216 instants
  both cover, the palm differs by up to 28.78° and the wrist-to-mouth vector
  by up to 101.15 mm, both at 0.13 s (2° and 5 mm allowed; from the second
  pair of tracks, made after the final review). At 12 frames a
  second the camera cut's jump is spread over 0.1 s (2.51 m/s, under the
  4 m/s limit), so no frame is left out and the movement starts in the cut's
  other framing; the load instant moves to 0.00 s, the scoop point 69 mm,
  and the search finds no feasible pose (each listed pose goes 13 to 18 mm
  into the trunk in the cut's frames). Leaving out the first 0.30 s, the
  largest differences are still 4.05° (5.90 s) and 12.41 mm (5.30 s), and
  5.02 mm at the mouth instant. Tracking took 137 s at 30 and 61 s at 12.
  `tools/video_fewer_frames.py` repeats the comparison.

### Built differently from the sections above

Design rules:

1. **The table plane (5.7).** Not `table_below_scoop_mm` under the scoop
   point with the edge pushed out, but `table_below_scoop_mm` under the
   lowest point reached over the table (in front of its near edge) by the
   carried food point, the model's palm slab (its corner spheres) or its
   forearm (five spheres from the elbow to the wrist), over the whole
   movement; the scoop point always counts; the edge stays at level 1's
   default distance. Why: the child eats from a tall bowl with the hand
   resting beside it, so the plane under the scoop point lay above the hand
   for 42% of the movement and the edge rule moved the table about 10 cm beyond
   the scoop. Now: 14.0 cm above the hips, 9.6 cm under the scoop point, set
   by the forearm's elbow end 2 mm past the assumed edge, so the height is
   sensitive to that assumption.
2. **The mouth instant (5.7, "while the hand is raised").** The hand is
   raised when the palm is at or above the midpoint of its lowest and highest
   height in the clip (`[video] raised_palm_fraction = 0.5`). Why: a first
   version (above the 40th percentile of the palm's height) put the mouth
   instant at 0.23 s, where the child is bent over the bowl with the wrist as
   near the mouth as at the bite (4.77 s).
3. **Body proportions (5.4).** `proportion_max_change` applies to the four
   segment lengths only; `mouth_up` and `mouth_forward` fall back only when
   more than `[video] mouth_max_shift` (0.06 of stature) from the default.
   The head's sphere moves with the mouth (`head_centre_forward`,
   `head_centre_up`, shifted by the same amounts; derived, never typed).
   Why: the clip's `mouth_forward` (0.035, against the default 0.085) was
   being rejected, which put the model's mouth centimetres from the tracked
   teeth and left 12.9° and 9.8° median error in the upper arm's and the
   forearm's directions; and with the
   mouth moved but the head left behind, the mouth lay inside the head's
   sphere and every pose "hit the head".
4. **Tracker jumps (new).** Retargeting leaves out frames between which the
   hand moves faster than `[video] max_hand_speed_m_s` (4 m/s) relative to
   the mouth, when they form a run shorter than `[video] min_run_s` (0.2 s);
   `track` prints how many, and the time trimmed. Why: the test clip's first
   four frames are another camera framing; the wrist "moves" 21 cm toward the
   mouth in one frame step there (7.6 m/s), and the scoop and the table were
   being taken from those frames. The limit is a speed, so it depends on the
   frame rate (see the fewer-frames result).
5. **The head near the mouth (5.8).** The head is left out of the clearances
   in the mouth window and also at any instant where the working end is in
   the mouth's own zone: at most `mouth_depth_mm` (40) behind the mouth's
   plane, `mouth_radius_mm` (40) off its axis and `mouth_zone_mm` (80) in
   front. Why: a spoon in the mouth is inside the head for as long as it
   stays there, which is longer than the fixed window. What remains: while
   the working end is in the mouth, a handle touching the face is not seen
   by the search (the holder is tested against the head at every instant by
   the replay).
6. **Stage 2's weights (5.8).** The reach weights are ten times the spike's
   (`[video.cost] tube_mouth_weight` 400, `tube_scoop_weight` 250), so that
   a gap remains only when a joint's bound stops the adjustment.
7. **Room beside the hand (5.8).** `[video.cost] hand_target_mm` is 5 (the
   spike's 2): the holder's pocket needs its wall (2.4 mm) and clearance
   between the utensil and the hand. At 2 mm every holder on the test clip
   was refused for the pocket.
8. **The short list.** It fills from the best status down (feasible, then
   needs adjustment, then infeasible), so a worse status never displaces a
   better one. An empty short list always carries the sentence about the
   hand (`--hand-posture default`).

Names, files and settings:

9. The track file's table key is `bite.table_height_cm` (the table top's
   height above the floor, with the default seat), not
   `table_top_above_hips_cm`; `track` prints the height above the hips. The
   track file also holds `tracker.revision`, `retarget.jump_frames`,
   `retarget.trimmed_s`, `retarget.error_series`, `retarget.finger_deg`,
   `body.typed`, the two derived head keys in `body`, and the bite's
   windows, phases and warnings. Every key is in `docs/files.md`.
10. The search is its own module, `src/easybite/video/search.py`; the command
    functions are in `src/easybite/video/commands.py`; the retargeting fit's
    weights are settings in `[video.fit]`. `[video]` gained
    `max_hand_speed_m_s`, `min_run_s`, `mouth_max_shift`,
    `drift_focal_factor`, the mouth zone's three sizes,
    `bite_max_wrist_mouth`, `raised_palm_fraction`, `min_carry_frames` and
    `ik_max_evaluations`, each with its `docs/sources.md` row.
11. Level 1 files changed beyond 5.1's list: `src/easybite/symbolic.py`
    gained `collision_margin_m(defaults)` (the replay needs its margin on a
    scene without a dish); `src/easybite/evaluate.py` writes `no_dish` only
    when it is true; `holder/replay.py` has a second sentence for a clear
    replay without a dish; `holder/output.py` writes `table_estimated` and
    its sentence for a holder on a track (5.9), and, when the video code
    passes it what a video run says (after the final review), the `video`
    key and its README lines. Level 1's own results and files are unchanged
    (checked byte for byte when those changes were made, and again after the
    final review).
12. A saved video result keeps a copy of the track file (`track.json`) beside
    `result.json` and `report.html`, checked by its SHA-256, so it can be
    reopened from its folder alone (`holder --result`).
13. With `--track`, `--export-reference` is refused too (the video search
    has no use for it), beside the options 5.11 lists.
14. The `vith` backbone is not supported in this version (the tracker's code
    for it needs a package the extra does not install, and it was never
    tried); `track` and `track-setup` refuse it at once. Only `dinov3` works.
15. `easybite track-setup` verifies what it fetches: the two source trees
    and the detector by digest, the three pinned Hugging Face files
    (`model.ckpt`, `model_config.yaml`, `assets/mhr_model.pt`) by SHA-256 in
    a staging folder before they take their final names; it says first that
    tracking runs the downloaded code and loads a checkpoint that can contain
    code. Its downloads have run only against stand-ins: the owner's first
    real run is the first.
16. The search's timing note is in `docs/validation.md` ("Video: the search
    on the test clip"), not `docs/solver-benchmark.md` (which a tool
    regenerates whole).
17. **The interface (5.12) was built afterwards**, on 2026-12-21, by its own
    plan (`docs/superpowers/plans/2026-12-21-video-interface.md`): the plan
    of 2026-12-20 left it out ("It gets its own plan after Tasks 1 and 8 here
    have passed their gates"). What was built, the plan's eleven decisions,
    what was built differently from that plan and what is still open are in
    "The interface, built 2026-12-21" at the end of these notes.
18. **Two licences in section 3 are unconfirmed.** The body model
    `mhr_model.pt` is fetched from the Hugging Face repository
    `facebook/sam-3d-body-dinov3`, whose only licence file is the SAM
    License; the Apache-2.0 that section 3 gives it is not stated by any file
    `track-setup` fetches. YOLOX's Apache-2.0 is as its source states. Both
    are flagged as unconfirmed in `NOTICE` and `docs/video.md` until the owner
    confirms them. Since the final review `easybite track-setup` asks for the
    body model under the SAM License, saying that the design believed it to
    be Apache-2.0 and that this is not confirmed, and asks for the detector
    under Apache-2.0 "as its source states; not yet confirmed by easybite's
    owner".

### After the final review (2026-12-20)

The final whole-branch review's findings were fixed in one wave. What
changed in behaviour, one line each:

- A feasible pose's sentence gives its own change ("This pose completes the bite when the recorded movement is changed by R degrees RMS, at most M degrees (JOINT)."); nothing says the recorded movement works as recorded.
- A holder built with `--track` or from a video result says, in the terminal, `README.txt` and `holder.json` (`"video"`), that its replay used the adjusted movement and how far that is from the recorded one; it gives the `score --track` command with the run's options, drops the "solved" weight note and ends with the claims. Level 1 holders are byte for byte as before.
- `track-setup` asks for the body model under the SAM License and flags both unconfirmed licences.
- Every time a user reads is clip time: the replay's hit times now start at the clip's first usable instant (the test clip's forearm hit moved from "0.40 s" to 0.53 s).
- A load or mouth instant at the movement's first or last instant (or in a window there) is adjusted by stage 2 like any other; an end instant outside the bite keeps no change.
- The bite is always found again with the run's own settings (identical to the stored bite at the defaults, because a track's bite is now computed from the movement as the file keeps it); `--set` keys that shaped the track before the bite are refused with `--track`, saying that this version cannot change them for a track (`track --set` takes only `body.*`).
- What was weak in the tracking (person missed in frames, proportions that fell back, time trimmed, frames left out as jumps, camera turning) is printed once by `score`, `search` and `holder` with `--track` and kept in `result.json` (`tracking_warnings`), `report.html` and `holder.json`, in the words `track` prints.
- A hit on the trunk or the head gives its distance (or depth) and the margin; clearances and gaps are shown to two decimals rounded down, and `result.json`'s clearances likewise.
- A carry tilt or an approach to the mouth that the adjusted movement still leaves beyond its limit is a warning on the pose, the angle and the limit to a tenth of a degree; the status does not read it (what "feasible" means is the owner's decision).
- A hand that jumps about throughout a clip (no run between jumps as long as `min_run_s`) is refused instead of switching the jump rule off.
- `track` writes the tracker's landmarks beside `--out` before the fit can refuse, says so, and takes `--start` and `--end` on a landmarks or track file; a track file tracked again keeps its typed camera pitch and proportions unless new ones are typed, and says which.
- Sentences no longer round onto their limits or name a time before the clip (the gap to a tenth, the lost time to a hundredth); pose numbers are given to a tenth in words.
- The search's table is followed by "Holders are not checked here; a feasible pose may still be refused when built."
- `tools/video_models_from_spike.py` removes what it made for a source whose files do not match.

On the test clip, the statuses are as before (one feasible pose for each
hand posture; every other listed pose under the trunk's margin at 0.13 s;
no holder of a feasible pose builds); the feasible poses moved by up to
2.3 mm and 0.8° through the refinement's sensitivity to the bite's
sixth-decimal change, so the two hand postures' poses are no longer the same
one. In the fewer-frames record the verdict is unchanged; the 12-frame
search's false "stays 14 mm from the scoop however the movement is
adjusted" is now a hit on the trunk, and the second 30-frame track has two
feasible poses whose holders are all refused.

### The interface, built 2026-12-21

**What was built.** `easybite gui` has a VIDEO group under CONDITIONS
(`src/easybite/gui/video.py`, `tracking.py`, `videopanel.py`,
`videopage.py`, with branch points in `app.py`, `results.py`, `panels.py`,
`scene3d.py` and `state.py`). Every line of 5.12 is there as the decisions
below qualify it (a standing notice for a missing extra only, missing model
files said when "Track" is pressed) and as "Built differently from that
plan" below says (the time line spans the tracked part of the clip; a
dragged marker runs the results again only when they are a finished video
run of the same track, with rows): "Upload a clip"
(`.mp4`, `.mov`, 150 MB) with a dialog for the height and the arm, and
"Open a track file"; a standing notice without the video extra; tracking in
the background with the tracker's progress ("Tracking frame 1 of 222"),
"Fitting the movement" and "Cancel tracking"; the VIDEO MODE badge until
"Clear video"; the PERSON, CONDITIONS and DISH groups read-only with what the
track gives; the hand posture selection, "From the clip" and "Default",
followed by the hand and the band; a time line with the load and mouth
markers, which find the bite again; "Score this pose" and "Search for best
poses" running the video score and search; the body at the table with the
scoop marker and no dish; the results table with 5.12's columns; a row
playing its movement with a switch between the recorded and the adjusted
one; "Generate holder" building as `holder --track` does and replaying on
the adjusted movement. 7.1.9's interface part is tested through NiceGUI's
simulated user (`tests/test_gui_video_state.py`,
`tests/test_gui_video_page.py`, `tests/test_gui_tracking.py`): video mode,
a dragged marker, and the page back to its own setup on "Clear video". The
test clip's committed landmarks, opened as a landmarks file and searched
from the page, give the command line's rows
(`test_the_test_clips_landmarks_through_the_page`), and the real clip,
uploaded and tracked through the page on the GPU, gives landmarks within
the backend test's tolerance of the committed ones and the command line's
rows for its track (`test_the_test_clip_tracked_through_the_page`, marked
`gpu`, run once on 2026-12-21: passed in 223 s). `docs/video.md` ("In the
interface") and `docs/validation.md` ("Video: the interface on the test
clip") have what the page showed.

**The plan's decisions beyond 5.12, each with its reason.**

1. *Landmarks files open too:* "Open a track file" takes a landmarks file,
   asks for the height and the arm, and fits it in the background without
   the GPU. The track command's refusals tell the user to track the
   landmarks again; the page must offer that remedy.
2. *Start and end:* the clip dialog has two optional fields, in seconds,
   because the refusal sentences tell the user to trim with `--start` and
   `--end`.
3. *Two downloads in the VIDEO group:* the track file, so two minutes of
   tracking are not lost with the page, and, when the tracker ran, its
   landmarks.
4. *A warnings column:* it shows how many warnings a pose has; the sentences
   are in the opened row with the reason and both sets of numbers. The plan
   gave no reason.
5. *Dragging a marker* finds the bite again and, if the results shown are a
   video run's and nothing is running, starts the same kind of run again: a
   video score or search takes seconds.
6. *Not offered in video mode:* "Export reference file", the ghost pose and
   "edit values". Video settings stay a command-line matter in this version,
   as `--export-reference` is refused with `--track`.
7. *Whose it is:* the setup, a loaded track included, belongs to the page;
   the tracking job belongs to the server, as a run does, so a page opened
   during tracking shows its progress and opens its track when it finishes.
8. *Which movement plays:* a watched row plays its adjusted movement first,
   the one its status and its holder's replay are about; the caption always
   names which one is playing.
9. *Cancel:* a cancelled video search gives no rows (the video search returns
   nothing when cancelled), and the page says so.
10. *Before any run* a loaded track is drawn as its recorded movement, paused
    at the mouth instant, with the utensil at the typed pose. The plan gave
    no reason.
11. *Missing model files* are reported when "Track" is pressed, with the
    tracker's own sentence, not by a standing notice: checking earlier would
    load the tracker's module into the page. A missing video extra is a
    standing notice, as 5.12 says.

**Built differently from that plan.**

- The time line spans the tracked part of the clip, from its first tracked
  instant to its last, not the whole clip: the track holds no movement
  outside it, so there is no instant there to type.
- A dragged marker runs the results again only when they are a finished
  video run of the same track, with rows, and nothing is running: another
  track's run, a level 1 run, or a cancelled search with no rows is not
  run again with this track's instants.
- The Weight field and the dish's three numbers ("From table edge",
  "Sideways", "Variation radius") are hidden in video mode, and come back
  with their own values on "Clear video": weight only scales the model's
  masses, a video run is kinematic and a track has no dish, so numbers that
  play no part are not shown as if they did. The two dish tick boxes stay,
  unticked and greyed: they say "no dish".
- In every message the page or the tracking job gives, a path inside the
  server's temporary folder is replaced by the file's own name, and the
  folder itself is never named; the sentence is otherwise the command
  line's. The page must not show a server folder.
- Pressing "Track" without a height says "Type the person's height in
  centimetres first." (the command line's sentence names `--height`, which
  the page does not have). A height the program refuses (`person.body_dims`)
  is refused with its sentence before anything starts, not by the fitting
  after minutes of tracking.
- A video score's progress line is a new sentence, "Scoring this pose along
  the tracked movement": the page's other one ("at every tested point") is
  false for a video run. So is a video search's line before its first step,
  "Searching along the tracked movement".
- When the one scored pose is rejected, its reason is also shown under the
  table: a rejected row is never watched, so otherwise the page would say
  "rejected" and nothing else.
- A newly opened track that cannot be prepared is not loaded: the page keeps
  what it had and the group shows the sentence.
- The plan's "mouth marker at the clip's first instant" case gives the
  command line's `--load-time ... must be before the mouth window` sentence,
  not the one for no time before the mouth (`NO_TIME_BEFORE_MOUTH`), which
  the time line cannot produce. Dragging one marker past the other swaps
  their roles (Quasar's range, from the library's source; not seen in a
  browser), so the lower marker is always the load instant and the upper
  one the mouth instant: a mouth marker at the clip's start has the load
  marker there too, and both instants are typed.
- A video holder's lines are the holder's own lines, then the pose's status
  ("Status: ..."), as `holder --track` prints them; the tracking warnings
  are shown once, in the results' notes, and not repeated under the holder
  (the holder's files still carry them).
- A rejected pose's holder cannot be built at all: the holder generator
  refuses on the same check of the hand, and a rejected row is never
  watched, so no button is offered for it.
- The page that started a tracking job (by the job's number, which goes up
  with each job) opens its track whatever it has loaded; another page opens
  it only if it has no track loaded; a page opened after the job finished
  does not.
- A clip left in the dialog without "Track" is deleted when the dialog is
  closed and also when its page goes for good (NiceGUI deletes the page's
  client); a clip whose saving fails partway is deleted, and the dialog
  says "The clip could not be saved: ..." with the reason.
- An opened file keeps a trailing `.track` as it keeps `.landmarks`: the
  page's own `dinner.track.json`, downloaded and opened again, keeps its
  name in the badge and in a holder's `easybite score --track` command.
- A landmarks file's job offers no landmarks download: the tracker did not
  run, and the user already has the file.
- `SceneView.show_points([])` works on a scene without a dish (it clears the
  dots and asks nothing of the dish), which video mode needs.

**Still open, for the owner.**

- The search still does not check that a holder can be built for the poses
  it lists, so on the test clip "Generate holder" ends in a refusal for
  every listed pose (A: "The bridge goes 4.6 mm into the model hand, deeper
  than the band's own overlap (1.8 mm).").
- Video settings (`--set`, `--no-hand-check`, `--sample-fps`, `track
  --set body.*`, a typed camera pitch) cannot be changed on the page.
- Nobody has looked at the page in a browser: every check went through
  NiceGUI's simulated user. From the library's source: Quasar's range
  swaps the two thumbs' roles when one is dragged past the other, and the
  page types each thumb by its position after release; the thumbs' labels
  change on release, not during a drag. Unseen: the greyed "Upload a clip" button,
  the tracking progress bar, the dialog's layout and the badge's place.
- The `--load-time` sentence for both markers at the test clip's first
  instant names a mouth window "which starts at -0.02 s", a time before the
  tracked part of the clip: the sentence is `video/bite.py`'s, unchanged by
  the interface, and the terminal shows it too.
- The time line's refusals name the command line's options ("--load-time",
  "--mouth-time"): the page shows the command line's sentences as they are.
- A rerun after a dragged marker scores the pose typed now, not the pose of
  the row shown.
- A page whose tracking job finishes with a track, while another page
  starts a job before the first page looks again (a 0.25 s window), does
  not open that track (it stays in the temporary folder until the server
  stops); it no longer opens the other page's track instead.
- A file of another type rejected by the browser reads "must be at most 150
  MB", as the page's other uploads do; the test suite imports the interface
  for every session; `Tracking`'s thread wrapper repeats `Runs`'; and the
  other minor findings deferred from the tasks before the tracking job.
- The whole suite's run in this plan's last task (1362 passed, 1 skipped)
  was made in an environment without the video extra, so
  `tests/test_video_backend.py` was skipped as a whole (its tests need
  OpenCV); the baseline before this plan (1279 passed, no skip) had the extra
  installed. The extra was not installed into the project's environment.

**After the final review.** The review of the whole branch found nothing
critical or important; one fix wave then changed what a user sees or what
touches footage. The idle caption reads "Recorded movement, utensil at the
typed pose (not a result): mouth, 4.78 s" on the test clip, in place of a
sentence joined to the phase by a colon. A video search's first line, before
its first step, is "Searching along the tracked movement", not "Step 0 of
0: ". A clip left in the dialog is deleted when its page goes for good, and
a clip whose saving fails partway is deleted with a sentence in the dialog.
Every message of the tracking job names files by their names, never the
server's folder. The height is checked when "Track" is pressed, as the rest
of the program checks it. A page opens the track of the job it started by
that job's number, so it no longer opens another page's track. A reopened
`dinner.track.json` keeps its name. The dish's three numbers are hidden in
video mode, as Weight is. A test was renamed for what it asserts
(`test_a_rejected_poses_holder_is_refused_and_says_there_was_no_replay`) and
puts the server's watched row back whatever happens. Left open, as the
list above says: the search not checking that a holder can be built, the
video settings not editable on the page, the page not seen in a browser,
the mouth window "which starts at -0.02 s", the option names in the time
line's refusals, the pose a rerun scores and the deferred minor findings;
and, of the 0.25 s window, the page that does not open its own track.
