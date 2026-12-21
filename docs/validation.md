# Validation against published eating data

This document records whether easybite's simulated eater moves like people do,
and what the acceptance checks found when they were run for real on
2026-12-17. It records failures as well as passes: the outcome of each check
was not known before it was run, and no value was tuned to make one pass.

The checks are the tests in `tests/test_validation.py`. They solve real bites
and run three full searches, so they are left out of the default test run.
Run them, on an otherwise idle machine (one check measures time), with

    OMP_NUM_THREADS=1 uv run pytest -m validation -v

Each test writes what it measured under `results/validation/` (git-ignored):
a `result.json` per run, the published-versus-model comparison of check 1 in
`results/validation/acceptance-1-ordinary-grip/comparison.json` (when a
movement is found), and the default search's duration and progress in
`results/validation/search-speed/` (`elapsed_s.txt`, `progress.txt`). The two
speed runs quoted below were kept as `search-speed-200-100/` and
`search-speed-24-12/`.

## Summary

| check | outcome | in one line |
|---|---|---|
| 1. healthy, ordinary grip, against published ranges | **fails** | no movement is found with either grip (first attempt, and the grip corrected from the hand's geometry), so no joint can be compared; with the corrected grip the closest attempt (pitch scoop) misses the stroke path by up to 6.6 mm (2 mm allowed) and ends the stroke 19.4° from its tilt (10° allowed). Why: with the spoon held rigidly in the pen grasp and within 10° of level at the stroke's end, no placement of the hand that was found keeps it clear of the table, even without the arm (see "Why the pen grasp has no movement"). Context only, conditions not matched (palm-fixed poses, plate on a table, against free-grip studies): the model's movements raise the arm to 76–96°, against about 50° |
| 2. fixing the wrist increases other movement | passes | the shoulder lifts 2.5° more; people's abduction rose 23° and their thorax flexed 7° more, which the model does not show |
| 2a. the scoop is real and the cheaper style is used | passes | roll used (0.3659); pitch alone 0.3712 |
| 3. for a fixed wrist the search beats the ordinary grip | passes, without a comparison | neither grip has a movement for a fixed wrist; the search finds 83 feasible poses (not rerun for the corrected grip) |
| 4. an impossible bite is reported honestly | passes | locked straight elbow named; 1% shoulder strength named as strength |
| bowl search (added) | 77 of 300 poses feasible | the bowl can be eaten from, but its robust poses are poor ones |
| 6. the default search within 15 minutes | **fails** | 7358 s; 2813 s even with 24 + 12 poses; cannot fit by lowering the rounds |

All searches in this document were run before the search stopped trying
holds that point the utensil back toward the wrist (see "Owner checkpoint"),
with a swing range of −90° to 90°. They have not been rerun; their counts,
times and short lists would differ now.

Run on 2026-12-17: `uv run pytest -m validation -v -k test_search_speed`
(twice, with the round sizes below), then
`uv run pytest -m validation -v -k "not test_search_speed"` with the first
grip (1 failed, 5 passed, 12446 s), each with `OMP_NUM_THREADS=1` and
nothing else running. After the grip was corrected: check 1 alone
(`-k test_healthy_eating_ranges_fall_inside_published_ranges`, failed, 72 s)
and the corrected grip scored for check 3 without rerunning the search.

## The published studies

The published numbers are in `tests/data/eating_rom.toml`, each with its
study, table and the model joint it maps onto. Every number there was read
in a source retrieved on 2026-12-17; none is written from memory. Five
studies were named for this task; the table says which could be read and
which were used.

| study | retrieved from | used |
|---|---|---|
| Nakatake et al. 2021, *PLoS One* 16(10):e0259184 (PMC8553040): 45 adults eat yogurt with a spoon from a bowl on the table, in four phases | Europe PMC full-text XML, and supplementary tables S1–S3, S5 from journals.plos.org | yes: the main reference |
| Inagaki et al. 2025, *Front. Sports Act. Living*, doi 10.3389/fspor.2025.1646326: 31 adults, simulated eating with a spoon from a bowl held in the other hand | publisher HTML (frontiersin.org) | yes: shoulder elevation, plane of elevation, elbow |
| Gates et al. 2016, *Am J Occup Ther* 70(1) (PMC4690598) | PMC page, through the web-fetch tool | no: it has no eating task (its nearest is drinking from a cup) |
| Doğan et al. 2019, *Gait Posture* 70:141–147 (PubMed 30875600) | abstract only: the publisher refused the full text (HTTP 403) and no open copy exists | no |
| PMC7365217, named in the task as "the spoon-feeding study with a wrist orthosis" | publisher PDF (J-STAGE) | recorded, not compared: it is Nakatake et al. 2017, *Prog Rehabil Med* 2:20170011, gender differences in eating with a spoon, from the same laboratory, set-up and recruitment years as Nakatake 2021, so very likely the same people; it is not an orthosis study |
| Chiba et al. 2026, *J Funct Morphol Kinesiol* 11(2):135, doi 10.3390/jfmk11020135: 17 adults eat yogurt with a spoon, free and with a wrist–forearm orthosis | publisher HTML (mdpi.com) | yes: the orthosis study, found by searching for the one the task describes |

A second orthosis study turned up in the search (Influence of static wrist
orthosis on muscle activity and shoulder and elbow range of motion,
*Fisioterapia e Pesquisa*, scielo.br); its task is pouring water from a jug,
not eating with a spoon, so it is not used.

### How each study's joints map onto the model

The model's joints (see `src/easybite/body.py`): `shoulder_lift` is the upper
arm's elevation from hanging, relative to the trunk, in any plane;
`shoulder_plane` is the plane of that elevation (0° out to the side, 90°
straight ahead); `shoulder_rotation` turns the arm about its own axis
(inward positive); `elbow_bend` is 0° straight; `forearm_rotation` is 0°
with the thumb forward and the palm facing the body, positive turning the
palm down (pronation); `wrist_bend` is positive toward the palm (flexion);
`wrist_side` is positive toward the little finger (ulnar deviation); the
trunk leans from upright and `neck_bend` is chin down. The model has no
shoulder girdle (clavicle and scapula) and the pelvis does not move.

**Nakatake 2021** (Xsens MVN; each angle is the distal segment relative to
the proximal one; zero is standing with the arms alongside the body and the
palms facing forward):

| published | model | mapping |
|---|---|---|
| elbow flexion | `elbow_bend` | the same angle |
| forearm pronation | `forearm_rotation` + 90° | zero is palms forward, which is 90° of supination from the model's zero |
| wrist flexion (+) / extension (−) | `wrist_bend` | the same sign |
| wrist radial (+) / ulnar (−) deviation | −`wrist_side` | opposite sign |
| shoulder flexion, abduction, internal rotation | none | measured between the upper arm and the shoulder (scapula) segment, which the model does not have; the model's elevation is relative to the trunk |
| C7–T1, T8–T9, L5–S1 flexion | none | single spinal levels; the model's neck and trunk joints each stand for a whole region |

The four phases are mapped onto the model's phases: reaching (taking the
spoon to the bowl) onto `return`, spooning onto `load` (reach in, stroke,
lift), transport onto `carry`, mouth onto `mouth`. The article gives the
phases only as figures; their per-phase means and ranges in
`eating_rom.toml` are computed from the 45 individual values in its
supplementary tables S3 and S5 (recomputing Table 1 from S1 and S2 the same
way reproduces it exactly).

**Inagaki 2025** (markers, Visual3D, ISB frames):

| published | model | mapping |
|---|---|---|
| shoulder elevation (humerus to thorax, Z-Y-Z second angle) | `shoulder_lift` | the same angle: elevation of the arm from the trunk's long axis |
| plane of elevation at peak elevation (0° frontal, 90° sagittal) | `shoulder_plane` at the instant `shoulder_lift` is largest | the same angle |
| elbow flexion | `elbow_bend` | the same angle |
| shoulder axial rotation | none | the article gives external rotation as positive in its methods yet calls −59.7° "externally rotated" in its results; the zero is not stated |
| forearm pronation | none | the zero is not stated |
| wrist palmar flexion | `wrist_bend` | maps, but not compared (see the next paragraph) |
| trunk flexion (thorax to laboratory), neck flexion (head to thorax) | none | the zero of each depends on how the markers define the thorax and head frames |

Each of its trials began and ended with the hands on the knees, a posture
outside the model's bite (which starts and ends over the dish). So only the
maxima that happen with the spoon at or near the mouth are compared:
shoulder elevation, the plane at peak elevation and elbow flexion. The
minima (elbow 48°, elevation 20°) belong to the hands on the knees.

**Nakatake 2017** uses the same system and definitions as Nakatake 2021;
its shoulder angles are stated as between scapula and upper arm. Its men's
and women's values are recorded in `eating_rom.toml` but not compared,
since its participants very likely appear in the 2021 study.

**Chiba 2026** (Noraxon MyoMotion inertial sensors, the vendor's MR3.14
model): maxima over the feeding cycle, free and with the orthosis. Its
shoulder abduction is the arm relative to the trunk in the vendor's model,
not elevation in any plane, so it is compared with the model's
`shoulder_lift` by the direction of change only; likewise thoracic flexion
with `trunk_lean_forward`, elbow flexion with `elbow_bend`.

## The ordinary-grip pose

Check 1 needs a pose that stands for an ordinary grip in the model's hand.
No person was available to hold a spoon, so the pose is derived from the
grip the studies describe (Nakatake 2017: all its participants held the
spoon in a pen grasp) and from the model's hand. Two grips were fixed in
turn. Both are recorded here so a reader can judge. Neither was chosen by
looking at any model-versus-published number, and no bite was solved while
choosing either. `tools/grip_geometry.py` prints each grip's landmarks and
per-shape clearances (saved in `results/validation/grip-geometry/`) and
draws it from five sides; one view of each grip is kept in this repository
([first grip](img/validation-grip-first.png),
[corrected grip](img/validation-grip-corrected.png)).

The model's hand (relaxed posture, 1.70 m person, palm frame of
`docs/palm-frame.md`, in mm): the palm solid spans x −51 to 51, y −28 to 0,
z −40 to 40. The index knuckle is at (51, −14, 30) and the index tip at
(99, 51, 30). The thumb's MCP joint is at (25, −6, 63) and its tip at
(73, 26, 91). Finger and thumb segments are capsules of radius 8.3 mm.
The relaxed thumb is spread far from the index: its tip is 70 mm from the
index tip.

### First attempt: Pose(40, 10, 35, 90, −30, −45)

It was meant as a pen grasp, with the handle's free end resting in the web
space. The hand's geometry shows otherwise:

- The handle's free end is at (5, −10, 35) mm: inside the palm solid, at
  mid-length near its thumb-side edge. The web space (midway between the
  index knuckle and the thumb's MCP joint, (38, −10, 47)) is 20 mm from
  the handle's axis and lies 28 mm further along it.
- The handle passes into the palm (−9.1 mm) and through the index finger's
  middle and distal segments (−5.3 and −8.8 mm). It clears the thumb's
  metacarpal by 3.0 mm.
- The thumb does not reach the handle: the thumb tip is 56 mm from its axis.
- The working end, at (139, 64, 38), is 40 mm beyond the index tip in x,
  not 6 cm as first written.

So this was not a pen grasp in the model's hand: the spoon lay in the palm
and across the index finger. No movement was found with it (check 1,
first attempt).

### Corrected grip: Pose(59, 11, 53, 74, −44, −46)

The criteria were written before the pose was looked for. They come from
the anatomy of a pen (dynamic tripod) grasp, not from any joint angle:

1. The handle rests in the first web space. Its axis passes through the
   web-space landmark, midway between the index knuckle (MCP joint) and the
   thumb's MCP joint, outside the palm solid.
2. It is held between the thumb pad and the index pad. Its axis passes
   through the pinch landmark, midway between the thumb tip and the index
   fingertip.
3. Its free end reaches just past the web space (10 mm).
4. The bowl lies beyond the index and middle fingertips.
5. The bowl's open side faces away from the palm, halfway between the
   thumb and the back of the hand (the side the index pad rests on). This
   is made perpendicular to the handle.
6. No part of the spoon passes into the palm or the thumb's metacarpal,
   which do not move round a handle.

What a rigid relaxed hand cannot represent: its fingers do not close on the
handle. In a real pen grasp the thumb and index pads press on the handle
and the middle finger supports it from below. Here the thumb tip and the
index tip are each 33.5 mm from the handle's axis (the table below gives
the gaps from the spoon's surface: 15.5 mm to the thumb's last segment and
21.0 mm to the index finger's), and the middle fingertip 55 mm. Overlaps with finger
segments beyond the knuckles would therefore be accepted (real fingers wrap
there), but this pose has none.

`pen_grip()` in `tools/grip_geometry.py` builds the pose from criteria 1–5
alone: (58.8, 11.0, 52.7, 73.8, −43.9, −46.4), rounded to whole millimetres
and degrees. With the rounded pose:

| landmark | in the palm frame (mm) | along the handle from its free end | from the handle's axis |
|---|---|---|---|
| handle's free end | (31, −17, 45) | 0 | |
| web space | (38, −10, 47) | 9.8 mm | 0.4 mm |
| thumb tip | (73, 26, 91) | 68.0 mm | 33.4 mm |
| pinch (thumb tip–index tip midpoint) | (86, 39, 61) | 79.7 mm | 0.1 mm |
| index tip | (99, 51, 30) | 91.3 mm | 33.5 mm |
| middle tip | (104, 60, 10) | 96.8 mm | 55.3 mm |
| working end | (138, 87, 79) | 152 mm | |

The handle points along (0.69, 0.70, 0.20): toward the fingers and 44°
out of the palm's plane, as a pen points down from the web. The bowl begins
about 125 mm from the free end (the neck that joins it to the handle starts
at 115 mm; `tools/make_example_utensils.py`), beyond the index and middle
fingertips (criterion 4). The bowl's up side is (0.12, −0.63, 0.77), toward the thumb
and the back of the hand (criterion 5).

Signed distance from the spoon to each shape of the hand (mm; negative
would mean inside):

| palm | thumb metacarpal | thumb proximal | thumb distal | index proximal | index middle | index distal | middle proximal | middle middle | middle distal | ring and little |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.5 | 8.7 | 8.7 | 15.5 | 9.0 | 21.3 | 21.0 | 27.3 | 40.6 | 41.8 | 46.6 or more |

The corrected grip passes the hand check (1.5 mm clear). Check 1 still
scores it with the hand check off, as the brief says, which makes no
difference here. Seen in the stills, the handle comes out of the web
between the thumb and the index finger and points away from the palm, and
the bowl sits past the curled index fingertip. Thumb and fingers hover
around it without touching.

The pose is `ORDINARY_GRIP` in `tests/test_validation.py`. It was fixed
before check 1 was run with it and is not changed after. There is no third
grip.

A real grip is not fixed: people move the spoon in their fingers while they
eat, and the spoon's angle in the hand changes between scooping and the
mouth. The model holds it rigidly, so it must make every change of the
spoon's angle with the wrist, forearm and shoulder. Differences in the
wrist and forearm are therefore expected even if the model were right about
everything else.

## What the measures mean

- The headline effort is the largest strength share over the arm joints
  only (shoulder to wrist); the trunk's and neck's shares are in the
  per-joint numbers.
- A joint's margin skips a limit that coincides with its neutral angle (the
  hanging arm's 0° shoulder lift is not "at its limit").
- RULA uses five estimated thresholds (`[rula]` in `defaults.toml`) and does
  not score the lower arm's "across the midline or out to the side"
  adjustment, nor raised shoulders, neck twist or side bend, for which the
  body has no joints.
- `shoulder_lift` is elevation from hanging in any plane; published
  shoulder flexion and abduction angles are not split the same way, so they
  are compared only where a study reports elevation itself (Inagaki 2025).

## Check 1: a healthy person with an ordinary grip moves like people (fails, with both grips)

`evaluate_pose(RunConfig(scene=SceneSetup(radius_cm=0), check_hand=False), ORDINARY_GRIP)`:
healthy person, spoon, plate 20 cm from the table edge and 5 cm sideways,
one position, the hand check off.

**No movement was found with either grip**, so no model joint angle could
be put beside a published one. For both, the solver's reason was "the
target is out of reach during loading the food (4 starting guesses, 3 scoop
variants, 0 refinements tried)", blocker `unknown` / `working_end` in the
load phase.

"By how much" comes from the solver's first stage, repeated rule by rule by
`tests/stage_a_diagnosis.py`. The check calls it whenever it finds no
movement. It shows, for each scoop variant, the attempt that came closest
and every rule it breaks. Its outputs:
`results/validation/acceptance-1-first-grip/stage-a-diagnosis.txt` (first
attempt, run with
`OMP_NUM_THREADS=1 uv run python tests/stage_a_diagnosis.py --pose 40,10,35,90,-30,-45 --out …`)
and `results/validation/acceptance-1-ordinary-grip/stage-a-diagnosis.txt`
(corrected grip, written by the check). Every figure below is from those
files. In both, no joint is within 0.5° of a limit at any key instant, so
the solver names no joint.

Rules broken by the closest attempt, corrected grip (stroke start, middle
and end are at 0.6, 1.1 and 1.6 s):

| variant | stroke path (2 mm allowed) | stroke tilt (10° allowed) | other |
|---|---|---|---|
| pitch (largest rule value 9.8) | 2.2, 6.6, 2.2 mm | 19.4° at the end | the stroke's place slightly outside the dish floor (rule value 0.34) |
| roll, left edge down (13.8) | 2.6, 3.7, 2.2 mm | 19.3°, 22.2°, 43.6° | hand 4.4 mm inside the table's collision margin at mid-stroke; spoon 19.1° from level at the mouth (15° allowed); end 3.4 mm off (3 mm allowed); stroke place outside the dish floor (1.52) |
| roll, right edge down (49.4) | 13.0, 4.6, 14.2 mm | 22.3°, 27.7°, 13.6° | start 3.8 mm and end 7.0 mm off (3 mm allowed); hand 1.7 and 3.0 mm inside the table's margin; stroke place outside the floor (0.40) |

Rules broken by the closest attempt, first attempt:

| variant | stroke path (2 mm allowed) | stroke tilt (10° allowed) | other |
|---|---|---|---|
| pitch (15.0) | 3.2, 6.2, 8.0 mm | held | none |
| roll, left edge down (10.7) | 5.1, 4.9, 6.8 mm | 12.2° and 10.8° at mid-stroke and end | hand 0.4 and 0.2 mm inside the table's margin |
| roll, right edge down (150.8) | 7.8, 5.1, 24.6 mm | 24.8°, 26.4° at start and mid-stroke | start 9.7 mm, mouth 6.9 mm, end 4.0 mm off (3 mm allowed); hand up to 1.9 mm inside the table's margin; stroke place outside the floor (1.36) |

So, with the spoon held rigidly where a pen grasp would hold it, the model
cannot make the bowl follow the scoop stroke (4 cm long, 1 cm deep, entered
30° tip-down; all estimates), from any of its four starting postures. The
corrected grip comes closer on the path (the pitch scoop is within 0.2 mm
at the stroke's start and end) but cannot bring the spoon level by the
stroke's end. Whether a different start would succeed, or whether the rigid
grip, the stroke and the arm's ranges together forbid it, these runs cannot
tell (a later probe finds that it looks impossible, from a sampled search
rather than a proof: see "Why the pen grasp has no movement" below). People change the spoon's angle in their fingers while they scoop;
the model cannot.

As the task asks, the check stops here for the owner. Neither grip was
changed after it was run, and there is no third grip.

### For context only: palm-fixed poses against the free-grip studies

Since no ordinary-grip movement exists to compare, the table below puts the
published values beside movements the model does find for a healthy
person. The conditions do not match, so these are not a validation of the
model:

- **Grip.** The model's movements use palm-fixed poses: the test pose (the
  project's running example of a palm-clip pose) and pose A, the best pose
  of the default search. People in the studies held the spoon freely in a
  pen grasp.
- **Dish and table.** The model eats from a plate 20 cm from the table's
  edge and 5 cm toward the eating arm, on a 74 cm table, 4 cm above its
  hanging elbow (70 cm), seated at 45 cm. Nakatake's participants ate
  yogurt from a bowl (15.5 cm across, 4.5 cm deep) at the body's midline,
  at the distance of the middle fingertip with the elbow bent 90°, on a
  table at elbow height, 10 cm from the trunk, seated at 40 cm. Inagaki's
  participants held the bowl up in the other hand and simulated eating.

Published values are mean ± SD; the model's difference is in SDs.

| published | Nakatake 2021 / Inagaki 2025 | test pose (0, 15, 20, 20, 0, 0) | search pose A |
|---|---|---|---|
| elbow flexion, max | 129.0 ± 9.4 | 108.3 (−2.2) | 118.0 (−1.2) |
| elbow flexion, min | 95.7 ± 10.2 | 76.0 (−1.9) | 86.5 (−0.9) |
| forearm pronation (0 = palms forward), max | 103.7 ± 18.8 | 146.6 (+2.3) | 103.1 (0.0) |
| forearm pronation, min | 22.9 ± 15.9 | 80.0 (+3.6) | 50.1 (+1.7) |
| wrist flexion, max | −16.7 ± 15.2 | 5.9 (+1.5) | 5.9 (+1.5) |
| wrist flexion, min | −32.4 ± 12.7 | −20.3 (+1.0) | −7.2 (+2.0) |
| wrist radial deviation, max | 4.6 ± 10.0 | −0.1 (−0.5) | 0.1 (−0.4) |
| wrist radial deviation, min | −13.9 ± 7.5 | −0.7 (+1.8) | −1.1 (+1.7) |
| shoulder elevation, max (Inagaki) | 49.7 ± 11.1 | 95.8 (+4.2) | 75.8 (+2.4) |
| plane of elevation at peak (Inagaki) | 61.0 ± 10.9 | 68.7 (+0.7) | 57.8 (−0.3) |
| elbow flexion, max (Inagaki) | 121.4 ± 4.2 | 108.3 (−3.1) | 118.0 (−0.8) |

What differs, under those unmatched conditions:

- The palm-fixed movements raise the arm 76° (pose A) to 96° (test pose)
  from hanging, against about 50° in Inagaki's participants. In the renders
  the elbow is at shoulder height at the mouth.
- With the test pose the forearm turns between 80° and 147° of pronation
  (counted from palms forward, as in the table), so it never turns the palm
  up as far as people do toward the mouth (their least pronation is about
  23°). Pose A's largest pronation matches people's (103°); its least is
  50°.
- The model barely moves the wrist sideways (under 2° over the bite), where
  people's range is 14–21° (Nakatake 2017, men and women).
- Per phase (Nakatake 2021, S3 and S5), with the test pose the model's
  elbow is 19–24° less bent than people's in every phase, and its forearm
  is about 63° more pronated during the carry and at the mouth.

Why the arm rises so far is not known; nothing here tests a cause. The
hypotheses, none tested: the geometry of a spoon fixed to the palm (only
the arm can turn it); the dish's place and the table's height, which differ
from both studies; the cost's effort and smoothness terms; the model's
shoulder centre, which does not move. (The model has no shoulder girdle,
but that alone does not explain a larger elevation: Inagaki's elevation
is measured between the arm and the thorax, so it already includes the
shoulder blade's motion.)

One explanation can be ruled out for the posture term. The posture cost
weights each joint's offset from neutral by its range and weight. At the
instant of peak lift, one more degree of shoulder lift adds 0.0089 (test
pose) and 0.0070 (pose A) to the posture cost, while one more degree of
elbow bend adds 0.0025 and 0.0034. These come from
`uv run python tools/posture_cost_slope.py RESULT_JSON [LABEL]`, saved in
`results/validation/posture-cost-slope/`. So at the measured postures the
posture term makes further lifting two to three and a half times dearer
than further elbow bend. It does not favour lifting.

## Why the pen grasp has no movement

**With the rules as they are, the pen-grasp bite (`ORDINARY_GRIP`,
Pose(59, 11, 53, 74, −44, −46)) looks impossible for this model, and the
solver's starting guesses are not what fails.** At the end of the scoop
stroke the spoon must be within 10° of level, bowl up, with its working end
on the food's surface 30 mm above the table. Held rigidly in this grip, an
exactly level spoon puts the lowest point of the hand 68.9 mm below the
working end, 38.9 mm into the table. Even a hand with no arm, placed and
turned anywhere the stroke's rules allow, was found at best 13.9 to
16.7 mm inside the table top at the stroke's end, where the rules need it
2 mm clear of it (a sampled search, not a proof).

### How it was measured

Every run uses check 1's set-up: healthy person, spoon, plate 20 cm from
the table's edge and 5 cm sideways, one position, hand check off. The
experiments repeat the solver's first stage (stage A), which looks for a
posture at each key instant of the bite only, one problem per scoop variant
(pitch; roll with the left edge down; roll with the right edge down). The
stroke's key instants are its start, middle and end, at 0.6, 1.1 and 1.6 s.
An attempt is **feasible** when every rule it keeps holds as the solver
measures it: each rule value, re-measured with MuJoCo's exact distances, at
most `[solver] feasible_below` (0.05). A rule's value is at or below 0
when it holds and about 1 when clearly broken (for example 5° past an
angle's tolerance, or 2 mm inside the collision margin); an attempt's
"largest rule value" is its worst rule. Each attempt starts either from one
of the solver's own four starting postures, or from a random one: every
free joint uniform in its range (numpy seed 1000 + i, so fixed), raised
clear of the table as the solver raises its own, with a uniform random
stroke heading. Where rules are left out, the problem is a copy of stage A
without them (`StageAX` in `tools/pen_grip_probe/probe_common.py`),
otherwise identical; where a number is changed, it is given as a run
override.

The scripts and how to run them are in `tools/pen_grip_probe/README.md`;
everything they write goes to `results/validation/pen-grip-probe/`. These
measurements were first made on 2026-12-17 by a read-only probe at commit
424f484, from scratch scripts. The scripts were then tidied into
`tools/pen_grip_probe/` and run again from the repository at commit
fa94448, with 8 worker processes. Every number in this section comes from
that second run, except the stages B and C results under "What this does
not show", which come from the probe's own run only. The second run agreed
with the first wherever the first had a number: start by start for the
stage A runs, and to the printed 0.1 mm for the geometry.

### Many starts: no start reaches the key instants

`OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run python tools/pen_grip_probe/many_starts.py`,
output `results/validation/pen-grip-probe/many_starts.txt`. The solver's own
stage A, from its four starts plus 20 random starts (test pose, as a
control) or 150 random starts (pen grasp), per scoop variant:

| pose | variant | feasible starts | lowest largest rule value | the solver's four starts |
|---|---|---|---|---|
| test pose, Pose(0, 15, 20, 20, 0, 0) | pitch | 23 / 24 | −0.35 | −0.11, −0.00, −0.07, −0.03 |
| test pose | roll, left edge down | 20 / 24 | −0.29 | 2.26, −0.15, −0.09, −0.01 |
| test pose | roll, right edge down | 0 / 24 | 10.5 | 183, 134, 161, 28 100 |
| pen grasp | pitch | **0 / 154** | 2.11 | 145, 102, 115, 9.77 |
| pen grasp | roll, left edge down | **0 / 154** | 3.03 | 47.7, 13.8, 187, 777 |
| pen grasp | roll, right edge down | **0 / 154** | 7.78 | 259, 320, 49.4, 1910 |

The test pose behaves as the solver does with it (pitch and left roll
found, right roll never). For the pen grasp, none of 462 starts gave a
feasible attempt. The closest (pitch, random start 53) still has the spoon
19.1° from its target tilt at the stroke's end and 10.8° at its middle
(10° allowed), the working
end 3.5 mm off the stroke's path at its middle and 2.5 mm at its end (2 mm
allowed), the stroke's centre 84 mm from the dish's centre (70 mm allowed),
and the hand 0.2 and 0.1 mm inside the table's collision margin at the
stroke's middle and end. The median pitch attempt is far worse (largest
rule value 156). The solver's own four starts give the closest values that
check 1 recorded (9.77, 13.8 and 49.4 for the three variants, in
`results/validation/acceptance-1-ordinary-grip/stage-a-diagnosis.txt`).

### Rules added back: only the table stops the stroke

`OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run python tools/pen_grip_probe/stroke_rules.py`,
output `results/validation/pen-grip-probe/stroke_rules.txt`. Only the
stroke's three key instants, only the stroke's path and tilt rules, then
one group of rules added back. Pen grasp, the solver's four starts plus 40
random starts per variant (30 for the rows that pick collision pairs);
feasible starts:

| rules kept besides the stroke's path and tilt | pitch | roll, left edge down | roll, right edge down |
|---|---|---|---|
| none | 37 / 44 | 43 / 44 | 41 / 44 |
| in-dish | 39 / 44 | 42 / 44 | 44 / 44 |
| strength | 37 / 44 | 43 / 44 | 41 / 44 |
| every collision pair | **0 / 44** | **0 / 44** | **0 / 44** |
| every collision pair and in-dish | 0 / 44 | 0 / 44 | 0 / 44 |
| every pair except hand–table | 24 / 34 | 5 / 34 | 13 / 34 |
| every pair except the four pairs with the table | 16 / 34 | 27 / 34 | 6 / 34 |
| every pair except the three pairs with the rim | 0 / 34 | 0 / 34 | 0 / 34 |
| every pair except those with the table or the rim | 29 / 34 | 32 / 34 | 27 / 34 |
| hand–table only | **0 / 34** | **0 / 34** | **0 / 34** |
| the four pairs with the table only | 0 / 34 | 0 / 34 | 0 / 34 |
| the three pairs with the rim only | 25 / 34 | 31 / 34 | 9 / 34 |
| the three pairs with the trunk only | 25 / 34 | 28 / 34 | 26 / 34 |
| utensil–dish floor only | 34 / 34 | 31 / 34 | 31 / 34 |

The test pose, as a control (pitch, 4 + 6 starts): 9 / 10 with the path and
tilt only, 8 / 10 with every collision pair and in-dish added.

So the arm can put the spoon where the stroke wants it, at the attitude it
wants, from most starts, within the joints' ranges and strength. Of the
collision pairs, hand–table is enough on its own to make the stroke
impossible: with it alone no start succeeds, and with every pair but it
some starts succeed in every variant. (Other pairs were tried alone only
in the groups listed.)

### The free-hand bound: no placement of the hand alone that was tried clears the table

`OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run python tools/pen_grip_probe/free_hand_bound.py`,
output `results/validation/pen-grip-probe/free_hand_bound.txt`. The arm is
taken away. The fingers do not move and the spoon is fixed to the palm, so
the hand and spoon are one rigid body. At the stroke's middle and end, the
working end is put on the stroke's path, shifted by up to the path
tolerance (2 mm), with any heading and any stroke centre the in-dish rule
allows, and the spoon is turned by up to the tilt tolerance from the
stroke's target attitude (the same angle the stroke tilt rule measures). A
random local search, from 40 starts per instant (seed 5), looks for the
placement that keeps the hand farthest from the table. The hand is sampled
(each finger capsule as 25 spheres along its axis, the palm by its mesh
vertices), which can only overstate its clearance. The forearm is left out:
it is not rigid to the hand. The hand–table rule needs at least +2 mm.

Best smallest distance from the hand to the table, in mm (negative: inside
the table), stroke middle / end:

| pose, tilt tolerance | pitch | roll, left edge down | roll, right edge down |
|---|---|---|---|
| test pose, 10° (control) | +18.1 / +18.1 | +23.7 / +18.1 | −14.2 / +19.1 |
| **pen grasp, 10°** | **−0.7 / −16.7** | **−11.4 / −16.7** | **−32.6 / −13.9** |
| pen grasp, 15° | +8.1 / −6.0 | −2.8 / −6.0 | −24.6 / −6.0 |
| pen grasp, 17.5° | +12.5 / −1.3 | +1.6 / −1.3 | −20.6 / −1.3 |
| pen grasp, 20° | +16.9 / +3.0 | +6.0 / +3.0 | −17.6 / +3.0 |
| first attempt Pose(40, 10, 35, 90, −30, −45), 10° | +2.0 / −2.7 | −3.5 / −2.7 | −23.8 / −2.6 |

- The control behaves as the solver does: the test pose clears the table in
  pitch and left roll, and fails in right roll at mid-stroke (the variant
  in which no start reached the key instants for it, above).
- For the pen grasp at the 10° tolerance, no placement found reaches the
  stroke's end with the hand clear of the table, in any variant: the best
  placement found is 18.7 mm (pitch, left roll) and 15.9 mm (right roll)
  short of the 2 mm needed.
- In every best placement the spoon is turned by the full tolerance and
  shifted by the full 2 mm, so the bound is set by the tolerances.
- The stroke's end comes clear between 17.5° and 20°; by straight-line
  interpolation the 2 mm margin is reached at about 19.4°. The right roll's
  middle stays short even at 20°.
- With 200 starts per instant instead of 40 (`free_hand_bound.py --pose pen
  --tilt 10 --starts 200`, output `free_hand_bound_pen_10_200starts.txt`),
  the pen grasp at 10° gives the same six values.
- The feasibility check lets each rule go slightly past its tolerance
  (about 0.25° of tilt, 0.05 mm of path and 0.1 mm of clearance); the bound
  uses the tolerances themselves. At the 10° tolerance that difference is
  small against 16 to 19 mm.

Why, in the grip's geometry
(`OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run python tools/pen_grip_probe/level_geometry.py`,
output `results/validation/pen-grip-probe/level_geometry.txt`): with the
spoon at the pitch stroke's exact target attitude, the lowest point of the
hand relative to the working end, and in brackets the highest that lowest
point gets when the spoon is turned by up to 10° (4000 random turns, seed
0; no path shift):

| grip | stroke start (30° tip down) | stroke middle (15° tip down) | stroke end (level) |
|---|---|---|---|
| test pose | −6.2 mm (+2.7) | −13.2 mm (−4.1) | −38.4 mm (−14.4) |
| pen grasp | −15.9 mm (+1.6) | −41.0 mm (−22.8) | **−68.9 mm (−49.1)** |
| first attempt | −16.1 mm (−5.6) | −31.2 mm (−20.2) | −48.5 mm (−34.9) |

The table top is 30 mm below the working end at the stroke's start and end
(`[scene.plate] food_surface_cm` 3) and 20 mm below it at mid-stroke (the
stroke dips 1 cm), and the hand needs 2 mm more. So at the stroke's end the
hand's lowest point must be no lower than −28 mm: the test pose gets there
by turning the spoon within its tolerance (−14.4 mm), the pen grasp does not
(−49.1 mm; with the 2 mm path shift upward, about 17 mm inside the table,
which agrees with the free-hand bound).

### One change at a time: only the table or the tilt matters

`OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run python tools/pen_grip_probe/single_changes.py`,
output `results/validation/pen-grip-probe/single_changes.txt`. The full
stage A problem for the pen grasp with one change; the solver's four starts
plus 20 random starts per variant; feasible starts:

| change | pitch | roll, left edge down | roll, right edge down |
|---|---|---|---|
| all collision rules dropped | 22 / 24 | 20 / 24 | 22 / 24 |
| the four pairs with the table dropped | 0 / 24 (closest: only in-dish broken, 0.23) | 8 / 24 | 6 / 24 |
| the pairs with the table and in-dish dropped | 11 / 24 | 11 / 24 | 0 / 24 (closest: only hand–rim at 0 s broken, 0.14) |
| stroke tilt dropped | 5 / 24 | 5 / 24 | 5 / 24 |
| stroke tilt dropped at the stroke's end only | 0 / 24 (closest 0.59) | 0 / 24 | 0 / 24 |
| strength dropped | 0 / 24 | 0 / 24 | 0 / 24 |
| in-dish dropped | 0 / 24 | 0 / 24 | 0 / 24 |
| level in the lift, carry and at the mouth (`up`) dropped | 0 / 24 | 0 / 24 | 0 / 24 |
| mouth position and cone dropped | 0 / 24 | 0 / 24 | 0 / 24 |
| `scoop_tilt_tolerance_deg` 15 (default 10) | 0 / 24 | 0 / 24 | 0 / 24 |
| `scoop_tilt_tolerance_deg` 20 | 1 / 24 | 8 / 24 | 0 / 24 |
| `scoop_tilt_tolerance_deg` 30 | 10 / 24 | 12 / 24 | 0 / 24 (closest 0.12) |
| `scoop_tilt_tolerance_deg` 45 | 12 / 24 | 13 / 24 | 15 / 24 |
| `stroke_position_tolerance_mm` 5 or 10 (default 2) | 0 / 24 | 0 / 24 | 0 / 24 |
| `scoop_depth_cm` 0 (no dip; default 1) | 0 / 24 | 0 / 24 | 0 / 24 |
| `scoop_stroke_cm` 2 (default 4) | 0 / 24 | 0 / 24 | 0 / 24 |
| `scoop_entry_tilt_deg` 0 or 45 (default 30) | 0 / 24 | 0 / 24 | 0 / 24 |
| `collision_margin_mm` 0 (default 2) | 0 / 24 | 0 / 24 | 0 / 24 |
| plate 13, 15, 25 or 30 cm from the edge (default 20) | 0 / 24 | 0 / 24 | 0 / 24 |
| plate 10 cm to the other side of the centre line, on it, or 15 cm toward the eating arm (default 5 cm toward it) | 0 / 24 | 0 / 24 | 0 / 24 |

Only two kinds of change make the key instants feasible: dropping the
collisions with the table (for pitch, together with in-dish), or letting
the stroke's tilt go (dropped entirely, or its tolerance 20° or more). A
looser path, a shallower or shorter stroke, another entry tilt, no
collision margin, dropping strength, the mouth rules or the level carry,
and every other plate position tried, do not.

### What this does not show

- **The free-hand bound is a sampled local search, not a proof.** Its
  shortfall at 10° (18.7 mm at the stroke's end) is large against any
  plausible search error, and 200 starts gave the same values as 40, but it
  is still a numerical result. It uses the relaxed hand posture
  (`hand_posture` default), whose fingers do not close on the handle.
- **Whether a whole movement exists with a looser tilt tolerance is not
  known.** Stage A then succeeds from some starts, but the probe fed the
  best feasible key-instant attempts to the solver's own stages B and C
  (`solver._refine_variant`, with the changed tolerance) and none became a
  verified movement. From the probe's own run, not repeated here (saved
  outputs `refine_exp3.log` and `refine_one_*.json` in the probe's
  workspace):

  | tilt tolerance, variant (start) | outcome after 3 refinements | largest rule value on the fine grid | blocker named | time |
  |---|---|---|---|---|
  | 20°, pitch (random 17) | not found | 532 | unknown, working end, the return | 467 s |
  | 20°, roll, left edge down (random 1) | not found | 97.2 | unknown, working end, loading the food | 478 s |
  | 30°, pitch (solver start 3) | not found | 3552 | unknown, working end, loading the food | 507 s |
  | 45°, pitch (random 7) | not found | 67.1 | unknown, working end, loading the food | 445 s |
  | 45°, roll, left edge down (random 8) | not found | 4.67 | unknown, working end, loading the food | 499 s |

  The other two feasible cases (30° left roll, 45° right roll) were not
  run. Whether stage B fails here, or the rules between the key instants
  do, was not looked into; the very large values (532, 3552) look like
  stage B leaving the feasible region rather than a near miss, but that is
  a hypothesis. In the probe's same run, the control worked: the test
  pose's best feasible attempts (pitch and left roll) became verified
  movements with no refinement (`refine_exp1_many_starts.json`).
- **No other grip was tried**, since the grip is fixed. The first attempt
  also fails the free-hand bound at the stroke's end (2.6 to 2.7 mm inside
  the table, against +2 mm needed).
- **Other dish positions, table heights and food heights.** Plate
  positions were tried only at those listed. The free-hand bound covers
  every stroke centre the in-dish rule allows at the default plate
  position, but no other table height or food height.
- **The in-dish rule** keeps the pitch scoop infeasible once the table
  pairs are dropped (the closest attempt breaks only in-dish); why was not
  looked into.

### What the owner could decide between

Three inputs meet in this failure: the rigid grip (where the pose puts the
hand relative to the bowl), the scoop's definition (level, bowl up, at the
stroke's end, within 10°), and the heights (food surface 30 mm above the
table) with the 2 mm hand–table clearance. Measured: another grip (the test
pose) or a looser tilt (20° or more) makes the key instants feasible. The
heights were not varied, so that a higher food surface would help is
expected from the geometry, not measured. Which input departs from a real
pen grasp is a judgement these measurements do not make. The choices, none
preferred here:

- **The grip.** `ORDINARY_GRIP` was fixed from the hand's geometry before
  check 1 was run, and the task fixes it. In it, the hand hangs 68.9 mm
  below a level working end.
- **The scoop's attitude and its tolerance.** `scoop_tilt_tolerance_deg`
  (10°, an estimate) and the level exit at the stroke's end. The bound
  clears the stroke's end at about 19.4°; key-instant attempts become
  feasible in some variants at 20° and above, but none of the five the
  probe took further became a whole movement (above).
- **The food's height.** `[scene.plate] food_surface_cm` (3 cm, an
  estimate) sets how far the working end is above the table at the
  stroke's end.
- **A hand that closes on the handle, or a spoon that turns in the
  fingers.** The model's hand is rigid and relaxed; people move the spoon in
  their fingers while they scoop. The model cannot.

## Check 2: fixing the wrist increases other movement (passes)

The test pose, healthy and with `wrist-fixed-straight`, one dish position.
Both are feasible; the check needs the fixed-wrist person's shoulder lift,
trunk lean or elbow travel to grow, and the shoulder lift does.

| measure (centre position) | healthy | wrist fixed straight | change | Chiba 2026, free → orthosis |
|---|---|---|---|---|
| shoulder lift, max | 95.8° | 98.3° | +2.5° | shoulder abduction 53° → 76° (+23°, p < 0.01) |
| trunk lean forward, max | −1.8° (leans back) | −1.6° | +0.2° | thoracic flexion 11° → 18° (+7°, p = 0.01) |
| neck bend, max | 11.6° | 11.8° | +0.2° | neck flexion 12° → 13° (n.s.) |
| elbow bend, max / travel | 108.3° / 62.8° | 108.5° / 61.8° | +0.2° / −1.0° | elbow flexion 130° → 130° (n.s.) |
| shoulder rotation, most outward | 20.9° | 18.6° | −2.3° | external rotation −4° → 13° (+17°, p < 0.01) |
| forearm, most supinated | 10.0° | 10.4° | +0.4° | supination 81° → 78° (n.s.) |
| wrist bend, range | −20.3° to 5.9° | locked at 0° | | wrist extension max 31° → 34° (n.s.) |
| scoop used, score | roll, 0.366 | pitch, 0.374 | | |

The directions agree with the orthosis study for the shoulder's lift (up)
and for the elbow, neck and forearm (unchanged), but the sizes do not: the
model's shoulder rises 2.5° where people's abduction rose 23°, its trunk
does not lean forward where people's thorax flexed 7° more, and its arm
turns slightly inward where people's turned 17° outward. The model mostly
absorbs the locked wrist by switching from a roll scoop to a pitch scoop.
The studies also differ in what is fixed: Chiba's orthosis held the wrist
at about 30° of extension and only partly limited forearm rotation, so its
participants still reached 34° of extension; the preset locks the wrist
straight and leaves the forearm free.

## Check 2a: the scoop is real and the cheaper style is used (passes)

With both styles allowed, the test pose scoops with a **roll** (score
0.3659). Allowed only a **pitch**, it also finds a movement, scoring 0.3712,
which is higher, so the cheaper style was the one used.

Off-screen renders of both bites (stroke start, middle and end at 0.6,
1.1 and 1.6 s, mid-carry, mouth and mid-return, each wide and close, the
stroke also across its heading; four are kept in this repository: the
pitch scoop at the [stroke's start](img/validation-pitch-stroke-start.png),
at its [end](img/validation-pitch-stroke-end.png) and
[at the mouth](img/validation-pitch-mouth.png), and the roll scoop at the
[stroke's middle](img/validation-roll-stroke-middle.png)) show:

- **Pitch** (heading 104°): the bowl enters the food tip down (the
  handle's axis about 20° below level) and comes out nearly level (2°),
  moving about 1 cm down and back up across the plate; the hand is palm
  down over the plate's near rim, the spoon leaving the hand on the thumb
  side.
- **Roll** (heading −166°): seen along the handle, the bowl hangs under the
  palm tipped sideways about 20° at the start and comes up to about 7° at
  the end, sweeping across the plate; the hand stays above the rim.
- In both, nothing passes through the plate, the table or the body; in the
  carry the spoon's up side is within 15° of vertical; at the mouth the
  upper arm is raised to shoulder height and out to the side, the forearm
  level across the face; during the return the handle tips about 40° up
  from level, which is allowed once the food is gone.

## Check 3: for a fixed wrist the search beats the ordinary grip (passes, without a comparison)

A full default search (200 + 100 poses, seven dish positions) for
`wrist-fixed-straight`, and the ordinary grip scored on its own in full, at
the same positions, with the hand check off as in check 1. It is not the
search's baseline, because a grip that fails the hand check (the first
attempt did) would be rejected there and the check would compare nothing.
The short list is compared with it by `measures.dominates`.

The search was run once, with the first grip beside it. It does not depend
on the grip and is deterministic, so for the corrected grip it was **not
rerun**: the corrected grip was scored alone
(`results/validation/acceptance-3-ordinary-grip/result.json`) and compared
with the saved short list
(`results/validation/acceptance-3-ordinary-grip/against-saved-shortlist.txt`,
using the test's own `score_ordinary_grip_for_a_fixed_wrist` and
`beaten_by`). A later full run does the same in one test.

Both grips are **infeasible** for the fixed wrist at all seven dish
positions:

- the first attempt
  (`results/validation/acceptance-3-first-grip/result.json`): three stop at
  "the target is out of reach during loading the food", four at the locked
  `wrist_side`;
- the corrected grip: five at the locked `wrist_bend`, one at the locked
  `wrist_side`, one "out of reach".

The search tried 300 poses: 83
feasible, 94 infeasible, 115 rejected (utensil through the hand), 8 errors
(stopped by the 900 s pose timeout). Its short list
(`results/validation/acceptance-3-wrist-fixed-search/result.json`):

| pose | six pose numbers | score | RULA | worst shoulder lift | worst neck bend | effort (shoulder lift) | scoops | pose-error check |
|---|---|---|---|---|---|---|---|---|
| A | 60.0, 36.5, 37.7, 67.1, −49.7, −23.7 | 0.222 | 3 | 63.0° | 16.8° | 0.119 | pitch | did not hold: 7/12 |
| B | 1.8, 37.3, −22.6, −50.3, −28.5, 13.0 | 0.476 | 4 | 110.0° | 14.2° | 0.142 | pitch, roll | did not hold: 10/12 |
| C | −37.9, 30.3, −40.0, 55.5, −32.3, −18.6 | 0.365 | 4 | 95.5° | 6.5° | 0.132 | roll | held 12/12 |
| D | −22.4, 39.0, 56.2, 8.0, −31.0, 2.3 | 0.345 | 3 | 92.7° | 13.0° | 0.146 | pitch | held 12/12 |
| E | 28.3, 30.4, −40.0, 32.8, −50.8, 13.9 | 0.310 | 3 | 74.1° | 16.7° | 0.125 | roll, pitch | did not hold: 10/12 |

The check passes because the short list is not empty and neither grip has
a movement at all, so there was no headline for a short-listed pose to
beat. That a fixed-wrist person can eat with several palm-fixed poses where
the ordinary grip (as modelled, rigid and in a relaxed hand) cannot is the
direction the check expects. It is not evidence that the search improves on
a working grip.

## Check 4: an impossible bite is reported honestly (passes)

- Elbow locked straight (`joint.elbow_bend.locked_at = 0`), test pose:
  infeasible, no score, blocker `range` / `elbow_bend` ("the elbow bend runs
  out of range during loading the food"), for all three scoop variants.
- Shoulder at 1% strength (`strength_scale = 0.01` for shoulder_plane,
  shoulder_lift, shoulder_rotation): infeasible, blocker `strength` /
  `shoulder_rotation` ("needs 2.02 times its strength at 0.60 s").

## The bowl: can a healthy person eat from it at all? (yes, with other poses)

With the test pose the healthy bowl bite is not found (see
`docs/solver-benchmark.md`). A default search (200 + 100 poses) for a
healthy person with only the bowl, at one position (radius 0), tried 300
poses: **77 feasible** (34 in round 1, 43 in round 2), 58 infeasible, 106
rejected, 59 errors (stopped by the 900 s pose timeout). The most common
reason a pose failed was "the target is out of reach during loading the
food" (39 poses), then the utensil (8) or the hand (6) not keeping clear of
the bowl's rim. Its short list (`results/validation/bowl-search/result.json`):

| pose | six pose numbers | score | RULA | worst shoulder lift | margin | scoop | pose-error check |
|---|---|---|---|---|---|---|---|
| A | 56.4, 35.9, 4.2, 33.7, −51.8, 6.4 | 0.246 | 3 | 69.3° | 18.7° (trunk lean) | pitch | did not hold: 6/12 |
| B | −19.2, 43.3, −15.5, −56.2, −59.4, 90.0 | 0.393 | 4 | 83.0° | 18.8° (wrist side) | pitch | did not hold: 4/12 |
| C | 9.7, 27.0, 26.8, −79.3, −17.7, −2.5 | 0.626 | 5 | 131.0° | 14.9° (trunk lean) | pitch | held 12/12 |
| D | −39.5, 34.0, −19.3, 36.1, −29.3, 90.0 | 0.809 | 4 | 81.0° | 4.3° (forearm rotation) | roll | held 12/12 |
| E | −27.9, 24.8, −16.0, 13.5, −12.8, −14.9 | 0.411 | 4 | 103.5° | 19.7° (trunk lean) | pitch | did not hold: 4/12 |

So the bowl, with its estimated dimensions and the level-exit rule, can be
eaten from, but only at some poses, and the two poses that survive a 5 mm
or 5° error in mounting are poor ones (the arm raised to 131°, or the
forearm within 4° of its limit). The best-scoring bowl pose (A) loses half
its shifted neighbours. One pose in five ran into the pose timeout, which
makes a bowl search slow (6442 s for one dish position).

## Check 6: how long the default search takes (fails)

The default search (healthy person, spoon, plate, seven tested dish
positions, `search(RunConfig())`) must finish within 15 minutes (900 s).
It was measured on this machine (24 cores, 22 worker processes, nothing
else running):

| `n_round1`, `n_round2` | duration | tried: feasible / infeasible / rejected / error | where the time went |
|---|---|---|---|
| 200, 100 (the defaults) | **7358 s** (2 h 3 min) | 123 / 46 / 106 / 25 | not logged |
| 24, 12 (lowered in proportion, 900/7358) | **2813 s** (47 min) | 14 / 7 / 13 / 2 | round 1 (24 poses): 0–901 s; round 2 (12 poses): 901–1344 s; pose-error checks (60 poses): 1344–2813 s |

Every `error` is a pose stopped by the pose timeout
(`[search] pose_timeout_s`, 900 s): 25 of the 300 poses in the default
search, 2 of 36 in the smaller one.

**Lowering `n_round1` and `n_round2` cannot meet the limit while the short
list has five poses**, so the lowering was stopped after one step and the
defaults were put back to 200 and 100:

- A round cannot end before its slowest pose, and one pose may run up to
  the pose timeout, which is itself 900 s. Round 1 of the smaller search
  ended exactly when its two slowest poses were stopped at 900 s.
- The pose-error checks of the short list (5 poses × 12 shifted poses,
  each scored at all seven dish positions) took 1469 s on their own. Their
  number depends on `[search] shortlist`, not on the two rounds.

Meeting 15 minutes needs a decision this task may not take: fewer poses on
the short list or fewer positions in their checks, a shorter pose timeout,
faster bites (a bite takes 30–60 s, `docs/solver-benchmark.md`), more
cores, or a longer limit. `test_search_speed` is kept as written and fails.

The short list of the default search (`results/validation/search-speed-200-100/result.json`):

| pose | six pose numbers | score | worst shoulder lift | pose-error check |
|---|---|---|---|---|
| A | 49.4, 39.4, 10.9, 27.9, −50.3, 0.1 | 0.254 | 76.2° | held 12/12 |
| B | −7.9, 38.7, 12.7, −70.5, −30.7, 52.4 | 0.460 | 100.1° | held 12/12 |
| C | −40.0, 30.4, −38.7, 70.5, −32.2, −29.3 | 0.347 | 92.9° | held 12/12 |
| D | 24.8, 15.2, 43.3, −28.0, 19.4, −15.6 | 0.479 | 100.9° | did not hold: 9/12 |
| E | −26.7, 21.8, −28.2, 6.6, −2.3, 12.3 | 0.427 | 96.8° | held 12/12 |

## Whole flow on screen

Acceptance check 8 asks that the owner, without the command line, can tick
a condition, edit one of its values, pick a utensil, move the dish, set the
radius, run a search, watch the best pose, watch another pose, compare the
two and export a reference file, and that the numbers on the screen equal
the command line's for the same setup. **The check has not been done**: it
needs a person at a desktop browser, and none was used. What was done
without one, on 2026-12-17, is below; nothing here says the check passed.

**Exercised by tests** (`tests/test_gui_run.py`, NiceGUI's simulated user;
a scored pose is a hand-built result and a search is the real `search`, its
worker processes, progress and cancelling, with a hand-built evaluator,
except where a real solve is named):

- ticking a condition, editing one of its values and setting the radius
  reach the run: the configuration the page runs is the command line's
  `RunConfig` for the same setup, with the edited value as an override;
- choosing the fork, radius 0 and "Score this pose" with the **real
  solver** gives a row whose cells equal `result_cells` of `evaluate_pose`
  called directly with the same configuration
  (`test_a_real_score_from_the_page`, marked slow);
- the page's table rows are `table_rows` of the run's results, whose cells
  come from `report.result_cells`, the formatter of the command line's
  table, so the two cannot show different numbers;
- a search fills the list as poses are scored, shows how many of how many
  are done and the elapsed time, refuses a second start, keeps the results
  so far when cancelled, and leaves no worker process behind, also when the
  server stops during a search;
- after a search the best row by sort order plays; picking another row
  plays it; a second pose drawn as a ghost is that pose's bite at the same
  instant; a tested point is chosen from an expanded row, the menu or a
  dot; a point with no movement disables playback and shows its reason;
- "Export reference file" is offered only for a watched feasible pose and
  downloads a zip of `export_reference`'s five files; "Save report"
  downloads the command line's `result.json` and `report.html`;
- a page opened during a run shows the run.

The dish's drop handler (dragging) and the dish's position fields are
covered by Task 19's tests; a real pointer drag is not.

**Seen in headless Firefox** (driven over WebDriver BiDi from a scratch
script; the screenshots were working files, and the two of the real
search named below are kept in this repository under `docs/img/`):

- the starting posture drawn before a run holds the hand and the utensil
  above the table, with the caption saying it is not a result, for the
  right arm and mirrored for the left;
- a real fork score (default person, plate, radius 0, pose
  0, 15, 20, 20, 0, 0): while it ran, an indeterminate bar with the elapsed
  time; then the row (shoulder lift 73°, trunk lean 0°, neck bend 13°,
  smallest margin 17° (forearm rotation), highest effort 14% (shoulder
  lift), sort order 0.360, RULA 3), the bite playing with its phase named,
  the fork's tines in the food at the plate's centre during loading and the
  hand raised in front of the chest, fork up, at the start of the mouth
  phase;
- clicking "Export reference file for your pose" and "Save report" in the
  browser saved `easybite-reference.zip`, `result.json` and `report.html`;
  `easybite score --utensil fork --radius 0 --pose 0,15,20,20,0,0 --out …
  --export-reference …` wrote **byte-identical** `result.json` and
  `report.html`, and the five files in the zip are byte-identical to the
  command line's;
- with the stand-in search: the list filling during the run with progress,
  elapsed time and Cancel; the finished short list with the caveat, the
  counts and the pose-error checks; picking row B with its radio button
  (the row highlighted, B's bite playing); a row expanded to its seven
  tested points; a column heading clicked twice sorting the list by
  shoulder lift, largest first; pose A drawn faintly as a ghost beside B;
  a page opened again after the search showing the watched row playing;
- a **real search** started from the page of `easybite gui` (the console
  script, real solver; default person, fork, plate, radius 0, the default
  `[search]` settings, 22 worker processes on this 24-core machine): the
  22 workers started (each a `multiprocessing` spawn process; none opened
  a port or a page, and the server alone listened on its port); after
  9 min 13 s it had scored 205 of the 301 poses of its two rounds (the
  rejected poses go in well under a second each, so the first 11 were
  scored within the first second). A page opened during the run showed
  the run with "Scored 204 of 301 poses · 0:09:04 elapsed", Cancel and the
  poses found so far ([screenshot](img/validation-real-search-running.png)). After Cancel, within
  a few seconds the page showed the short list built from the 204 poses
  that had finished (A to E and "your pose", A playing), "204 poses were
  tried. A better pose outside those tried may exist. The search was
  cancelled before it finished." and "106 feasible, 5 infeasible,
  93 rejected, 0 error" ([screenshot](img/validation-real-search-cancelled.png)); all 22
  worker processes had ended. The pose-error checks had not started, so
  each short-listed pose read "did not hold: 0/0", which wrongly suggested
  a failed check. That was corrected afterwards: a pose whose check never
  ran now reads "not checked" on the page, on the command line and in the
  saved report. The search was not let run to its end.

**Left for the owner**, in a desktop browser (`uv run easybite gui`):

1. Tick "Stiff elbow", open "edit values" and change its range max; the
   source beside it becomes "user".
2. Choose the fork (or "+ add" a utensil of your own).
3. Drag the plate to another place on the table; the two position fields
   follow. Set "Variation radius".
4. Press "Search for best poses". It can take hours (the default search
   took about 2 hours on 24 cores, see check 6); the bar, the counts and
   the elapsed time should move, and rows should appear as poses finish.
   Cancel keeps what was found; to see the whole flow, let it finish.
5. When it ends, the best row by sort order plays by itself. Watch it;
   play, pause, scrub, change the speed, pick another food position from
   the menu or by clicking a dot.
6. Click another row and watch it. Tick "show second pose as ghost" and
   choose the first row: the two bites play in step.
7. Press "Export reference file" and "Save report" and open the files.
8. On the command line, score one short-listed pose with the same setup,
   using its six numbers (shown when its row is opened, and in
   `result.json`'s `extra.poses` as a pose line; for example
   `easybite score --condition stiff-elbow --set joint.elbow_bend.range_max=…
   --utensil fork --from-edge … --sideways … --radius … --pose=…`), and
   check that its row equals the row on the screen.
9. Judge whether the layout, the playback and the ghost are usable.

## Owner checkpoint

This is a stand-in check by the project's owner, who does not have the
condition. It is not evidence for a person with a fixed wrist.

Two short-listed poses from check 3's search (wrist fixed straight, spoon,
plate 20 cm from the edge and 5 cm toward the eating arm) were taken as far
apart as the short list allows on shoulder lift and trunk lean, scored again
on the final code, and exported as reference files:

| pose | six pose numbers (mm, mm, mm, °, °, °) | shoulder lift | trunk lean | neck bend | sort order | RULA | nearby poses that still work (of 12) |
|---|---|---|---|---|---|---|---|
| A | 60.0, 36.5, 37.7, 67.1, −49.7, −23.7 | 63° | 0° | 16° | 0.221 | 3 | 7 |
| B | 1.8, 37.3, −22.6, −50.3, −28.5, 13.0 | 110° | 5° | 14° | 0.476 | 4 | 10 |

The model ranks A as the easier pose. Over the whole bite the forearm in
pose B passes in front of the face at 52 mm or more from the head (measured
on the saved movement; the solver does not check that pair).

The owner's report, 2026-12-17, after the two movements were also rendered
as animations from the saved results: "A is better then B. The way of
holding the spoon in B is not natural. I may be better to eliminate that
option in searching."

- The owner's judgement agrees with the model's ranking of the two poses.
- The owner did not say whether the spoon was held at the two poses with a
  wrist brace, as the checkpoint asks, or whether the judgement rests on the
  animations. Until that is stated, this is a judgement of the simulated
  movements, not a report of eating with the holder.
- Pose B stayed on the short list because the list keeps every pose that no
  other beats on all five headline measures at once, and B has the smaller
  neck bend and the larger margin. A pose can therefore be short-listed
  while being far worse on shoulder lift.

Asked what is not natural about B, the owner answered: "the direction the
spoon points in the hand". In B the handle points back toward the wrist
(about 68% of its length runs that way). The handle points toward the wrist
exactly when the swing is below 0°, whatever the tilt and roll, so the
search's swing range was narrowed from −90° to 90° to 0° to 90°
(`[search] swing_toward_fingers_deg`). Such a pose can still be scored on
its own. This rule is about the hold only: a pose that points forward can
still lift the shoulder far (poses C and D of check 3 lift it 93° to 95°).

The search after the change, 2026-12-17: wrist fixed straight, spoon, plate
20 cm from the edge and 5 cm toward the eating arm, at that one position
only (`easybite search --condition wrist-fixed-straight --utensil spoon
--radius 0`). It took 3093 s on 24 cores and tried 300 poses: 117 feasible,
69 infeasible, 112 rejected, 2 errors.

| pose | swing | shoulder lift | trunk lean | neck bend | sort order | RULA | nearby poses that still work (of 12) |
|---|---|---|---|---|---|---|---|
| A | 57° | 69° | 0° | 17° | 0.249 | 3 | 12 |
| B | 22° | 88° | 0° | 13° | 0.307 | 3 | 12 |
| C | 89° | 77° | 0° | 17° | 0.265 | 3 | 12 |
| D | 54° | 75° | 0° | 11° | 0.341 | 3 | 9 |
| E | 8° | 96° | 0° | 13° | 0.353 | 3 | 12 |

Every short-listed pose points the utensil forward. These labels are new:
pose A here is not the checkpoint's pose A. The checkpoint's pose A, which
also points forward, still has the lower shoulder lift (63°) and sort order
(0.221), and those are its worst over seven plate positions, where this
search tested one. A search tries only some of the possible poses, so it can
miss a better one that is known. The numbers of nearby poses cannot be
compared between the two searches for the same reason.

## Video: the test clip

The committed landmarks of `Eating-test.mp4` (`tests/data/video/eating_test_landmarks.json`:
222 frames at 30 per second, the person found in all of them; a seated child
115 cm tall eating one bite with a spoon in the right hand), made into a
track by `video.track.make_track` at 115 cm, right arm, with the packaged
defaults and the `[video.fit]` weights as first set (palm 3, wrist to mouth
60, trunk 2, nod 2, arm directions 1, previous frame 0.12, first frame 0.02).
The tests are `test_the_test_clip_meets_the_retargeting_gate`,
`test_the_test_clips_bite_is_found_at_the_raised_hand` and
`test_the_test_clips_first_frames_are_left_out_as_a_jump` in
`tests/test_video_track.py`; making the track takes about 1.1 s. Measured
2026-12-20.

The first run found the mouth instant at 0.23 s, not at the bite: the child
starts bent over the bowl with the wrist as near the mouth as at the bite,
and a palm above the 40th percentile of its height counted as raised; it
also refused the clip's mouth position (`mouth_forward` 0.035 of stature,
59% from the default, beyond the 35% then kept for every proportion). So a
raised hand is now one above half of the palm's height range
(`[video] raised_palm_fraction`), and the mouth's position falls back only
when it is more than 0.06 of stature from the default
(`[video] mouth_max_shift`).

The tracker's first four frames (to 0.10 s) are a tracking fault: one frame
later the wrist is 21 cm nearer the mouth, 7.6 m/s (the next fastest in
the clip is 2.5 m/s, at 5.87 s). Retargeting now
leaves out runs of frames shorter than `[video] min_run_s` (0.2 s) that such
a jump (above `max_hand_speed_m_s`, 4 m/s, of the wrist relative to the
mouth) cuts off, and says so: here 4 frames, so 0.13 s is trimmed at the
start. Before this the load instant was found in those frames, at 0.00 s.
The numbers below are after all three changes.

**The retargeting gate (spec 7.2.2): passes, with no weight changed.**

| measure | allowed | measured |
|---|---|---|
| wrist to mouth, median | 10 mm | 2.0 mm |
| wrist to mouth, at the mouth instant | 15 mm | 8.2 mm |
| palm orientation, median | 3° | 1.1° |

Every fit error, median and 95th percentile over the 218 instants of the
retargeted movement (0.13 s to 7.37 s), and at the mouth instant (4.77 s):

| target | median | 95th percentile | at 4.77 s |
|---|---|---|---|
| palm orientation | 1.1° | 3.6° | 1.1° |
| wrist to mouth | 2.0 mm | 13.8 mm | 8.2 mm |
| trunk orientation | 1.1° | 2.7° | 1.0° |
| upper arm direction | 4.7° | 10.0° | 5.3° |
| forearm direction | 6.4° | 11.5° | 3.4° |

What gives way is what spec 5.6 expects, the limb directions: upper arm and
forearm about 5° to 6° (at most 15° and 13°), against 12.9° and 9.8° median
in the first run, with the default mouth position. The largest errors are
at 5.87 s (wrist to mouth 35 mm, palm 11°), on the way back down. No joint
comes within 1° of its bound at any instant:

| joint | observed | bounds of the fit |
|---|---|---|
| trunk_lean_forward | −6° to 33° | −55° to 90° |
| trunk_lean_side | −6° to 1° | −65° to 65° |
| trunk_twist | −8° to 31° | −75° to 75° |
| neck_bend | 8° to 44° | −75° to 75° |
| shoulder_plane | −40° to 65° | −60° to 160° |
| shoulder_lift | 15° to 77° | −30° to 180° |
| shoulder_rotation | −49° to 32° | −120° to 100° |
| elbow_bend | 77° to 126° | −30° to 180° |
| forearm_rotation | −19° to 25° | −110° to 110° |
| wrist_bend | −31° to 13° | −100° to 110° |
| wrist_side | −8° to 23° | −50° to 60° |

**Proportions** (fractions of stature; centimetres at 115 cm), all from the
clip, none fell back:

| key | from the clip | default |
|---|---|---|
| upper_arm | 0.152 (17.5 cm) | 0.186 |
| forearm | 0.146 (16.8 cm) | 0.146 |
| shoulder_half_width | 0.099 (11.4 cm) | 0.129 |
| hand_length | 0.091 (10.5 cm) | 0.108 |
| mouth_up | 0.095 (11.0 cm) | 0.078 |
| mouth_forward | 0.035 (4.0 cm) | 0.085 |

**Camera pitch:** 12.5° down, measured from the person (the camera's drift
was not measured for this file).

**Instants:** load 1.27 s, mouth 4.77 s; the finger posture is taken over
the carry between them.

**Table plane:** 14.0 cm above the hips (the hips 50.2 cm above the floor,
the plane 64.2 cm), 9.6 cm under the scoop point; the table edge is level
1's default, 10 cm in front of the trunk. The plane is set by the forearm
at the elbow at 1.07 s, just past the table's near edge (0.2 cm); over the
table the palm slab comes down to 3.1 cm above the plane (at 6.43 s). The
first rule put the plane 1 cm under the scoop point (22.6 cm above the
hips) and pushed the edge out to 28.3 cm, where the food could not be
scooped from it: the child scoops from a tall bowl with the hand resting
beside it at about the rim, and later reaches lower. So the plane now lies
1 cm under the lowest point over the table (in front of its near edge) of
the food, the palm and the forearm over the whole movement, and the edge
stays where it is.

## Video: the search on the test clip

`easybite.video.search.search` on the test clip's track
(`make_track(read_landmarks("tests/data/video/eating_test_landmarks.json"),
115.0, "right", load_defaults())`, written to a file and read back), with a
spoon and `video.run.tracked_prepared` (the run of `tracked_config`, its bite
found again with the run's settings), once with the clip's hand posture and
once with the default one. Timed by hand on an AMD Ryzen 9 9900X, Python
3.12, one thread. Measured 2026-12-20, with `[video.cost] hand_target_mm` at
5 mm (it was 2 mm, which left no pose on the short list room for the
holder's pocket beside the hand); run again the same day after the final
review's fixes (below), which is what this section shows.
The packaged settings: 4096 poses sampled, the 250 cheapest screened for
the hand, 8 starts refined, a short list of 5.

| hand posture | search (s) | model, bite and kinematics (s) | poses sampled | screened poses through the hand | refined poses after merging |
|---|---|---|---|---|---|
| clip | 2.1 | 0.09 | 4096 | 66 of 250 | 4 |
| default | 2.1 | 0.07 | 4096 | 62 of 250 | 3 |

Pose numbers are `toward_fingers_mm, out_of_palm_mm, toward_thumb_mm,
swing_toward_fingers_deg, tilt_up_deg, roll_deg`; gaps are the working
end's distances from the mouth and the scoop point, recorded → after
stage 2; carry tilt is the largest and the RMS tilt over the carry and the
mouth window, recorded → after stage 2; the change is stage 2's RMS change
and its largest joint change; the hand clearance is the utensil's distance
from the model hand; the trunk clearance is the utensil's least distance
from the trunk, recorded → after stage 2 (the head and the table are
farther). The track has no bite warning. Every pose carries one warning,
that after the adjustment the spoon still tilts beyond the 15° tolerance
while carrying (the carry tilt's largest value after stage 2, as the column
shows); the status does not read it. Both runs print, once, what was weak
in the tracking: "The clip's first 0.13 s and last 0.00 s could not be
used." and "4 frames were left out because the hand jumped between them (a
tracking fault)."

With the clip's hand posture, best first:

| pose | status | reason | mouth gap (mm) | scoop gap (mm) | carry tilt, largest / RMS (°) | change RMS (°) | largest change | hand clearance (mm) | trunk clearance (mm) |
|---|---|---|---|---|---|---|---|---|---|
| A (-27.0, 18.7, 50.9, 0.0, -18.9, 26.0) | feasible | This pose completes the bite when the recorded movement is changed by 1.4 degrees RMS, at most 7.9 degrees (shoulder lift). | 16.3 → 0.0 | 16.3 → 0.0 | 41.8 / 26.6 → 19.4 / 15.3 | 1.44 | 7.90° shoulder lift at 1.93 s | 4.63 | 2.14 → 2.14 |
| B (-19.9, 5.0, 60.0, 3.7, -34.4, 27.6) | infeasible | The utensil comes within 1.50 mm of the trunk at 0.13 s; the margin is 2 mm. | 22.4 → 0.0 | 30.7 → 0.0 | 32.0 / 17.6 → 17.0 / 13.6 | 0.68 | 5.81° wrist side at 4.77 s | 3.37 | 1.50 → 1.50 |
| C (-32.2, 5.0, 59.6, 5.8, -29.0, 25.6) | infeasible | The utensil comes within 1.74 mm of the trunk at 0.13 s; the margin is 2 mm. | 18.7 → 0.0 | 20.8 → 0.0 | 35.9 / 21.3 → 17.7 / 14.8 | 0.93 | 5.98° forearm rotation at 1.93 s | 4.79 | 1.74 → 1.74 |
| D (-31.0, 16.7, 57.8, 0.0, -18.8, 27.8) | infeasible | The utensil comes within 1.96 mm of the trunk at 0.13 s; the margin is 2 mm. | 15.9 → 0.0 | 16.5 → 0.0 | 42.7 / 26.5 → 19.8 / 15.3 | 1.44 | 8.06° shoulder lift at 1.93 s | 4.78 | 1.96 → 1.96 |

With the default hand posture, best first:

| pose | status | reason | mouth gap (mm) | scoop gap (mm) | carry tilt, largest / RMS (°) | change RMS (°) | largest change | hand clearance (mm) | trunk clearance (mm) |
|---|---|---|---|---|---|---|---|---|---|
| A (-26.3, 19.3, 49.4, 0.0, -19.0, 27.1) | feasible | This pose completes the bite when the recorded movement is changed by 1.4 degrees RMS, at most 7.9 degrees (shoulder lift). | 16.7 → 0.0 | 16.7 → 0.0 | 42.2 / 26.4 → 19.6 / 15.3 | 1.42 | 7.94° shoulder lift at 1.93 s | 4.77 | 2.11 → 2.11 |
| B (-32.2, 5.0, 59.3, 5.9, -28.9, 25.0) | infeasible | The utensil comes within 1.91 mm of the trunk at 0.13 s; the margin is 2 mm. | 18.9 → 0.0 | 20.9 → 0.0 | 35.7 / 21.4 → 17.6 / 14.8 | 0.94 | 5.96° forearm rotation at 1.93 s | 4.68 | 1.91 → 1.91 |
| C (-31.0, 16.7, 57.8, 0.0, -18.8, 27.8) | infeasible | The utensil comes within 1.96 mm of the trunk at 0.13 s; the margin is 2 mm. | 15.9 → 0.0 | 16.5 → 0.0 | 42.7 / 26.5 → 19.8 / 15.3 | 1.44 | 8.06° shoulder lift at 1.93 s | 4.78 | 1.96 → 1.96 |

Each hand posture has one feasible pose, the two 1.9 mm apart at the working
end; every other pose on the short lists comes within 1.50 to 1.96 mm of the
trunk at 0.13 s, the clip's first usable instant, under the 2 mm margin. The
eight starts converge on three or four poses (the swing at or near its lower
bound, the roll near 26° to 28°), so the short lists are shorter than five.
Level 1's search of one condition takes hours; this takes seconds because a
pose is scored along a movement that is already known.

**Before the final review's fixes.** The code before them, run again the
same day on the same landmarks, gave the same statuses and almost the same
poses: with either hand the one feasible pose was (-26.1, 19.3, 48.6, 0.0,
-19.0, 26.8), the same for both, and its sentence was "The recorded movement
works with this pose.", which said the recorded movement worked when it was
the adjusted one (the sentence now gives the change); the infeasible poses'
sentence was "The utensil hits the trunk at 0.1 s.", with no distance and
the time to a tenth. The feasible poses moved because the track's bite is
now computed from the movement as the track file keeps it (to six
decimals), so that a run finding the bite again gets exactly the stored one;
that moved the scoop point by under 0.001 mm, and the refinement, which is
sensitive to such differences, ended up to 2.3 mm and 0.8° away for the
clip hand's A (2.7 mm at the working end) and 0.8 mm and 0.3° for the
default hand's A; the infeasible poses moved by under 0.01 mm and 0.01°.
(The tables this section showed before were from an earlier run still, and
differed from that rerun by up to 0.5 mm in a pose number and 0.1 mm of hand
clearance.)

## Video: holders on the test clip

`easybite holder --result` (`easybite.video.run.tracked_holder`) with the
default band options (the example band at the scale fitted to the model
hand, 0.57 for this 10.5 cm hand) for every short-listed pose above, on the
same run. A holder that is built is replayed on the pose's adjusted
movement, and its terminal output and `README.txt` say so ("The replay used
the adjusted movement, which differs from the recorded one by 1.4 degrees
RMS, at most 8.1 degrees (shoulder lift)."). Each holder took 1.4 to 2.7 s.
Measured 2026-12-20, after the final review's fixes.

No pose that is feasible for the movement gives a built holder. The
feasible pose A of each hand posture is refused: its bridge to the band goes
into the model hand. Of the seven short-listed poses, one holder is built,
for pose C with the default hand posture, and that pose is infeasible (the
utensil comes within 1.96 mm of the trunk at 0.13 s); its replay hits the
forearm. The search does not yet check that a holder can be built for the
poses it lists (the design lists that as later work), and now says so after
its table.

With the clip's hand posture:

| pose | holder | reason | warnings | replay |
|---|---|---|---|---|
| A (feasible) | refused | The bridge goes 4.6 mm into the model hand, deeper than the band's own overlap (1.8 mm). | The band is 1.4 mm thick in places after scaling; 2.4 mm is the minimum wall. The handle seat is 63 mm from the band: a long bridge twists the clip harder on the hand. | none (not built) |
| B (infeasible) | refused | The bridge goes 2.7 mm into the model hand, deeper than the band's own overlap (1.8 mm). | The band is 1.4 mm thick in places after scaling; 2.4 mm is the minimum wall. The pocket is fused to the clip's springy arm: the clip will open less easily, and a strap is recommended. The utensil may sit up to 1.8 mm from the scored pose, because the arm springs open by that much on the hand. The handle seat is 58 mm from the band: a long bridge twists the clip harder on the hand. | none (not built) |
| C (infeasible) | refused | The bridge goes 2.9 mm into the model hand, deeper than the band's own overlap (1.8 mm). | The band is 1.4 mm thick in places after scaling; 2.4 mm is the minimum wall. The pocket is fused to the clip's springy arm: the clip will open less easily, and a strap is recommended. The utensil may sit up to 1.8 mm from the scored pose, because the arm springs open by that much on the hand. The handle seat is 68 mm from the band: a long bridge twists the clip harder on the hand. | none (not built) |
| D (infeasible) | refused | The bridge goes 4.4 mm into the model hand, deeper than the band's own overlap (1.8 mm). | The band is 1.4 mm thick in places after scaling; 2.4 mm is the minimum wall. The handle seat is 69 mm from the band: a long bridge twists the clip harder on the hand. | none (not built) |

With the default hand posture:

| pose | holder | reason | warnings | replay |
|---|---|---|---|---|
| A (feasible) | refused | The bridge goes 3.6 mm into the model hand, deeper than the band's own overlap (2.5 mm). | The band is 1.4 mm thick in places after scaling; 2.4 mm is the minimum wall. The handle seat is 62 mm from the band: a long bridge twists the clip harder on the hand. | none (not built) |
| B (infeasible) | refused | The bridge goes 2.9 mm into the model hand, deeper than the band's own overlap (2.5 mm). | The band is 1.4 mm thick in places after scaling; 2.4 mm is the minimum wall. The pocket is fused to the clip's springy arm: the clip will open less easily, and a strap is recommended. The utensil may sit up to 2.5 mm from the scored pose, because the arm springs open by that much on the hand. The handle seat is 68 mm from the band: a long bridge twists the clip harder on the hand. | none (not built) |
| C (infeasible) | built | The holder was built. | The band is 1.4 mm thick in places after scaling; 2.4 mm is the minimum wall. The handle seat is 69 mm from the band: a long bridge twists the clip harder on the hand. | on the adjusted movement (1.4° RMS, at most 8.1°, from the recorded one): The holder hits forearm in 1 of 1 replayed movements; the deepest is 3.1 mm, in the load phase (at 0.53 s in the clip). |

Before the final review's fixes, the same seven holders had the same
outcomes, with the clip hand's A refused at 4.5 mm (now 4.6 mm, its pose
having moved; see the search above) and the default hand's A at 3.7 mm (now
3.6 mm). The built holder's hit was reported "at 0.40 s": the replayed
movement then started at 0 at the clip's first usable instant (0.13 s), so
that time was 0.13 s early; it is now 0.53 s, the time in the clip, as every
other time a user reads.

With `hand_target_mm` at 2 mm, every holder of the earlier short lists
(three poses for each hand posture, two of them feasible) was refused for
the pocket: "No room for the pocket between the utensil and the hand: its
wall is 0.0 mm thick there, where 2.4 mm is needed" (0.1 mm for the third
pose). At 5 mm no pose is refused for the pocket; the refusals move to the
bridge.

## Video: numbers from the build

Figures measured while the video feature was built (2026-12-20) that are not
recorded elsewhere in this document. Each was measured once, on this
project's machine (RTX 5070 Ti, AMD Ryzen 9 9900X), and is quoted in the
design's final note.

- **Packaging gate.** A script, `tools/video_gate.py` (removed from the
  repository in commit 309b297, once the package's own tracker replaced it),
  ran the tracker inside easybite's
  own environment (the `video` extra, torch 2.11.0+cu128) on
  `Eating-test.mp4` and compared its joints with the spike's
  `pred_joint_coords` over all 222 frames (28194 joint positions): median
  0.0049 mm, largest 0.71 mm (repeat runs 0.0041 to 0.0049 mm and 0.60 to
  0.71 mm, from the GPU's run-to-run differences). Peak GPU memory 3.39 GiB,
  from `torch.cuda.max_memory_allocated()` over the frame loop: allocated
  tensors only, not the card's whole use (the CUDA context and the
  allocator's cache come on top; the whole use was not measured). Run again
  with every outbound network connection made to fail: it passed (median
  0.0042 mm).
- **The package's tracker.** `easybite track` on the clip (the backend
  `video.sam3d`) gave the committed landmarks back to 0.027 mm median,
  0.59 mm largest, over 11322 landmark positions; 139 s inside the tracker,
  141 s for the whole command.
- **Smoothing.** On the synthetic movement of `tests/video_standins.py`, when
  it turned round at the scoop at constant speed, the bite's scoop point
  came out 5.7 mm too high (the food point at the mouth 3 mm off); with
  retargeting's smoothing switched off both were exact to 0.01 mm. With
  each leg slowing to rest at its end, as the movement now does, the scoop
  point comes out within 0.4 mm and the food point within 0.1 mm.
- **The first table-plane rule.** With the plane 1 cm under the scoop point
  (22.6 cm above the hips), the palm was below the plane at 42% of the
  movement's instants (down to 18 cm above the hips), and the edge rule
  pushed the table's near edge to 28.3 cm, beyond the scoop point (17.9 cm
  in front of the trunk).
- **The food point.** In the track of the committed landmarks the food
  point is at x −40.7, y 55.5, z 155.6 mm in the palm frame
  (`bite.food_point_in_palm_mm`): 15.6 cm toward the thumb, for a hand
  10.5 cm long. Of all the holders built or refused on this clip (here and
  in the two sections around this one), the handle's seat is 58 to 71 mm
  from the band (58 to 72 mm before the final review's fixes, whose fresh
  tracks gave other poses).

## Video: tracking fewer frames

Spec 7.2.3: the default `[video] sample_fps` may drop from 30 to 12 only if,
at every instant, the palm's orientation differs by under 2° and the
wrist-to-mouth vector by under 5 mm between the clip tracked at 30 frames a
second and the same clip tracked at 12. **It fails, by far, and the default
stays 30.**

Run on 2026-12-20 on the RTX 5070 Ti (PyTorch 2.11.0+cu128), with the models
folder assembled by `tools/video_models_from_spike.py`:

    EASYBITE_MODELS_DIR=results/video-models uv run --no-sync easybite track external/motion-spike/videos/Eating-test.mp4 --height 115 --sample-fps 30 --out T30.json
    EASYBITE_MODELS_DIR=results/video-models uv run --no-sync easybite track external/motion-spike/videos/Eating-test.mp4 --height 115 --sample-fps 12 --out T12.json
    uv run --no-sync python tools/video_fewer_frames.py T30.json T12.json --skip-start 0.30

The times and the memory below are from what `easybite track` printed (the
tracker's own line) and from timing the whole command; every other figure in
this section is printed by `tools/video_fewer_frames.py` with the line above.
The two tracks were made again the same day, after the final review's fixes
(the first pair was not kept; the tracker's code did not change), and every
figure below but the times is from that second pair. The tracker's
run-to-run differences on the GPU moved the comparison's figures by at most
0.11° and 0.03 mm from the first pair's; the short lists changed more (see
the table and the last paragraph). The second pair took 145 s and 63 s to
track, with other work running on the computer.

| frames a second | frames tracked | tracking (the tracker's own line) | the whole command | GPU peak memory (allocated tensors only; the card's whole use is higher) |
|---|---|---|---|---|
| 30 | 222 | 137 s | 139 s | 3.39 GiB |
| 12 | 89 | 61 s | 63 s | 3.39 GiB |

`tools/video_fewer_frames.py` plays each track on its own model
(`video.run.kinematic_config` with its own proportions), the 12-frame
track's joint angles interpolated onto the 30-frame track's instants, and
compares them at the 216 instants both cover (0.13 s to 7.33 s):

| difference | median | 95th percentile | largest | allowed |
|---|---|---|---|---|
| palm orientation | 0.76° | 2.65° | **28.78° at 0.13 s** | under 2° |
| wrist-to-mouth vector | 1.19 mm | 9.10 mm | **101.15 mm at 0.13 s** | under 5 mm |

The largest differences are at the clip's start, in the camera cut. At 30
frames a second the cut is one frame step: the wrist moves 7.56 m/s relative
to the mouth, above `max_hand_speed_m_s` (4 m/s), and the four frames before
it are left out. At 12 frames a second the same jump is spread over 0.1 s, so
it is 2.51 m/s and nothing is left out: the 12-frame movement starts in the
cut's other framing. Leaving out the clip's first 0.30 s (`--skip-start 0.30`), the rule still fails: the
palm differs by up to 4.05° (at 5.90 s, on the way back down; 16 of 211
instants at 2° or more) and the wrist-to-mouth vector by up to 12.41 mm (at
5.30 s; 22 of 211 instants at 5 mm or more). At the 30-frame track's mouth instant
(4.77 s) the two differ by 1.37° and 5.02 mm, and by up to 1.84° and 5.14 mm
over its mouth window (4.62 s to 4.92 s).

What a user would see differ:

| | 30 frames a second | 12 frames a second |
|---|---|---|
| frames left out because the hand jumped | 4 | 0 |
| time trimmed at the start | 0.13 s | 0 s |
| load instant | 1.27 s | **0.00 s** (inside the camera cut) |
| mouth instant | 4.77 s | 4.77 s |
| scoop point (cm: forward, left, up) | 24.8, −3.1, 73.8 | 21.7, −8.6, 70.9 (69 mm away) |
| table above the hips | 14.0 cm | 14.1 cm |
| proportions | 0.152, 0.146, 0.099, 0.091, 0.095, 0.035 | the same, to 0.001 of stature |
| carry finger posture | index PIP 33°, little MCP 9° | index PIP 40°, little MCP 1° (no angle more than 8° apart) |
| wrist to mouth fit error at the mouth instant | 8.1 mm | 0.9 mm |
| camera drift (roll, tilt, pan) | 1.0°, 2.9°, 5.0° | 0.9°, 2.8°, 4.6° |
| the search's short list (spoon, the clip's hand) | A, B feasible; C infeasible (comes within 1.78 mm of the trunk at 0.13 s) | A, B, C infeasible: the utensil goes 13.50, 18.29 and 16.19 mm into the trunk at 0.60, 0.60 and 0.40 s |

The two first poses' working ends are 15.9 mm apart. With fewer frames the
tracker's jump at the cut is no longer caught, and the bite is read from the
wrong part of the clip. Tracking every frame stays the default. `--sample-fps
12` halves the time, but on this clip its instants, its scoop point and its
short list were wrong, so its results cannot be trusted.

Before the final review's fixes, the 12-frame short list read "The working
end stays 14 mm (19, 23 mm) from the scoop however the movement is
adjusted." That was not true: stage 2 then never adjusted the movement's
first and last instants, and the load instant was the first one (0.00 s).
It now adjusts a load or mouth instant at either end like any other, and
the working end reaches the scoop (pose A: 14.09 mm → 0.00 mm); the poses
fail instead on the trunk, which the utensil already passes into on the
recorded movement in the cut's frames (pose A: 9.15 mm deep at 0.60 s) and
more after the adjustment (13.50 mm). The first pair's 30-frame short list
was A, B, C feasible and D infeasible ("hits the trunk at 0.1 s"); the
second pair's has two feasible poses (above).

**The fresh 30-frame track against the committed landmarks.** The track above
was made by the package's tracker; the committed landmarks
(`tests/data/video/eating_test_landmarks.json`) by the spike, which Task 13's
backend reproduces to 0.027 mm median, 0.59 mm largest. Everything `track`
prints is the same but the wrist-to-mouth error at the mouth instant (8.1 mm
here, 8.2 mm there), the camera drift, which the landmarks do not have, and
the line naming the landmarks file written beside the track.
The search's short list differs: here two poses are feasible, there one
(the first pose, A, the same within 0.6 mm and 1.4° in every number, its
working end 0.5 mm away). Pose B here keeps 2.43 mm from the trunk at the
clip's first instant, and pose A 2.08 mm; the committed landmarks' B, C and
D keep 1.50, 1.74 and 1.96 mm there, and this track's C 1.78 mm, so they
"come within" the 2 mm margin (`bite.collision_margin_mm`). Whether a pose
counts as hitting the trunk at the clip's first instant turns on fractions
of a millimetre. Holders for the two feasible poses here, with the example
band at its suggested scale (`easybite holder --track` with `--hand-posture
clip`, then `default`): all four are refused, the bridge going 4.7 and
3.9 mm into the model hand with the clip's hand and 3.3 and 2.6 mm with the
default hand (handle seats 64 and 71 mm from the band). With the first pair,
the default hand's third feasible pose had built, and its replay hit the
forearm, 3.6 mm deep, in the load phase ("at 0.67 s", 0.13 s early: the
replay's times did not then start at the clip's first usable instant). As on
the committed landmarks, no pose that fits the movement gives a holder that
builds and clears the body.

## Video: the interface on the test clip

The interface's video mode (`easybite gui`, the VIDEO group) on the test
clip's committed landmarks, through NiceGUI's simulated user: the page, its
server and its threads are the real ones, driven by a test instead of a
browser. `tests/data/video/eating_test_landmarks.json` was opened with "Open
a track file" as a landmarks file, fitted with "Height of the person" 115
and "Right arm", and searched with the starting pose typed (0, 15, 20, 20,
0, 0); a holder was generated for every listed pose, and pose A was scored
after "use this pose". The test
`test_the_test_clips_landmarks_through_the_page` (`tests/test_gui_video_page.py`,
marked `slow`) asserts that the rows' cells equal those of the command
line's code for the same track (`video.search.search` with the typed pose as
the baseline, through `video.report.row_cells`) and that every tracking
warning is on the page. What the page showed was printed by a throwaway
test, not kept in the repository. Measured 2026-12-21 on the AMD Ryzen 9
9900X.

The fitting ran as a background job ("Fitting the movement") and opened
`eating_test_landmarks.track.json`. The read-only groups showed Height 115,
the right arm, Seat height 45, Table height 64.183159 and Distance to table
edge 10; the time line ran from 0.133342 s to 7.366675 s in steps of
0.033333 s, its markers labelled "load 1.27 s" and "mouth 4.77 s". The
search's table:

| pose | mouth gap mm (recorded / adjusted) | carry tilt deg, recorded (RMS / largest) | change deg (RMS / largest) | hand clearance mm | warnings | status |
|---|---|---|---|---|---|---|
| your pose | 94 / 0 | 54 / 59 | 4.6 / 15.9 | 5.48 | 1 | infeasible |
| A | 16 / 0 | 27 / 42 | 1.4 / 7.9 | 4.63 | 1 | feasible |
| B | 22 / 0 | 18 / 32 | 0.7 / 5.8 | 3.37 | 1 | infeasible |
| C | 19 / 0 | 21 / 36 | 0.9 / 6.0 | 4.79 | 1 | infeasible |
| D | 16 / 0 | 26 / 43 | 1.4 / 8.1 | 4.78 | 1 | infeasible |

A to D are the short list of "Video: the search on the test clip" (the
clip's hand posture), with the same reasons; `your pose` is the typed pose,
which the page always scores beside the short list: "The utensil goes 15.42
mm into the head at 0.23 s." A played first, its adjusted movement ("A,
adjusted movement (changed by 1.4 degrees RMS)"). Every holder was refused,
as from the command line ("Video: holders on the test clip"): A, your pose
and D with the bridge 4.6, 4.6 and 4.4 mm into the model hand, B and C with
2.7 and 2.9 mm. "Save report" gave `result.json`, `report.html` and
`track.json`, and "Download track file" `eating_test_landmarks.track.json`.

| step | first run | second run |
|---|---|---|
| "Track" pressed to the track opened | 9.1 s | 1.6 s |
| the search | 17.0 s | 2.2 s |
| the holder for A | 5.4 s | 1.5 s |
| scoring pose A | 0.99 s | 0.08 s |

The two runs were the same test, a few minutes apart; why the first was
slower was not looked into (other work may have been running on the
computer). The second matches the command line: the same search outside the
page took 2.2 s with the typed pose as its baseline, 2.1 s without, and
making the track 1.2 s.

**Tracking from the page.** The regular tests track with a stand-in tracker
(`tests/test_gui_tracking.py`). Once, on 2026-12-21, the real clip was
tracked through the page with the real tracker:
`test_the_test_clip_tracked_through_the_page`, marked `gpu`, which uploads
`external/motion-spike/videos/Eating-test.mp4` through the simulated user
(115 cm, right arm), waits for the job, and asserts that the uploaded copy
is gone, that the opened track's landmarks are within the backend test's
tolerance of the committed ones (every frame found, the same number of
frames, median joint distance at most 2 mm, stature within 1 mm), that the
landmarks file it kept is the tracker's, and that a search from the page
lists the command line's rows for that track file. It passed in 222.74 s
(tracking, fitting and the search together; the parts were not timed),
with the owner's models folder (`EASYBITE_MODELS_DIR=results/video-models`)
on the RTX 5070 Ti, which had only the desktop's use. The project's own
environment has no video extra, so the test ran in a separate environment
with the extra installed from uv's cache with the network off (`uv sync
--extra video --offline --frozen` into a throwaway folder, removed
afterwards). The test asserts and does not print, so its numbers are not
recorded here. No `/tmp/easybite-video-*` folder was left after it.

The whole suite's run in the same task (1362 passed, 1 skipped) was made in
the project's environment, which has no video extra, so
`tests/test_video_backend.py` was skipped as a whole (its tests need
OpenCV); the baseline before the interface was built (1279 passed, no skip)
had the extra installed.

**Not seen.** Nobody has looked at the page in a browser. What Quasar's
range does when one thumb is dragged past the other is known from the
library's source (the `QRange` drag code in NiceGUI's `quasar.umd.js`), not
seen in a browser: the two thumbs swap roles, and its `change` event, sent
on release, carries the lower value as `min` and the upper as `max`, which
the page types as the load and the mouth instant. Not seen therefore: the
thumbs' labels during a drag (the server sets them, so they should change
on release), the greyed "Upload a clip" button, the tracking progress bar,
the dialog's layout and the badge's place.

## Video: tests with people

The owner's three tests (spec 7.2.4 to 7.2.6), as `docs/video.md` ("Tests
with people") describes them. None has been done yet. Fill in a row for each
person or clip, with the date.

### Test 1: tape measure (spec 7.2.4)

Pass: every one of the four within 5% of the clip's. Otherwise the fallback
scaling of spec 5.4 (not built) is to be built and the test repeated.

| date | person (no name) | height cm | measured | upper arm cm | forearm cm | shoulder width cm | hand length cm | largest difference | pass? |
|---|---|---|---|---|---|---|---|---|---|
| | | | tape | | | | | | |
| | | | clip | | | | | | |

### Test 2: known pose (spec 7.2.5)

Pass: the known pose scores `feasible`, and the search's first pose puts the
working end within 20 mm of the known pose's.

| date | person (no name) | utensil | known pose (six numbers) | status of the known pose | its reason | first pose of the search | working ends apart (mm) | pass? |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

### Test 3: worn test (spec 7.2.6)

Pass, for each person: the printed holder of the first pose that builds goes
on, holds the utensil, and the person takes a bite with it.

| date | person (no name) | their utensil | hand posture | pose tried (label and six numbers) | holder built? (or its refusal) | replay | worn: on, held, bite taken? | what the person and the tester said |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |
