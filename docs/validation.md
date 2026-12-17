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
| 1. healthy, ordinary grip, against published ranges | **fails** | no movement is found with either grip (first attempt, and the grip corrected from the hand's geometry), so no joint can be compared; with the corrected grip the closest attempt (pitch scoop) misses the stroke path by up to 6.6 mm (2 mm allowed) and ends the stroke 19.4° from its tilt (10° allowed). Context only, conditions not matched (palm-fixed poses, plate on a table, against free-grip studies): the model's movements raise the arm to 76–96°, against about 50° |
| 2. fixing the wrist increases other movement | passes | the shoulder lifts 2.5° more; people's abduction rose 23° and their thorax flexed 7° more, which the model does not show |
| 2a. the scoop is real and the cheaper style is used | passes | roll used (0.3659); pitch alone 0.3712 |
| 3. for a fixed wrist the search beats the ordinary grip | passes, without a comparison | neither grip has a movement for a fixed wrist; the search finds 83 feasible poses (not rerun for the corrected grip) |
| 4. an impossible bite is reported honestly | passes | locked straight elbow named; 1% shoulder strength named as strength |
| bowl search (added) | 77 of 300 poses feasible | the bowl can be eaten from, but its robust poses are poor ones |
| 6. the default search within 15 minutes | **fails** | 7358 s; 2813 s even with 24 + 12 poses; cannot fit by lowering the rounds |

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
draws it (`.superpowers/…/renders/task18b-grip-{first,corrected}-*.png`).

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
index tip are each 33.5 mm from the handle's axis (about 25 mm of gap after
their radius), and the middle fingertip 55 mm. Overlaps with finger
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
about 115 mm from the free end, beyond the index and middle fingertips
(criterion 4). The bowl's up side is (0.12, −0.63, 0.77), toward the thumb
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
tell. People change the spoon's angle in their fingers while they scoop;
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
- With the test pose the forearm stays pronated throughout, where people
  turn the palm up toward the mouth; pose A matches people's range.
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

Off-screen renders of both bites (`.superpowers/…/renders/task18-pitch-*`
and `task18-roll-*`; stroke start, middle and end at 0.6, 1.1 and 1.6 s,
mid-carry, mouth and mid-return, each wide and close, the stroke also
across its heading) show:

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

**No values of `n_round1` and `n_round2` can meet the limit**, so the
lowering was stopped after one step and the defaults were put back to
200 and 100:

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
