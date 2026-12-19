# Holder generator: acceptance record

This document records what the acceptance checks of the holder generator
found when they were run for real on 2026-12-19, and what has **not** been
done. It records failures as failures: the outcome of each check was not
known before it was run, and no default, setting or pose rule was changed to
make a check pass. The checks are the ones in section 9 of the design,
`docs/superpowers/specs/2026-12-18-holder-generator-design.md`; level 1's own
acceptance record, in the same style, is [validation.md](validation.md).

The automated checks (1 to 8) are the tests in
`tests/test_holder_acceptance.py`. They build real holders and solve one real
bite, so they are left out of the default test run. Run them with

    OMP_NUM_THREADS=1 uv run pytest -m validation -k holder -v

Each test writes what it measured under `results/holder-validation/`
(git-ignored): one `check-N*.json` per check, and for check 6 the saved
result and the holder's files (`check-6-pose-A/`), which can be played back.

Checks 9, 10 and 11 need a person. Check 9 was **not** done by hand; checks
10 and 11 are **pending**. They are in their own sections below.

## Summary

| check | outcome | in one line |
|---|---|---|
| 1. the owner's clips load, lose their holder, scale and are drawn | passes | both files become one closed solid each, lose their utensil holder (3805 and 3400 mm³ removed), scale exactly with the typed factor (every extent equals the factor within 10⁻⁶, asserted), and are drawn on the hand in the interface and redrawn when a factor is typed. A holder generated on either clip at pose A builds at 1.00, 0.8 and 1.25 and, since the final review's fixes (2026-12-19), is refused at 1.5 for its bridge going 0.8 mm into the model hand (it built before that check existed); pinned in the test not to end in an error. It first ended in an error; see "Owner's clips" |
| 2. a holder is built | passes | pose A builds for the example spoon and the example fork, with no fallback pose: one closed solid that reads back from STL as written (21 010 faces, 27 555 mm³, 34.2 g), the screw and the test piece too |
| 3. the utensil is at the pose | passes | no overlap (0 mm³); the exact wall's gap is −6·10⁻⁷ mm; the gap on both sides across the handle is 0.300 mm (the clearance); the closed end is an exact stop; drawn straight out 150 mm, never blocked |
| 4. honest refusal | passes | handle on the skin, utensil through the band, screw unreachable and (added) utensil through the fingers: each refused with its own sentence, no holder, no file and no folder |
| 5. back of the hand | passes | builds, joins the arm only, carries the "fused to the springy arm" warning (with the 3.5 mm the arm may move) |
| 6. replay | passes, partly checked | a holder known to pass through the plate's rim is reported as a hit on the rim (13.3 mm deep, load phase, plate at 20 cm and 5 cm, at 1.27 s); pose A is reported **clear**, and a finer second measure agrees. **Not checked by eye against the 3D playback** (see "Check 6") |
| 7. left arm | passes | the left holder equals the right one mirrored (difference 0.0 mm³), with a right-handed thread, for both closed-end sides |
| 8. repeatable | passes | same bytes in the same process, in two other processes through the command line, and the zip; report, reason and warnings equal |
| 9. whole flow on screen | **not done by hand** | covered by automated interface tests; the by-hand pass is left to the owner, with the worn test (Task 14) |
| 10. print test | **pending** | files handed to the owner on 2026-12-18; their report is awaited |
| 11. worn test | **pending** | Task 14 |

Run on 2026-12-19: `OMP_NUM_THREADS=1 uv run pytest -m validation -k holder -v`
(15 tests: 15 passed, 102.6 s, with nothing else running; rerun after the fix round of Task 13b with the same result; the same command run earlier the same day, before the rim test and the extra measures of check 1 were added, took 89.7 s). The usual tests, run once at the end:
`uv run pytest -q` (897 passed, 22 deselected, 20 min 32 s; `uv run pytest -m "not slow"`: 866 passed, 53 deselected, 2 min 56 s, and 871 passed in 3 min 5 s after the fix round (Task 13b added tests; the full run was not repeated); the holder's own test files, `uv run pytest tests/test_holder_*.py`: 164 passed, 96 s).

## What was set up for the checks

- **Pose A** is the owner checkpoint's pose A of level 1
  ([validation.md](validation.md), "Owner checkpoint"): toward fingers
  60.0 mm, out of palm 36.5 mm, toward thumb 37.7 mm, swing 67.1°, tilt up
  −49.7°, roll −23.7°. In the tests it is `POSE_A` of `tests/holder_poses.py`
  (rounded as the checkpoint printed it).
- The run is the defaults: a healthy 170 cm, 65 kg person, right arm, the
  example spoon (or fork), the plate 20 cm from the table's edge and 5 cm
  sideways, radius 0 (one food position) where a bite is solved. The holder
  is the example band at its suggested scale, 1.00, with the closed end on the
  thumb side, 35 mm toward the fingers, and the default holder settings.
- One pose was added to `tests/holder_poses.py` for check 4:
  `SCREW_UNREACHABLE = Pose(45, 20, 20, 0, 0, 90)`. The unit tests had run
  the "screw cannot be reached" refusal only with `holder.knob_room_mm` raised
  to 60; the acceptance check wanted a pose at the defaults. It was found by
  building 144 poses at toward fingers 30 and 45, out of palm 10, 20 and 30,
  toward thumb −20, 0, 20 and 40, swing 0 and 30, tilt 0 and roll 90, −90 and
  180: 50 built, 32 were refused for the screw (16 at roll 90 and 16 at
  roll −90, none at roll 180) and 62 for other reasons. The pose is accepted
  by level 1 (its hand clearance is positive) and refused by the holder
  generator only. No setting was changed to get it.

## Check 1: the owner's clips (passes)

Run on `models/hand-support-for-fork-and-spoon.stl` and
`hand-support-for-fork-and-spoon-toast.stl` with the descriptions written for
them (`models/*.toml`, which are git-ignored with the clips, and are skipped
by the test when absent). Numbers are from
`results/holder-validation/check-1-*.json`.

| | spoon-and-fork clip | toast clip |
|---|---|---|
| file's solid | 16 934 mm³ | 18 368 mm³ |
| after the utensil holder is cut away | 13 130 mm³, one piece | 14 967 mm³, one piece |
| removed | 3805 mm³ (equal to what the cut boxes hold of the file's solid, within 0.1%) | 3400 mm³ (same) |
| parts (plate, closed end, arm) | 4964, 3195, 4970 mm³ | 6323, 3195, 5450 mm³ |
| suggested scale factor | 1.00 | 1.00 |
| fit at 0.8 / 1.0 / 1.25: gap | 19.5 / 24.4 / 30.4 mm | 19.5 / 24.4 / 30.4 mm |
| overlap with the model hand at 0.8 / 1.0 / 1.25 | 10.2 / 5.9 / 2.8 mm | 10.2 / 5.9 / 2.8 mm |

- Both are closed solids in one piece (`manifold3d` status `NoError`), and
  scaling by 0.8, 1.0 and 1.25 scales every extent by the factor (the
  test asserts it within a relative 10⁻⁶) and the volume by its cube
  (within 0.1%).
- At scale 1.00 the clips overlap the model hand by about 5.9 mm, so the
  overlap warning appears by default (as it does for the example band, by
  3.5 mm).
- **In the interface** (NiceGUI's simulated user, two tests): uploading each
  clip's two files draws one band on the hand, with the fit line; typing a
  scale factor of 1.2 draws it again, changed. This is the test, not a person
  at a screen.

**History.** When this check was first run, a holder built on either clip
ended in the outcome `error` at every scale tried. That was fixed in Task 13b;
the cause, the fix and the outcome now are in "Owner's clips" below. The test
now asserts that such a holder does not end in an error.

## Owner's clips: webs from the crack repair (found by the owner, 2026-12-19)

**What was seen.** The owner loaded a holder STL built on the spoon-and-fork
clip and saw redundant connections on the clip: flat webs on the top and
bottom edges of its arm.

**The cause.** The clip's file has a hairline crack, a few tenths of a
millimetre wide and about 60 mm long, along the seam between the arm's bottom
face and its outer side wall (and another at the top); its two edges even
cross each other near the closed end. `closed_solid` closed every crack with
a fan of triangles from one of its points. On a long curved crack the fan
reaches across the inside of the curve, so the repaired clip carried flat
webs, about 440 mm² on each of the arm's top and bottom faces, spanning the
inside of the C. Their triangles overlap and cancel, so the volume was right
(16934.3 mm³ either way), which is why no volume check caught them; a fan was
the plan's choice, and an earlier review had noted it could do this on a
concave crack but judged it unlikely in a real file.

**The fix** (`src/easybite/holder/solid.py`, `_cap`). A flat opening now gets
the filling with the least total area among: the opening triangulated as a
polygon in its plane, the opening zipped shut as a seam crack (its two edges
joined by a strip of triangles, walking from one tip to the other), and the
fan. A filling that overlaps itself covers more than the opening, so the least
area stays inside it; the seam cracks on these clips are zipped shut. An
opening that is not flat keeps the fan, as before. A test closes a curved
C-shaped opening and checks its filling covers exactly the C (the fan covered
4754 mm² for a 402 mm² opening).

**The new outcome.** Flat faces on the repaired clip's arm: spoon-and-fork
795 → 317 mm² (bottom) and 781 → 302 mm² (top), toast 809 → 330 and
794 → 316 mm²; volumes and piece counts unchanged. On the worn-test holders
(pose A and D on the spoon-and-fork clip, scale 1.00) the flat faces on the
band's top and bottom dropped from 1233 to 277 mm² (A) and 1236 to 279 mm²
(D), with the same volume, mass and outcome. Run on 2026-12-19:
`uv run pytest tests/test_holder_*.py -q` (187 passed),
`uv run pytest -m "not slow" -q` (899 passed) and
`OMP_NUM_THREADS=1 uv run pytest -m validation -k holder -q` (15 passed).
The worn-test holders were regenerated with the fix; holders made before it
should be discarded.

## Owner's clips: holders after the fix (Task 13b, 2026-12-19)

**What failed.** Every holder on either owner clip ended in the outcome
`error` (check 1 above).

**The cause.** The repaired clip touches itself. Where two bodies of a mesh
meet only along an edge or at a point, `manifold3d` keeps one closed solid by
giving each body its own vertices there, at exactly the same coordinates (not
near ones). `solid.canonical` merged vertices at equal coordinates before
export, which joined those pairs and left edges used by four faces, so the
exported mesh was not watertight and the generator refused it, as designed.
The contacts come from the clips' own files and the crude repair, not from
rounding:

- spoon-and-fork clip: its file has 226 open edges (cracks); filling them with
  fans (`closed_solid`, as it then did; see the section above) makes two edges each used by four faces, a point where
  the filled shell touches itself, which the union keeps as one pair of equal
  vertices. Placing the clip in the palm frame (a rotation, in single
  precision) then rounds two other vertices, 10⁻⁶ mm apart, to one point: a
  second pair.
- toast clip: its file holds 323 edges used by four faces (bodies meeting
  along edges) and three shells; their union keeps 66 pairs of equal
  vertices.

**The fix** (`src/easybite/holder/solid.py`). `canonical` no longer merges
any vertices; it only drops unused ones and sorts vertices (by their exact
coordinates, ties by index) and faces as before, so a closed mesh stays
closed and the same input still gives the same bytes. An STL keeps no vertex
indices, and `trimesh` reads one back by joining vertices at equal
coordinates, so a touching solid would still read back open (no slicer was
run; a slicer may join vertices within a tolerance, which this does not
test). So each vertex that shares its coordinates with another is moved at
most 0.001 mm into its own body (`part_contacts`): 0.001 mm, or a quarter of
its least height above the opposite edge of one of its faces if that is less
(not at all for a vertex of a face with no area), so that no face can turn
over; a face that turns over all the same (by
rounding) has its vertices' steps halved, and at worst they are left where
they were and nothing is written. `closed_solid` does this, and so does every
mesh the generator writes out, which must now also read back closed (no two
vertices at the same place). The shapes change by at most 0.001 mm at those
vertices (the clips' volumes by under 0.0001%);
the example band's holder, screw and test piece are byte-for-byte as before.
Moving vertices that are merely *near* each other (within 10⁻⁴ mm) was tried
and dropped: it moves both ends of short edges, and on the spoon-and-fork
clip it left a thin sliver (a surface point 5.6 mm from the clip's surface, at
no change of volume) that moved the band 4.5 mm at scale 1.25.

**The new outcome at pose A**, with the example spoon (run on 2026-12-19 with
`uv run pytest tests/test_holder_assemble.py -k owners -v`, which builds each
holder twice and checks it is one closed solid that reads back closed from
its STL, with identical bytes both times; all four scales are also in
`results/holder-validation/check-1-*.json` from
`OMP_NUM_THREADS=1 uv run pytest -m validation -k holder -q`, run the same
day):

| scale | spoon-and-fork clip | toast clip |
|---|---|---|
| 1.00 (suggested) | built, 32.5 g, 41 922 faces | built, 34.8 g, 80 736 faces |
| 0.8 | built, 24.2 g | built, 25.4 g |
| 1.25 | built, 47.1 g | built, 51.5 g |
| 1.5 | refused (built, 74.2 g, before 2026-12-19's final review fixes) | refused (built, 81.9 g, before) |

Every one has the screw away from the hand and the bridge joining the plate
and the closed end. At 1.00 both carry two warnings: "The band is 2.3 mm
thick in places after scaling; 2.4 mm is the minimum wall." and "The band
overlaps the model hand by 5.9 mm: a real clip would spring open by about that
much. Raising the scale factor removes it." (at 0.8: 1.8 mm and 10.2 mm; at
1.25 and 1.5 none). No slicer was run and none has been printed or worn.

**Changed on 2026-12-19 (final review's fixes).** At 1.5 both clips are now
refused: "The bridge goes 0.8 mm into the model hand, deeper than the band's
own overlap (0.0 mm)." At that scale the band no longer overlaps the model
hand, but the bridge's hull within its footprint still reaches 0.8 mm into
it; before the check was added that holder was built and reported as clear of
the hand except within the footprint. The other scales are unchanged. See
"Final review fixes" below.

## Strap openings (2026-12-19)

The generator now cuts a hook-and-loop strap opening (18 × 3 mm, centred 6 mm
from the free end; 10.5 mm since the final review, below) through the
plate and through the arm, unless the clip's description says
`strap_openings = false` or the request turns them off.
On the owner's spoon-and-fork clip (plain, scale 1.00, closed end on the
thumb side) at pose A: 2 openings cut, outcome built, mass 32.2 g (32.6 g
without them), the same warnings, replay clear. Poses D and B on the same
clip also build with 2 openings, 52.2 g and 65.5 g (52.6 g and 65.9 g
without), replay clear. The example band and the owner's toast clip say
`strap_openings = false` and are unchanged. Run on 2026-12-19:
`uv run pytest -m "not slow" -q` (917 passed) and
`OMP_NUM_THREADS=1 uv run pytest -m validation -k holder -q` (15 passed). The
openings are not printed or worn yet: whether a 16 mm strap passes and holds
is for the worn test. The worn-test holders (A, D, B) were regenerated with
the openings; the ones before are kept in `results/worn-test-before-strap-openings`.

After the strap openings' final review (2026-12-19), the openings are cut with a plain box
(the earlier cut left slivers that turned some holders into errors: on the
plain clip with the closed end on the little-finger side, pose A at scale 1.00
and pose B at scale 1.1, for either arm), centred 10.5 mm from the free end and on the part
itself, and the strap's path on each part's outer side past its free end is
kept clear of the bridge. On the plain clip, poses A, D and B, right and left
arm, closed end on either side, scale 0.9, 1.0 and 1.1 (36 holders): all
built, as without openings; 2 openings at 1.0 and 1.1, none at 0.9 (the
clip is at most 22.5 mm wide at that scale, under 18 mm plus two 2.4 mm
walls; a warning says so). The worn-test holders were regenerated (the ones before are in
`results/worn-test-before-strap-fixes`): A, D and B built, 2 openings each,
32.2 g, 52.2 g and 65.5 g (32.6 g, 52.6 g and 65.9 g without them), the same
warnings, replay clear. The band beside each opening, measured across the
holder at the opening's two ends and its centre, is 3.0 to 3.5 mm (it was
about 0.6 mm at the free-end corner at 6 mm). Run on 2026-12-19:
`uv run pytest -m "not slow" -q` (926 passed) and
`OMP_NUM_THREADS=1 uv run pytest -m validation -k holder -q` (15 passed).

Re-review (2026-12-19): the strap's path was also taken out of the pocket
block, so on the little-finger side at pose A (scale 1.00 and 1.1, either
arm) it cut the pocket's wall open, to 0 mm, while the holder was reported
built. The strap's room is now taken out of the bridge only; where the
pocket or the screw's boss meets it, no openings are cut and the warning
"The pocket or screw is in the strap's way; no strap openings were cut." is
given. Those four holders now build with 0 openings and that warning, their
thinnest pocket wall 2.39 mm (2.385 at 1.00, 2.393 at 1.1; the wall rule
passes at 2.35). The same 36 holders as above: all built; 2 openings at 1.0
and 1.1 except pose A on the little-finger side (the warning); none at 0.9.
The worn-test holders (thumb side) and the example band's outputs are
byte-identical to before. Run on 2026-12-19: `uv run pytest -m "not slow" -q`
(930 passed) and `OMP_NUM_THREADS=1 uv run pytest -m validation -k holder -q`
(15 passed).

## Check 2: a holder is built (passes)

Pose A **built** for both utensils at the default settings, so no
fallback pose was needed or tried (the fallback, a short-listed pose of
[validation.md](validation.md)'s post-change search, is in the test but did
not run; of that search only pose A, `results/owner-checkpoint/new-pose-A`, was
kept, so the fallback has one pose to try).

| | spoon | fork |
|---|---|---|
| outcome | built | built |
| screw side | away from the hand | away from the hand |
| bridge joins | plate, closed end | plate, closed end |
| distance from the band to the handle seat | 35.3 mm | 35.3 mm |
| mass (solid PLA, 1.24 g/cm³) | 34.2 g | 34.2 g |
| warnings | the band overlaps the model hand by 3.5 mm | the same |
| `holder.stl` | 21 010 faces, 27 555 mm³ | the same |
| `screw.stl` | 24 540 faces, 6919 mm³ | the same |
| `pocket-test.stl` | 20 934 faces, 4892 mm³ | the same |

(The fork's holder equals the spoon's: both example utensils have the same
handle where the holder grips it.)

"A slicer opens it without repair" was measured as: one closed solid
(`trimesh` watertight, winding consistent, a volume), `manifold3d` status
`NoError` and one piece, no face of zero area (the smallest holder face is
1·10⁻⁷ mm², tiny but not empty), and the STL written and read back closed with
the same number of faces. **No slicer was run.** The owner printed the test
files with a slicer (check 10), but not this holder.

## Check 3: the utensil is at the pose (passes)

Measured on the generated shape at pose A, for both utensils (the same
numbers, as the handles are the same):

| measurement | result | needed |
|---|---|---|
| the utensil at the pose and the holder share | 0 mm³ | under 0.001 mm³ |
| gap to the exact wall, along the handle's thickness at the seat | −6·10⁻⁷ mm | 0 ± 0.05 mm |
| gap on the two sides across the handle's width | 0.2999999 and 0.3000000 mm | the clearance, 0.3 mm ± 0.05 |
| gap at the closed end, along the handle | −2·10⁻⁷ mm | 0 ± 0.05 mm |
| utensil moved 0.1 mm into the wall | 44 mm³ shared | more than 0.001 mm³ |
| utensil moved 0.1 mm away from the wall | 0 mm³ | under 0.001 mm³ |
| utensil moved 0.1 mm into the closed end | 2.0 mm³ shared | more than 0.001 mm³ |
| utensil moved 0.1 mm out of the closed end | 0 mm³ | under 0.001 mm³ |
| drawn straight out along the handle, 1 mm at a time, to 150 mm | blocked at no step | no step blocked |

Not measured: the gap on the screw side (twice the clearance by design). A ray
from the seat on that side goes through the threaded hole and meets no
material, so the gap cannot be read that way.

## Check 4: honest refusal (passes)

Each pose was generated at the default settings (example spoon, example band)
and written with `write_holder`:

| pose | refused with | files |
|---|---|---|
| handle on the skin, `ON_SKIN` (40, 4, 0, 30, 0, 0) | "No room for the pocket between the utensil and the hand: its wall is 0.8 mm thick there, where 2.4 mm is needed." | none, no folder |
| utensil through the band, `THROUGH_BAND` (35, −24, 46, 90, 0, 0) | "The utensil passes through the clip's band: it would cut the band in two." | none |
| screw cannot be reached, `SCREW_UNREACHABLE` (45, 20, 20, 0, 0, 90) | "The screw cannot be reached: on both sides of the handle the knob's room meets the hand and the band (by 6.0 mm on the nearer side)." | none |
| utensil through the fingers, level 1 rejects it (added) (40, 14, 0, 70, 0, 0) | "The utensil passes through the hand at this pose." (level 1's sentence) | none |

The four reasons differ; each refused holder has no holder, screw or test
piece, and each folder was not made. Refused holders are not tuned away: the
poses are as found.

All the refusal and error sentences, for reference (`{…}` are numbers):

- The screw cannot be reached: on both sides of the handle the knob's room
  meets {the hand | the band | the hand and the band} (by {mm} mm on the
  nearer side).
- The utensil passes through the clip's band: it would cut the band in two.
- The utensil passes through the clip's band: the band is left {t} mm thick
  where {wall} mm is needed.
- No room for the pocket between the utensil and the hand: its wall is {t} mm
  thick there, where {wall} mm is needed.
- No solid path from the clip to the pocket: the pocket and the band do not
  meet.
- No solid path from the clip to the pocket: the bridge is {a} mm² at its
  narrowest, where {min} mm² is needed.
- The bridge goes {d} mm into the model hand, deeper than the band's own
  overlap ({o} mm). (Added 2026-12-19 in the final review's fixes; no pose
  found so far is refused for it: see "Final review fixes" below.)
- Error: the holder is not one closed solid ({detail}). This is a fault in
  easybite, not a property of the pose.

## Check 5: the back of the hand (passes)

`BACK_OF_HAND` (40, −45, 0, 70, 0, 0), the utensil behind the palm (out of
palm −45 mm): **built**, one closed solid (21 756 faces, 34 735 mm³, 43.1 g),
joined to the band's arm only (`attaches_to == ("arm",)`, asserted), with both warnings: the band overlaps the model
hand by 3.5 mm, and "The pocket is fused to the clip's springy arm: the clip
will open less easily, and a strap is recommended. The utensil may sit up to
3.5 mm from the scored pose, because the arm springs open by that much on the
hand."

## Check 6: replay (passes; not checked by eye)

**A holder known to pass through the rim.** A holder that really does this was
not at hand, so one was made: pose A's holder with a 20 mm bar added from the
palm out through the plate's rim, at the rim point nearest the palm in the
middle of the loading phase (1.1 s). It is not a printable holder; it stands
for one. The real solved bite at pose A (one food position, plate 20 cm from
the edge and 5 cm sideways, 46 s when timed on its own; shoulder lift 64°, trunk lean 0°,
neck bend 15°, sort order 0.217) was replayed with it:

> The holder hits rim at 1 of 1 food positions; the deepest is 13.3 mm, in
> the load phase.

The rim hit is 13.3 mm deep, plate at 20 cm and 5 cm, load phase, at 1.27 s,
and the bar also touched the table, 0.4 mm deep, at 1.37 s: the report names
the dish, the position, the phase and the depth, as the design asks.

**Pose A, unchanged.** The same bite replayed with pose A's real holder:

> The holder clears the dish, table and body through every replayed bite.

The replay of 571 instants (every 0.01 s to 5.7 s) took 0.4 s when timed on its own. How close the
holder comes, at its closest (collision margin 2.0 mm): the rim 29.7 mm, the
table 37.4 mm, the dish floor 55.6 mm, the forearm 73.8 mm, the head
93.3 mm, the trunk 173.7 mm, the upper arm 191.8 mm. A second measure, the
holder as convex pieces on a 5 mm grid instead of the 15 mm grid, gives the
same clear result with the same distances to within 0.1 mm of the first. The
check is that the pieces on the finer grid cannot hit what the coarser grid
finds clear; that held.

**Not checked by eye.** The design asks that the report be checked against
the 3D playback by eye. That was **not done**. The result and the holder's
files were saved under `results/holder-validation/check-6-pose-A/`
(`result.json` and `holder/`); to look at it, run
`uv run easybite holder --result results/holder-validation/check-6-pose-A/result.json --label A --out DIR`
for the report, or score pose A in the interface, press "Generate holder for
your pose" and watch the playback. An attempt to see it in headless Firefox
failed because that browser could not create a WebGL renderer here ("Could
not create WebGL renderer."), so the 3D view stayed empty; the page's text,
read by the script, did show the same sentence ("The holder was built." and
"The holder clears the dish, table and body through every replayed bite.")
after scoring pose A and pressing "Generate holder for your pose". That
showed the same sentence on the page and on the command line; it is not
looking at the playback. It is left to the owner. (Correction, 2026-12-19:
at that time the page replayed the exact joint curves on the 0.01 s grid and
the command line the stored samples, one every 0.1 s, so the two could
differ: the final review measured, at pose A, joint angles up to 2.2° apart,
27 of 571 instants with another phase name and distances up to 0.9 mm apart.
Both now replay the stored samples; see "Final review fixes" below.)

## Check 7: left arm (passes)

Pose A, example spoon, right and left arm, for both closed-end sides: both
built. The left holder, with its threaded hole filled by a plain cylinder so
the thread does not count, and the right one mirrored in z the same way,
differ by **0.0 mm³** of 30 633 mm³ (thumb side; the same for the little-finger
side, `check-7-*.json`). The screw's STL is byte-identical for both arms, and
the warnings are the same.

The thread's handedness was measured as the turn of the threaded hole's crest
over each of six quarter pitches (a right-handed thread turns +90° counter-
clockwise per quarter pitch). Left arm: 99°, 83°, 104°, 68°, 111°, 82°
(mean 91°); right arm: 102°, 90°, 99°, 99°, 74°, 108° (mean 96°). As a control, the
right arm's holder mirrored plainly, thread and all, reads exactly the
negative of those (a left-handed thread). The individual turns scatter (68° to
111°) because the thread is modelled in 48 steps a pitch, so each reading is
coarse, but every one has the right sign and the means are near 90°.
`thread_handedness` in `tests/test_holder_assemble.py` (one quarter pitch,
needing 90° ± 8°) reads 99.4° at pose A and so would fail its own sanity
assertion there; it was not changed, and the check above uses six quarter
pitches instead.

## Check 8: repeatable (passes)

Two builds at pose A in one process gave the same `holder.stl`, `screw.stl` and
`pocket-test.stl` bytes, the same reason and warnings, the same `holder.json`
content and the same zip. The five files written twice in that process are
byte-identical, and so are the five written by two runs of
`easybite holder --pose=60,36.5,37.7,67.1,-49.7,-23.7 --out …` in two other
processes, and those equal the first process's files. (The same-bytes claim
for the interface's download is not part of this check.)

## Check 9: the whole flow on screen (not done by hand)

The design asks that the owner, without the command line, can pick a clip,
type a scale factor and see the band change, watch a pose, generate its
holder, see it in playback, and download the files. **An agent cannot do this
at a desktop, and it has not been done by a person.** The by-hand pass is
left to the owner, with the worn test (Task 14).

What covers the flow without a person, in NiceGUI's simulated user
(`tests/test_gui_scene.py`, `tests/test_gui_run.py`):

- pick a clip and see the band: `test_the_holder_group_has_every_part`,
  `test_an_uploaded_clip_is_kept_chosen_and_drawn`,
  `test_a_bad_clip_upload_shows_the_libraries_message_and_is_not_kept`;
- type a scale factor and see the band change: `test_band_drawn_on_the_hand`,
  `test_the_band_sits_at_the_palm_frame_with_the_palm_axes`,
  `test_the_band_is_mirrored_for_a_left_arm_and_kept_across_redraws`,
  `test_the_other_closed_end_and_position_redraw_the_band`,
  `test_typing_back_to_the_shown_value_while_another_is_placed_keeps_the_shown_one`,
  `test_a_scale_outside_the_limits_is_a_message_and_no_band`,
  `test_a_thin_band_warning_is_shown_under_the_fit_line`;
- score and watch a pose, generate its holder: the holder is built for the
  run that produced the watched pose, not the setup shown now
  (`test_generate_uses_the_runs_setup`,
  `test_the_holder_is_built_for_the_watched_pose_and_the_runs_setup`), the
  buttons are disabled while it works
  (`test_the_buttons_are_disabled_while_generating`), a refusal says why and
  offers no download (`test_a_refused_holder_says_why_and_offers_no_download`),
  the replay's hits come first, in bold dark orange (`test_replay_hits_come_first_in_a_legible_colour`),
  and a failure leaves the page usable
  (`test_a_failing_generation_is_shown_and_the_page_stays_usable`);
- see it in playback: `test_a_built_holder_is_drawn_in_place_of_the_band_and_in_playback`,
  `test_a_new_run_clears_the_holder_back_to_the_band`,
  `test_watching_another_pose_clears_the_holder`;
- download the files: `test_download_holder_files`.

These use hand-built results for the scored pose, except where a real solve is
named; none draws a pixel. One scripted run of the real page in headless
Firefox, on 2026-12-19 (Firefox with WebDriver; no person), typed pose A's six
numbers and radius 0, pressed "Score this pose" (a real solve: a row with
shoulder lift 64°, sort order 0.217) and "Generate holder for your pose" ("The
holder was built." with the overlap warning and "The holder clears the dish,
table and body through every replayed bite."); the 3D view could not be drawn,
for want of WebGL in that browser, and the clip, scale factor, playback and
download steps were not driven. It is not the by-hand pass either.

**Left for the owner**, in a desktop browser (`uv run easybite gui`):

1. Under Holder, pick the example band (or "+ add" a clip of your own).
2. Type a scale factor (try 1.2, then 1.0 and 3.0) and watch the band change
   on the hand, and the fit line under it.
3. Score a pose (for example pose A, 60, 36.5, 37.7, 67.1, −49.7, −23.7, one
   food position), and watch it.
4. Press "Generate holder for your pose"; read the sentence under the buttons.
5. Look at the holder on the hand in the playback; scrub through the bite.
6. Press "Download holder files" and open the zip.

If any step fails, file it as a fix before the worn test.

## Check 10: print test (pending)

On 2026-12-18 the pocket test piece, the screw and the example spoon were
written to `results/print-test/` (`pocket-test.stl`, `screw.stl`,
`utensil.stl`; made by `easybite pocket-test --out results/print-test`) and
handed to the owner. Their report is **still awaited**; nothing in this
document says the print worked. The files are unchanged by the code since
(rebuilt on 2026-12-19, they have the same SHA-256: `pocket-test.stl`
9180bcf3…, `screw.stl` 159469a7…, `utensil.stl` c6aefd09…).

What the owner is asked to report:

1. Does the printed spoon go into the pocket test piece, and how loose or tight
   is it?
2. Does the printed screw turn in the test piece's threaded boss, and does it
   hold the spoon against a pull by hand?
3. Is the printed spoon stiff enough to eat with?
4. The printer, material, nozzle and layer height, and whether the parts were
   printed in the orientation given.

Work pauses for this report; the clearance and thread defaults
(`holder.clearance_mm` 0.3, `holder.thread_clearance_mm` 0.3 and the others,
all estimates in [sources.md](sources.md)) are corrected from it.

## Check 11: worn test (pending)

Pending, Task 14: the owner prints holders for two poses level 1 ranks far
apart, wears each with a wrist brace, eats, and reports whether what they felt
matches the ranking. It completes level 1's owner checkpoint
([validation.md](validation.md), "Owner checkpoint"). It is a stand-in and not
evidence for a person with the condition.

## Final review fixes (2026-12-19)

The final review of the branch found the gaps below; they were fixed the same
day, and the holder's acceptance checks were run again afterwards
(`OMP_NUM_THREADS=1 uv run pytest -m validation -k holder -q`: 15 passed in
105 s). Every outcome recorded above is unchanged except where this section
says otherwise.

- **The interface and the command line replay the same movements.** The
  page's "Generate holder" now replays the samples `result.json` keeps for the
  pose (one every 0.1 s, interpolated onto the 0.01 s grid), as `easybite
  holder --result` does. A test builds the page's holder and the command
  line's for the same hand-built run and finds the same movements, the same
  replay and the same `holder.json` bytes
  (`test_the_page_replays_the_stored_samples_as_the_command_line_does`). At
  pose A the replay from the stored samples is **clear**, as the replay of the
  exact curves is (recorded in `check-6-pose-A.json` as
  `replay_from_the_saved_samples`); `easybite holder --result
  results/holder-validation/check-6-pose-A/result.json --label A` wrote a
  `holder.stl` with the same bytes as the check's own and the same replay.
- **`easybite holder --result` uses what the result keeps.** A utensil of the
  user's own must have the SHA-256 and description the result saved, or the
  command stops (exit 2) naming the utensil; a condition that is not packaged
  is read from the text saved in the result, so editing the user's condition
  since changes nothing (tested by editing it to a gripping hand, which level 1
  would reject at the pose: the holder's files are unchanged).
- **The bridge in the hand is checked.** Within the footprint the bridge is not
  kept off the hand; the README promised it would lie inside the model hand by
  no more than the band's own overlap, but nothing enforced it. Now the holder
  less the band is measured into the model hand, and a holder deeper than the
  band's overlap (with 0.05 mm for the facets) is refused with "The bridge goes
  {d} mm into the model hand, deeper than the band's own overlap ({o} mm).",
  after the narrow-bridge check. Measured with the example spoon: `BUILDS`
  0.00 mm, `BACK_OF_HAND` 3.54 mm against the band's 3.54 mm (within the
  tolerance: built), pose A 0.00 mm with the example band and with both owner
  clips at 1.00. Poses that are now **refused** for it: pose A with the
  example band at scale 1.25 (1.1 mm, the band's overlap 0.05 mm; pinned in
  `test_pose_a_at_scale_1_25_is_refused_for_its_bridge_in_the_hand`; at 1.00
  and 1.5 it builds) and pose A on both owner clips at 1.5 (0.8 mm against
  0.0 mm; above). These holders were built before; the new outcome is the
  honest one, and no setting was changed to avoid it.
- **Smaller fixes.** A fault while building the model or placing the band is
  the outcome `error` rather than an exception; `easybite holder` makes its
  `--out` folder only for a built holder; a `result.json` point with no
  `times_s`, `phases` or `joint_angles_deg` is a mistake in the file (exit 2);
  `easybite score` and `search` refuse `holder.*` settings; the download is
  given only while the holder's pose is still watched; a replay hit is shown in
  bold dark orange (it was a pale yellow), and the band's notes in dark orange;
  the seat-too-far message names both causes; the band position's default
  comes from `holder.band_toward_fingers_mm` alone; `README.txt` and the docs
  say that a hit's depth is how far inside the 2 mm collision margin the
  holder's convex stand-in came.

## What was not done

- Check 9 by hand; check 10 and 11 (pending, above).
- Check 6 by eye against the 3D playback.
- A slicer was not run on the holder; "reads without repair" is the geometry's
  closedness, measured.
- The holder was not printed or worn.
- A holder on the owner's clips has been built (see "Owner's clips") but not
  printed, sliced or worn.
- The fallback of check 2 (a short-listed pose of the post-change search) was
  not needed, so it was never run.
- No holder setting is validated: every one is an estimate until the print
  test is back.
