# Making a holder

Once you have a pose you like, easybite can build the holder for it: a
palm clip (a band that closes round the palm) with a pocket that holds the
utensil's handle at exactly that pose, a bridge joining the two, and a
printed screw that presses the handle into the pocket. It uses the
`manifold3d` and `trimesh` packages that `uv sync` already installed; no CAD
program is needed. The holder is built at exactly the pose you give and is
never moved to make it fit: if it cannot be built there, you are told why.

The [README](../README.md) ("Make a holder") has the short version. This
page has the rest: the clip and your own hand, the strap openings, the
scale factor and the fit line, every option of the interface and the command
line, what is checked, why a pose is refused, and the warnings.

## The clip

The holder is built on a palm clip. easybite ships one, a
plain **example band** (a plate on the palm, a springy arm on the back of the
hand, a closed end joining them, no utensil holder of its own). You can use
a clip of your own: its STL and a short description of where its palm side
and closed end are and which part to cut away, in the format of
[files.md](files.md) ("The clip description"). The maintainer's
own clips, made from a palm clip by another designer, are **not shipped
with easybite**: that design's licence has not been checked.

## Your own hand

Without a hand of your own, the holder is built on the
model hand: simple rounded pieces sized from the person's height. You can
give a 3D mesh of the real hand instead, from a phone scanning app or from a
photo-to-3D tool such as Meshy. The band is then shaped to that hand (or a
clip is put on it), and the pocket, the bridge and the checks keep clear of
the real palm, thumb and fingers. The mesh is an `.stl`, `.obj` or `.glb`
file of at most 20 MB that shows the palm *and* the back of the hand, with
the thumb and the fingers clear of the palm. It may be turned any way, end
openly at the wrist, and have small holes and loose specks. A photo tool may
send your pictures to its own servers; easybite sends the mesh nowhere.

In the interface, under **Holder**, click **+ add** beside **Hand**:

1. Choose the file and say whether it is a right or a left hand. The hand is
   lined up by its shape and drawn with three arrows: green points out of the
   palm, red toward the fingers, blue toward the thumb. An orange ring shows
   where the band will sit.
2. **Check the arrows.** The shape alone can be read the wrong way round. If
   green comes out of the back of the hand, press **Flip palm / back**; if
   red points to the wrist, press **Reverse wrist / fingers**; if blue points
   away from the thumb, the other side (right or left) is the right one. If
   the arrows are crooked, press **Pick 2 points on palm** and click the
   palm's centre, then a point toward the middle finger. **Reset to auto**
   goes back to the first guess.
3. **Give the size.** A scan with a real size can use the unit of its file
   (**Use file units**: mm, cm, m or inch). A mesh from a photo has no real
   size: choose **Scale to palm breadth**, and measure across the palm with a
   ruler where the ring is, without the thumb. Either way, compare the
   **measured palm breadth** and **thickness** with the real hand. If the
   thickness is wrong, which is common for a mesh made from photos, type the
   real one: the mesh is then stretched along that direction only.
4. **Save hand** keeps it in your own easybite folder, and it is in the
   **Hand** list from then on. A mesh of a hand is personal data: it stays on
   this computer, and reports name the file only, never its folder.

With your own hand chosen, **Clip** starts at **contoured to hand**: a band
25 mm wide and 3.5 mm thick, open on one side, 0.5 mm off the skin and
smooth inside, so that it slides on from the side. It takes no scale factor,
because it is made to size. The example band and your own clips can still be
chosen; they are then scaled and checked on your hand.

The movement is still solved with the model hand, and the pose is not moved
to suit yours. So a pose that builds on the model hand can be refused on a
real one, most often because the utensil passes through the band: a hollow
palm holds the band a few millimetres higher than the flat model palm does.
Then score a pose a few millimetres further out of the palm. A pose is also
refused when the pocket or the bridge would be in the hand's way as it slides
into the band: choose the other closed end, or another pose. On a hand whose
palm is too short for a band at the default 35 mm, the band is moved back to
where it fits, and a warning says where that is; a position you type yourself
is kept, or refused with the range that fits. Nothing here has been printed
and worn on a real hand yet.

## Strap openings

So that a hook-and-loop strap can hold the clip on the
hand, the generator cuts an opening through the plate and one through the
arm, near each one's free end: 18 mm across the band and 3 mm along it, for
a 16 mm strap (the maintainer's choice; one of the maintainer's own clips has
openings of about 20.4 × 3 mm), centred 10.5 mm from the free end and across
the middle of the part there. The strap runs through one opening, across the C's open side,
round the hand's edge, and through the other. The room the strap needs (4 mm
on each side of the part at each opening, and its path on the part's outer
side from the opening past the free end, 3 mm deep) is kept clear of the
bridge; if that leaves no solid path from the pocket to the band, or the
bridge too thin, the holder is refused and says so. The pocket's walls and
the screw's boss are never cut for the strap: if they lie in that room, no
openings are cut and a warning says so ("The pocket or screw is in the
strap's way; no strap openings were cut."). If a part is narrower, where its
opening would be, than 18 mm plus two walls (or does not reach that far), no
openings are cut and a warning says so. A clip whose description says
`strap_openings = false` (it has openings of its own, as the example band
has) gets none from easybite. Untick **strap openings** in the interface, or
give `--no-strap-openings` on the command line, to cut none; `holder.json`
says how many were cut (2, or 0 if none were).

## The scale factor

A clip is scaled by a typed factor, 0.5 to 2.0. The
interface and the command line suggest the one that makes the clip suit the
model hand's length (1.00 for the example band on the default hand); leaving
the field empty uses that. A factor outside 0.5 to 2.0, or text, is refused
with the limits named, and nothing is built. On a hand of your own, the
suggested factor suits its palm; a band contoured to the hand has none.

## The band's place

The band sits 35 mm from the palm's centre toward the
fingers by default (`holder.band_toward_fingers_mm`; at 25 mm the model's
thumb passes through the example band). Its closed end is on the thumb
side unless you choose the little-finger side (`--closed-end little-finger`
on the command line; `holder.json` spells it `little_finger`), and is moved
off the palm's edge until it clears the palm.

## The fit line

The interface draws the band on the model hand as soon as
you change the clip, the scale factor, the side or the position, and writes
a line under it, for example for the example band at scale 1.00:

```
gap 24.0 mm for a palm 27.5 mm thick; inner length 90 mm for a palm 81 mm broad
```

The gap is the room between the plate and the arm, to be compared with the
palm's thickness; the inner length is the room inside the closed end, to be
compared with the palm's breadth. A gap smaller than the palm means the
clip must spring open to go on; a larger one, that it hangs loose. The
band's own warnings appear under the line (below).

## In the interface

1. Under **Holder** in the setup column, choose the hand and the clip (or
   add yours with "+ add"), type a scale factor, choose the closed end's side
   and the band's position. "edit holder settings" changes the pocket and
   screw numbers (clearance, wall, screw size and the rest, each with its
   source).
2. Score a pose and watch it (a row of the results table).
3. Press **Generate holder for** followed by the watched pose's label
   ("Generate holder for your pose" for a pose you scored by itself).

The holder is built for the run that produced the pose you are watching,
whatever the setup column says now, and the solved bites are replayed with it
attached, from the same samples a saved `result.json` keeps (one every
0.1 s), so the interface and `easybite holder --result` give the same replay
and the same files.

The holder is then drawn in place of the band, on the hand, in the playback,
and the replay's result is written under the buttons: either "The holder
clears the dish, table and body through every replayed bite." or a hit, in
bold dark orange, with the thing hit, the food position, the phase of the
bite and its depth in millimetres. The depth is how far inside the collision
margin (`bite.collision_margin_mm`, 2 mm) the holder's convex stand-in came,
not how far the holder goes into the thing hit: a hit 1.5 mm deep is a
stand-in 0.5 mm from the rim.

**Download holder files** saves a zip of the files described in
[files.md](files.md) ("Holder files"): `holder.stl`, `screw.stl`,
`pocket-test.stl`, `holder.json` and `README.txt`.

## On the command line

```
uv run easybite holder --pose 60,36.5,37.7,67.1,-49.7,-23.7 --out my-holder
uv run easybite holder --result my-result/result.json --label "your pose" --out my-holder
uv run easybite holder --result my-result/result.json --label "your pose" --hand ~/.config/easybite/hands/my-hand.stl --out my-holder
uv run easybite pocket-test --out my-test
```

What each one does:

- **`holder --pose`** builds the holder for a typed pose, with the common
  options of `easybite score` for the run, and `--clip`, `--scale`,
  `--closed-end`, `--band-position`, and `--set holder.KEY=VALUE` for the
  pocket and screw numbers.
- **`holder --result`** takes the run and the pose from a saved `result.json`
  (from `easybite score --out`), and also replays its solved bites. It uses
  the files the result keeps: a condition of your own is read from the text
  saved in the result (so editing it since changes nothing), and a utensil of
  your own is taken from your uploaded utensils folder only if it is the same
  file (its SHA-256 and description are checked; otherwise it stops with a
  message naming the utensil).
- **`--hand`** builds the same on a hand of your own: a hand saved in the
  interface, or any `.stl`, `.obj` or `.glb` with a description beside it
  ([files.md](files.md), "The hand description"). With `--hand` the band is
  contoured to the hand unless `--clip example` or `--clip my-clip.stl` names
  another; `--clip contoured` without `--hand`, or with `--scale`, is a
  mistake (exit code 2).
- **`pocket-test`** writes the pocket test piece, the screw and the utensil,
  with no pose, to **print first**: if the utensil goes into the test piece
  and the screw holds it against a pull by hand, the pocket's clearance is
  right; if not, change `holder.clearance_mm` (or the thread's) and print
  again.

Only a built holder writes files: a refused holder writes nothing, not even
the `--out` folder, and prints the reason. The exit code is 0 for a holder
built or refused (a refusal is an answer, as "no movement found" is), 1 for
an error (a fault in easybite, not a property of the pose), and 2 for a
mistake in what you gave it, such as a scale factor out of range.

Holder settings belong to `easybite holder` and the interface's Holder group
only: `easybite score` and `search` refuse a `--set holder.KEY=VALUE`.

## What is checked

For the pose, the holder is checked for: the utensil
not intersecting the holder, lying against one exact wall and the pocket's
closed end with the clearance on its other sides, and drawing out straight
along its handle; a pocket wall at least `holder.wall_mm` thick between the
utensil and the hand, which keeps `holder.skin_clearance_mm` from the skin
(except where the bridge meets the band); a solid path from the band to the
pocket; the screw being reachable. The result is always one closed solid (or
nothing is written). It is **not checked for strength**.

## Refusals

These are answers, not faults, and they are not tuned away: no
setting or default is changed to make a pose build. A pose is refused for
the utensil passing through the fingers (scoring rejects such a pose too), for the
utensil passing through the band (cutting it in two, or leaving it too
thin), for a pocket wall thinner than `holder.wall_mm` between the utensil
and the hand (a handle on the skin), for the screw's room meeting the hand or
the band on both sides, for no solid path from the band to the pocket, for
the bridge being too narrow, or for the bridge going deeper into the model
hand than the band itself does. Each has its own sentence, listed in
[holder-validation.md](holder-validation.md). A band contoured to
your own hand is stiff and goes on from its open side only, so a pose is
also refused when the pocket or the bridge reaches more than 2 mm into the
palm's way there. This looks at the palm only: the thumb and the fingers can
be moved out of the way.

## Settings that cannot work

Settings that cannot work are refused too, before anything is built, with
a message naming the setting: a `holder.screw_diameter_mm` under 8 mm (too
thin for a printed coarse thread), a `holder.screw_pitch_mm` whose thread
would be as deep as the screw's radius, a `holder.knob_diameter_mm` not wider
than the screw and its hole, and a `holder.knob_height_mm` under one thread
pitch. This applies to `--set holder.KEY=VALUE`, to "edit holder settings"
in the interface and to `easybite pocket-test`.

## The bridge and the model hand

The pocket and its bridge keep
`holder.skin_clearance_mm` from the model hand, with one exception: inside
the bridge's footprint (a ball `holder.footprint_mm` across on the band,
where the bridge joins it) the bridge may reach the band even where the band
itself overlaps the model hand. At scale 1.00 the example band lies inside the
model hand by 3.5 mm, so within the footprint the bridge's material may lie
inside the hand by up to the band's overlap; everywhere else the skin
clearance holds. This is checked: a holder whose material besides the band
goes deeper into the model hand than the band's own overlap (with 0.05 mm
for the meshes' facets) is refused. Pose A with the example band at scale
1.25 is one: the band barely touches the model hand there, but the bridge
reaches 1.1 mm into it.

On a hand of your own, "the model hand" above is that hand, and a flat plate
rests on the palm's highest skin under it. The model's forearm is added
behind a mesh that ends at the wrist.

## Warnings

A holder that is built can still carry warnings, in the
interface, in `README.txt` and in `holder.json`:

- *The band overlaps the model hand by N mm: a real clip would spring open
  by about that much.* At scale 1.00 the example band overlaps the model
  hand by 3.5 mm (its arm is 3.5 mm too close to the plate for the model's
  palm), and the maintainer's clips by about 5.9 mm, so **this warning appears by
  default** until the scale factor is raised or `holder.warn_overlap_mm` is
  changed. The band is taken as it is in the file; a real clip springs open
  by that amount.
- *The band is N mm thick in places after scaling*, when it is thinner than
  the wall.
- *The pocket is fused to the clip's springy arm*, with the distance the
  utensil may sit from the scored pose, when the bridge joins the arm (poses
  behind the hand).
- *The handle seat is N mm from the band*, for a bridge longer than
  `holder.warn_bridge_mm`.
- *The screw is on the handle's side toward the hand*, when there was no
  room on the other side.
- *The band is too narrow for the strap openings*, *The band's plate (or
  arm) is too short for the strap openings* or *The pocket or screw is in the
  strap's way*: no strap openings were cut (see "Strap openings" above).
- *The band overlaps the uploaded hand by N mm, where the thumb or a finger
  reaches into it*, for a contoured band, from 0.5 mm.
- *As the hand slides in from the band's open side, the pocket or its bridge
  presses into the palm by N mm*, for a contoured band, from 0.5 to 2 mm.
- *The band sits N mm toward the fingers, not at the default 35 mm*, for a
  contoured band on a short palm.
- On a hand of your own, what was done to its mesh: loose pieces dropped, a
  hole filled, an open wrist closed with a flat cut, or a palm stretched or
  compressed by more than 25% to the thickness you typed. Look at the hand in
  the 3D view when one of these appears.

## Notices

Every holder's report repeats the model notice, says "Nothing
here is checked for strength.", that tightening the screw may need a helper,
and, for the example spoon and fork, that printed plastic is not food-safe by
default. The movement was solved without the holder's weight (about 34 g for
the example band, spoon and pose A of the maintainer checkpoint): the report says
so.

## What this has and has not been through

The holder generator has been
run on 2026-12-19 against the first eight of its acceptance checks, in
[holder-validation.md](holder-validation.md): that file records
each outcome, with the failures. Two things were **not** done: the
check that the replay matches the 3D playback was not made by eye (check 6),
and the whole flow on screen was not run by hand by a person (check 9); the
automated interface tests stand in for it. A printed holder has not been tried on a
person: the print test (does the printed spoon go in and does the screw
hold it) and the worn test are with the project's maintainer and are recorded
there as pending. Holders on the maintainer's two clips (not shipped) build at
pose A at every scale tried (see that file). Holders on a hand of one's own
have been built and checked on made-up hand shapes only, not on a scan of a
real hand; that print test is with the project's maintainer too.
