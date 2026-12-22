# easybite

easybite simulates a seated person eating with a spoon or fork that is
fixed to the palm, as it is in a printed utensil holder such as a palm
clip. You give it a utensil and the position and angle at which the holder
fixes it to the hand (the **pose**); it works out how the arm and trunk
have to move to take one bite, and reports how far the shoulder lifts, how
far the trunk leans, how close each joint comes to its limit and how hard
the joints work. It is meant to help you compare holder designs, and
choose a more comfortable pose for a given physical limit, before anything
is printed.

It is for people who design utensil holders: makers, designers and
occupational therapists. You need to be able to install a command-line
tool; after that, most things can be done in a page in your browser.

> These results come from a model that uses typical condition values which
> have not been validated on people with these conditions. This is not a
> medical device and does not replace an occupational therapist.

## What it does and does not do

It does:

- simulate one whole bite as one continuous movement: reach into a plate
  or bowl, scoop (spoon) or press (fork), carry the food to the mouth, and
  return;
- say plainly when no movement can be found, and why (for example, "the
  elbow bend runs out of range during loading the food"), rather than
  giving a low score;
- test each pose at several food positions around the dish, because one
  holder has to serve every bite of a meal;
- model limits such as a stiff elbow, a weak shoulder or a wrist fixed by
  a splint, from seven presets or your own numbers;
- search for poses and return a short list of about five that trade off
  differently, each checked for whether it still works when the hand sits
  a few millimetres or degrees off in the holder;
- export a chosen pose as STL files of the hand and the utensil, to model
  a holder around in your own CAD tool;
- generate a printable holder for a pose: a palm clip with a pocket that
  holds the utensil's handle at exactly that pose, and a printed screw
  (see "Make a holder" below), and replay the solved bite with the holder
  attached to see whether it hits the dish, the table or the body;
- build that holder on a 3D mesh of the person's own hand, with a band
  shaped to it.

It does not:

- simulate how the holder grips. When a bite is solved, the utensil is
  simply fixed to the palm. A generated holder is only checked for fitting
  (it holds the utensil at the pose, clear of the hand) and, by the replay,
  for hitting things; whether it keeps the utensil there under load, how it
  presses on the hand, and whether it is strong enough are not simulated.
- move the fingers. The hand is one rigid shape made of simple rounded
  pieces (capsules); the fingers do not close on the handle.
- use simulated muscles. Each joint has a range and a strength limit, and
  the movement chosen is the one with the lowest cost (effort, distance
  from a comfortable posture, and smoothness).
- let the arm rest on the table. The table is only something to avoid.
- replace a trial with a real person, or an occupational therapist.

## What it looks like

![The easybite page in a browser: the setup on the left, the 3D view of the bite in the middle, and one scored pose in the results table](docs/img/interface.png)

The setup is on the left (person, conditions, utensil, dish, pose), the
bite plays in the 3D view, and each scored pose is a row of the results
table. This screenshot shows the example fork scored at one food position,
the bite playing at the mouth.

## Install

easybite is tested on Linux. It is written in Python and installed with
[uv](https://docs.astral.sh/uv/), which also fetches the right Python
version (3.12) for it. Install uv first if you do not have it (see its
page), and git. Then:

```
git clone https://github.com/yf-gao/printable-assistive-tool.git easybite
cd easybite
uv sync
```

`uv sync` downloads easybite's packages into a folder `.venv` inside
`easybite`. uv also keeps its own copy of Python 3.12 and a cache of the
packages it downloaded, in its own folders in your home directory; nothing
else is installed. It needs no graphics card.

If you also want to track eating movements from phone clips on an NVIDIA
graphics card, install the optional video packages instead (about 8 GB;
see "A holder from a phone clip (video)" below and [docs/video.md](docs/video.md)):

```
uv sync --extra video
```

Running plain `uv sync` again later removes the video packages; run
`uv sync --extra video` to keep them. `uv run easybite ...` leaves them in
place.

Every command below is run from the `easybite` folder and starts with
`uv run`. (If you prefer to activate the virtual environment with
`source .venv/bin/activate`, you can drop `uv run` and run `easybite ...`
directly.)

## First run: the interface

```
uv run easybite gui
```

This starts easybite on your own computer and opens
`http://127.0.0.1:8080` in your browser. Nothing is sent over the
internet, and by default no other computer can reach the page. Stop it
with Ctrl+C in the terminal. `--port` chooses another port and `--host`
chooses another address (binding outside this computer prints a warning,
as the interface has no login).

To score your first pose:

1. Under **Utensil**, choose **fork**.
2. Under **Dish**, set **Variation radius** to 0, so only one food
   position is tested.
3. Leave the pose at its starting numbers (0, 15, 20, 20, 0, 0) and press
   **Score this pose**.

After a few tens of seconds a row appears in the results table and the
bite plays in the 3D view. Change the pose numbers and score again to
compare; click a row to watch it, and open it (the arrow at its left) to
see its six pose numbers, every food position tested and **use this
pose**, which copies the numbers into the POSE fields. The three arrows
at the palm show the palm frame the numbers are measured in (the **palm
axes** box hides them). Tick a condition (such as **Wrist fixed straight**) to see how a
limit changes the movement; **edit values** lets you change its numbers,
and **Save as my condition** keeps them. **Export reference file** and
**Save report** save the files described in [docs/files.md](docs/files.md).
The **VIDEO** group, under CONDITIONS, tracks a phone clip or opens a track
file and then scores, searches and builds holders on the person's movement
from the clip (see "A holder from a phone clip" below).

## Commands at a glance

Every subcommand runs as `uv run easybite <command>`:

| command | what it does |
|---|---|
| `gui` | start the browser interface (`--port`, `--host`) |
| `score` | score one `--pose` across every selected dish and food position (or on `--track`) |
| `search` | search poses and print a short list, checked for small mounting errors (or on `--track`) |
| `holder` | build a printable palm-clip holder for a `--pose` or a saved `--result` / `--label`, and replay it |
| `pocket-test` | write `pocket-test.stl`, `screw.stl` and `utensil.stl` to print first and test the fit |
| `view` | open MuJoCo's interactive 3D viewer on the model in its starting posture |
| `presets` | list the built-in condition presets |
| `track-setup` | download the third-party video tracker's files once (needs `--extra video` and a Hugging Face login) |
| `track` | track a person eating in a phone clip (GPU), or re-fit a saved track/landmarks `.json` (CPU) |

`uv run easybite --help`, and `uv run easybite <command> --help`, list
every option. User-saved conditions, uploaded utensils and clips live in
`~/.config/easybite` (override with `EASYBITE_CONFIG_DIR`), and downloaded
tracker models live in `~/.config/easybite/models` (override with
`EASYBITE_MODELS_DIR`).

## The same example from the command line

```
uv run easybite score --utensil fork --radius 0 --pose 0,15,20,20,0,0
```

It took 17 s here. It printed:

```
pose       shoulder lift  trunk lean  neck bend  smallest margin         highest effort       scoop  sort order (not a verdict)  RULA (coarse; made for healthy workers)  status
---------  -------------  ----------  ---------  ----------------------  -------------------  -----  --------------------------  ---------------------------------------  ------
your pose  73°            0°          13°        17° (forearm rotation)  14% (shoulder lift)         0.360                       3

These results come from a model that uses typical condition values which have not been validated on people with these conditions. This is not a medical device and does not replace an occupational therapist.
```

The six pose numbers are, in order: toward fingers (mm), out of palm (mm),
toward thumb (mm), swing toward fingers (°), tilt up (°), roll (°). They
are explained, with a picture, in [docs/palm-frame.md](docs/palm-frame.md).
For a left arm they mean the same on the left hand (toward its own
fingers, palm and thumb); the left hand is the right one mirrored, so each
angle turns the opposite way when seen from the same side.

The command line, the interface and the search give the same numbers for
the same setup, whatever the number of processor cores: easybite solves
every bite with one numerical thread and sets the thread-count variables
(`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS`) itself,
overriding any you have set.

Useful variations:

- `--out my-result` also writes `my-result/result.json` and
  `my-result/report.html` (a page with every tested food position and a
  plot of every joint through the bite).
- `--export-reference my-reference` writes the hand and the utensil at the
  pose as STL files.
- `--condition stiff-elbow` scores for a person with a stiff elbow;
  `uv run easybite presets` lists the presets.
- `--height`, `--weight`, `--arm left`, `--dish bowl` and `--set KEY=VALUE`
  adjust the person, dish and settings.
- Without `--utensil fork` the spoon is used; without `--radius 0` the dish
  is tested at its centre and at six more points 5 cm around it.
- `uv run easybite view --utensil fork --pose 0,15,20,20,0,0` opens
  MuJoCo's viewer directly on the model in its starting posture (a preview
  of the setup, not a solved bite).

`uv run easybite --help`, and `--help` after each command, list every
option.

### How long things take

Each bite is solved as an optimisation problem, which is slow. Measured on
one computer (from [docs/solver-benchmark.md](docs/solver-benchmark.md)):
one fork bite takes about 12 s, one spoon bite 34 to 50 s, because a spoon
tries more ways of scooping. Scoring one pose with the spoon at the default
seven food positions took about 5 minutes (303 s) here.

A **search** scores hundreds of poses, in parallel on all but two of the
computer's processor cores, and is much slower:

- The default search (spoon, seven food positions, 200 + 100 poses) took
  **about 2 hours** (7358 s) on a 24-core computer. That was measured when
  the search still tried holds pointing the utensil back toward the wrist,
  which it no longer does.
- A single pose can take up to 15 minutes before it is stopped and
  reported as an error.

Try a small search first. This one, with the fork, one food position and
24 + 12 poses, took **6 to 11 minutes** in two runs (367 s, and 649 s with
other work running) on the same 24-core computer:

```
uv run easybite search --utensil fork --radius 0 --poses 24,12
```

It tried 36 poses (19 feasible, 17 rejected because the utensil passed
through the hand) and printed a short list of five, with each pose's
exact numbers for `--pose`. With fewer cores it takes longer. A search
that tries only 36 poses can easily miss better ones, and the output says
so. In the interface, the **Search for best poses** button runs the
default numbers of poses unless you change them under **edit values**,
**Search**: with the fork and a variation radius of 0 it had scored 205
of its 301 poses after 9 minutes on the 24-core computer. **Cancel** keeps
the poses found so far.

## Describing your own utensil

Export your spoon or fork as an STL file and write a short description
beside it: a `.toml` file of the same name that says whether it is a spoon
or a fork, its units, where the holder grips the handle, which way the
handle points, where the working end is and which side carries food. A
complete example, and every field, is in [docs/files.md](docs/files.md).
Then:

```
uv run easybite score --utensil my-spoon/my-spoon.stl --pose 0,15,20,20,0,0
```

or click **+ add** under **Utensil** in the interface and choose both
files.

The pose places the handle's grip point on the palm; how the six numbers
are measured is in [docs/palm-frame.md](docs/palm-frame.md). Condition
files (a person's limits) are described in [docs/files.md](docs/files.md)
too.

## Make a holder

Once you have a pose you like, easybite can build the holder for it: a
palm clip (a band that closes round the palm) with a pocket that holds the
utensil's handle at exactly that pose, a bridge joining the two, and a
printed screw that presses the handle into the pocket. It uses the
`manifold3d` and `trimesh` packages that `uv sync` already installed; no CAD
program is needed. The holder is built at exactly the pose you give and is
never moved to make it fit: if it cannot be built there, you are told why.

**The clip.** The holder is built on a palm clip. easybite ships one, a
plain **example band** (a plate on the palm, a springy arm on the back of the
hand, a closed end joining them, no utensil holder of its own). You can use
a clip of your own: its STL and a short description of where its palm side
and closed end are and which part to cut away, in the format of
[docs/files.md](docs/files.md) ("The clip description"). The clip's files
of the project's owner, a palm clip by another designer, are **not shipped
with easybite** and are kept out of the repository until the licence of that
design has been checked.

**Your own hand.** Without a hand of your own, the holder is built on the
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

**Strap openings.** So that a hook-and-loop strap can hold the clip on the
hand, the generator cuts an opening through the plate and one through the
arm, near each one's free end: 18 mm across the band and 3 mm along it, for
a 16 mm strap (the owner's choice; the toast clip's own openings are about
20.4 × 3 mm), centred 10.5 mm from the free end and across the middle of the
part there. The strap runs through one opening, across the C's open side,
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

**The scale factor.** A clip is scaled by a typed factor, 0.5 to 2.0. The
interface and the command line suggest the one that makes the clip suit the
model hand's length (1.00 for the example band on the default hand); leaving
the field empty uses that. A factor outside 0.5 to 2.0, or text, is refused
with the limits named, and nothing is built. On a hand of your own, the
suggested factor suits its palm; a band contoured to the hand has none.

**The band's place.** The band sits 35 mm from the palm's centre toward the
fingers by default (`holder.band_toward_fingers_mm`; at 25 mm the model's
thumb passes through the example band). Its closed end is on the thumb
side unless you choose the little-finger side (`--closed-end little-finger` on the command line; `holder.json` spells it `little_finger`), and is moved off the palm's
edge until it clears the palm.

**The fit line.** The interface draws the band on the model hand as soon as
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

**In the interface**, under **Holder** in the setup column, choose the hand
and the clip (or add yours with "+ add"), type a scale factor, choose the closed end's
side and the band's position; "edit holder settings" changes the pocket and
screw numbers (clearance, wall, screw size and the rest, each with its
source). Score a pose and watch it (a row of the results table), then press
**Generate holder for** followed by the watched pose's label ("Generate
holder for your pose" for a pose you scored by itself). The holder is built
for the run that produced the pose you are watching, whatever the setup
column says now, and the solved bites are replayed with it attached, from
the same samples a saved `result.json` keeps (one every 0.1 s), so the
interface and `easybite holder --result` give the same replay and the same
files. It is then drawn in place of the band, on the hand, in the playback,
and the replay's result is written under the buttons: either "The holder
clears the dish, table and body through every replayed bite." or a hit, in
bold dark orange, with the thing hit, the food position, the phase of the bite
and its depth in millimetres. The depth is how far inside the collision
margin (`bite.collision_margin_mm`, 2 mm) the holder's convex stand-in came,
not how far the holder goes into the thing hit: a hit 1.5 mm deep is a
stand-in 0.5 mm from the rim.
**Download holder files** saves a zip of the files described in
[docs/files.md](docs/files.md) ("Holder files"): `holder.stl`, `screw.stl`,
`pocket-test.stl`, `holder.json` and `README.txt`.

**On the command line**:

```
uv run easybite holder --pose 60,36.5,37.7,67.1,-49.7,-23.7 --out my-holder
uv run easybite holder --result my-result/result.json --label "your pose" --out my-holder
uv run easybite holder --result my-result/result.json --label "your pose" --hand ~/.config/easybite/hands/my-hand.stl --out my-holder
uv run easybite pocket-test --out my-test
```

The first builds the holder for a typed pose (with the common options of
`easybite score` for the run, and `--clip`, `--scale`, `--closed-end`,
`--band-position`, and `--set holder.KEY=VALUE` for the pocket and screw
numbers). The second takes the run and the pose from a saved `result.json`
(from `easybite score --out`), and also replays its solved bites. It uses the
files the result keeps: a condition of your own is read from the text saved
in the result (so editing it since changes nothing), and a utensil of your
own is taken from your uploaded utensils folder only if it is the same file
(its SHA-256 and description are checked; otherwise it stops with a message
naming the utensil). The third builds the same on a hand of your own: a hand
saved in the interface, or any `.stl`, `.obj` or `.glb` with a description
beside it ([docs/files.md](docs/files.md), "The hand description"). With
`--hand` the band is contoured to the hand unless `--clip example` or
`--clip my-clip.stl` names another; `--clip contoured` without `--hand`, or
with `--scale`, is a mistake (exit code 2). The
fourth writes the pocket test piece, the screw and the utensil, with no
pose, to **print first**: if the utensil goes into the test piece and the
screw holds it against a pull by hand, the pocket's clearance is right; if
not, change `holder.clearance_mm` (or the thread's) and print again. Only a
built holder writes files: a refused holder writes nothing, not even the
`--out` folder, and prints the reason. The exit code is 0 for a holder built
or refused (a refusal is an answer, as "no movement found" is), 1 for an
error (a fault in easybite, not a property of the pose), and 2 for a mistake
in what you gave it, such as a scale factor out of range. Holder settings
belong to `easybite holder` and the interface's Holder group only:
`easybite score` and `search` refuse a `--set holder.KEY=VALUE`.

**What is checked.** For the pose, the holder is checked for: the utensil
not intersecting the holder, lying against one exact wall and the pocket's
closed end with the clearance on its other sides, and drawing out straight
along its handle; a pocket wall at least `holder.wall_mm` thick between the
utensil and the hand, which keeps `holder.skin_clearance_mm` from the skin
(except where the bridge meets the band); a solid path from the band to the
pocket; the screw being reachable. The result is always one closed solid (or
nothing is written). It is **not checked for strength**.

**Refusals.** These are answers, not faults, and they are not tuned away: no
setting or default is changed to make a pose build. A pose is refused for
the utensil passing through the fingers (level 1 rejects it too), for the
utensil passing through the band (cutting it in two, or leaving it too
thin), for a pocket wall thinner than `holder.wall_mm` between the utensil
and the hand (a handle on the skin), for the screw's room meeting the hand or
the band on both sides, for no solid path from the band to the pocket, for
the bridge being too narrow, or for the bridge going deeper into the model
hand than the band itself does. Each has its own sentence, listed in
[docs/holder-validation.md](docs/holder-validation.md). A band contoured to
your own hand is stiff and goes on from its open side only, so a pose is
also refused when the pocket or the bridge reaches more than 2 mm into the
palm's way there. This looks at the palm only: the thumb and the fingers can
be moved out of the way.

**Settings that cannot work are refused too**, before anything is built, with
a message naming the setting: a `holder.screw_diameter_mm` under 8 mm (too
thin for a printed coarse thread), a `holder.screw_pitch_mm` whose thread
would be as deep as the screw's radius, a `holder.knob_diameter_mm` not wider
than the screw and its hole, and a `holder.knob_height_mm` under one thread
pitch. This applies to `--set holder.KEY=VALUE`, to "edit holder settings"
in the interface and to `easybite pocket-test`.

**The bridge and the model hand.** The pocket and its bridge keep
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

**Warnings.** A holder that is built can still carry warnings, in the
interface, in `README.txt` and in `holder.json`:

- *The band overlaps the model hand by N mm: a real clip would spring open
  by about that much.* At scale 1.00 the example band overlaps the model
  hand by 3.5 mm (its arm is 3.5 mm too close to the plate for the model's
  palm), and the owner's clips by about 5.9 mm, so **this warning appears by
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

**Notices.** Every holder's report repeats the model notice, says "Nothing
here is checked for strength.", that tightening the screw may need a helper,
and, for the example spoon and fork, that printed plastic is not food-safe by
default. The movement was solved without the holder's weight (about 34 g for
the example band, spoon and pose A of the owner checkpoint): the report says
so.

**What this has and has not been through.** The holder generator has been
run on 2026-12-19 against the first eight of its acceptance checks, in
[docs/holder-validation.md](docs/holder-validation.md): that file records
each outcome, with the failures. Two things were **not** done: the
check that the replay matches the 3D playback was not made by eye (check 6),
and the whole flow on screen was not run by hand by a person (check 9); the
automated interface tests stand in for it. A printed holder has not been tried on a
person: the print test (does the printed spoon go in and does the screw
hold it) and the worn test are with the project's owner and are recorded
there as pending. Holders on the owner's two clips (not shipped) build at
pose A at every scale tried (see that file). Holders on a hand of one's own
have been built and checked on made-up hand shapes only, not on a scan of a
real hand; that print test is with the project's owner too.

## A holder from a phone clip (video)

easybite can also take the movement from the person instead of inventing it:
you film a short phone clip of them eating one bite with their own utensil,
`easybite track` follows their upper body and hand in it, and `easybite
search`, `score` and `holder` with `--track` find a holder pose for that
recorded movement and build its holder. Each pose is judged on the recorded
movement and on the smallest change to it that completes the bite with the
new utensil (every pose says how much the movement had to change), and a
holder is replayed on that adjusted movement. Tracking needs an NVIDIA
graphics card and the optional video packages (`uv sync --extra video`, several gigabytes), and
`easybite track-setup` downloads the tracker's files from Meta and OpenMMLab
under their own licences, which you accept yourself. Everything after
tracking runs without a graphics card, on a track file. It is new and has
been tried on one clip only; on that clip no pose that fits the movement
gave a holder that builds and clears the body. From the command line:

```
uv sync --extra video
uv run hf auth login
uv run easybite track-setup
uv run easybite track clip.mp4 --height 170 --out track.json
uv run easybite search --track track.json --utensil spoon --out video-result
uv run easybite score --track track.json --utensil spoon --pose 0,15,20,20,0,0
uv run easybite holder --result video-result/result.json --label A --out my-holder
```

How to film, every option (including re-tracking a saved `.json` on the
CPU with new height, arm or start/end times), how to read what the commands
print, and what the numbers do not tell you are in
[docs/video.md](docs/video.md). The interface does the same in its
**VIDEO** group: upload a clip or open a track file, then score, search,
watch the recorded and the adjusted movement and build the holder
("In the interface" in that page).

## What the measures mean

Each pose gets one row. Every number is the worst over the whole bite and
over every food position tested.

- **shoulder lift**: how far the upper arm is raised from hanging at the
  side, in any direction. With the utensil fixed to the palm, the hand can
  no longer adjust its angle, so the elbow tends to lift instead; this is
  the discomfort the project was started to measure.
- **trunk lean**: how far the trunk leans forward.
- **neck bend**: how far the head bends forward or back.
- **smallest margin**: the closest any joint comes to the end of its range,
  and which joint. Small means the movement only just fits.
- **highest effort**: the largest share of a joint's strength used to hold
  the arm and utensil up, over the arm's joints, and which joint. 100%
  would be the joint's full strength. A movement counts as found when every
  rule holds within the solver's tolerance (`[solver] feasible_below`,
  0.05), so a found movement may use up to 1.05 times a joint's strength
  and this cell can read up to 105%.
- **scoop**: which way the spoon scooped: **pitch** (tip down, then level,
  like a shovel) or **roll** (tipped sideways). Empty for a fork.
- **sort order (not a verdict)**: the cost the movement was chosen by
  (effort, distance from a comfortable posture, smoothness). Lower is
  better, but it is only a default order for the list: compare the
  measures themselves.
- **RULA**: the Rapid Upper Limb Assessment, a workplace posture score
  from 1 to 7 (higher is a worse posture), shown as a familiar reference.
  It is coarse and was made for healthy workers.
- **status**: empty when a movement was found at every food position;
  otherwise why not, at the first position that failed. The command line
  then lists every food position with no movement under the table, and the
  report and the interface show every position tested.

Under the table there is always the notice above. When any joint is
weaker than healthy, a second note says: "The arm cannot rest on the table
in this version, so shoulder effort is overstated for people who would
prop their elbow."

## Known limits

Read these before you trust a result.

**What the model leaves out.**

- The arm never rests on the table, so shoulder effort is overstated for
  people who would prop their elbow.
- There is no shoulder girdle: the collarbone and shoulder blade do not
  move, and the shoulder joint stays in one place.
- The hand is a rigid shape made of capsules; the fingers do not move or
  close on the handle. People adjust a spoon in their fingers while they
  scoop; the model cannot.
- The values for the conditions are typical values. None has been checked
  on people with those conditions. Of the 225 numbers the model uses, 26
  were checked against a published source (for healthy adults), 160 are
  estimates (11 of them, the joint weights, are ranks from a published
  study turned into weights by judgement) and 39 are choices of method
  ([docs/sources.md](docs/sources.md)).
- The preset "Wrist fixed at an angle" locks the wrist 20° toward the palm,
  a chosen angle with no source. Splints usually hold the wrist bent back
  (the orthosis study in [docs/validation.md](docs/validation.md) held
  about 30° of extension), so the direction is still to be confirmed;
  until then, change its angle under **edit values** if it does not fit
  (a negative angle bends the wrist back).
- With the bowl ticked, the starting pose (0, 15, 20, 20, 0, 0) has no
  movement for a healthy person; a search for the bowl found poses that
  work, but few that survive a small mounting error ("The bowl" in
  [docs/validation.md](docs/validation.md)).

**What validation found.** The acceptance checks were run on 2026-12-17
and the outcome is mixed. The model's movements have **not** been compared
with published measurements of people eating under matching conditions:
the check meant to do that could not be made (first point below). They
were set beside those measurements only for context, under conditions
that do not match the studies (second and third points). In full in
[docs/validation.md](docs/validation.md); in short:

- **The model has not been compared with people's measured movements.**
  The check that should have done it (a healthy person holding a spoon in
  an ordinary pen grasp, against published joint angles) **failed**: the
  model finds no movement for a pen grasp, and a later probe found that
  one looks impossible. With the spoon held rigidly where a pen grasp holds
  it, and close to level at the end of the scoop, no placement of the hand
  that was tried keeps it clear of the table (a sampled search, not a
  proof). Which input departs from a real pen grasp is left open: the
  rigid grip, the scoop's required angle and its 10° tolerance, the food's
  height above the table, or a hand that cannot close on the handle or
  turn the spoon in its fingers as people do. See "Why the pen grasp has
  no movement" in [docs/validation.md](docs/validation.md).
- For context only, under conditions that do not match the studies: the
  model's palm-fixed movements raise the arm to 76–96°, where people eating
  with a free spoon raised it to about 50°. Why is not known.
- Fixing the wrist made the model's shoulder lift more, as it did in a
  study of people wearing a wrist orthosis, but by 2.5° where people's
  rose by 23°.
- The check that the search beats the ordinary grip for a fixed wrist
  passed **without a real comparison**: the ordinary grip had no movement
  at all.
- Impossible bites are reported as impossible, naming the cause (passed).
- **The search is slow**: the check that a default search finishes in
  15 minutes **failed**; it took about 2 hours on 24 cores, and some poses
  run into the 15-minute pose time limit and are reported as errors.
- Whether the tool's order of poses agrees with what a person feels has
  not been tested. Nobody has yet used the interface's whole flow at a
  desktop and checked it.

**What the holder generator leaves out.**

- The holder's strength, how it grips under load and how it presses on the
  hand are not simulated. The bite is solved with the utensil alone; the
  holder's weight is not in it.
- The clearances, the wall, the screw's size and thread and every other
  holder number are estimates ([docs/sources.md](docs/sources.md)); none has
  been tried in a printed part yet. The print test is pending
  ([docs/holder-validation.md](docs/holder-validation.md)).
- The band is taken as it is in the clip's file. A real clip springs open to
  fit a hand; the model hand does not, and the overlap is only warned about.
- The replay sees the dish, the table and the body as the model has them,
  with convex stand-ins slightly larger than the holder. It is a warning to
  look at, not a proof of clearance.
- The model hand is rigid: fingers and thumb do not move, so a holder that
  needs the fingers to close or open is not modelled. The same is true of a
  hand of your own: it stays as it was scanned.
- A hand of your own is used for the holder only. The movement, the pose's
  score and the replay still use the model hand and arm.

**Other limits.** One bite is simulated, with one arm (right or left).
Only a plate and a bowl are modelled. The interface runs on your own
computer for one person at a time. It has no login and is meant for use
on your own machine: by default it listens only on this computer
(`127.0.0.1`), and with `--host` set to another address it warns that
anyone who can reach that address can use it and upload files; its page's
live connection accepts any origin, as the interface framework (NiceGUI)
ships it. easybite has been run on Linux only; Windows and macOS are
untested.

## Where the numbers come from

- [docs/sources.md](docs/sources.md): every number the model uses, with
  its source and whether it was checked or is an estimate.
- [docs/validation.md](docs/validation.md): the comparison with published
  eating studies, and every acceptance check with its outcome.
- [docs/solver-benchmark.md](docs/solver-benchmark.md): how long bites take
  to solve.
- [docs/palm-frame.md](docs/palm-frame.md): the pose's six numbers.
- [docs/holder-validation.md](docs/holder-validation.md): the holder
  generator's acceptance checks, each with its outcome.
- [docs/files.md](docs/files.md): every file easybite reads and writes.

Every report repeats each number's source, so you can tell a measured
value from an estimate.

## Running the tests

```
uv run pytest -m "not slow"
uv run pytest
```

The first runs the quick tests (1,626 tests, roughly 15 minutes); the second
runs all the usual tests, including ones that solve real bites (1,658
tests). The holder generator's own test files (`tests/test_holder_*.py`,
370 tests) take a few minutes. The comparison with published data runs
only on request (`uv run pytest -m validation`) and takes about 5.5 hours;
the holder's acceptance checks (`uv run pytest -m validation -k holder`,
15 tests) take about two minutes and write what they measured under
`results/holder-validation/` ([docs/holder-validation.md](docs/holder-validation.md)).
The GPU tracking test runs only with `uv run pytest -m gpu` (needs the
video extra, downloaded models and an NVIDIA GPU).

## Licence

easybite is licensed under the Apache License, Version 2.0: see
[LICENSE](LICENSE) and [NOTICE](NOTICE). NOTICE also lists the licences of
the packages easybite installs, including CasADi (LGPL-3.0) and the IPOPT
solver inside it (EPL-2.0), which are used unmodified.

The project's owner has not yet confirmed the choice of licence.
