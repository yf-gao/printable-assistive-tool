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
  a holder around in your own CAD tool.

It does not:

- simulate the holder itself. The utensil is simply fixed to the palm.
  Whether a holder can keep it there, and how it presses on the hand, is
  not simulated.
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
git clone <address of this repository> easybite
cd easybite
uv sync
```

`uv sync` downloads easybite's packages into a folder `.venv` inside
`easybite`. uv also keeps its own copy of Python 3.12 and a cache of the
packages it downloaded, in its own folders in your home directory; nothing
else is installed. It needs no graphics card.

Every command below is run from the `easybite` folder and starts with
`uv run`.

## First run: the interface

```
uv run easybite gui
```

This starts easybite on your own computer and opens
`http://127.0.0.1:8080` in your browser. Nothing is sent over the
internet, and by default no other computer can reach the page. Stop it
with Ctrl+C in the terminal. (`--port` chooses another port.)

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
- Without `--utensil fork` the spoon is used; without `--radius 0` the dish
  is tested at its centre and at six more points 5 cm around it.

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
- [docs/files.md](docs/files.md): every file easybite reads and writes.

Every report repeats each number's source, so you can tell a measured
value from an estimate.

## Running the tests

```
uv run pytest -m "not slow"
uv run pytest
```

The first runs the quick tests (627 tests, about a minute); the second
runs all the usual tests, including ones that solve real bites (655 tests,
18 minutes here). The comparison with published data runs only on request
(`uv run pytest -m validation`) and takes about 5.5 hours.

## Licence

easybite is licensed under the Apache License, Version 2.0: see
[LICENSE](LICENSE) and [NOTICE](NOTICE). NOTICE also lists the licences of
the packages easybite installs, including CasADi (LGPL-3.0) and the IPOPT
solver inside it (EPL-2.0), which are used unmodified.

The project's owner has not yet confirmed the choice of licence.
