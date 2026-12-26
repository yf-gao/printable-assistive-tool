# Using easybite

The [README](../README.md) gets you to a first scored pose. This page has the
rest of everyday use: installing in more detail, the interface, scoring from
the command line, how long things take, your own utensil, what each measure
means, and running the tests. Making a holder is in [holder.md](holder.md),
and starting from a phone clip in [video.md](video.md).

## Installing

- **What is installed.** `uv sync` downloads easybite's packages into a
  folder `.venv` inside `easybite`. uv also keeps its own copy of Python
  3.12 and a cache of the packages it downloaded, in its own folders in
  your home directory; nothing else is installed.
- **Running commands.** Every command is run from the
  `easybite` folder and starts with `uv run`. (If you prefer to activate
  the virtual environment with `source .venv/bin/activate`, you can drop
  `uv run` and run `easybite ...` directly.)
- **Your own files.** Conditions you save and utensils, clips and hands you
  upload live in `~/.config/easybite` (override with `EASYBITE_CONFIG_DIR`).
- **Video (optional).** To track eating movements from phone clips on an
  NVIDIA graphics card, run `uv sync --extra video` instead of `uv sync`
  (about 8 GB; see [video.md](video.md)).
  Running plain `uv sync` again later removes the video packages; run
  `uv sync --extra video` to keep them. `uv run easybite ...` leaves them
  in place. Downloaded tracker models live in `~/.config/easybite/models`
  (override with `EASYBITE_MODELS_DIR`).

## The interface

`uv run easybite gui` runs on your own computer. Nothing is sent over the
internet, and by default no other computer can reach the page. Stop it
with Ctrl+C in the terminal. `--port` chooses another port and `--host`
chooses another address (binding outside this computer prints a warning,
as the interface has no login).

What you can do in the page:

- **Compare poses.** Change the pose numbers and press **Score this pose**
  again; each scored pose is a row of the results table.
- **Watch a pose.** Click a row to watch its bite. Open the row (the arrow
  at its left) to see its six pose numbers, every food position tested and
  **use this pose**, which copies the numbers into the POSE fields.
- **See what the pose numbers mean.** The three arrows at the palm show the
  palm frame the numbers are measured in (the **palm axes** box hides
  them); [palm-frame.md](palm-frame.md) explains them.
- **Model a physical limit.** Tick a condition (such as **Wrist fixed
  straight**) to see how a limit changes the movement; **edit values** lets
  you change its numbers, and **Save as my condition** keeps them.
- **Search for better poses.** **Search for best poses** tries many poses
  and lists the best few. It can take hours: see
  [How long things take](#how-long-things-take).
- **Use your own utensil.** **+ add** under **Utensil** takes its two files
  ([Your own utensil](#your-own-utensil)).
- **Make a holder.** The **Holder** group builds a printable holder for the
  pose you are watching ([holder.md](holder.md)).
- **Start from a phone clip.** The **VIDEO** group, under CONDITIONS,
  tracks a phone clip or opens a track file and then scores, searches and
  builds holders on the person's movement from the clip
  ([video.md](video.md)).
- **Save your work.** **Export reference file** and **Save report** save
  the files described in [files.md](files.md).

## Scoring a pose from the command line

The README lists every command; `uv run easybite --help`, and
`uv run easybite <command> --help`, list every option.

```
uv run easybite score --utensil fork --radius 0 --pose 0,15,20,20,0,0
```

The six numbers after `--pose` are the pose you want scored, in order:
toward fingers (mm), out of palm (mm), toward thumb (mm), swing toward
fingers (°), tilt up (°), roll (°). They are explained, with a picture, in
[palm-frame.md](palm-frame.md). For a left arm they mean the same
on the left hand (toward its own fingers, palm and thumb); the left hand is
the right one mirrored, so each angle turns the opposite way when seen from
the same side.

After a few tens of seconds it prints one row of results for that pose:

```
pose       shoulder lift  trunk lean  neck bend  smallest margin         highest effort       scoop  sort order (not a verdict)  RULA (coarse; made for healthy workers)  status
---------  -------------  ----------  ---------  ----------------------  -------------------  -----  --------------------------  ---------------------------------------  ------
your pose  73°            0°          13°        17° (forearm rotation)  14% (shoulder lift)         0.360                       3

```

Each column is one measure of the movement that was found (shoulder lift,
trunk lean and so on); they are explained under
[What the measures mean](#what-the-measures-mean).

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

The command line, the interface and the search give the same numbers for
the same setup, whatever the number of processor cores: easybite solves
every bite with one numerical thread and sets the thread-count variables
(`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS`) itself,
overriding any you have set.

## How long things take

Each bite is solved as an optimisation problem, which is slow. Measured on
one computer (from [solver-benchmark.md](solver-benchmark.md)):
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

## Your own utensil

Export your spoon or fork as an STL file and write a short description
beside it: a `.toml` file of the same name that says whether it is a spoon
or a fork, its units, where the holder grips the handle, which way the
handle points, where the working end is and which side carries food. A
complete example, and every field, is in [files.md](files.md).
Then:

```
uv run easybite score --utensil my-spoon/my-spoon.stl --pose 0,15,20,20,0,0
```

or click **+ add** under **Utensil** in the interface and choose both
files.

The pose places the handle's grip point on the palm; how the six numbers
are measured is in [palm-frame.md](palm-frame.md). Condition
files (a person's limits) are described in [files.md](files.md)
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

Under the table there is always the notice ([limits.md](limits.md)). When any joint is
weaker than healthy, a second note says: "The arm cannot rest on the table
in this version, so shoulder effort is overstated for people who would
prop their elbow."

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
`results/holder-validation/` ([holder-validation.md](holder-validation.md)).
The GPU tracking test runs only with `uv run pytest -m gpu` (needs the
video extra, downloaded models and an NVIDIA GPU).
