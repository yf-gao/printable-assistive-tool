# easybite

**Find the best position and angle for a spoon or fork in a 3D-printed
holder, by simulating the bite before anything is printed.**

A utensil holder such as a palm clip fixes a spoon or fork to the palm.
Where on the hand the utensil sits, and at what angle (together, the
**pose**), decides how the person has to move to eat: the hand can no
longer adjust the utensil, so with a poor pose the shoulder lifts and the
trunk leans instead. easybite's goal is to find the pose that makes eating
most comfortable for a particular person, physical limits included.

To do that, it simulates a seated person taking one bite with the utensil
fixed at a pose. It works out how the arm and trunk have to move, and
reports how far the shoulder lifts, how far the trunk leans, how close each
joint comes to its limit and how hard the joints work. You can:

- **score** a pose you have in mind, and compare it with others;
- **search** for the poses that do best, and get a short list of about five
  that trade off differently;
- **generate a printable holder** for the pose you choose.

![The easybite page in a browser: the setup on the left, the 3D view of the bite in the middle, and one scored pose in the results table](docs/img/interface.png)

*The setup is on the left (person, conditions, utensil, dish, pose), the
bite plays in the 3D view, and each scored pose is a row of the results
table. Here the example fork is scored at one food position, the bite
playing at the mouth.*

## Quick start

You need Linux (the only system easybite has been run on), git and
[uv](https://docs.astral.sh/uv/), which also fetches the right Python
version (3.12). No graphics card is needed.

```
git clone https://github.com/yf-gao/printable-assistive-tool.git easybite
cd easybite
uv sync
uv run easybite gui
```

The last command starts easybite on your own computer and opens
`http://127.0.0.1:8080` in your browser. To score your first pose:

1. Under **Utensil**, choose **fork**.
2. Under **Dish**, set **Variation radius** to 0, so only one food
   position is tested.
3. Leave the pose at its starting numbers (0, 15, 20, 20, 0, 0) and press
   **Score this pose**.

After a few tens of seconds a row appears in the results table and the
bite plays in the 3D view. Change the pose numbers and score again to
compare.

The same from the terminal, without the browser:

```
uv run easybite score --utensil fork --radius 0 --pose 0,15,20,20,0,0
```

Every command is run from the `easybite` folder and starts with `uv run`.
[docs/usage.md](docs/usage.md) has more about installing, the interface and
the command line.

## What you can do

### Score and compare poses

A pose is six numbers: toward fingers, out of palm and toward thumb in
millimetres, then swing toward fingers, tilt up and roll in degrees
([docs/palm-frame.md](docs/palm-frame.md) explains them with a picture). In
the interface, type them under **Pose** and press **Score this pose**; each
scored pose becomes a row of the results table, and clicking a row plays
its bite. From the terminal:

```
uv run easybite score --utensil fork --radius 0 --pose 0,15,20,20,0,0 --out my-result
```

Each row gives the shoulder lift, trunk lean, neck bend, the smallest joint
margin, the highest effort and more
([what the measures mean](docs/usage.md#what-the-measures-mean)). When no
movement can be found, the row says why instead of giving a low score.
`--out` also writes `result.json` and a `report.html` with a plot of every
joint through the bite.

To see how a physical limit changes the movement, tick a condition in the
interface or add `--condition stiff-elbow`. There are seven presets (a
stiff elbow, a weak shoulder, a wrist fixed by a splint and others;
`uv run easybite presets` lists them), and you can edit their values or
write your own.

### Search for better poses

**Search for best poses** in the interface, or `easybite search`, scores
many poses and returns a short list of about five that trade off
differently, each checked for whether it still works when the hand sits a
few millimetres or degrees off in the holder. Try a small search first:

```
uv run easybite search --utensil fork --radius 0 --poses 24,12
```

That one took 6 to 11 minutes on a 24-core computer. The default search
(spoon, seven food positions, 300 poses) took about 2 hours
([how long things take](docs/usage.md#how-long-things-take)).

### Use your own utensil

Export your spoon or fork as an STL file and write a short description
beside it, a `.toml` file of the same name
([docs/files.md](docs/files.md) has an example and every field). Then give
`--utensil my-spoon/my-spoon.stl`, or click **+ add** under **Utensil** in
the interface.

### Make a holder

Once you have a pose you like, easybite can build the holder for it: a
palm clip with a pocket that holds the utensil's handle at exactly that
pose, and a printed screw that presses the handle in. In the interface,
watch a scored pose and press **Generate holder for** it; from the
terminal:

```
uv run easybite pocket-test --out my-test
uv run easybite holder --result my-result/result.json --label "your pose" --out my-holder
```

- Print the pocket test first, to check that your utensil fits and the
  screw holds it.
- The holder is built at exactly the pose you give. If it cannot be built
  there, it is refused with the reason, and nothing is written.
- The solved bite is replayed with the holder attached, to see whether it
  hits the dish, the table or the body.
- The band can be shaped to a 3D scan of the person's own hand.
- **Strength is not checked**, and no generated holder has been tried on a
  person yet.

[docs/holder.md](docs/holder.md) is the full guide.

### Start from a phone clip

easybite can also take the movement from the person instead of inventing
it: you film a short phone clip of them eating one bite, `easybite track`
follows their upper body and hand in it, and `search`, `score` and `holder`
with `--track` work on that recorded movement. Tracking needs an NVIDIA
graphics card and the optional video packages (`uv sync --extra video`,
about 8 GB). It is new and has been tried on one clip only.
[docs/video.md](docs/video.md) is the full guide.

## Commands

Every command runs as `uv run easybite <command>`; add `--help` to see its
options.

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

## Limits

> These results come from a model that uses typical condition values which
> have not been validated on people with these conditions. This is not a
> medical device and does not replace an occupational therapist.

easybite is at an early stage. In short:

- Its movements have **not** been compared with measurements of people
  eating: the check meant to do that failed.
- The values for the conditions are typical values, not checked on people
  with those conditions, and most of the model's numbers are estimates.
- The hand is rigid (the fingers do not close on the handle) and the arm
  never rests on the table, so shoulder effort is overstated for people who
  would prop their elbow.
- A holder is not checked for strength, and none has been printed and tried
  on a person yet.
- A search is slow: hours for the default one.
- It has been run on Linux only. The interface has no login and is meant
  for use on your own computer.

[docs/limits.md](docs/limits.md) has the full list, and
[docs/validation.md](docs/validation.md) every check with its outcome.

## Documentation

- [docs/usage.md](docs/usage.md): installing, the interface, the command
  line, timings, your own utensil, what the measures mean, the tests.
- [docs/palm-frame.md](docs/palm-frame.md): the pose's six numbers, with a
  picture.
- [docs/holder.md](docs/holder.md): making a holder.
- [docs/video.md](docs/video.md): a holder from a phone clip.
- [docs/limits.md](docs/limits.md): what easybite does and does not do, and
  its known limits.
- [docs/files.md](docs/files.md): every file easybite reads and writes.
- [docs/sources.md](docs/sources.md): every number the model uses, with
  its source and whether it was checked or is an estimate.
- [docs/validation.md](docs/validation.md) and
  [docs/holder-validation.md](docs/holder-validation.md): the acceptance
  checks, each with its outcome.
- [docs/solver-benchmark.md](docs/solver-benchmark.md): how long bites take
  to solve.

## Tests

```
uv run pytest -m "not slow"    # the quick tests, roughly 15 minutes
uv run pytest                  # all the usual tests
```

## Licence

easybite is licensed under the Apache License, Version 2.0: see
[LICENSE](LICENSE) and [NOTICE](NOTICE). NOTICE also lists the licences of
the packages easybite installs, including CasADi (LGPL-3.0) and the IPOPT
solver inside it (EPL-2.0), which are used unmodified.
