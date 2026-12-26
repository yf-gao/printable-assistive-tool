# easybite's files

This page describes every file you give easybite and every file it writes:

- [the utensil description](#the-utensil-description) (a `.toml` beside your utensil's STL),
- [the clip description](#the-clip-description) (a `.toml` beside the STL of a palm clip, for the holder),
- [the hand description](#the-hand-description) (a `.toml` beside a mesh of the person's own hand, for the holder),
- [a condition file](#a-condition-file) (a person's limits),
- [the result file](#the-result-file-resultjson) (`result.json`, with `report.html` beside it),
- [the reference export](#the-reference-export) (the hand and the utensil at a pose, for your CAD tool),
- [holder files](#holder-files) (what `easybite holder` and "Generate holder" write: the holder, the screw, a test piece and the numbers),
- [the track file](#the-track-file) (what `easybite track` writes from a phone clip: how one person moved during one bite),
- [the video result](#the-video-result) (what `easybite score --track` and `easybite search --track` write with `--out`, and "Save report" in the interface's video mode).

All of them are plain text, except the STL meshes. Files you write are
[TOML](https://toml.io); files easybite writes for other programs are JSON.
The six pose numbers, and the palm frame they are measured in, are explained
in [palm-frame.md](palm-frame.md).

## The utensil description

easybite needs two files for a utensil: its shape as an STL file, and a
short description with the same name and the extension `.toml`, in the
same folder:

```
my-spoon/
  my-spoon.stl
  my-spoon.toml
```

The description says what the utensil is and where its important points
are. All points are in the STL file's own coordinates and units: read them
off the model in your CAD tool.

| field | what it is |
|---|---|
| `kind` | `"spoon"` or `"fork"` |
| `units` | the unit of the STL file and of every point below: `"mm"`, `"cm"`, `"m"` or `"inch"` |
| `handle_seat` | `[x, y, z]`: the point on the handle that the holder grips. It must lie within 5 mm of the utensil's surface. The pose places this point on the hand. |
| `handle_direction` | `[x, y, z]`: the direction along the handle, pointing toward the working end. It need not have length 1. |
| `working_end` | `[x, y, z]`: the centre of the spoon's bowl, or the centre of the fork's tine tips. It must lie within 15 mm of the utensil's surface. |
| `up` | `[x, y, z]`: the direction the food-carrying side faces (the open side of a spoon's bowl). It must be more than 5° away from the handle's line. |
| `press_direction` | fork only, and required for a fork: `[x, y, z]`, the direction the tines push into food |
| `mass_g` | the utensil's mass in grams |
| `density_g_cm3` | instead of `mass_g`: the material's density in g/cm³; the mass is then computed from the mesh's volume, which needs a closed mesh |

Give exactly one of `mass_g` and `density_g_cm3`. No other fields are
allowed. These are your own statements about your utensil, so they carry
no `source`. easybite checks the file when it loads it: for example, a
utensil that comes out shorter than 50 mm or longer than 400 mm after
`units` is applied is refused with a message that asks you to check
`units`.

The example spoon shipped with easybite (`src/easybite/data/utensils/spoon.toml`):

```toml
# Example spoon shipped with easybite, built by tools/make_example_utensils.py.
kind = "spoon"
units = "mm"
handle_seat = [40, 0, 1.25]   # on the handle's axis, 40 mm from its free end
handle_direction = [1, 0, 0]
working_end = [152.3, 0, 5.562]
up = [-0.2079, 0, 0.9781]
mass_g = 35
```

Its bowl is tilted 12° from the handle, so `up` leans back toward the
handle's free end. The example fork (`fork.toml`):

```toml
# Example fork shipped with easybite, built by tools/make_example_utensils.py.
kind = "fork"
units = "mm"
handle_seat = [40, 0, 1.25]   # on the handle's axis, 40 mm from its free end
handle_direction = [1, 0, 0]
working_end = [180, 0, -11.12]
up = [0, 0, 1]
press_direction = [0.94, 0, -0.34]
mass_g = 30
```

To use your own utensil:

- **On the command line**, give the STL's path:
  `uv run easybite score --utensil my-spoon/my-spoon.stl --pose 0,15,20,20,0,0`.
  The description is read from the `.toml` beside it.
- **In the interface**, click "+ add" under Utensil and choose both files
  together (at most 20 MB each). They are copied into your own easybite
  folder (below) and listed beside the spoon and the fork from then on.

## The clip description

The holder generator needs a palm clip to build on: a band that closes
around the palm (a plate on the palm, a springy arm on the back of the hand
and a closed end joining them). A clip is two files, as a utensil is: its
shape as an STL file, and a description with the same name and the
extension `.toml`, in the same folder. The clip may have its own utensil
holder in it (a pocket, a clamp); the description says which part of the
STL to cut away, and easybite builds its own pocket and screw in its place.

```
my-clip/
  my-clip.stl
  my-clip.toml
```

All points are in the STL file's own coordinates and `units`: read them off
the model in your CAD tool.

| field | what it is |
|---|---|
| `units` | the unit of the STL file and of every point, length and box below: `"mm"`, `"cm"`, `"m"` or `"inch"`. A clip that comes out shorter than 30 mm or longer than 300 mm after `units` is applied is refused with a message that asks you to check `units`. |
| `hand_length` | a number: the hand length the clip is meant for, in `units`. The scale factor the interface and the command line suggest is the model hand's length divided by this, rounded to 0.01. |
| `palm_point` | `[x, y, z]`: the point on the plate's inner face (the face that lies on the palm) at the middle of the band. The clip is placed so that this point is at the band's position on the palm. |
| `out_of_palm` | `[x, y, z]`: the direction the plate's inner face points, away from the hand (it need not have length 1). |
| `toward_closed_end` | `[x, y, z]`: the direction from the band's middle to its closed end. It must be at right angles to `out_of_palm`, within 1°. |
| `cut` | a list of boxes, `{ min = [x, y, z], max = [x, y, z] }`, that are removed from the STL: the clip's own utensil holder. `cut = []` for a clip that has none. Each box needs `min` below `max` in every axis. The cut must leave one piece, must not remove the whole clip, and (unless the list is empty) must remove something. |
| `attach` | the parts the pocket's bridge may join: any of `"plate"`, `"closed_end"` and `"arm"`. At least one. |
| `strap_openings` | optional, `true` or `false`, default `true`. `true`: easybite cuts a strap opening near the free end of the plate and of the arm (below). `false`: the clip already has openings for a strap, so none are cut. |
| `[parts]` | three boxes, `plate`, `closed_end` and `arm`, each `{ min = [x, y, z], max = [x, y, z] }`, which together split the band (after the cut) into its three parts. Every piece of the band must lie in exactly one box (within 0.1% of its volume), and each box must hold some of it. |

**Strap openings.** With `strap_openings = true` (the default), the holder
generator cuts one opening through the plate and one through the arm, near
their free ends, for a hook-and-loop strap. The size and place are four
holder settings (`holder.*`, in millimetres, each with a row in
[sources.md](sources.md)): `strap_opening_length_mm` (18, across the band's
width) and `strap_opening_width_mm` (3, along the band), for a 16 mm strap
(the maintainer's choice; one of the maintainer's own clips has openings of about 20.4 × 3 mm);
`strap_opening_inset_mm` (10.5, from the part's free end to the opening's
centre, where that clip has the opening in its plate) and
`strap_room_mm` (4, the room kept clear on each side of the part at an
opening, where the strap comes in and out). Across the band, an opening is
centred on its part where it is cut. The strap's path on the part's outer
side, from the opening to 4 mm past the free end and 3 mm deep, is part of
that room. The room is kept clear of the bridge only: if the pocket or the
screw's boss lies in it, no openings are cut (the pocket's walls are never
cut for the strap) and the warning "The pocket or screw is in the strap's
way; no strap openings were cut." is given. If a part, where its opening
would be, is narrower than the opening plus two walls (`holder.wall_mm`), or
does not reach that far, no openings are cut and a warning says so. A request can turn the openings off (`--no-strap-openings`, or the
interface's "strap openings" tick box); a clip with `strap_openings = false`
gets none whatever the request says.

No other fields are allowed. These are your own statements about your
clip, so they carry no `source`. easybite checks the file when it loads it,
before anything is built: a description that is wrong (the two directions
not at right angles, a box that removes nothing or everything, `units` that
make the clip the wrong size) is refused with a message that names the
field. The STL is repaired as a utensil's is (small cracks are closed); it
must then be one closed solid.

**The clip frame.** easybite works in a frame fixed to the clip: the origin
is `palm_point`; **y** is `out_of_palm` (the plate lies at y ≥ 0 and the
arm at y < 0); **z** is `toward_closed_end`, made exactly at right angles to
y; **x** is y × z, which points toward the fingers on a right hand. The
band is put on the model hand with that frame on the palm frame
([palm-frame.md](palm-frame.md)), scaled by the scale factor about the
origin.

The example band shipped with easybite
(`src/easybite/data/clips/example-band.toml`, built by
`tools/make_example_band.py`) is a plain band with no utensil holder:
a plate 3.5 mm thick, an arm 2.5 mm thick 24 mm below it, 78 mm long and
25 mm wide, joined by a half-ring closed end, with a strap slot through each
free end. Its mesh is already in the clip frame, so `palm_point` is the
origin:

```toml
# Example palm-clip band shipped with easybite, built by tools/make_example_band.py.
# It has no utensil holder, so nothing is cut away. The mesh is already in the clip frame.
units = "mm"
hand_length = 183.6                      # the hand length this clip suits: level 1's default hand
palm_point = [0, 0, 0]                   # on the plate's inner face, at the band's centre
out_of_palm = [0, 1, 0]                  # the plate's inner face's normal, pointing away from the hand
toward_closed_end = [0, 0, 1]
cut = []                                 # no utensil holder
attach = ["plate", "closed_end", "arm"]

[parts]                                  # boxes that split the band into its parts
plate = { min = [-20, -12, -50], max = [20, 10, 39] }
closed_end = { min = [-20, -40, 39], max = [20, 10, 70] }
arm = { min = [-20, -40, -50], max = [20, -12, 39] }
```

A clip with its own utensil holder needs `cut` as well: one box, or
several, around the holder, in the STL's own coordinates. For example,
`cut = [{ min = [31, -10, -1], max = [50, 100, 30] }]` removes everything of
the STL inside that box (the box is not placed relative to `palm_point`).
The cut is made before the band is moved into the clip frame, and the
`[parts]` boxes are then applied to what is left. The maintainer's own clips,
which have a holder of this kind, are not shipped with easybite (see the
README).

To use a clip of your own:

- **On the command line**, give the STL's path:
  `uv run easybite holder --clip my-clip/my-clip.stl --pose ... --out DIR`.
  The description is read from the `.toml` beside it.
- **In the interface**, click "+ add" under Clip in the holder group and
  choose both files together (at most 20 MB each). They are copied into
  your own easybite folder (below) and listed beside the example band from
  then on.

## The hand description

To build a holder on the person's own hand, easybite needs a mesh of that
hand and a description beside it, with the same name and the extension
`.toml`. The interface's "Add a hand" writes both (README, "Your own hand");
this section is for writing or checking the description by hand.

```
my-hand/
  my-hand.stl
  my-hand.toml
```

The mesh is an `.stl`, `.obj` or `.glb` file, in any position and at any
size. All points and directions are in the file's own coordinates.

| field | what it is |
|---|---|
| `hand` | `"right"` or `"left"`: which hand the mesh is. It must be the hand of the arm the run uses. |
| `units` | the unit of the mesh and of `palm_point`: `"mm"`, `"cm"`, `"m"` or `"inch"`, or `"unknown"` for a mesh with no real size, such as one made from photos. |
| `palm_point` | `[x, y, z]`: the centre of the palm, on the skin. It becomes the origin of the [palm frame](palm-frame.md). |
| `out_of_palm` | `[x, y, z]`: the direction straight out of the palm at that point, away from the hand (it need not have length 1). |
| `toward_fingers` | `[x, y, z]`: the direction from the wrist to the middle finger. It is made exactly at right angles to `out_of_palm`, and must be at least 45° away from it. |
| `palm_breadth_mm` | the palm's breadth by ruler, in millimetres, across the palm where the band sits and without the thumb. It scales the whole hand, and is used in place of `units`' size when both are given. Needed when `units = "unknown"`, otherwise optional. 40 to 140. |
| `palm_thickness_mm` | optional: the palm's thickness by ruler, in millimetres, at the same place. It stretches the hand along `out_of_palm` only. 10 to 60, and 0.5 to 2 times the mesh's own thickness. |

For example, for a mesh made from photos:

```toml
hand = "right"
units = "unknown"
palm_point = [0.02, -0.01, 0.0]
out_of_palm = [0.0, 0.0, 1.0]
toward_fingers = [0.0, 1.0, 0.0]
palm_breadth_mm = 84.0
palm_thickness_mm = 29.0
```

"Where the band sits" is always the default position, 35 mm toward the
fingers from `palm_point`, whatever position or
`--set holder.band_toward_fingers_mm` a holder is later built with, so the
hand's size does not change with the band's place. On a small hand whose palm
ends before that, it is where the palm ends.

No other fields are allowed, and the description carries no `source`: it is
your own statement about the hand. A field that is wrong is refused with a
message that names it: a `palm_point` that is not on the skin, an
`out_of_palm` that points into the hand, a palm outside the sizes above.

**What easybite does to the mesh.** Loose pieces are dropped and small holes
closed, wherever they are; a wrist left open, which is an opening that goes
round most of the hand behind the palm, is cut flat. A mesh with a larger
opening, such as the palm's skin alone, is refused, and so is one whose open
wrist reaches so far into the palm that the flat cut would take the thumb or
another part of the hand with it. The surface is then smoothed
(`holder.band_hand_smooth_mm`), so that a scan's bumps are not printed. What
was done is told in the holder's warnings. The files themselves are not
changed.

**The contoured band** (`--clip contoured`, "contoured to hand" in the
interface) is made from the palm's cross-sections: an open C that slides on
from the side. Its shape is set by these `[holder]` settings, in millimetres,
each with a row in [sources.md](sources.md). They are changed like every
other holder setting (`--set holder.KEY=VALUE`, "edit holder settings"):

| setting | default | what it is |
|---|---|---|
| `band_width_mm` | 25 | the band's width, along the palm |
| `band_thickness_mm` | 3.5 | its thickness |
| `band_clearance_mm` | 0.5 | the room between the skin and the band's inside |
| `band_hand_smooth_mm` | 1 | how far the hand's surface is smoothed first; it must be more than 0 |
| `band_edge_round_mm` | 1 | how much the band's two rims are rounded |
| `warn_thickness_scale` | 0.25 | a warning is given when `palm_thickness_mm` stretches or compresses the hand by more than this share |

A mesh of a hand is personal data. A hand added in the interface is kept in
`hands/` in your own easybite folder (below), as an STL in the file's own
coordinates with its description. easybite sends it to no service, and
reports name the file, never its folder. The interface shows it in the
page, so if you start easybite with `--host` set to another address, whoever
opens the page can see it. To remove a hand, delete its two files.

## A condition file

A condition describes a person's limits: joints that move less, joints
that are locked, joints that are weaker. easybite ships seven presets;
`uv run easybite presets` lists them:

```
healthy                No limits beyond the healthy defaults. The reference.
limited-shoulder       Reduced shoulder movement: the arm rises less, reaches across less and rotates less.
limited-wrist-forearm  Reduced wrist movement and forearm rotation, as in arthritis of the wrist.
stiff-elbow            The elbow neither straightens nor bends fully.
weak-shoulder          The shoulder is weak: much less than healthy strength in every direction.
wrist-fixed-angle      The wrist is locked bent 20 degrees toward the palm, with no sideways movement, as with a fused wrist or a rigid splint.
wrist-fixed-straight   The wrist is locked straight in both directions, as with a fused wrist or a rigid splint.
```

A condition file has, at the top, a `name` and a `description` (both
text) and, optionally, a `hand_posture`. Then one table `[joint.<name>]`
for each joint it changes, with any of these fields:

| field | what it sets |
|---|---|
| `range_min`, `range_max` | the joint's range, in degrees |
| `locked_at` | locks the joint at this angle, in degrees; a locked joint does not move at all |

A range limit or lock more than 30° outside the joint's healthy range (in
`defaults.toml`), or beyond ±180°, is refused as a typing mistake, with a
message that gives the allowed span.
| `strength_scale` | the joint's strength as a fraction of the healthy strength, in both directions (0.3 is 30%); greater than 0 |
| `weight` | how much the simulated person avoids moving this joint, relative to the other joints; not negative |

Every number is written `{ value = ..., source = "..." }`. The source says
where the number comes from: a citation, `"estimate"`, `"definition"` or
`"user"` for a number you chose yourself. It is copied into every report,
so a reader can tell a measured value from a guess.

The joints, with the direction their angle counts as positive:

| joint | what it is |
|---|---|
| `trunk_lean_forward` | the trunk leaning forward from upright |
| `trunk_lean_side` | the trunk leaning sideways, toward the eating arm |
| `trunk_twist` | the trunk turning about its long axis, the chest turning away from the eating arm |
| `neck_bend` | the head bending, chin down |
| `shoulder_plane` | the direction the arm is raised in: 0° out to the side, 90° straight ahead |
| `shoulder_lift` | the upper arm raised from hanging, in any direction (0° hanging) |
| `shoulder_rotation` | the arm turning about its own axis, inward |
| `elbow_bend` | the elbow bending (0° straight) |
| `forearm_rotation` | the forearm turning the palm down (0° with the thumb forward and the palm facing the body) |
| `wrist_bend` | the wrist bending toward the palm |
| `wrist_side` | the wrist bending toward the little finger |

The healthy values of every joint, with their sources, are listed in
[sources.md](sources.md) under "joints".

`hand_posture` is how the fingers are curled, which sets the hand's shape:
`"flat"`, `"relaxed"` (the default) or `"gripping"`, or a table of your own
angles (`fingers` as three angles from knuckle to tip, `thumb` as four),
each written `{ value = [...], source = "..." }`. The fingers never move
during a bite.

A complete example, `my-condition.toml`:

```toml
# A condition of my own: the elbow bends to 100 degrees only and the wrist is
# locked straight. Angles in degrees.
name = "Stiff elbow, wrist in a splint"
description = "Elbow bends from 20 to 100 degrees; wrist held straight by a splint."
hand_posture = "relaxed"

[joint.elbow_bend]
range_min = { value = 20, source = "user" }
range_max = { value = 100, source = "user" }

[joint.wrist_bend]
locked_at = { value = 0, source = "user" }

[joint.wrist_side]
locked_at = { value = 0, source = "user" }

[joint.shoulder_lift]
strength_scale = { value = 0.6, source = "user" }
```

Use it with `--condition my-condition.toml` (any name ending in `.toml`,
or containing a `/`, is read as a file). Several `--condition` options
combine in order: a field set by a later condition replaces the same field
set by an earlier one. `--set joint.elbow_bend.range_max=90` changes one
value on top of them all, with source `"user"`. A lock set by one
condition cannot be undone by a later one or by `--set`; they can only
move it to another angle.

In the interface, tick conditions, open "edit values" to change their
numbers, and "Save as my condition" to keep the result. Saved conditions
are files like the one above in your own easybite folder; they are listed
after the presets by `uv run easybite presets` and can be used by their
name on the command line.

### Your own easybite folder

Saved conditions, added utensils, added clips and added hands are kept in
`~/.config/easybite/` (`conditions/`, `utensils/`, `clips/` and `hands/` inside
it). Set the environment variable `EASYBITE_CONFIG_DIR` to use another folder.

## The result file (`result.json`)

`easybite score --out FOLDER` and `easybite search --out FOLDER` write two
files into `FOLDER`; the interface's "Save report" button downloads the
same two:

- `report.html`: one page for people. It needs no internet connection: the
  notices, the results table, for each pose its six numbers and a table of
  every tested point (the same rows the interface shows when a row is
  opened, so a point with no movement shows its reason), the setup, for
  each pose a plot of every joint's angle through the bite, then where
  every number came from.
- `result.json`: the same results for other programs.

The same run always writes the same bytes: keys are sorted, numbers are
rounded to 6 decimals, and nothing depends on the clock. A number that is
not finite (the margin of a body with no free joint) is written `null`.
The file holds no folder paths: a condition file or a utensil of your own
is named by its file name, and its contents are kept in the file.

Top level:

| key | what it holds |
|---|---|
| `schema_version` | `1` |
| `notices` | the notice, and the note about the table, when it applies (see the README) |
| `config` | the whole setup: person, conditions, overrides, utensil, scene, scoop styles |
| `sources` | where every number of the run came from, by the same keys as in `defaults.toml` |
| `poses` | one entry per pose, in the order of the table |
| `user_conditions` | only when a condition file of your own was used: its file name and its text |
| `utensil_files` | only when a utensil of your own was used: its file names, its description's text and the STL's SHA-256 |
| `extra` | a search only: `caveat`, `counts` (tried poses by status), `pose_error_checks`, `pose_error_check_words` (each check as the table and the page word it) and `poses` (each pose's exact numbers, ready for `--pose=`) |

Each entry of `poses`:

| key | what it holds |
|---|---|
| `label` | `your pose`, or `A`, `B`, ... for a search's short list |
| `pose` | the six pose numbers |
| `status` | `feasible` (a movement at every tested point), `infeasible`, `rejected` (the utensil passes through the hand) or `error` (a crash or a timeout, never a property of the pose) |
| `reason` | in words, why |
| `cells` | the table row exactly as printed |
| `worst` | the headline measures, worst over every tested point |
| `score` | the sort order (not a verdict); `null` unless feasible |
| `rula` | the RULA score; `null` unless feasible |
| `scoops_used` | the spoon's scoop styles used (`pitch`, `roll`); empty for a fork |
| `points` | one entry per dish and tested position |

Each entry of `points`: the dish and its position (`dish`, `from_edge_cm`,
`sideways_cm`); the solver's `outcome` (`found`, `not_found` or `error`),
its `message`, and, when no movement was found, a `blocker` (`kind`:
`range`, `strength`, `collision` or `unknown`, with the `phase`, the
`subject` and a `detail`; for `unknown`, `rule` names the task rule that
fails most, such as `stroke_position` when the spoon leaves the scoop's
path, and `detail` lists every task rule not met there); how hard it tried (`n_starts`,
`n_refinements`, `attempts` per scoop style); `converged` (`false` means
the movement is verified but the optimiser stopped early, so the cost may
not be the lowest); the cost's parts (`cost`); the measures per joint and
headline (`measures`); the scoop chosen (`scoop_style`,
`scoop_heading_deg`, `scoop_offset_cm`). For a found movement, the
movement itself every 0.1 s: `times_s`, `phases`, `joint_angles_deg` and
`torques_nm` (one list per joint), and `palm_wrench` (the force in newtons
and the torque in newton-metres that the utensil puts on the hand, about
the palm's centre, in the palm frame), which a later holding simulation
could use.

A complete example, shortened: the file written by the README's first
example with `--out` added
(`uv run easybite score --utensil fork --radius 0 --pose 0,15,20,20,0,0 --out my-first-result`).
To keep it readable, every list of the movement is cut to its first two
instants (the file has 54, from 0 to 5.3 s), the per-joint tables keep two
of the eleven joints, and `sources` keeps a few of its entries.

```json
{
  "config": {
    "check_hand": true,
    "conditions": ["healthy"],
    "n_starts": 4,
    "overrides": {},
    "person": {
      "arm": "right",
      "height_cm": 170.0,
      "weight_kg": 65.0
    },
    "scene": {
      "dishes": ["plate"],
      "edge_distance_cm": 10.0,
      "from_edge_cm": 20.0,
      "radius_cm": 0.0,
      "seat_height_cm": 45.0,
      "sideways_cm": 5.0,
      "table_height_cm": 74.0
    },
    "scoop_styles": ["pitch", "roll"],
    "utensil": "fork"
  },
  "notices": ["These results come from a model that uses typical condition values which have not been validated on people with these conditions. This is not a medical device and does not replace an occupational therapist."],
  "poses": [
    {
      "cells": {
        "effort": "14% (shoulder lift)",
        "margin": "17° (forearm rotation)",
        "neck_bend": "13°",
        "pose": "your pose",
        "rula": "3",
        "scoop": "",
        "shoulder_lift": "73°",
        "sort_order": "0.360",
        "status": "",
        "trunk_lean": "0°"
      },
      "label": "your pose",
      "points": [
        {
          "attempts": [
            {
              "outcome": "found",
              "reason": "verified on the fine grid",
              "style": "fork",
              "total_cost": 0.359819
            }
          ],
          "blocker": null,
          "converged": true,
          "cost": {
            "effort": 0.026915,
            "posture": 0.256617,
            "smoothness": 0.762868,
            "spoon_jerk": 0.0,
            "total": 0.359819
          },
          "dish": "plate",
          "from_edge_cm": 20.0,
          "joint_angles_deg": {
            "elbow_bend": [80.909439, 81.697389],
            "shoulder_lift": [64.323073, 62.998661]
          },
          "measures": {
            "headline": {
              "effort_joint": "shoulder_lift",
              "effort_share": 0.142409,
              "margin_deg": 17.320308,
              "margin_joint": "forearm_rotation",
              "neck_bend_deg": 13.255827,
              "shoulder_lift_deg": 73.426769,
              "trunk_lean_deg": 0.0
            },
            "joints": {
              "elbow_bend": {
                "effort_share": 0.038472,
                "margin_deg": 40.473729,
                "min_deg": 79.987462,
                "peak_deg": 109.526271,
                "travel_deg": 59.076451
              },
              "shoulder_lift": {
                "effort_share": 0.142409,
                "margin_deg": 106.573231,
                "min_deg": 34.097156,
                "peak_deg": 73.426769,
                "travel_deg": 127.525381
              }
            },
            "rula": 3,
            "score": 0.359819
          },
          "message": "Movement found (4 starting guesses, 0 refinements tried).",
          "n_refinements": 0,
          "n_starts": 4,
          "outcome": "found",
          "palm_wrench": {
            "force_n": [[0.011925, 0.257734, 0.141574], [0.010348, 0.262532, 0.132598]],
            "torque_nm": [[-0.01795, -0.002079, 0.005297], [-0.018472, -0.002012, 0.005425]]
          },
          "phases": ["load", "load"],
          "scoop_heading_deg": 0.0,
          "scoop_offset_cm": [0.0, 0.0],
          "scoop_style": null,
          "sideways_cm": 5.0,
          "times_s": [0.0, 0.1],
          "torques_nm": {
            "elbow_bend": [0.792393, 0.864979],
            "shoulder_lift": [7.00304, 6.90399]
          }
        }
      ],
      "pose": {
        "out_of_palm_mm": 15.0,
        "roll_deg": 0.0,
        "swing_toward_fingers_deg": 20.0,
        "tilt_up_deg": 0.0,
        "toward_fingers_mm": 0.0,
        "toward_thumb_mm": 20.0
      },
      "reason": "A movement was found at every tested point.",
      "rula": 3,
      "scoops_used": [],
      "score": 0.359819,
      "status": "feasible",
      "worst": {
        "effort_joint": "shoulder_lift",
        "effort_share": 0.142409,
        "margin_deg": 17.320308,
        "margin_joint": "forearm_rotation",
        "neck_bend_deg": 13.255827,
        "shoulder_lift_deg": 73.426769,
        "trunk_lean_deg": 0.0
      }
    }
  ],
  "schema_version": 1,
  "sources": {
    "joints": {
      "elbow_bend": {
        "locked_at": "definition",
        "neutral": "estimate",
        "range_max": "AAOS, Norkin and White 2016",
        "range_min": "AAOS, Norkin and White 2016",
        "strength_neg": "estimate",
        "strength_pos": "estimate",
        "weight": "estimate (ranks from Kee and Karwowski 2003)"
      }
    },
    "person": {
      "arm": "definition",
      "height_cm": "estimate",
      "weight_kg": "estimate"
    },
    "scene": {
      "from_edge_cm": "estimate",
      "radius_cm": "user"
    }
  }
}
```

A search's result file also has `extra`. The complete `extra` of the
small search in the README, run with `--out` added
(`uv run easybite search --utensil fork --radius 0 --poses 24,12 --out my-first-search`),
shown inside an object of its own:

```json
{
  "extra": {
    "caveat": "36 poses were tried. A better pose outside those tried may exist.",
    "counts": {
      "error": 0,
      "feasible": 19,
      "infeasible": 0,
      "rejected": 17
    },
    "pose_error_check_words": {
      "A": "did not hold: 10/12",
      "B": "held 12/12",
      "C": "did not hold: 7/12",
      "D": "held 12/12",
      "E": "did not hold: 6/12"
    },
    "pose_error_checks": {
      "A": {
        "holds": false,
        "n_expected": 12,
        "n_feasible": 10,
        "n_tried": 12,
        "worst": {
          "effort_joint": "shoulder_lift",
          "effort_share": 0.132607,
          "margin_deg": 16.300401,
          "margin_joint": "elbow_bend",
          "neck_bend_deg": 18.902505,
          "shoulder_lift_deg": 64.346701,
          "trunk_lean_deg": 0.0
        }
      },
      "B": {
        "holds": true,
        "n_expected": 12,
        "n_feasible": 12,
        "n_tried": 12,
        "worst": {
          "effort_joint": "shoulder_lift",
          "effort_share": 0.158263,
          "margin_deg": 11.815962,
          "margin_joint": "forearm_rotation",
          "neck_bend_deg": 11.012862,
          "shoulder_lift_deg": 87.182763,
          "trunk_lean_deg": 0.0
        }
      },
      "C": {
        "holds": false,
        "n_expected": 12,
        "n_feasible": 7,
        "n_tried": 12,
        "worst": {
          "effort_joint": "shoulder_lift",
          "effort_share": 0.14504,
          "margin_deg": 17.54805,
          "margin_joint": "trunk_lean_forward",
          "neck_bend_deg": 12.613645,
          "shoulder_lift_deg": 87.840495,
          "trunk_lean_deg": 0.0
        }
      },
      "D": {
        "holds": true,
        "n_expected": 12,
        "n_feasible": 12,
        "n_tried": 12,
        "worst": {
          "effort_joint": "shoulder_lift",
          "effort_share": 0.141878,
          "margin_deg": 15.048715,
          "margin_joint": "elbow_bend",
          "neck_bend_deg": 19.391883,
          "shoulder_lift_deg": 77.255522,
          "trunk_lean_deg": 0.0
        }
      },
      "E": {
        "holds": false,
        "n_expected": 12,
        "n_feasible": 6,
        "n_tried": 12,
        "worst": {
          "effort_joint": "shoulder_lift",
          "effort_share": 0.145832,
          "margin_deg": 11.313546,
          "margin_joint": "forearm_rotation",
          "neck_bend_deg": 12.706438,
          "shoulder_lift_deg": 80.247612,
          "trunk_lean_deg": 0.0
        }
      }
    },
    "poses": {
      "A": "--pose=2.150101438164711,31.373960077762604,-11.644508466124535,73.64907564595342,-51.75266548991203,-3.344943467527628",
      "B": "--pose=-5.895479536459952,12.944389744478771,60.0,42.23886904259477,29.250045268818184,63.267977557645686",
      "C": "--pose=11.838917943958283,14.899141488741082,27.755779427461114,42.5639765100601,21.85990366694362,-34.42894408915903",
      "D": "--pose=-9.330197577451225,25.491445046277992,-40.0,75.40536066554083,-31.084200624286243,-90.0",
      "E": "--pose=53.46103221178055,33.246570620685816,56.68490896001458,18.951942566782236,5.7229747250676155,52.25078009068966"
    }
  }
}
```

`counts` gives the tried poses by status. Each pose-error check scores
the pose 12 more times (`n_expected`), with each of its six numbers in turn
shifted up and down by 5 mm or 5°, because a hand never sits in a holder
exactly; `n_tried` is how many of those were scored. `holds` is true only
when all 12 were scored and every one was feasible, and `worst` is the
worst headline over the shifted poses that were. `pose_error_check_words`
gives each check in the words the terminal and the page use: "held 12/12"
or "did not hold: 10/12" for a whole check, "not checked" when the search
was cancelled before the check began, and "checked 7 of 12, cancelled"
when it was cancelled part-way through it. `poses` gives each short-listed
pose's exact numbers, ready to paste after `easybite score`.

## The reference export

When you have chosen a pose, export it as a reference to model your holder
around: `easybite score ... --export-reference FOLDER` on the command line,
or "Export reference file" in the interface (a zip of the same files) for a
feasible pose you are watching. It writes five files:

| file | what it is |
|---|---|
| `hand.stl` | the simulated person's hand (their hand size, the run's hand posture), one closed body |
| `utensil.stl` | the utensil placed at the pose, one closed body |
| `reference.stl` | both in one file, as two separate bodies, to import at once |
| `pose.json` | the six pose numbers, the person, the conditions, the hand posture and the utensil |
| `README.txt` | what the files are, their frame and their units |

Every mesh is in millimetres, in the palm frame
([palm-frame.md](palm-frame.md)). For a left arm the meshes are mirrored,
so the left hand's thumb is on the −z side, and `pose.json` says
`"mirrored": true` (`false` for a right arm). The export holds no time
stamps, so the same export gives the same bytes.

The complete `README.txt` and `pose.json` of the README's first example
with `--export-reference my-reference` added:

```
easybite reference export: your pose

hand.stl       the hand of a 170 cm person (right arm, relaxed posture).
utensil.stl    the utensil (fork) placed at the pose.
reference.stl  the hand and the utensil together, as two separate bodies.
pose.json      the six pose numbers, the person, the conditions and the hand posture.

All meshes are in millimetres, in the palm frame: the origin is the centre of the palm on the skin; x points toward the fingers, y out of the palm, z toward the thumb.
The handle seat (where a holder grips the utensil) is at x = 0, y = 15, z = 20 mm.
Pose: toward fingers 0 mm, out of palm 15 mm, toward thumb 20 mm, swing toward fingers 20 deg, tilt up 0 deg, roll 0 deg.

These results come from a model that uses typical condition values which have not been validated on people with these conditions. This is not a medical device and does not replace an occupational therapist.
```

```json
{
 "arm": "right",
 "conditions": [
  "healthy"
 ],
 "frame": "palm",
 "hand_posture": {
  "fingers_deg": [
   30.0,
   40.0,
   20.0
  ],
  "name": "relaxed",
  "thumb_deg": [
   30.0,
   10.0,
   15.0,
   10.0
  ]
 },
 "label": "your pose",
 "mirrored": false,
 "notes": [],
 "notice": "These results come from a model that uses typical condition values which have not been validated on people with these conditions. This is not a medical device and does not replace an occupational therapist.",
 "person": {
  "arm": "right",
  "height_cm": 170.0,
  "weight_kg": 65.0
 },
 "pose": {
  "out_of_palm_mm": 15.0,
  "roll_deg": 0.0,
  "swing_toward_fingers_deg": 20.0,
  "tilt_up_deg": 0.0,
  "toward_fingers_mm": 0.0,
  "toward_thumb_mm": 20.0
 },
 "units": "mm",
 "utensil": {
  "kind": "fork",
  "name": "fork"
 }
}
```

`notes` holds the note about the table when a strength is reduced. A
condition file or a utensil of your own is kept in `pose.json` too, named
by its file name.

## Holder files

`easybite holder ... --out DIR` and "Download holder files" in the interface
(a zip, `easybite-holder.zip`, of the same files) write five files for a
holder that was built:

| file | what it is |
|---|---|
| `holder.stl` | the holder: the band, the pocket for the utensil's handle, the bridge joining them and the threaded hole for the screw, as one closed solid |
| `screw.stl` | the printed screw that presses the handle into the pocket, one closed solid in its own frame, ready to print |
| `pocket-test.stl` | the pocket and its threaded boss alone, with no band: a small piece to print first, to check that the utensil goes in and that the screw turns |
| `holder.json` | every number below, for programs |
| `README.txt` | the same in plain sentences, with the replay's hits (when there are any) first |

Every mesh is in millimetres. `holder.stl` is in the palm frame
([palm-frame.md](palm-frame.md)), the same frame as the
[reference export](#the-reference-export)'s `hand.stl`, so the two can be
opened together: for a left arm the holder is mirrored, as the reference
export's hand is. `screw.stl` and `pocket-test.stl` are not mirrored for a
left arm (the screw is the same part for both hands). The threaded hole in `holder.stl` runs from the boss's outer face to the
plane of the handle's pressed face (the face the screw presses on) and stops
there: it never cuts the wall on the other side, the one the handle is pressed
against. A holder that was
refused, or ended in an error, **writes no file at all**, and `easybite
holder` does not make its `--out` folder: the reason is printed (command
line) or shown (interface) instead.

`easybite pocket-test --out DIR` writes the test piece, the screw and the
utensil (`pocket-test.stl`, `screw.stl`, `utensil.stl`, in millimetres, the
utensil in its own frame) without any pose, to print and check the fit
before a holder is built; `--set holder.KEY=VALUE` changes a setting of the
pocket or the screw (for example `holder.clearance_mm=0.4`). Settings that
cannot work are refused with a message naming the setting, before anything is
built: `holder.screw_diameter_mm` under 8 mm, a `holder.screw_pitch_mm` whose
thread would be as deep as the screw's radius, a `holder.knob_diameter_mm` not
wider than the screw and its hole, a `holder.knob_height_mm` under one pitch.
The same holds for `easybite holder --set holder.KEY=VALUE` and "edit holder
settings" in the interface.

The files hold no time stamps, and every mesh is put in a fixed order before
it is written, so the same input gives the same bytes (the zip's entries
have the fixed date 1980-01-01). The command line and a script in the same
checkout gave the same bytes in the check recorded in
[holder-validation.md](holder-validation.md).

### `holder.json`

Keys are sorted; numbers are rounded to six decimals.

| key | what it is |
|---|---|
| `outcome` | `"built"` for any file that exists (a refused or failed holder writes none) |
| `reason` | one sentence: `"The holder was built."` |
| `warnings` | a list of sentences, empty when there are none. They are the ones in the README's "Make a holder" section. |
| `pose` | the six pose numbers (`toward_fingers_mm`, `out_of_palm_mm`, `toward_thumb_mm`, `swing_toward_fingers_deg`, `tilt_up_deg`, `roll_deg`), as in `result.json` |
| `config` | the run the pose was scored with (person, conditions, utensil, scene, scoop styles), as in `result.json`'s `config`; a utensil of your own is named by its file name only |
| `request` | what the holder was built from besides the run: `clip` (`"example"`, `"contoured"`, or the clip's STL file name), `scale` (the scale factor used; `null` for a contoured band), `hand` (only for a holder on an uploaded hand: the mesh's file name), `closed_end` (`"thumb"` or `"little_finger"`), `toward_fingers_mm` (the band's position along the palm, as it was placed), `strap_openings` (`true` or `false`: whether the request asked for strap openings) and `overrides` (the holder settings you changed, `{}` if none) |
| `settings` | every holder setting, each as `{ "value": ..., "source": ... }`; the source is `"estimate"` or `"definition"` as in [sources.md](sources.md), or `"user"` for one you changed. The six settings of an uploaded hand and its contoured band ([the hand description](#the-hand-description)) are listed only for a holder on an uploaded hand |
| `band_fit` | the band on the model hand, or on the uploaded one: `gap_mm` (the plate to the arm at the band's centre), `palm_thickness_mm`, `inner_length_mm` (inside the closed end to the plate's far end), `palm_breadth_mm`, `overlap_mm` (the deepest the band lies inside the model hand; 0 when it does not) and `thinnest_mm` (the band's thickness: the 5th percentile over sampled points, since single rays at sharp edges read too thin) |
| `strap_openings` | how many strap openings were cut: 2, or 0 if none were (turned off, the clip has its own, a part was too narrow or too short where its opening would be, or the pocket or screw was in the strap's way); both are cut or neither |
| `mass_g` | the holder's mass, from its volume and `holder.density_g_cm3` |
| `mass_note` | a sentence: the movement was solved without the holder's weight (and that weight, in grams); `null` for a holder of a video run, whose movement was recorded, not solved |
| `band_to_seat_mm` | the distance from the band to the handle seat |
| `attaches_to` | the band parts (`"plate"`, `"closed_end"`, `"arm"`) the bridge joins |
| `screw_side` | `"away from the hand"` or `"toward the hand"` |
| `replay` | the replay of the solved bite with the holder attached, or `null` when no movement was given (a pose typed by hand): `outcome` (`"clear"`, `"hits"` or `"not_done"`), `reason` and `hits`, a list of `{ against, dish, from_edge_cm, sideways_cm, phase, time_s, depth_mm }`, deepest first, one for each food position and thing hit; `against` is one of `rim`, `dish_floor`, `table`, `trunk`, `head`, `upper_arm`, `forearm`. `depth_mm` is how far inside the collision margin (`bite.collision_margin_mm`, 2 mm) the holder's convex stand-in came, not how far the holder goes into the thing hit: 1.5 is a stand-in 0.5 mm from it |
| `notices` | the model notice, then `"Nothing here is checked for strength."`, `"Tightening the screw may need a helper."` and, for the example spoon and fork, that printed plastic is not food-safe by default |
| `mirrored` | `true` for a left arm: the holder is the right arm's mirrored in z, with a right-handed thread (the screw is the same part) |
| `custom_hand` | only for a holder on an uploaded hand: `name` (the file's name without its extension), `side` (`"right"` or `"left"`), `units` (as in its description), `palm_breadth_mm` and `palm_thickness_mm` (at the band's default position, after scaling) and `thickness_scale_ratio` (how many times as thick `palm_thickness_mm` made the mesh; 1 when it was not given). `README.txt` says the same in a sentence, and what was done to the mesh is in `warnings`. |
| `table_estimated` | only for a holder built on a track (`easybite holder --track`, or `--result` of a video result): `true`, the table's height was estimated from the clip, not measured. `README.txt` says so in a sentence. In such a holder's `replay`, each hit's `dish` is `null` and its `from_edge_cm` and `sideways_cm` are 0: there is no dish in a video run; each hit's `time_s` is its time in the clip. |
| `video` | only for a holder built on a track: what the video run says beyond a holder made without a clip. `status` and `reason` (the pose's, on the movement); `replayed_on` (`"adjusted"`: the replay used the movement as stage 2 adjusted it to the pose, not the recorded one; `null` when there was no replay); `change` (that movement's change from the recorded one: `rms_deg`, `max_deg`, `max_joint`, `max_time_s`; `null` for a rejected pose); `replay_line` (that in a sentence, as `README.txt` and the terminal give it, or why there was no replay); `score_command` (the `easybite score --track ...` command that scores the pose again on the same track, with the utensil, hand posture, hand check, settings and instants the holder was built with; for a holder from a result, the track is its copy `track.json`); `tracking_warnings` (what was weak in the tracking, as in a video `result.json`) and `claims` (the three sentences on what the numbers can claim, which end `README.txt`) |

A saved `result.json` and a pose's label are enough to build the holder
afterwards, with the solved movements replayed:
`easybite holder --result my-result/result.json --label "your pose" --out DIR`.
The run is the one the result saved, from what it keeps: each condition that
is not a packaged preset from its text in `user_conditions` (not from your
file of that name now), and a utensil of your own from your uploaded utensils
folder, refused with a message naming it unless its STL's SHA-256 and its
description are the ones in `utensil_files`. The movements are the stored
samples (one every 0.1 s), interpolated onto a 0.01 s grid; the interface's
"Generate holder" replays the same samples, so both give the same
`holder.json` for the same run and pose. A found point with no `times_s`,
`phases` or `joint_angles_deg` is a mistake in the file (exit 2).
For a pose typed with `--pose`, `replay` is `null`: nothing was solved, so
nothing is replayed. A holder built on a track (`--track` with `--pose`, or
`--result` of a video result) is replayed on the pose's adjusted movement;
its `README.txt` says so, gives the `easybite score --track` command, names
what was weak in the tracking first and ends with the video claims (the
`video` key above). A holder built without a clip has exactly the files it
always had, and so has one built without an uploaded hand.

In the interface's video mode (a track loaded, or the results of a run on a
track shown), "Generate holder" builds the holder as `easybite holder
--track` does, and "Download holder files" gives `easybite-holder.zip` with
the same five files, made by the same code as `write_holder`'s
(`holder.output.holder_zip`, given the video run's notes): `README.txt`
with what was weak in the tracking, the replay's line, the `easybite score
--track` command and the claims, and `holder.json` with `table_estimated`
and `video`. The command in such a
`README.txt` names the track file by its name (for example
`eating_test_landmarks.track.json`), which is the name "Download track file"
gives it.


## The track file

`easybite track CLIP --height CM --out FILE` writes one JSON file, the
**track file**: what the tracker saw in the clip and everything easybite
worked out from it. `score`, `search` and `holder` take it with `--track
FILE`, and `easybite track FILE --out OTHER` reads it back in place of a clip
and works everything out again from its landmarks, on the processor, without
the tracker (for the other arm, a typed camera pitch, a typed body
proportion, or part of the clip with `--start` and `--end`); the camera
pitch and proportions typed when it was made are kept unless new ones are
typed. Before it works anything out, `easybite track CLIP` writes the
tracker's landmarks beside the track file (`NAME.landmarks.json` for `--out
NAME.json`), a landmarks file as below, so a clip refused after tracking can
be tracked again from it. How to make one is in [video.md](video.md).

**A track file is personal data**, and so is the landmarks file written
beside it, every video result folder (a copy of the track, and the person's
proportions in `result.json`'s `config`) and a holder's `holder.json` built
from one (its `config`). A track file holds no pictures and no face shape,
but it is a record of how one person moves: their body's proportions, their
fingers' posture and every joint angle through a bite. Keep it as you would
keep a clinical note, and share it only with people the person has agreed
may see it. The clip is named by its file name only, never by its folder.

The file is about 580 KB for a 7.4 s clip. Keys are written in a fixed order;
every number is rounded to 6 decimals; a value that was not measured (a
frame without the person) is `null`. Lengths are in the unit the key names
(`_mm`, `_cm`, `_m`), angles in degrees, times in seconds from the clip's
start. A file of another `format` is refused, never converted: track the
clip again.

Top level, in the file's order:

| key | what it holds |
|---|---|
| `format` | `1` |
| `easybite_version` | the version of easybite that wrote it |
| `person` | `height_cm` (as typed) and `arm` (`"right"` or `"left"`, the eating arm) |
| `source` | the clip: `filename` (its file name only), `duration_s`, `fps` (its own frame rate) |
| `tracker` | `backend` (`"sam3d_body"`), `backbone` (`"dinov3"`), `revision` (the tracker's code commit), `sample_fps` (frames tracked per second), `frames` (how many), `detection_coverage` (the share of them in which the person was found, 0 to 1) and `device` (the graphics card) |
| `camera` | `pitch_deg` (how far the camera looked down), `pitch_from` (`"person"`: measured from the person's most upright moment; `"typed"`: given with `--camera-pitch`) and `drift_deg` (how far the camera turned during the clip, `roll`, `tilt` and `pan`, roughly measured from the background; `null` when not measured) |
| `landmarks` | what the tracker gave, frame by frame: `stature_m` (the standing height of the tracker's fitted body, in its own scale), `times_s`, `detected` (`true` or `false` per frame) and `joints`: for each landmark a list of `[x, y, z]`, one per frame, in the camera's frame (x right, y down, z away from the camera) and the tracker's scale. The landmarks are `spine_base`, `spine_top`, `neck`, `head`, `mouth`, `shoulder_right` and `shoulder_left`, and for **both** arms (`_right` and `_left`) `elbow`, `wrist`, the four fingers' (`index`, `middle`, `ring`, `little`) `mcp`, `pip`, `dip` and `tip`, and the thumb's `cmc`, `mcp`, `ip` and `tip`, such as `index_tip_left`. Both arms are kept so the file can be tracked again for the other arm. |
| `body` | the body proportions the model was built with, each a fraction of the height: `upper_arm`, `forearm`, `shoulder_half_width`, `hand_length`, `mouth_up` and `mouth_forward` (the mouth above and in front of the shoulders' midpoint), and `head_centre_forward` and `head_centre_up` (the head's centre, moved by as much as the mouth moved from its default; worked out, not measured). Then `fell_back` (the measured ones that were too far from the default and were replaced by it) and `typed` (the ones given with `--set body.KEY=VALUE`). |
| `hand_posture` | the fingers' posture while carrying the food, the hand `--hand-posture clip` uses: `index`, `middle`, `ring`, `little` (MCP, PIP and DIP bend, degrees) and `thumb` (abduction, flexion, MCP and IP, degrees), each the middle value over the carry; and `spread_deg`, the same keys, how much each angle varied over the carry (the middle half of its values) |
| `retarget` | the movement on easybite's model (below) |
| `bite` | the bite found in that movement (below) |

`retarget`:

| key | what it holds |
|---|---|
| `fps` | the steps per second of the movement (30) |
| `joints` | the names of the model's 11 joints, in the order of `q_deg`: `trunk_lean_forward`, `trunk_lean_side`, `trunk_twist`, `neck_bend`, `shoulder_plane`, `shoulder_lift`, `shoulder_rotation`, `elbow_bend`, `forearm_rotation`, `wrist_bend`, `wrist_side` |
| `times_s` | the instants of the movement: an even grid from the first to the last frame used |
| `q_deg` | the joint angles at each instant, a list of 11 per instant |
| `errors` | how closely the model follows the tracker, per target: `palm_orientation_deg`, `wrist_to_mouth_mm`, `trunk_deg`, `upper_arm_deg`, `forearm_deg`, each with its `median` and `p95` (95th percentile) over the movement; `wrist_to_mouth_mm` also has `at_mouth`, at the mouth instant. Worked out from `error_series` when written, and not read back. |
| `error_series` | the same five, one value per instant |
| `observed_range_deg` | for each joint, `[lowest, highest]` over the movement |
| `trimmed_s` | `[at the start, at the end]`: time of the clip that could not be used (no person found, or frames left out after a jump) |
| `jump_frames` | how many frames were left out because the tracked hand jumped between them, faster than a hand moves (a tracking fault) |
| `finger_deg` | each finger's angles on every tracked frame (the frames of `landmarks`, not the even grid), as in `hand_posture`; `null` where the person was not found |

`bite`:

| key | what it holds |
|---|---|
| `mouth_time_s` | the mouth instant: the wrist's closest approach to the mouth while the hand is raised |
| `load_time_s` | the load instant: before the mouth, where the food point is lowest |
| `mouth_window_s`, `load_window_s` | `[start, end]` of each window round its instant |
| `phases` | one per instant of `retarget.times_s`: `"load"`, `"carry"`, `"mouth"` or `"return"` |
| `food_point_in_palm_mm` | where the food was relative to the palm at the mouth instant, in the palm frame ([palm-frame.md](palm-frame.md)): x toward the fingers, y out of the palm, z toward the thumb. A new utensil's working end has to be here. |
| `scoop_point_cm` | the food point at the load instant, in the world frame (x forward, y to the person's left, z up, from the floor under the hips; for a left arm, in the mirrored model) |
| `table_height_cm` | the estimated table top's height above the floor, with easybite's default seat (45 cm), as in a run without a clip. `easybite track` prints it as a height above the hips. |
| `edge_distance_cm` | the table's near edge in front of the trunk: the default of a run without a clip, 10 cm |
| `warnings` | sentences about the bite, such as the hand changing shape while carrying; empty when there are none |

Part of the track file of the committed test clip, tracked with
`uv run easybite track tests/data/video/eating_test_landmarks.json --height 115 --out t.json`
(every long list cut, and `landmarks`, `q_deg`, `error_series` and
`finger_deg` left out; a child 115 cm tall, right arm):

```json
{
  "format": 1,
  "easybite_version": "0.1.0",
  "person": {"height_cm": 115.0, "arm": "right"},
  "source": {"filename": "Eating-test.mp4", "duration_s": 7.400494, "fps": 29.997999},
  "tracker": {"backend": "sam3d_body", "backbone": "dinov3", "revision": "b5c765a0d89d789985e186d396315e7590887b94",
              "sample_fps": 29.997999, "frames": 222, "detection_coverage": 1.0, "device": "NVIDIA GeForce RTX 5070 Ti"},
  "camera": {"pitch_deg": 12.543119, "pitch_from": "person", "drift_deg": null},
  "body": {"upper_arm": 0.15199, "forearm": 0.146361, "shoulder_half_width": 0.099248, "hand_length": 0.091003,
           "mouth_up": 0.095447, "mouth_forward": 0.035026, "head_centre_forward": -0.029974,
           "head_centre_up": 0.122447, "fell_back": [], "typed": []},
  "hand_posture": {"index": [38.041265, 32.910445, 10.047292], "middle": [42.4738, 62.864138, 23.003725],
                   "ring": [28.885271, 72.367959, 29.158731], "little": [8.780338, 63.926558, 38.645288],
                   "thumb": [12.989517, 30.644292, -5.931059, 6.842539],
                   "spread_deg": {"index": [6.652238, 15.225828, 11.049796], "...": "..."}},
  "retarget": {
    "fps": 30.000001,
    "joints": ["trunk_lean_forward", "trunk_lean_side", "trunk_twist", "neck_bend", "shoulder_plane", "shoulder_lift",
               "shoulder_rotation", "elbow_bend", "forearm_rotation", "wrist_bend", "wrist_side"],
    "times_s": [0.133342, 0.166675, 0.200009],
    "errors": {"palm_orientation_deg": {"median": 1.106707, "p95": 3.570618},
               "wrist_to_mouth_mm": {"median": 2.032008, "p95": 13.829042, "at_mouth": 8.152753},
               "trunk_deg": {"median": 1.109452, "p95": 2.677479},
               "upper_arm_deg": {"median": 4.748068, "p95": 9.986033},
               "forearm_deg": {"median": 6.403192, "p95": 11.517444}},
    "observed_range_deg": {"trunk_lean_forward": [-6.405257, 32.91635], "elbow_bend": [76.633852, 125.779013]},
    "trimmed_s": [0.133342, 0.0],
    "jump_frames": 4
  },
  "bite": {
    "mouth_time_s": 4.766675,
    "load_time_s": 1.266675,
    "mouth_window_s": [4.616675, 4.916675],
    "load_window_s": [0.966675, 1.566675],
    "phases": ["load", "load", "load"],
    "food_point_in_palm_mm": [-40.673657, 55.454075, 155.578475],
    "scoop_point_cm": [24.7777, -3.146623, 73.807398],
    "table_height_cm": 64.183159,
    "edge_distance_cm": 10.0,
    "warnings": []
  }
}
```

The committed file `tests/data/video/eating_test_landmarks.json` is a
**landmarks file**: only `format`, `easybite_version`, `source`, `tracker`,
`camera` (with `drift_deg` alone) and `landmarks`, what the tracker gives
before easybite works anything out. `easybite track` reads it as it reads a
track file, but needs `--height`, since a landmarks file has no `person`.

## The video result

`easybite score --track FILE ... --out DIR` and `easybite search --track
FILE ... --out DIR` write three files into `DIR`:

- `result.json`: the results for programs (below);
- `report.html`: one page for people, needing no internet connection: the
  notice and the three sentences about what the numbers mean, the results
  table (for a search, followed by "Holders are not checked here; a feasible
  pose may still be refused when built."), what was weak in the tracking
  when anything was, for each pose its six numbers (to a tenth), its
  `--pose` option, its reason, a table of its numbers on the recorded
  movement beside those on the adjusted one and its warnings, then what the
  run was made with;
- `track.json`: a copy of the track file, byte for byte, so that the folder
  alone is enough to build a holder later
  (`easybite holder --result DIR/result.json --label A --out HOLDER`).

In the interface's video mode, "Save report" gives these three files,
written by the same function as `--out` (`video.report.write_result`), so
they are the same bytes `easybite score --track` or `easybite search --track`
writes for the same run; "Download track file" gives the track file itself,
and "Download the tracker's landmarks" (after a clip was tracked on the page)
the landmarks file `easybite track` writes beside its output.

The same run writes the same bytes: keys are sorted, numbers are rounded to 6
decimals except the six pose numbers, your own `--set` values and typed
instants (kept exactly, so the run comes back as it was) and the clearances
(rounded down to two decimals, as the table shows them, so that what is
written never contradicts a status), and nothing depends on the clock. No
folder of yours is written, only file names. The folder is personal data
(above).

Top level of `result.json`:

| key | what it holds |
|---|---|
| `mode` | `"video"`: what tells easybite (and `easybite holder --result`) that this is a video result |
| `easybite_version` | the version of easybite that wrote it |
| `notice` | the model notice |
| `claims` | the three sentences on what the numbers can and cannot say about the person (see [video.md](video.md)) |
| `tracking_warnings` | what was weak in the tracking of the track, one sentence each, the same `easybite track` printed: the person not found in some frames, proportions that fell back, time trimmed at the clip's ends, frames left out as jumps, a camera that turned more than 5°; `[]` when nothing was |
| `config` | the whole run, in the form of the `config` of a `result.json` made without a clip: the person (height and arm from the track, the default weight), the healthy condition, the overrides (the track's `body.*` proportions, the clip's `hand_posture` when it was chosen, then your own settings), the utensil, the scene (the default seat, the table at the clip's estimated height, its edge at the default distance, `"no_dish": true`) and whether the hand was checked |
| `hand_posture` | `"clip"` or `"default"`: the hand chosen with `--hand-posture` |
| `run` | what the run is rebuilt from, with the track: `utensil` (`spoon`, `fork` or your utensil's STL file name), `check_hand` (`false` with `--no-hand-check`) and `overrides` (your own `--set KEY=VALUE` settings, in the order given, each `[key, value]`; `[]` when none) |
| `instants` | `mouth_time_s` and `load_time_s` as typed with `--mouth-time` and `--load-time`, or `null` when they were found in the clip |
| `track` | `file` (`"track.json"`, the copy beside the result), `sha256` (that copy's SHA-256, checked when the result is opened again) and `name` (the track file's own file name) |
| `poses` | one entry per row of the table, in its order |
| `utensil_files` | only for a utensil of your own: as in a `result.json` made without a clip |

Each entry of `poses`:

| key | what it holds |
|---|---|
| `label` | `your pose` (from `score`, or `--baseline` of `search`), or `A`, `B`, ... for the short list |
| `pose` | the six pose numbers, exactly |
| `status` | `feasible`, `needs_adjustment`, `infeasible` or `rejected` (see [video.md](video.md)) |
| `reason` | the status in one sentence |
| `warnings` | sentences: the utensil near or into the estimated table; a carry tilt or an approach to the mouth that the adjusted movement still leaves beyond its limit (warnings only: the status does not read them); and the track's own bite warnings; empty when there are none |
| `recorded` | the numbers on the recorded movement, `null` for a rejected pose: `mouth_gap_mm` and `scoop_gap_mm` (the working end's distance from the mouth at the mouth instant and from the scoop point at the load instant), `mouth_cone_deg` (how far the utensil comes into the mouth off the face's straight-ahead line), `mouth_tilt_deg` (how far the food side is from facing up, at the mouth), `carry_max_tilt_deg` and `carry_rms_tilt_deg` (the largest and the RMS tilt of the food side from facing up, over the carry and the mouth window), and `clearance_mm`: the utensil's least distance from the `hand`, `trunk`, `head` and `table`, rounded down to two decimals (a negative number is a depth inside it) |
| `adjusted` | the same numbers on the movement as the adjustment changed it to complete the bite with this pose, `null` for a rejected pose |
| `change` | how much the adjustment changed the movement, `null` for a rejected pose: `rms_deg` (over all joints and instants), `max_deg` (the largest change of any joint), `max_joint` and `max_time_s` (which joint, and when) |

One entry of the result of `easybite search --track t.json --out search`,
on the track above (the first of the short list; that result's
`tracking_warnings` are "The clip's first 0.13 s and last 0.00 s could not
be used." and "4 frames were left out because the hand jumped between them
(a tracking fault)."):

```json
{
 "adjusted": {
  "carry_max_tilt_deg": 19.410398,
  "carry_rms_tilt_deg": 15.300243,
  "clearance_mm": {"hand": 4.63, "head": 25.16, "table": 45.4, "trunk": 2.14},
  "mouth_cone_deg": 29.021113,
  "mouth_gap_mm": 0.009572,
  "mouth_tilt_deg": 15.118978,
  "scoop_gap_mm": 0.018641
 },
 "change": {"max_deg": 7.896852, "max_joint": "shoulder_lift", "max_time_s": 1.933342, "rms_deg": 1.435603},
 "label": "A",
 "pose": {
  "out_of_palm_mm": 18.72258090931192,
  "roll_deg": 25.951584086474124,
  "swing_toward_fingers_deg": 0.0,
  "tilt_up_deg": -18.896669694469228,
  "toward_fingers_mm": -27.00090504544183,
  "toward_thumb_mm": 50.915769455024275
 },
 "reason": "This pose completes the bite when the recorded movement is changed by 1.4 degrees RMS, at most 7.9 degrees (shoulder lift).",
 "recorded": {
  "carry_max_tilt_deg": 41.809911,
  "carry_rms_tilt_deg": 26.591936,
  "clearance_mm": {"hand": 4.63, "head": 25.16, "table": 45.4, "trunk": 2.14},
  "mouth_cone_deg": 28.908486,
  "mouth_gap_mm": 16.322202,
  "mouth_tilt_deg": 21.736156,
  "scoop_gap_mm": 16.322202
 },
 "status": "feasible",
 "warnings": ["After the adjustment the spoon still tilts up to 19.4 degrees while carrying; the limit is 15.0."]
}
```
