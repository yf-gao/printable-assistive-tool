# easybite's files

This page describes every file you give easybite and every file it writes:

- [the utensil description](#the-utensil-description) (a `.toml` beside your utensil's STL),
- [a condition file](#a-condition-file) (a person's limits),
- [the result file](#the-result-file-resultjson) (`result.json`, with `report.html` beside it),
- [the reference export](#the-reference-export) (the hand and the utensil at a pose, for your CAD tool).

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

Saved conditions and added utensils are kept in
`~/.config/easybite/` (`conditions/` and `utensils/` inside it). Set the
environment variable `EASYBITE_CONFIG_DIR` to use another folder.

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
