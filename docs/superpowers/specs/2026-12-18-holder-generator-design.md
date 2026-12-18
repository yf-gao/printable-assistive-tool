# Holder generator: design

Date: 2026-12-18
Status: draft, awaiting approval
Builds on: `2026-12-16-eating-movement-simulation-design.md` (level 1,
finished). This is the first half of that design's level 2. The second
half, the holding check, is not designed here (section 12).

## 1. Intent

Level 1 tells which utensil pose is easier on the arm and trunk for a given
physical limit. Its result is six numbers and a reference file. To try a
pose, the designer still has to model a holder around that reference by
hand in a CAD tool, once per pose and per utensil.

The holder generator removes that step. From a palm clip, a utensil and a
pose that level 1 scored, it produces a printable holder that holds the
utensil at exactly that pose.

### Why now

Level 1's own validation left its largest doubt open: whether its ordering
of poses agrees with what a hand and arm feel. The owner's checkpoint was
judged from animations, not from eating with a holder
(`docs/validation.md`, "Owner checkpoint"). Printed holders at two poses
the tool ranks far apart are the cheapest real test of that.

### Who uses it

The same people as level 1: the owner first, then makers and therapists.
They need a 3D printer and no CAD tool.

### What success means

The owner prints holders for two poses, wears each with a wrist brace,
eats with them, and can say whether the ranking matches what they felt.
A holder that prints, fits the hand and holds the utensil at the scored
pose is what makes that possible.

## 2. Goals, non-goals, anti-goals

### Goals

- Take the band of an existing palm clip from its STL file, without the
  part that holds the utensil.
- Scale the band by a factor typed in the interface, and show it on the
  hand before anything is generated.
- Build a pocket for the utensil from the utensil's own shape, fixed with
  a printed screw.
- Join pocket and band into one solid part that holds the utensil at
  exactly the pose level 1 scored.
- Refuse a pose that cannot be built, and name the reason.
- Replay the solved bite with the holder attached and report whether the
  holder hits the dish, table or body.
- Write files a slicer accepts without repair: the holder, the screw, and
  a small test piece for the pocket and screw fit.
- Work from the interface and from the command line.

### Non-goals

- **The holding check** (does the clip stay put under the eating loads,
  what strap tension it needs, where it presses). Section 12.
- **Any change to level 1's search or solver.** The search does not learn
  about the band, the pocket or the back of the hand here. The owner
  accepted this order because the search is already about eight times
  slower than its target. Section 12.
- The holder's weight in the solved movement. It is reported, not solved
  with.
- Strength of the printed part. The tool checks minimum thicknesses, not
  whether the bridge breaks.
- Slicing, supports and print orientation.
- The strap. A clip's strap slots are kept as they are in the file;
  nothing is generated for the strap.
- Separate scale factors for the band's length and gap. One factor.
- A band and connector as separate, swappable pieces.
- STEP output. Cups.

### Anti-goals

These would make the generator a failure even if it produces parts:

- A holder that holds the utensil at a different pose from the one level 1
  scored, for example one quietly nudged away from the hand to make room.
- A file that is not one closed solid, exported anyway.
- A refusal without a reason.
- A hit found in the replay check that is hidden or shown as a detail.
- Any claim that a part is strong enough, safe, or fitted to a real hand.

## 3. Constraints

- Clips and utensils are STL files. *(Owner's decision, level 1.)*
- The band is the owner's palm clip in `models/`, without its utensil
  holder. *(Owner's decision.)*
- Those clip files derive from another designer's work and are not in the
  repository (`models/` is git-ignored) until their licence is checked.
  The generator must be testable and usable without them (section 5.12).
- Neither clip STL is a closed solid as shipped (trimesh reports both as
  not watertight; cross-sections show overlapping shells). They must be
  repaired on loading.
- No new heavy dependency. `trimesh` and `manifold3d` are already
  installed and are enough (section 4).
- Linux, no GPU, `uv`, Apache-2.0, as in level 1.
- The same input gives the same result.

## 4. Approaches considered

### What the part is

These were laid out in conversation and the owner chose.

| Choice | Options | Chosen |
|---|---|---|
| Band and connector | Separate, swappable pieces on a standard mount; or one fused solid per pose and utensil | **Fused.** *(Owner. I recommended separate.)* |
| How the utensil is held | Move the clip's existing slot to the new pose; or a new pocket shaped from the utensil's STL | **New pocket.** *(Owner. I recommended moving the slot.)* |
| How it stays in | Pocket with a screw; snug tapered pocket; open channel with a hook-and-loop wrap | **Pocket with a screw.** *(Owner, on my recommendation.)* |
| Clip size | One scale factor; separate length and gap factors | **One factor, typed in the interface.** *(Owner.)* |
| When the holder is checked against the dish and body | Inside level 1's search; or after, on the solved movement | **After.** *(My recommendation once level 1's speed was known; the owner agreed to build the generator first on that basis.)* |

Fused costs a full reprint for every pose and utensil. The owner accepted
that. A pocket shaped from the utensil depends on printer tolerance; the
screw and the test piece are there to make that forgiving.

### How the shape is built

*(My call. The owner left the how to me.)*

- **A. Solid mesh operations** (`manifold3d`: union, difference, hull,
  offset, slicing). The inputs are meshes, the output is a mesh, and the
  library is already a dependency and guarantees closed solids. Edges are
  sharp unless rounded explicitly. **Chosen.**
- **B. A CAD kernel** (build123d). Clean fillets, real threads, STEP
  output. But the clip and utensil arrive as meshes, which a CAD kernel
  handles poorly and slowly, and it is a large new dependency.
- **C. Implicit surfaces** (distance fields, meshed at the end). Smooth
  blends between bridge and band come for free. But the result is only as
  fine as the grid, threads and the pocket's fit lose accuracy, and it is
  slow at the 0.2 mm the pocket needs.

### Where the band comes from

- **From the clip STL plus a short description file.** What the owner
  asked for. **Chosen.**
- A band generated from numbers (gap, length, thicknesses). Not chosen as
  the main path, but the shipped example band is built this way, because
  the owner's clip cannot be shipped yet (section 5.12).

## 5. How it works

### 5.1 Flow

```
clip STL         utensil STL       pose + run setup        solved movement
+ description    + description     (person, arm, hand      for that pose
     │                │             posture)               (if there is one)
     ▼                ▼                 │                        │
   band  ─────────► pocket ◄────────────┘                        │
(cut, repaired,   + screw hole                                   │
 scaled, placed)       │                                         │
     └───────► bridge ◄┘                                         │
                  │                                              │
                  ▼                                              ▼
        checks at the pose  ───────────────────────────►  replay check
        (built, or refused with a reason)                 (clear, or what it hits)
                  │
                  ▼
   holder.stl   screw.stl   pocket-test.stl   holder report
```

### 5.2 Parts

| Part | Does |
|---|---|
| Clip | Loads a clip STL and its description, repairs it, removes the utensil holder, scales it, places it on the hand |
| Pocket | Builds the cavity and its walls from the utensil's handle |
| Screw | The threaded hole and boss in the pocket, and the screw as its own part |
| Bridge | Joins pocket and band, clear of the hand, the utensil and the screw |
| Holder | Assembles the parts, runs the checks at the pose, refuses or returns one solid |
| Replay | Runs a solved movement with the holder attached and reports hits |
| Output | Writes the STL files and the holder report |
| Interface, command line | Clip choice, scale factor, preview, generate, download |

Each part is usable and testable without the ones after it. The band can
be loaded and viewed with no pocket; a pocket can be built for a utensil
with no clip (that is the test piece); everything runs without the
interface.

### 5.3 The band

Each clip STL has a text file beside it, like a utensil's. It gives:

- units
- **what to cut away**: one or more regions that hold the utensil holder.
  For the owner's clips this is everything outside the outer face of the
  palm plate (measured on the files: the plate runs from x = 27 to 31 mm
  and the holder sits beyond 31 mm).
- **how it sits on the hand**: which face lies on the palm, which
  direction runs across the palm, which along it, and which end is closed
- **the hand length it suits**, used to prefill the scale factor. For the
  owner's clips this is level 1's default hand: 183.6 mm, the hand of the
  default 1.70 m person. *(Owner's decision.)* The prefilled factor is
  therefore 1.00 for the default person.
- **where a bridge may attach**: the palm plate, the closed end, the arm

Loading:

- The file is repaired into one closed solid. If that cannot be done the
  clip is refused with a message; nothing is generated from a broken band.
- The marked regions are cut away. What remains is the band: the plate
  across the palm, the closed end, and the long thin arm over the back of
  the hand. Strap slots and decoration on the band stay.
- The band is scaled about its own centre by one factor, in all three
  directions. *(Owner's decision.)*

The scale factor:

- A typed number in the interface. 1.00 is the file as it is.
- Prefilled with the run's hand length divided by the hand length the
  clip suits. Level 1's hand scales every dimension with hand length, so
  this one ratio is the right starting point for all of them.
- Allowed from 0.5 to 2.0.
- Beside it the interface shows the fit in numbers: the band's gap against
  the model's palm thickness, and its inner length against palm breadth.
  For scale: the owner's clip has a 22 to 24 mm gap and about 76 mm
  inner length; the model hand of a 1.70 m person has a palm 27.5 mm
  thick and 81 mm broad. So at the prefilled 1.00 the band's arm lies a
  few millimetres inside the model hand. That is expected, is shown as a
  number, and is handled as section 5.7 says.
- A warning, not a refusal, when scaling leaves the band thinner than the
  minimum wall.

Placement on the hand *(my calls)*:

- The plate's inner face lies on the palm skin. The band runs across the
  palm. The inside of the closed end touches the edge of the palm.
- **The closed end is on the thumb side by default,** passing through the
  web between thumb and index finger, as the earlier design notes describe
  for this clip. A setting puts it on the little-finger side instead.
- **How far toward the fingers the band sits** is a typed number, with a
  default that puts it clear of the thumb's base. Marked "estimate".
- For a left arm everything is mirrored.
- The band is meant to touch the hand, and the model hand is a rough
  shape (a rounded slab and capsules). So the band is never refused for
  overlapping the hand. The overlap is shown as a number, with a warning
  above a few millimetres.

### 5.4 The pocket

The utensil sits in a pocket around the free end of its handle.

- **The cavity is the handle's own shape,** read from the utensil STL from
  the handle's free end to the pocket depth, widened by a clearance.
- **The utensil must slide in free end first along the handle's
  direction.** Cutlery handles are usually widest at the free end, so the
  cavity never narrows toward its mouth: at each depth it is at least as
  wide as every part of the handle that has to pass through it.
- **The pocket is closed at the free end.** The end wall is the stop that
  sets how deep the utensil sits, so the handle seat lands where the pose
  says.
- **One wall is exact.** The screw presses the handle against the wall
  opposite it. That wall sits exactly on the handle's surface at the pose,
  with no clearance; the clearance goes on the other sides. This is what
  keeps the utensil at the scored pose once the screw is tight. *(My
  call.)*
- **Walls** have a set thickness around the cavity.
- **The utensil's path is cleared.** The utensil with its clearance, along
  the way it slides in, is removed from everything, the band included. A
  low pose can therefore run the handle in a channel along the palm plate.

Typed settings, each with a default marked "estimate": clearance, wall
thickness, pocket depth. The default depth reaches a little past the
handle seat.

### 5.5 The screw

- A printed screw with a large knob, exported as its own part. Coarse
  thread, 8 mm or larger, so that it prints without supports and can be
  turned with little grip. *(My call, as in the superseded design's
  blocks.)*
- It passes through a threaded boss on the pocket wall and presses on the
  handle's broad face at the handle seat.
- Of the handle's two broad faces, the tool takes the one facing away from
  the hand. If the screw, its knob and a finger's room around the knob do
  not fit there, it tries the other face. If neither fits, the pose is
  refused.
- The thread is right-handed for both arms.
- Thread clearance is a typed setting.
- Tightening the screw may need a helper. The report says so.

### 5.6 The bridge

Solid material that joins the pocket to the band.

- It runs from the pocket to the nearest part of the band where the
  clip's description allows attaching.
- It stays out of: the hand in its selected finger posture and the
  forearm, each with a skin clearance; the utensil's path; the screw, its
  knob and the room around the knob.
- It must not be thinner than a minimum cross-section anywhere. If
  clearing the hand leaves it thinner, or leaves pocket and band
  unconnected, the pose is refused.
- **On the arm.** A utensil on the back of the hand has to attach to the
  clip's long thin arm, which is the part that springs open to let the
  hand in. The bridge's footprint along the arm is limited so the arm
  still flexes, and the report warns that the clip will open less easily
  and that a strap is recommended. *(My call. The owner said the clip can
  hold a spoon on the back of the hand; this is how the generator allows
  it.)*
- The report gives the distance from the band to the handle seat. A long
  bridge twists the clip harder on the hand; the holding check will need
  this number.

### 5.7 Checks at the pose

The holder is built at exactly the pose given. It is never moved to make
it buildable.

Refusals, each with a one-sentence reason that names what is in the way
and by how much:

| Refused when | Reason given |
|---|---|
| The pocket wall between utensil and skin would be thinner than the minimum | No room for the pocket between the utensil and the hand |
| Clearing the utensil's path leaves the band thinner than the minimum, or cuts it in two | The utensil passes through the clip's band |
| The screw fits on neither broad face | The screw cannot be reached |
| The bridge is too thin or cannot connect | No solid path from the clip to the pocket |
| The result is not one closed solid | An internal fault, reported as an error and not as a property of the pose |

Warnings, which do not block: the band is thin after scaling; the band
overlaps the model hand by more than a few millimetres; the bridge
attaches to the arm; the bridge is long.

How near the hand the holder may come *(my calls)*:

- The band is allowed to touch the hand.
- The pocket and the bridge keep the skin clearance from the hand,
  **except where the band lies between them and the hand.** There they
  sit on the band and merge into it, and the band's material counts
  toward the minimum wall. A pocket lying on the palm plate therefore
  needs no wall of its own on that side.
- The band is taken as it is in the file, at the typed scale. It is not
  bent open onto the skin. If the band overlaps the model hand, a real
  clip would spring open by about that much, and anything fused to the
  arm would move with it. The overlap is given as a number, and for a
  holder attached to the arm the warning says the utensil may sit that
  far from the scored pose. Raising the scale factor removes it.

### 5.8 Replay check

Level 1 solved its movements with the utensil alone. The holder adds a
pocket, a knob and a bridge that could hit the dish rim, the table or the
face.

- For a pose that has a solved result, every tested food position's
  movement is replayed with the holder attached to the hand.
- Checked along the whole movement, with level 1's margin: the holder
  against the dish rim, the dish floor, the table, the trunk, the head,
  the upper arm and the forearm. The head is checked in every phase,
  because the holder never goes into the mouth.
- For this check the holder is a set of simple convex pieces that contain
  the real shape. The check therefore errs toward reporting a hit.
- The result is **clear**, or **hits**, naming what is hit, the dish and
  food position, the phase, and how deep.
- A hit does not block the download. It is shown at the top of the holder
  report and beside the button in the interface. *(My call: the stand-in
  shapes overstate, so a hit is a warning to look at, not a verdict.)*
- A pose typed by hand with no solved movement gets the checks of section
  5.7 only, and the report says the replay was not done.
- The report gives the holder's mass and says the movement was solved
  without that weight.

No solving happens here. The solver and the search are untouched; the
model gains an optional holder shape that only this check and the 3D view
use.

### 5.9 Output

For one pose:

- `holder.stl`: band, bridge and pocket as one closed solid, millimetres.
- `screw.stl`.
- `pocket-test.stl`: the pocket and its threaded boss alone, to check the
  utensil and screw fit in a few minutes before printing a whole holder.
  *(My call.)*
- A holder report: the pose, clip, utensil, scale factor and settings;
  the fit numbers; mass; every warning; the replay result; and the notice
  that nothing here is checked for strength and that this is not a
  medical device.

In the interface these download as one archive, as the reference file does
today. The reference file stays.

### 5.10 Interface and command line

Interface, added to what exists *(my calls)*:

- **Setup panel, new "Holder" group:** clip (the example band, or an
  uploaded STL with its description), scale factor with its fit numbers,
  closed end side, position toward the fingers, and the pocket and screw
  settings.
- **3D view:** the band is drawn on the hand as soon as a clip is chosen,
  and follows the scale factor and placement as they are typed. After
  generating, the whole holder is drawn on the hand, in playback too.
- **Results:** a "Generate holder" button beside "Export reference file",
  for the watched pose. It shows the outcome: built with any warnings and
  the replay result, or refused with the reason. Then a download.

Command line: one new command that takes a pose (typed, or by label from
a saved result), the clip and the settings, and writes the files to a
folder. With a saved result it runs the replay check.

### 5.11 The utensil for the tests

The owner prints the example spoon and eats with that in the print test
and the worn test. *(Owner's decision.)* Real cutlery from a scanned or
modelled STL comes later (section 12).

- The example spoon is already a closed solid (about 5 cm³, 178 mm long,
  with a flat 8 × 2.5 mm handle) and is printed from the file level 1
  uses, so the poses level 1 scored apply to it unchanged.
- The print test (check 10) also reports whether the printed spoon is
  stiff enough to eat with and for the screw to press on. If it is not, a
  sturdier spoon is added as a new example utensil and the test poses are
  scored again with it. The existing example files stay as they are,
  because level 1's recorded results use them. *(My call.)*
- The report for a printed utensil says that printed plastic is not
  food-safe by default and that this is a test, not everyday cutlery.
  *(My call.)*

### 5.12 The example band and the owner's clip

- The project ships **its own simple example band**, built by a script
  from numbers as the example utensils are: a plate, a closed end, a thin
  arm and two strap slots. Tests and the README's first example use it.
  *(My call.)*
- The owner's two clips in `models/` each get a description file there.
  They stay out of the repository until their licence is checked. If the
  licence allows redistribution they move into the package and become the
  default.

## 6. Settings

All typed, all with defaults marked "estimate" unless a source is found.

| Setting | Default to start from |
|---|---|
| Scale factor | hand length ÷ the clip's stated hand length |
| Closed end | thumb side |
| Band position toward fingers | clear of the thumb's base |
| Pocket clearance | 0.3 mm |
| Wall thickness, also the minimum wall | 2.4 mm |
| Pocket depth | handle seat's distance from the free end + 15 mm |
| Screw diameter and pitch | 10 mm, 2.5 mm |
| Thread clearance | 0.3 mm |
| Room around the knob | 10 mm |
| Skin clearance | 2 mm |
| Minimum bridge cross-section | 40 mm² |
| Bridge footprint limit on the arm | 25 mm |
| Print density, for the mass | 1.24 g/cm³ (PLA, solid) |

## 7. Decisions made by the owner

- The handle is the palm clip in `models/`, without its utensil holder.
- The connector is adapted to the pose level 1 selected.
- Level 2 produces the connector as a printable shape.
- Fused: one solid per pose and utensil.
- A new pocket made from the utensil's own shape.
- A pocket with a screw.
- The clip's scale factor is an input in the interface.
- The clip can hold a utensil on the back of the hand.
- Build the generator before the holding check, on level 1 as it stands.
- The print and worn tests start with the printed example spoon.
- The clip is recorded as suiting level 1's default hand.

## 8. Calls I made, for the owner to check

- Solid mesh operations with the libraries already installed.
- Clip description file, and cutting the utensil holder away by marked
  regions.
- The band is scaled in all three directions; the pocket and screw are
  never scaled.
- Scale factor prefilled from hand length; limits 0.5 to 2.0; fit shown in
  numbers.
- Band placement: plate on the palm, closed end on the thumb side by
  default with a setting for the other side, a typed position toward the
  fingers.
- The band is never refused for overlapping the model hand.
- Pocket and bridge may sit on the band, whose material then counts as
  their wall; elsewhere they keep the skin clearance.
- The band is used as it is in the file and is not bent open onto the
  skin; the overlap is reported, with a pose warning for holders attached
  to the arm.
- If the checkpoint's pose A cannot be built, acceptance moves to another
  short-listed pose and no default is tuned.
- The exact wall opposite the screw.
- A closed pocket end as the depth stop.
- A printed screw with a large knob, on the broad face away from the hand.
- Clearing the utensil's path through the band when enough band remains.
- The bridge may attach to the arm, with a limited footprint and a
  warning.
- The refusals and warnings of section 5.7.
- The replay check, its convex stand-in, and that a hit warns and does not
  block.
- Holder mass reported but not solved with.
- The pocket test piece.
- The example band shipped with the project.
- A sturdier example spoon as a new utensil if the printed one is too
  weak, and the food-safety notice.
- The settings and their starting defaults in section 6.
- The acceptance checks in section 9.

## 9. Acceptance

1. **The owner's clips load.** Both files in `models/` become closed
   solids, lose their utensil holder, scale by a typed factor, and are
   drawn on the hand in the interface.
2. **A holder is built.** For the example spoon and the example fork, at
   pose A of level 1's owner checkpoint (60.0, 36.5, 37.7, 67.1, −49.7,
   −23.7), the generator returns one closed solid that a slicer opens
   without repair. Pose A puts the handle's free end about 4 mm from the
   palm skin, so it builds only if the palm plate lies under the pocket.
   If pose A is refused at the default settings, the refusal and its
   reason are recorded, no default is tuned to make it pass, and this
   check is run on the best-ranked short-listed pose that does build.
3. **The utensil is at the pose.** Measured on the generated shape: the
   utensil at the pose does not intersect the holder, touches the exact
   wall, has the clearance on the other sides, and can be drawn straight
   out along its handle without intersecting anything.
4. **Honest refusal.** A pose with the handle on the skin, one with the
   utensil through the band, and one where the screw cannot be reached
   are each refused with their own reason and produce no file.
5. **Back of the hand.** A pose that puts the utensil behind the hand
   builds, attaches to the arm, and carries the warning.
6. **Replay.** A pose whose holder is known to pass through the dish rim
   is reported as a hit with the dish, position, phase and depth. The
   checkpoint's pose A is reported clear or as a hit, whichever it is,
   and the report is checked against the 3D playback by eye.
7. **Left arm.** The left-arm holder is the mirror image of the right-arm
   one, with a right-handed thread.
8. **Repeatable.** The same input gives the same report and the same
   shape.
9. **Whole flow on screen.** Without the command line the owner can pick a
   clip, type a scale factor and see the band change, watch a pose,
   generate its holder, see it in playback, and download the files.
10. **Print test.** The owner prints the example spoon, the pocket test
    piece and the screw. The spoon goes in and the screw holds it against
    a pull by hand. The owner also says whether the printed spoon is stiff
    enough to eat with.
    Work pauses for this report; clearance defaults are corrected from it.
11. **Worn test.** The owner prints holders for two poses level 1 ranks
    far apart, wears each with a wrist brace, eats, and reports whether
    what they felt matches the ranking. This completes level 1's owner
    checkpoint. It is a stand-in and not evidence for a person with the
    condition.

## 10. Suggested build order

1. Clip loading, repair, cutting and scaling, on the example band and on
   the owner's two files. This is the riskiest step, because the owner's
   files are not closed solids; it comes first so that a failure is known
   early. Check 1 (without the interface).
2. Band placement on the hand and the fit numbers.
3. Pocket from the utensil, and the test piece. Check 3.
4. Screw, boss and thread. Then the print test, check 10.
5. Bridge, assembly and the checks at the pose. Checks 2, 4, 5, 7, 8.
6. Replay check. Check 6.
7. Output files and the command line.
8. Interface. Check 9. Then the worn test, check 11.

## 11. Left to the builder

- The clip description file's format, and how regions and attachment
  areas are written in it.
- How the clip mesh is repaired.
- How the cavity is computed from the handle so that it never narrows
  toward its mouth, and how the handle's broad faces are found.
- The thread's profile, the knob's shape, and the boss.
- How the bridge is shaped between its footprint and the pocket, and how
  its thinnest cross-section is measured.
- How the holder is split into convex pieces for the replay check.
- The default for the band's position toward the fingers.
- The thresholds for the warnings.
- The command's name and options, the report's format, and how the
  interface shows progress while generating.
- Rounding of edges that touch skin, if it can be done cheaply.

## 12. Later

### The holding check

Not designed. Where the conversation stands:

- Level 1 records the force and twisting load at the palm through the
  bite; the saved results carry them.
- With a rigid, fused connector the question is whether the clip slides or
  twists on the hand under those loads, and where it presses.
- The owner raised a hook-and-loop strap across the clip's open end. I
  proposed that the check report, for each pose, the smallest strap
  tension that keeps the clip in place, how far it shifts at that tension,
  and roughly where and how hard it presses, with zero tension standing
  for no strap.
- Known limit: skin is soft and the hand model is rigid and rough, so
  pressure numbers would be coarse.

### Changes to level 1's search

- A second stretch of the "out of palm" range behind the hand, skipping
  the stretch inside it.
- The band, pocket and bridge as shapes the search rejects poses with and
  the solver keeps clear of the dish and body, and the holder's weight in
  the loads.
- Both make the search larger, and it already takes about two hours
  against a quarter-hour target. They wait until it is faster.

### Other

Real cutlery from a scanned or modelled STL, with a pocket that copes
with a curved, tapering handle; separate length and gap factors; a
swappable connector; the clip's
existing slot as an alternative to the pocket; a strap generated with the
holder; smooth blends; STEP output.
