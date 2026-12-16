# Assistive Tool Designer: design

Date: 2026-12-15
Status: superseded by `2026-12-16-eating-movement-simulation-design.md`

## 1. Intent

Many people cannot use everyday objects because the object demands a pinch,
a firm grip or two steady hands: a charging plug, a toothbrush, a glass, a
cupboard handle. Printable adaptations for these exist (Rehab-Lab,
Printables, Makers Making Change), but each is a fixed design for one object
and an average hand.

This project is a web application that designs a 3D-printable adaptation for
one specific object and one specific person. A helper captures the object,
describes what the person is trying to do, and receives a printable part
that fits both the object and the person's hand, together with the reasons
it was chosen and the results of a set of sanity checks.

It is a personal project, built because it is interesting and useful. There
is no paper, client or deadline behind it.

### Who it serves

People with fine motor limits: weak pinch, limited finger movement, tremor,
arthritis, hand weakness, hemiplegia, parkinsonism.

### Who operates it

Usually a helper (family member, carer, maker), not the person the tool is
for. The helper films the object, types the description, runs the printer
and reports how the printed tool worked.

### What success means

The person completes the task with the printed tool. Checks inside the
software only show that a design is sane. They never count as success.

## 2. Goals, non-goals, anti-goals

### Goals for the first version

- Take an object (scan or typed measurements), a person profile and a task
  description, and produce a printable rigid part that holds the object and
  gives the person a way to use it without pinching.
- Choose the kind of help per person and object, not only the size.
- Tolerate rough measurements by preferring self-seating and adjustable
  holds.
- Run sanity checks on every design and show their results plainly.
- Remember each person, so a second tool needs only the new object and one
  sentence about the task.
- Take feedback after a print and produce a revised design.
- Work end to end for three target cases (section 9).

### Non-goals for the first version

- Flexible filament parts (TPU bands, soft cuffs).
- Mechanisms with moving parts, such as the lever frame for a nail clipper.
- Understanding a video of the person attempting the task. Text first; video
  is a later, second way to fill in the same answers.
- Blocks written by the AI. The structure must allow them later (section 5.4).
- Simulation of a human hand or of the task being performed.
- Accounts, multiple users, cloud hosting.

### Anti-goals

These would make the project a failure even if it technically works:

- A design shown as fine when a check failed or could not run.
- A part that needs millimetre-exact capture to work at all, when an
  adjustable or self-seating hold was possible.
- A flow that asks the helper for careful measuring as the normal path.
- Any claim that the output is a medical device or replaces an occupational
  therapist.

## 3. Constraints

- Rigid filament only (PLA, PETG).
- Fully printed by default. Bought hardware (metal screw and nut, Velcro
  strap, cable ties) is an optional setting, off by default. *(My call; the
  owner did not answer this.)*
- Ordinary desktop filament printer. Bed size, nozzle size and a hole
  tolerance offset are settings. *(My call.)*
- Runs on the owner's Linux workstation: RTX 5070 Ti 16 GB, 59 GB RAM,
  24 cores. `uv`, `conda`, `node` and `npm` are installed. System Python is
  3.14, which CAD and ML packages may not support yet, so use a managed
  environment with a suitable version.
- Reconstruction may take a few minutes. That is acceptable.
- The person profile is health-related and stays in local files.

## 4. Approaches considered

**A. The AI writes each design from scratch.** A language model writes CAD
code for the whole tool for every request, and check failures are fed back
for another attempt. Nothing limits what it can make, including mechanisms.
But current models reason poorly about 3D space around a scanned shape, so
many results would not fit or would be weak, it is slow, and it is hard to
trust for something a person leans on.

**B. A library of hand-written building blocks that the AI selects and
sizes.** Adjustable pieces are written once: holds for the object, pieces
for the body, connectors. The model chooses the strategy and the pieces;
ordinary code builds the shape. Dependable, fast, easy to check because
every dimension is known. Limited to what the library allows; no mechanisms
at first.

**C. B as backbone with A as an escape hatch.** When no combination suits,
the model writes a new block that follows the same contract as the
hand-written ones and passes the same checks. Reliable in common cases and
able to grow, but the most work, and only worth it once B is solid.

**Chosen by the owner: B first, shaped so C can be added later.** Five of
the six example tools collected during the design conversation are a hold
joined to a body piece, so B covers them. The block contract in section 5.4
is what keeps C open.

## 5. How it works

### 5.1 Flow

```
1 Person      2 Object           3 Task            4 Proposal           5 Print
pick or       upload video or    free text,        3D view of tool on   download
create     →  photos with     →  then follow-up →  object, check     →  files and
profile       marker → shape     questions         results, reasons     settings
              and sizes                            adjust / redo            │
                                                                            ▼
              6 Feedback: "too tight", "slips" → revised design, profile updated
```

### 5.2 Parts of the system

| Part | Does | Depends on |
|---|---|---|
| Capture | Turns video or photos plus a size reference into a mesh and a set of measurements for the object | GPU |
| Person profile | Stores hand sizes, abilities and what worked before | local files |
| Interview | Turns the task text into the answers the chooser needs, asking follow-ups | language model |
| Chooser | Produces a design recipe from measurements, profile and task | language model, block descriptions |
| Block library | Adjustable pieces as code | CAD library |
| Builder | Turns a recipe into solid parts | block library |
| Checks | Judges a built design: fit, hand clearance, printability, strength | builder output, object mesh |
| Test pieces | Makes small fit samples when a measurement is uncertain | block library |
| Feedback | Turns a report on a printed tool into a revised recipe and profile updates | chooser |
| Web app | The browser interface and the server behind it | all of the above |

Each part must be usable and testable without the others. In particular the
builder and checks must run from a hand-written recipe and typed
measurements, with no scan and no language model.

### 5.3 Capture

Input: a short video or a set of photos of the object with a known-size
reference in view, uploaded from a phone or the workstation.

Output:

- a mesh of the object in millimetres, for display and collision checks
- **measurements of the grip region**: the part of the object the hold
  attaches to. This is an axis plus cross-sections at several stations
  along it (outline, width, depth or diameter), and the region's length.
  For a cup this captures the taper; for a handle, its width and thickness.
- a confidence level per measurement

Rules:

- **The scan is never cut directly into the part.** Scans are noisy. Clean
  measurements drive clean parametric shapes.
- **A size reference is required.** Reconstruction models guess absolute
  scale badly (errors of 20–42% were reported in one evaluation). The
  reference fixes scale. My recommendation is a printed marker sheet the
  object stands on, which also gives the table plane and the vertical; for
  fixed objects such as a door handle, a marker card taped beside it.
- **Every measurement is shown to the helper and can be corrected** by
  typing a ruler reading. Typed measurements with no scan at all must be a
  complete path through the application.
- **Glass and shiny metal reconstruct poorly.** The system must detect low
  confidence and say so. Fallbacks, in order: a silhouette-based shape for
  objects that are round about an axis, typed measurements, test pieces.
- The grip region is proposed by the system and can be changed by the
  helper in the 3D view.

Reconstruction sits behind an interface so the method can be replaced.

### 5.4 Block library

A block is a Python function using the build123d CAD library: sizes in,
solid out. Blocks are code and not mesh files, because resizing must keep
wall thickness and edge rounding constant while openings change.

Every block carries a description record beside its code:

- name, purpose and family (hold, body piece, connector, fastener)
- adjustable sizes with units, limits and defaults
- which sizes are computed from measurements and which are free choices
- named attachment frames where it joins other blocks
- which abilities and object shapes it suits and does not suit
- its insertion direction (how the object goes in, or how the hand does)
- its critical section for the strength check and its preferred print
  orientation

**This record is the contract.** The chooser reads only the records. The
builder calls only the function. A block written later by an AI fills in
the same record and goes through the same checks, which is how approach C
is added without reworking B.

Blocks for the first version:

| Family | Block | Used for |
|---|---|---|
| Hold | Tapered socket | cups and glasses; self-seating |
| Hold | Oversized socket with large screw | handles of cutlery, toothbrush, pen |
| Hold | Open channel with retaining lips | cable plugs and other small flat objects |
| Body | Pair of large loop handles | two-handed or whole-hand lifting |
| Body | Rigid palm clip | holding a tool with no grip at all |
| Body | Finger rings | hooking fingers through to push and pull |
| Connector | Direct join with rounded blend | hold touching body piece |
| Connector | Offset arm | hold set away from or angled to the body piece |
| Fastener | Printed screw with large wing knob | the screw socket; coarse thread, 8 mm or larger |

Order of preference for holds: self-seating first, adjustable second, exact
fit with test pieces last.

**Reference shapes.** These come from the example tools the owner showed
during the design conversation. They fix the intent; exact geometry is the
builder's.

- *Tapered socket with loop handles* (cup example): a conical sleeve around
  the lower part of the glass, open at the top, with a cut-out on one side
  so the glass can be seen and lifted out. Two large D-shaped loops stand
  out on opposite sides, each big enough for four fingers or the whole hand
  to pass through. The cup rim stays clear for drinking.
- *Rigid palm clip* (CEAPAT utensil clip example,
  `rehab-lab.org`): a flat base plate that lies across the palm and a long
  curved arm that passes over the back of the hand, joined at one end to
  form a C that is open at the other. The hand slides in sideways. The gap
  is set from palm thickness and the length from knuckle width. It stays on
  through the spring of the long thin arm and a slight inward curl at its
  free end, so it tolerates the 3–5 mm accuracy of hand measurements. The
  hold sits at the joined end, where the thumb side of the hand is.
- *Oversized socket with screw* (same example): a short upright tube at the
  end of the palm clip. The handle drops in and a large-headed screw through
  the tube wall presses it against the opposite side. The inside face
  opposite the screw is V-shaped so round and flat handles both centre.
- *Finger rings* (cable example, `printables.com` model 1886478 family):
  two rings side by side with the hold between them, ring openings facing
  the same way as the plug axis, so index and middle finger hook through and
  the hand pushes or pulls along the plug's direction of travel.
- *Open channel with retaining lips* (same example): a U-shaped trough the
  plug body presses into from the side, with small lips that keep it in and
  an end stop behind the plug body that carries the pushing force. The
  metal connector tip and the cable both stay clear.

**Which combinations are allowed.** Each block record lists the blocks it is
proven to join with. The chooser may only pick listed combinations and the
builder rejects any other with a clear message. The first version must
prove three combinations by printing (section 9). More may be listed once
the builder has built and checked them, but general any-with-any joining is
not required. *(My call.)*

A forearm hook for fixed handles and strap slots are natural next blocks
but are not required for the first version.

### 5.5 Chooser and recipe

The chooser is a language model (Claude through the Anthropic API, model
name in configuration) given:

- the task text and interview answers
- the person profile, without the person's name
- the object measurements, and rendered views of the scan
- the block description records
- printer settings and whether bought hardware is allowed

It returns a **design recipe**: structured data, not geometry.

- the strategy and a plain-language reason for it
- the hold, body piece, connector and any fastener, by block name
- the free-choice sizes for each
- how the pieces are placed relative to the grip region and to each other
- anything it is unsure of

Rules:

- **Sizes that follow from measurements are computed by code**, not chosen
  by the model: socket diameters from the cross-sections plus clearance,
  ring openings from finger width plus clearance, and so on. The model
  chooses among options and sets only the sizes marked as free choices.
- The recipe is validated against the block records before building. An
  invalid recipe goes back to the model with the reason.
- After building, failed checks go back to the model for revision, up to a
  fixed number of rounds. If checks still fail, the design is shown as
  failed with the reasons, never hidden or passed.
- The helper can edit any size in the recipe directly, and the design
  rebuilds and rechecks without calling the model.

### 5.6 Interview and profile

The helper writes what the person is trying to do and what goes wrong. The
system then asks only the follow-up questions whose answers it lacks, for
example: which hand, can it close into a fist, can the fingers hook, is
there tremor, is the other hand available to steady the object, can the
person put the tool on unaided.

A profile per person stores:

- hand measurements, good to about 3–5 mm: width across the knuckles, palm
  thickness, finger width, wrist or forearm width. From a reference photo
  or typed.
- abilities, from the interview answers
- history: tools made, feedback given, and corrections learned (for example
  "needs 3 mm more ring clearance")

Printer settings are stored separately, including a tolerance offset
learned from test pieces and feedback.

### 5.7 Checks

Every design gets every applicable check. Each result is pass, warning or
fail, with one sentence the helper can understand.

1. **Valid solid.** Each part is a single closed body.
2. **Fits the object.** With the object seated, the part does not intersect
   the scanned mesh beyond tolerance, clearance is within the block's
   range, and the object can travel along the insertion direction to its
   seat without collision.
3. **Fits the body.** Every opening meant for the hand is at least the
   profile dimension plus clearance. A simple hand stand-in built from the
   profile sizes passes through.
4. **Printable.** Fits the bed, walls meet the minimum for the nozzle,
   overhangs in the chosen orientation are within limits, and there is
   enough flat area on the bed. Reports the orientation.
5. **Strong enough.** A hand calculation of bending stress at each block's
   critical section under a stated load with a safety factor, taking layer
   direction into account. The load comes from the object (a full glass)
   or is entered. No finite-element analysis in the first version.
6. **Kind to skin.** Edges that touch the body are rounded to a minimum
   radius.

A check that cannot run, for example fit against a missing or poor scan,
reports "not checked" with the reason. It never reports a pass.

### 5.8 Test pieces

When a measurement is uncertain and the hold needs it, the system offers a
fit sample: a thin slice of the hold in a few sizes around the estimate.
The helper prints it in minutes, tries it on the object and reports which
fits. That confirms the measurement and updates the printer offset.

### 5.9 Feedback

After printing, the helper reports the outcome: works; too tight or loose
on the object; too tight or loose on the hand; slips; broke, and where;
uncomfortable, and where; cannot be put on unaided; plus free text. The
chooser revises the recipe. Corrections that are about the person go into
the profile and those about the printer into the printer settings.

### 5.10 Output

- STEP file, editable in other CAD tools
- 3MF or STL for the slicer
- a print sheet: orientation, material, suggested settings, bought parts
  if any, assembly steps, and warnings

Warnings the print sheet must carry where relevant: not a medical device;
PLA softens near 60 °C, so use PETG for hot drinks; printed parts are hard
to clean, which matters for anything used with food or in the mouth.

### 5.11 Web app

- Runs on the workstation, with a Python server and a browser front end
  that has a 3D viewer.
- Reachable on the local network so a phone can upload video straight to
  it. No accounts or login. *(My call.)*
- Long steps such as reconstruction run in the background with visible
  progress.
- Projects, profiles and settings are stored as local files.
- Interface language: English. *(My call.)*

## 6. Data and privacy

Kept locally: person profiles including names, scans, designs, feedback.

Sent to the language-model service: task text, interview answers and
abilities without the name, object measurements, rendered views of the
object. This is health-related information about an unnamed person, and the
application must tell the helper so at first use. *(My call on the
wording and timing of that notice.)*

## 7. Decisions made by the owner

- People served, and success defined as the real task being done.
- A helper usually operates the software.
- Simulation is a sanity check only.
- Reconstruction from video or photos with a reference; longer running time
  is acceptable.
- Tapered holds can seat higher or lower to absorb error.
- Small test pieces when shape is uncertain.
- Adjustable holds with a larger screw in place of exact shape.
- Text description first; video of the attempt later.
- Hand measurements need not be accurate; remember the person.
- Rigid filament only for now.
- Web interface.
- Approach B first, shaped so C can be added.

## 8. Calls I made, for the owner to check

- Fully printed by default; bought hardware as an optional setting.
- Generic desktop printer with bed size, nozzle and offset as settings.
- The six checks in 5.7, with a hand-calculated strength check and no
  finite-element analysis or physics simulation.
- build123d as the CAD library, over OpenSCAD (no STEP export, poor edge
  rounding, outside Python).
- Sizes that follow from measurements are computed by code; the model only
  chooses among options and sets free-choice sizes.
- Claude through the Anthropic API as the chooser; reconstruction runs
  locally on the GPU.
- The profile stores abilities and history as well as hand sizes.
- The three target cases and the first block list.
- First-version acceptance without a person with a motor limit (section 9).
- Scan fallbacks count toward acceptance (section 9).
- Only listed block combinations are allowed; three must be proven
  (section 5.4).
- The reference shapes in section 5.4 are my reading of the example photos.
- Local network access with no login; English interface.
- Marker sheet as the recommended size reference.

## 9. Acceptance for the first version

Three target cases, each run end to end from capture to a printed part:

1. **Handle** (cutlery or toothbrush): palm clip with screw socket.
2. **Cup**: tapered socket with two loop handles.
3. **Charging cable**: channel hold with finger rings.

For each case:

- the printed part fits the object by the first or second print, counting a
  test piece as a print
- all checks ran and their results matched what happened in the hand
- the task can be done using only the movements the profile allows. With no
  test user who has a motor limit, the tester imitates the limit, for
  example keeping the fist closed for a no-pinch profile. This is a stand-in
  and not evidence that it works for a real person.

One feedback round ("too tight") must produce a visibly corrected design.

**What "capture" must achieve.** *(My call.)* The fallbacks count. The scan
path must produce usable measurements, unaided, for at least one target,
expected to be the handle. For the others it is enough that the system
either measures well or correctly reports low confidence and leads the
helper to typed measurements or a test piece. The plug channel is expected
to need typed measurements or a test piece, since its fit is finer than a
scan delivers. A scan that is confidently wrong is a failure.

**Who prints.** The owner prints and tries every part. Each print-and-try
step in the plan is a checkpoint where work pauses for the owner's report.

## 10. Suggested build order

Each stage is usable by itself, and the riskiest part, the scan, comes after
the core is proven with typed measurements.

1. Block library, recipe format, builder and checks, driven by hand-written
   recipes and typed measurements. Print the three target tools.
2. Interview, profile and chooser. The recipe now comes from the model.
3. Web app around stages 1 and 2, with typed measurements.
4. Capture: reconstruction, measurement extraction, grip region selection.
5. Test pieces and the feedback loop.

## 11. Left to the builder

- Which reconstruction method to use first. A short spike should compare a
  learned multi-view model (the VGGT, MASt3R or MapAnything family) with a
  marker-based silhouette method on the three target objects, since the
  glass and the small plug are hard cases.
- How measurements are extracted from the mesh.
- Web framework, front-end library, 3D viewer, background job mechanism,
  on-disk layout.
- Exact recipe and block-record schemas, within section 5.4 and 5.5.
- How blocks are joined in build123d.
- Clearance values, minimum wall, minimum edge radius, safety factor,
  thread form for the printed screw. Start from common printing practice
  and tune with test prints.
- Number of revision rounds between checks and chooser.
- Which Claude model to use and how the prompts are structured.
- How hand sizes are read from a reference photo, or whether the first
  version only accepts typed values.

## 12. Later

Flexible parts; forearm hook and strap blocks; video of the attempt;
AI-written blocks (approach C); mechanisms; finite-element strength
checks; sharing designs back to open repositories.
