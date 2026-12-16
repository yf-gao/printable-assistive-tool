# Eating movement simulation: design

Date: 2026-12-16
Status: draft, awaiting approval
Supersedes: `2026-12-15-assistive-tool-designer-design.md`

## 1. Intent

A printed holder such as a palm clip lets a person with little or no grip
use a spoon or fork. It does this by fixing the utensil at one position and
angle relative to the palm. A healthy hand keeps adjusting that angle with
the fingers and wrist during a bite. With the utensil fixed, and more so
with a limited wrist, the adjustment moves to the elbow, shoulder and
trunk: the elbow lifts and the body leans. That is uncomfortable, and it is
very hard to judge by looking at a design.

This project is an open-source tool that simulates a seated person eating
with a utensil held at a fixed pose relative to the palm, and reports how
much the arm and trunk have to move. Its purpose is to tell which utensil
pose is more comfortable for a given physical limit before anything is
printed.

It is an open-source project, not a paper. It is not a medical device.

### Who uses it

Someone designing a holder: the owner first, then makers and therapists who
find the project. They bring a utensil as an STL file and model the holder
in their own CAD tool.

### Who it is for in the end

People who eat with a holder because of arthritis, a fixed or limited
wrist, weak grasp or similar limits. The first version has no real person
behind it. It works from typical conditions taken from the literature, with
every number adjustable.

### What success means

The tool's ordering of poses agrees with what a person feels. In the first
version this can only be checked against published measurements and against
the owner imitating a limit with a wrist brace. Both are stand-ins. The
project must say so wherever it shows a result.

## 2. Goals, non-goals, anti-goals

### Goals for the first version

- Load a spoon or fork as an STL file with a short description file.
- Model a seated upper body whose size and physical limits are adjustable.
- Simulate one bite as one continuous movement, with a real scoop, from
  the dish to the mouth and back, with the utensil fixed to the palm at a
  given pose.
- Say plainly whether the bite can be completed, and if not, why.
- Report a small set of named measures of arm and trunk movement.
- Test each pose over a spread of food positions, not one, on a plate, a
  bowl or both.
- Offer a graphical interface in which settings are ticked on and off,
  values are typed, and solved movements are watched and compared.
- Search the possible poses and return a short list of good ones that
  trade off differently.
- Export a chosen pose as a reference file the designer can model a holder
  around.
- Ship condition presets whose numbers each name their source.
- Install with one command and be usable by a stranger from the README.

### Non-goals for the first version

- **Level 2, the holding simulation** (contact, friction, pressure on the
  hand). The owner is still thinking about it. Section 12 records where
  the discussion stands.
- Holder STL files. Level 1 does not use the holder at all.
- Cups and cup holders.
- Simulated muscles, and controllers that learn by trial and error.
- Moving fingers. The hand is one rigid shape.
- Tremor, momentum and other effects of fast movement.
- Resting the elbow or forearm on the table. Real people with a weak
  shoulder do this, so the first version overstates their shoulder
  effort. Reports for strength-limited conditions say so. *(My call.)*
- Generating or modifying holder geometry.
- Fitting the model to a measured real person.
- Object scanning, language-model design chooser, interview. These were
  in the superseded design and are dropped.
- Accounts, hosting on the internet, several users at once. The
  interface runs on the user's own machine.
- Chewing, swallowing, two-handed eating.

### Anti-goals

These would make the project a failure even if it technically works:

- A bite that cannot be completed shown as merely a low score.
- A solver failure reported as a property of the design. "No movement
  found" must be distinguishable from a crash, and must say how hard the
  solver tried.
- One combined number presented as the verdict on a pose.
- A preset number presented as a literature value when it is an estimate.
- Different results from the same input on different runs.
- Any claim that the results are validated on people with the conditions
  modelled, or that the tool replaces an occupational therapist.

## 3. Constraints

- Utensils are STL files. *(Owner's decision.)*
- No simulated muscles. Joints are driven directly, each with a range and
  a strength limit. *(Owner's decision.)*
- The optimiser is CasADi with IPOPT. *(Owner's decision.)* CasADi is
  LGPL-3.0 and IPOPT is EPL-2.0. Both are installed as dependencies and
  used unmodified, which an Apache-2.0 project may do; neither is copied
  into the repository.
- Open source. Proposed licence: Apache-2.0, which matches MuJoCo.
  *(My call; the owner has not confirmed the licence.)*
- Anything borrowed (body model, example utensils) must have a licence
  that allows redistribution under the project's licence. This is checked
  before it is added.
- Linux is the tested platform for the first version. Nothing should be
  done that prevents Windows or macOS, but they are not tested.
  Installation is from the repository; publishing a package comes later.
  *(My call.)*
- Runs on an ordinary Linux workstation without a GPU. The owner's machine
  has system Python 3.14, which simulation packages may not support yet,
  so use a managed environment (`uv`) with a suitable version.
- No personal data. Conditions are generic.

## 4. Approaches considered

**A. Optimisation in one physics engine.** The bite is defined by what the
utensil must do. A solver finds the joint movement that does it at the
lowest discomfort inside the condition's joint limits. A bite solves in
seconds, so hundreds of poses can be searched in minutes, and the same
input always gives the same answer. It assumes the person moves in the
most comfortable way open to them and that eating is slow enough to ignore
momentum. The engine is MuJoCo, chosen so that a later contact simulation
(level 2) can live in the same tool.

**B. A learned controller.** The simulated person learns to eat by trial
and error, as in User-in-the-Box and MyoSuite. It can discover strategies
nobody wrote down. But each condition and pose needs hours of training,
and a bad score may mean a badly trained controller instead of a bad
design. Its main advantage is driving muscles, which this project does not
model.

**C. The biomechanics toolchain (OpenSim).** The standard in the field,
with validated models and its own movement optimiser. Easier to defend in
a paper. It is slower and weak at contact, so level 2 would need a second
tool.

**Chosen: A.** I recommended it. The owner did not object, and said the
project is open source and not a paper, which removes C's main advantage.

### How the movement is solved

Within approach A, four ways of solving one bite were considered after
the owner asked for something better than checkpoints joined by straight
lines.

- **Smooth curves per joint,** with cost integrated along the movement
  and rules checked at many instants. Standard in digital human motion
  prediction. Few unknowns, smooth by construction. **Chosen.**
- **Many closely spaced postures,** as in robot arm planners such as
  TrajOpt and CHOMP. Workable, but several times more unknowns, and only
  as smooth as the cost makes it.
- **Direct collocation,** as in OpenSim Moco. Built for movements where
  momentum matters, which this project ignores. Two of its ideas are
  kept: integrating the cost, and refining the time step where a check
  fails.
- **Following the spoon's path one small step at a time.** Fast but
  short-sighted. It can get stuck at a joint limit that an earlier choice
  would have avoided and then wrongly report that no movement exists.

The owner also asked whether the spoon's path should be the curve being
solved for, in place of the joints. It should not, for the reasons in
section 5.8, but the task is written in terms of the spoon's path.

### Two levels

The owner split the simulation into two levels:

- **Level 1, movement.** The utensil is rigidly fixed to the palm. The
  question is how the arm and trunk must move. No holder is needed. This
  is the first version.
- **Level 2, holding.** Whether a given holder can keep the utensil in
  that pose under the loads of eating, and how it presses on the hand.
  Deferred (section 12).

Level 1 hands level 2 two things: the chosen pose, and the forces at the
hand through the bite. Level 1 must record those forces even though
nothing uses them yet.

## 5. How it works

### 5.1 Flow

```
utensil STL      pose             body + condition      bite        measures
+ description →  (6 numbers,   →  + scene            →  solver  →   per food
                 handle to palm)                                    position
                                                                         │
                                                                         ▼
       score one pose:  table, plots, 3D playback
       search:          short list of poses, reference file for the designer
```

All of this is driven from a graphical interface (section 5.13) and can
also be driven from a command line.

### 5.2 Parts

| Part | Does |
|---|---|
| Utensil | Loads an STL and its description file |
| Pose | Places the utensil relative to the palm; rejects poses that pass through the hand or forearm |
| Body | Seated upper body with adjustable size |
| Condition | A file of joint limits and strengths, layered onto the body |
| Scene | Chair, table, dish, mouth |
| Bite | What the utensil must do in each phase |
| Solver | Finds the joint movement for one bite, or reports that none was found |
| Measures | Turns a movement into the named measures |
| Food positions | Runs a pose over the chosen dishes and a spread of food positions |
| Search | Tries many poses and keeps a short list |
| Report | Table, plots, result file |
| Reference export | Writes a chosen pose as a file for the designer |
| Interface | Graphical setup, 3D view, playback and results in the browser; a small command line beside it |

Each part must be usable and testable without the ones after it. In
particular the body, condition and scene must be viewable with no bite,
one bite must be solvable with no search, and everything above the
interface must run and be tested without it.

### 5.3 Utensil and pose

Each utensil STL has a text file beside it giving:

- units
- **the handle seat**: a point on the handle and the handle's direction.
  This is what a holder grips.
- **the working end**: the centre of the spoon bowl or the fork's tine
  tips, and which way is up for it (the open side of the bowl; for a
  fork, the direction the tines press)
- mass, or material density to compute it

A **pose** is where the handle seat sits relative to the palm: three
offsets in millimetres and three angles in degrees, named in plain terms.
The pose is defined at the handle, not at the bowl, so the same pose can
be tested with a spoon and a fork, as a real holder would hold either.
*(My call.)*

The palm reference (its origin and directions on the hand) is fixed by the
project, documented with a picture, and drawn in the 3D view.

The 3D view shows the hand with the utensil at a typed pose so the user
can check it before running anything. To score an existing holder, the user
reads its pose off their CAD model and types it in. Reading a pose from a
holder STL belongs to level 2.

The first version ships one example spoon and one example fork with
description files. *(My call. The owner supplies them, or the builder
models simple ones.)*

### 5.4 Body

- Seated, pelvis fixed to the chair.
- Joints: trunk (forward lean, side lean, twist), neck, shoulder, elbow,
  forearm rotation, wrist (two directions).
- The hand is a rigid shape. Fingers do not move during a bite.
- The hand's fixed finger posture is selectable. The default is a relaxed
  hand with loosely curled fingers, which is how a hand sits in a palm
  clip. A gripping posture exists for the healthy reference check
  (section 9). A condition may set its own, for example fingers stuck
  curled. The palm, thumb and fingers all count when rejecting poses,
  because the posture decides which poses are physically possible.
  *(My call.)*
- The hand needs a realistic shape, not blocks, because the same shape
  goes into the reference file (section 5.12).
- Either arm can be chosen.
- Segment lengths and weights scale with stature and body weight using
  standard body-proportion tables.
- Each joint has a range, a strength limit in each direction, and a
  neutral angle.
- Simple collision shapes for the hand, forearm, upper arm, torso and
  head, and for the table and dish.

### 5.5 Conditions

A condition is a plain text file. Per joint it can set: a reduced range, a
lock at a fixed angle, a reduced strength limit, and the joint's weight
in the movement cost (section 5.8). No preset in the first version
changes the weights. It can also set the
hand's fixed finger posture (section 5.4).

Rules:

- Every number carries a source: a citation, or the word "estimate".
- Conditions can be combined. Later ones override earlier ones.
- Every value can be overridden in the interface, from the command line
  or in a personal file.

Presets for the first version:

| Preset | Changes |
|---|---|
| Healthy | Nothing. The reference. |
| Wrist fixed straight | Wrist locked at neutral |
| Wrist fixed at an angle | Wrist locked at a given angle |
| Limited wrist and forearm | Reduced wrist range and forearm rotation, as in arthritis of the wrist |
| Stiff elbow | Reduced elbow range |
| Limited shoulder | Reduced shoulder range |
| Weak shoulder | Reduced shoulder strength |

Finger arthritis and weak grasp change nothing at level 1, because the
fingers do not move and the utensil is fixed. They are level 2 conditions
and get no preset now.

### 5.6 Scene

Chair seat height, table height, distance from body to table edge, and
the dishes (section 5.10), each with a floor, a rim and a depth of food.
The mouth moves with the head. All adjustable,
with defaults from ordinary furniture sizes.

### 5.7 Bite

One bite is one continuous movement in four phases. Each phase is stated
as what the utensil's working end must do, at every instant of the phase
and not only at its ends.

1. **Load.**
   - *Spoon: a real scoop.* The owner asked for a real scoop in place of
     a single point in the food. The bowl enters the food tilted, travels
     through it along a stroke, levels out and lifts. There are two
     styles:
     - **Pitch scoop.** The tip dips by an entry angle, the bowl travels
       tip first along the handle direction, and the spoon pitches back
       to level by the end of the stroke.
     - **Roll scoop.** The spoon is rolled about its handle so one edge
       of the bowl leads, the bowl sweeps sideways, and the spoon rolls
       back to level by the end of the stroke. It may sweep to either
       side.
     The bowl's depth follows a smooth dip along the stroke: down to a
     set depth below the food surface, then up.
   - *Fork.* The tines descend along their own direction into the food,
     press with a stated force, and lift.
2. **Carry.** A loaded spoon's bowl stays level within a tolerance for
   the whole carry. A fork has a looser rule. The utensil carries the
   weight of the food.
3. **Enter the mouth.** The working end reaches the mouth, approaching
   from within a cone in front of the face.
4. **Return** to above the dish.

Rules:

- **The simulated person chooses the scoop style.** *(Owner's decision.)*
  The solver solves the pitch scoop and the roll scoop and keeps the
  cheaper movement, as a real person scoops whichever way is easier. The
  result says which style was used. The user can restrict a run to one
  style.
- **Constrain only what eating itself constrains.** Whatever a real eater
  is free to choose stays free for the solver: the compass direction of
  the stroke across the dish and where in the dish it starts, as long as
  the whole stroke stays inside the dish. Extra constraints would force
  movement that a person would not make and would make every pose look
  worse than it is.
- **The dish is a real obstacle.** It has a floor and a rim. The tip
  cannot dig through the floor and the handle must clear the rim, which
  is what makes a bowl harder than a plate.
- The food pushes back on the bowl during the stroke with a small drag
  force, which counts in the joint torques.
- The neck and trunk may move to bring the mouth toward the utensil. That
  movement is counted, not forbidden.
- Entry tilt, stroke length, depth, drag force, tolerances, press force,
  food weight and the duration of each phase are adjustable and carry a
  source or the word "estimate" like condition numbers. *(The scoop's
  shape and these numbers are my call, after the robot-feeding work in
  section 6.)*

### 5.8 Solver

For one pose, condition, scene and utensil, the solver finds how every
joint moves through the bite so that the bite's rules and the joint
limits hold, nothing collides, and a **movement cost** is as low as
possible.

How the movement is represented and solved. The owner asked for something
better than a few checkpoints joined by straight lines with cost counted
only at the checkpoints. *(The method below is my call, after the
literature in section 6.)*

- **Each joint follows a smooth curve over the whole bite,** set by a
  handful of control points. The optimiser moves the control points. This
  is the usual method in digital human motion prediction. A joint's range
  holds along the whole curve, not only at sampled instants.
- **The joints are the unknowns, not the spoon's path.** The body has
  more joints than the spoon has freedoms, and choosing between, say,
  more trunk lean and more shoulder lift is the comfort question itself.
  Range, strength and cost are per joint. A fixed wrist simply removes
  two unknowns, whereas it would make most spoon paths unreachable.
- **The task is written in terms of the spoon's path** (section 5.7), as
  rules the joint curves must satisfy. A few spoon-path choices are extra
  unknowns: the direction of the scoop across the dish and where it
  starts.
- **Cost is integrated along the whole movement,** not summed at a few
  points.
- **Rules hold along whole stretches.** The bowl is level at every
  instant of the carry, the scoop follows its path at every instant of
  the stroke, and collisions are checked along the whole movement.
- **The result is verified at a finer time step than the optimiser
  used.** If the finer check finds a rule broken, the time step is
  refined and the bite is solved again. Whether a movement counts as
  found is decided by this check, not by the optimiser's own report.
- **A quick solve at a few key instants comes first.** It gives the
  starting guess, and when no movement exists it gives the named reason.
- Both scoop styles are solved and the cheaper one is kept (section 5.7).

- Movement is treated as slow. Torques come from gravity, the food's
  drag on the spoon and the fork's press force. Momentum is ignored. Each
  phase has a fixed duration, which matters only for the smoothness cost
  and for playback.
- **A joint's strength limit is a hard limit.** A movement that needs
  more torque than a joint has is not allowed, the same as one that
  exceeds a joint's range. Below the limit, torque counts in the cost.
  This is what lets a weak-shoulder condition make a bite impossible
  instead of merely costly. *(My call.)*
- The arm does not rest on the table. The table is only an obstacle. See
  the non-goals.
- The movement cost is built as follows. *(Agreed with the owner after a
  look at the literature; sources in section 6.)*
  - **Posture.** Each joint has a U-shaped cost over its range: lowest
    near its neutral angle and rising steeply toward its limits. Angles
    are measured as a fraction of the joint's range, not in raw degrees.
    The range used is the condition's, so a joint with a reduced range
    becomes costly sooner.
  - **Joint weights.** Each joint's posture cost is multiplied by a
    weight. The default weights follow the published ranking of how
    stressful people find each joint's movement: the trunk counts most,
    then the shoulder, and the elbow least.
  - **Effort.** Holding torque as a share of the joint's strength. This
    needs no chosen weights between joints: heavy segments cost more
    because they take more torque to hold.
  - **Smoothness.** A small cost on joint speed along the movement, so
    the solver does not wander and the movement is not jerky. An optional
    cost on jerkiness of the spoon's own path is available and is zero by
    default.
  - How posture, effort and smoothness are balanced against each other
    is a set of three numbers, also editable, marked "estimate".
- **Every preset ships with the same default weights.** Presets differ
  only in joint range, locks and strength, which come from the
  literature. The user may edit the weights, for example to see how a
  person protecting a sore shoulder would move.
- **The weights do two jobs, and the tool says so.** They decide how the
  simulated person moves, and they produce the combined score used for
  sorting. Editing a weight therefore changes the movement and the
  measures shown, not only the order of the list.
- The solver tries several starting guesses. The number is fixed and
  reported.
- The same input gives the same output.
- Outcomes are **found** or **not found**. Not found names the phase and
  what came closest to blocking it: a joint's range, a joint's strength,
  or a collision. It is never given a score. A crash or timeout is a third, separate outcome.
- It records the force and twisting load at the palm through the bite, for
  level 2.
- Speed. A bite solved this way is a bigger problem than a few
  checkpoints, and two scoop styles are solved. The time per bite is
  measured early and reported. The aim is that a search over several
  hundred poses finishes within about a quarter of an hour on the owner's
  workstation; if it cannot, the default number of poses is lowered and
  the report says how many were tried. *(My call. This relaxes the
  earlier "minutes".)*

### 5.9 Measures

All measures are taken along the whole movement, not at a few points.

Per joint: total travel, peak angle, smallest margin to its limit, and
peak holding torque as a share of the strength limit.

Headline measures, always shown side by side:

- peak shoulder lift
- peak trunk lean
- peak neck bend
- smallest margin to any joint limit, and which joint
- highest holding effort, and which joint

Also reported:

- which scoop style the simulated person used, pitch or roll

- a **combined score**: the movement cost of section 5.8 for the solved
  movement. It is a default sort order only, labelled as such.
- **RULA**, an established workplace posture score, as a familiar
  reference. It is coarse and was made for healthy workers, and the
  report says so.

### 5.10 Dishes and food positions

A holder fixes one pose, and that pose has to serve every bite of a meal,
wherever the food lies. So a pose is judged over a spread of food
positions, each simulated as its own separate bite.

- **Utensil.** One per run, chosen by the user. A designer may give the
  fork its own holder and pose, so one pose is not forced to suit both.
  Anyone who wants one pose for both runs each and compares. *(My call.)*
- **Dish.** The user ticks plate, bowl, or both. *(Owner's decision.)*
- **Position.** The user places each ticked dish by dragging it on the
  table in the 3D view, or by typing its distance from the table edge.
  Near and far movement is the owner's decision; I added sideways
  movement, since a dish is often off-centre toward the eating arm.
- **Variation radius.** One number. The tool tests the selected position
  and a fixed ring of points at that radius around it. A radius of 0
  tests only the selected position. *(Owner's decision; the fixed ring
  pattern is my call, so that the same setup always gives the same
  result.)*

The report gives, per headline measure, the worst value over all tested
points and ticked dishes, with every point available underneath. It lists
any point at which no movement was found. A pose is called feasible only
if a movement was found at every tested point.

### 5.11 Search

The search tries poses across a bounded region around the palm.

- Poses where the utensil passes through the hand or forearm are rejected
  before solving.
- It keeps the poses that no other pose beats on every headline measure,
  then thins them to about five that differ noticeably from each other.
- For each pose on the short list it re-runs with the pose shifted by a
  few millimetres and degrees, and reports whether the result holds. A
  hand never sits in a holder exactly, so a pose that only works when
  exact is flagged. *(My call.)*
- If the user supplies a baseline pose, such as their current holder's,
  it is shown beside the short list.
- The report states how many poses were tried and that a better pose
  outside those tried may exist.

### 5.12 Output

- The results table and 3D playback in the interface (section 5.13).
- A report file with the tables and plots of each joint angle through the
  bite.
- A result file other programs can read.
- From the command line, the same table in the terminal.
- For a chosen pose, a **reference file**: the utensil placed at that
  pose beside the hand shape at the body's hand size, plus the six
  numbers. It is a mesh file (STL or 3MF), in keeping with the owner's
  choice of STL for utensils and holders. No CAD kernel is needed. The
  designer imports it into their own tool and models the holder around
  it. *(My call on the format.)*
- Every report carries a short notice: results come from a model with
  typical, unvalidated condition values, and this is not a medical device.

### 5.13 Interface

The owner asked for a user-friendly graphical interface: settings that
can be ticked on and off, values that can be typed, and the ability to
watch the best movement or pick which ones to watch.

Form *(my calls)*:

- The interface runs on the user's own machine and opens in the browser,
  so the controls and the 3D view share one page and it is not tied to
  one operating system. By default it is reachable only from that
  machine.
- Underneath is a Python library, with a small command line offering the
  same two actions: score one pose, and search. Tests and repeatable runs
  use these, not the screen.

The screen:

```
┌─ Setup ──────────────────┬─ 3D view ────────────────────────────────────┐
│ PERSON                   │                                              │
│  Height [170] cm         │        (seated body at the table,            │
│  Weight [ 65] kg         │         spoon moving dish → mouth;           │
│  Arm  (•) right ( ) left │         tested food positions as dots)       │
│                          │                                              │
│ CONDITIONS               │                                              │
│  [x] Wrist fixed         │  ▶ ⏸  ├────●─────────┤  speed [1x]           │
│       at [ 0]°           │  Food position: [plate, centre ▾]            │
│  [ ] Limited forearm     ├─ Results ────────────────────────────────────┤
│  [ ] Stiff elbow         │ watch pose       shoulder trunk neck  margin │
│  [ ] Weak shoulder       │  (•)  your pose    68°    14°    9°    2°    │
│      ▸ edit values       │  ( )  A            31°     3°   12°   18°    │
│                          │  ( )  B            40°     1°    4°   11°    │
│ UTENSIL                  │  ( )  C            no movement found:        │
│  (•) spoon.stl           │                    elbow range, carry phase  │
│  ( ) fork.stl  [+ add]   │                                              │
│                          │  [x] show second pose as ghost: [A ▾]        │
│ DISH                     │  [Export reference file for pose A]          │
│  [x] plate  [x] bowl     └──────────────────────────────────────────────┘
│  From table edge [20] cm
│  Sideways        [ 5] cm
│  Variation radius[ 5] cm
│
│ POSE
│  offsets [ ][ ][ ] mm
│  angles  [ ][ ][ ] °
│
│ [Score this pose]
│ [Search for best poses]
└──────────────────────────
```

Numbers in the sketch are made up.

Behaviour:

- **Tick on and off.** Conditions and dishes are tick boxes. Ticking
  several conditions combines them. Two more tick boxes, "pitch scoop"
  and "roll scoop", both on by default, restrict the scoop style; at
  least one must stay on. The results show which style each pose used.
- **Type values.** Body size, the pose, the dish position and radius, and
  every number inside a condition under "edit values", each shown with
  its source. The joint weights appear there as a movement preference,
  with a note that changing them changes how the simulated person moves. An edited condition can be saved as the user's own preset.
  A value the user typed is marked as theirs, not as a literature value.
- **Place the dish.** Dishes can be dragged on the table in the 3D view.
  The tested food positions are drawn as dots, and after a run each dot
  shows whether a movement was found there.
- **Watch.** After a search the best pose by the default sort plays
  first. Clicking any row plays that pose. The food-position menu, or a
  click on a dot, switches between that pose's bites. Playback can be
  paused, scrubbed and slowed.
- **Compare.** A second pose can be overlaid as a ghost.
- **Read.** Each row shows the worst case over the tested points and
  expands to show every point. Columns can be sorted. The combined score
  is one sortable column, labelled as a sort order.
- **Failures.** A pose with no movement found stays in the list with its
  reason and no numbers. A crash or timeout is shown differently from
  "no movement found".
- **Progress.** A search takes minutes. It shows progress, fills the list
  as poses are solved, and can be cancelled.
- **Notice.** The screen carries the same short notice as the reports
  (section 5.12).
- **Check a pose before running.** The hand with the utensil at the typed
  pose is shown as soon as the numbers change (section 5.3).

## 6. Data sources for checking the model

- Joint ranges used by healthy adults when eating: Inagaki et al. 2025
  (Frontiers in Sports and Active Living), Gates et al. 2016
  (PMC4690598), and the 2019 inertial-sensor study (PubMed 30875600).
- Effect of restricting the wrist on shoulder and elbow movement: the
  wrist-restriction studies (Yale brace study; PubMed 14642503).
- Drinking from a glass, for a later cup stage: Alt Murphy et al.
  (PMC1562432).

For the movement cost (section 5.8):

- Joint weights: Kee and Karwowski 2003, "Ranking systems for evaluation
  of joint and joint motion stressfulness based on perceived
  discomforts", Applied Ergonomics 34(2). Back and hip movements ranked
  most stressful, elbow least. Their related LUBA method (2001) gives
  discomfort scores per joint at set fractions of its range.
- U-shaped cost per joint, summed over joints: Cruse et al. 1990,
  Biological Cybernetics (doi 10.1007/BF00205114).
- Cost on distance from neutral as a fraction of range, with a penalty
  near limits: Marler et al. 2005, the Santos discomfort function (SAE
  2005-01-2680).
- Effort as a cost that needs no per-joint weights: Berret et al. 2011
  (PMC3192804).
- A warning that such weights are usually set by trial and error and
  have predicted natural postures only moderately well: Zou et al. 2012,
  Robotica 30(3).

For the solver (section 5.8) and the scoop (section 5.7):

- Smooth curves per joint for predicting human movement: Xiang, Arora
  and Abdel-Malek, predictive dynamics (Multibody System Dynamics, doi
  10.1007/s11044-012-9306-y); B-spline trajectory optimisation, Wang et
  al. (arXiv 2212.10500).
- Integrating cost and refining the time step: Kelly 2017, "An
  Introduction to Trajectory Optimization", SIAM Review; OpenSim Moco
  (PMC7793308).
- Collision checks between time steps: Schulman et al. 2014, TrajOpt.
- Scoops as a continuous path with changing tilt, forward and sideways:
  the Lincoln workshop paper on scooping trajectories and the IROS 2018
  abstract on constant-forward-velocity scooping; Gordon et al. 2023 and
  Grannen et al. 2022 on scooping in robot-assisted feeding.

More data for checking the model (section 9):

- Eating split into reaching, spooning, transport and returning, with
  joint angles per phase: the PLOS ONE study of 45 healthy adults
  (PMC8553040). Its phases match this design's.
- Spoon-feeding with the wrist and forearm restricted by an orthosis,
  reporting changed shoulder-blade and trunk movement (PMC7365217).
  Direct evidence for acceptance check 2.

Only abstracts and summaries of these were read while writing this
design. The builder reads the papers and takes the actual numbers from
them. The discomfort ratings come from healthy people holding still
postures, so for people with arthritis the weights stay marked
"estimate" even though they have a citation.

## 7. Decisions made by the owner

- Focus on eating: spoon, fork, cup. Cup comes after spoon and fork.
- The centre of the project is simulation, to design more comfortable
  parts, because comfort is hard to judge by imagination.
- Simulate the upper body.
- No muscles.
- Two levels: movement first with the utensil fixed to the palm, holding
  second.
- Start with level 1 only.
- Level 1 uses only the utensil STL. The holder is not needed.
- Utensils and holders are STL files.
- Typical conditions from the literature, with no real person yet,
  treated as adjustable parameters.
- A pose is not judged by one score: feasibility first, named measures
  side by side, a short list from the search, and a combined score only
  for sorting.
- Joint weights follow the literature, as set out in section 5.8: a
  U-shaped cost per joint over its range, multipliers from the published
  discomfort ranking, and effort from torque. All presets share the same
  default weights, which the user can edit.
- The bite solver should do better than checkpoints joined by straight
  lines with cost counted only at the checkpoints.
- A real scoop, in the pitch or the roll direction, in place of the
  simplified one. The simulated person chooses which.
- A graphical interface: settings ticked on and off, values typed, and
  the best movement watched, or any other the user picks.
- Plate, bowl or both. The user moves the dish nearer or further, and
  tests run over the selected position with a variation radius.
- Open-source project, not a paper.
- Start from the palm clip (this matters for level 2).
- The package and its command are named `easybite`.
- The optimiser is CasADi with IPOPT.

## 8. Calls I made, for the owner to check

- Approach A and MuJoCo (the owner did not object).
- Apache-2.0 licence.
- The joints included in the body, and a rigid hand.
- The hand's finger posture is fixed but selectable, relaxed by default,
  and fingers count when rejecting poses.
- Strength is a hard limit, so a weak joint can make a bite impossible.
- The arm cannot rest on the table in the first version.
- The reference file is a mesh, not STEP.
- Linux is the tested platform; install from the repository.
- The pose is defined at the utensil's handle so one pose serves spoon
  and fork.
- The four phases of the bite and the "constrain only what eating
  constrains" rule.
- Smooth curves per joint as the way the movement is solved, with the
  joints and not the spoon's path as the unknowns, and a finer check
  deciding whether a movement counts as found.
- The shape of the two scoops, their numbers, the food's drag force, the
  dish floor, and the fork's descend-press-lift movement.
- Fixed phase durations.
- The small smoothness cost in the movement cost, the optional cost on
  the spoon path's jerkiness (zero by default), and the three numbers
  that balance posture, effort and smoothness.
- The search may take about a quarter of an hour instead of minutes.
- The combined score is the movement cost itself, so the list is sorted
  by the same thing the simulated person minimises.
- The headline measures.
- One utensil per run.
- Dishes can also be moved sideways.
- The variation radius is tested as the selected position plus a fixed
  ring of points.
- A pose is feasible only if every tested point is solved.
- The interface opens in the browser on the user's own machine, with a
  library and small command line underneath.
- Interface details the owner did not ask for: the ghost overlay, saving
  edited conditions as presets, sortable columns, cancelling a search.
- The short list is checked against small pose errors.
- The preset list.
- The reference file as the way a result reaches the designer's CAD tool.
- Recording palm loads for level 2 now.
- Example spoon and fork shipped with the project.
- Dropping the scan, language-model chooser and interview.
- The acceptance checks in section 9.

## 9. Acceptance for the first version

1. **Healthy reference.** The healthy preset, holding the example spoon at
   a pose that imitates an ordinary grip, in the default scene, produces
   shoulder, elbow, forearm and wrist ranges that fall inside the ranges
   published for healthy adults eating. The comparison is written up in
   the repository with the source numbers. An ordinary grip is not truly
   fixed, so some difference is expected and is discussed.
2. **Direction.** With the same pose, fixing the wrist increases shoulder,
   elbow or trunk movement compared with healthy, as the wrist-orthosis
   study in section 6 reports for real people.
2a. **A real scoop.** In playback the spoon visibly enters the food
   tilted, travels through it and comes out level, for both styles. A
   healthy person's result names a scoop style, and restricting the run
   to the other style gives a movement that costs the same or more.
3. **Search is useful.** For the wrist-fixed-straight preset, the search
   returns at least one pose whose headline measures are clearly better
   than the ordinary-grip pose.
4. **Honest failure.** A condition that makes the bite impossible, such as
   an elbow locked straight, is reported as no movement found, with the
   phase and joint named, and no score. A shoulder strength set very low
   is reported the same way, naming strength as the cause.
5. **Repeatable.** Running the same command twice gives identical results.
6. **Speed.** A search over several hundred poses with the default dish
   setup finishes within about a quarter of an hour on the owner's
   workstation, or the default number of poses is lowered until it does.
7. **Stranger test.** On a clean Linux machine, the README's install
   command and first example run without help, and the interface opens.
8. **Whole flow on screen.** Without touching the command line, the owner
   can tick a condition, edit one of its values, pick a utensil, move the
   dish, set the radius, run a search, watch the best pose, watch another
   pose of their choice, compare the two, and export a reference file.
   The numbers on screen equal those the command line gives for the same
   setup.
9. **Owner checkpoint.** The owner wears a wrist brace and tries two poses
   the tool ranks far apart, using printed or improvised holders, and
   reports whether what they felt matches the ranking. Work pauses for
   this report. It is a stand-in and not evidence for a person with the
   condition.

## 10. Suggested build order

1. Body, conditions and scene, viewable in 3D. Licence check of any
   borrowed body model.
2. Utensil loading, pose, and rejection of colliding poses, viewable.
3. Bite and solver for one food position. Acceptance checks 1, 2, 4 and 5.
4. Measures and report. Presets with sources.
5. Dishes and food positions, search, short list, reference export, all
   from the command line. Checks 3 and 6.
6. Interface: setup panel, 3D view with playback, results list, dish
   dragging, comparison. Check 8.
7. Packaging, README, licence. Check 7. Then the owner checkpoint.

Stages 1 and 2 need something to look at before the interface exists.
MuJoCo's own viewer is enough for that.

## 11. Left to the builder

- Where the skeleton comes from: an existing validated arm and torso
  model with its muscles removed (the MyoSuite arm, derived from the
  OpenSim MoBL arm model, is a candidate) or one built from
  body-proportion tables. Licence decides.
- How the shoulder girdle is represented.
- Where the hand shape and its relaxed and gripping postures come from.
  Licence decides here too.
- How the model is written for CasADi, the IPOPT settings (settled by a
  short benchmark on the healthy bite), and the number of control points
  and the time steps used for solving and for the finer check.
- The exact curve of the scoop's dip and tilt along the stroke.
- The palm reference convention and the plain names of the six pose
  numbers.
- File formats for utensil descriptions, conditions, dish setups and
  results.
- The number and layout of points in the variation ring, and the default
  radius.
- The interface framework and the in-browser 3D viewer.
- How a running search reports progress to the interface.
- Default values and their sources: joint ranges, strength limits,
  tolerances, fork press force, food weight, furniture sizes.
- The exact shape of the U-shaped joint cost, and how the published
  discomfort ranking is turned into weight numbers for the joints this
  body has.
- The search method, its bounds, and how the short list is thinned.
- Size of the shifts in the pose-error check.
- Report format and plots.
- How RULA is computed from the model's angles.

## 12. Later

### Level 2, holding

Not designed. Where the conversation stands:

- The owner wants contact, forces and friction, to find which holding
  parts carry the loads best.
- The owner observed that a holder has two parts: how it holds the
  utensil, and how the hand holds it.
- I proposed two separate tests fed by level 1's loads: a seat test
  (holder fixed, does the utensil shift) and a hand test (utensil locked
  to holder, does the holder shift on the hand and where does it press).
  I proposed building the hand test first. **The owner has not agreed to
  this and is still thinking.**
- I proposed starting with holders that need no grip (the palm clip is
  one) and leaving grip-dependent holders such as a thick handle for
  later, because simulating closing fingers is much harder.
- Known limit: skin is soft and would be approximated by contact settings
  on a rigid hand, so pressure numbers would be rough.
- Holder STL files would need a description file marking where the hand
  goes and where the utensil goes.
- The palm clip files in `models/` derive from another designer's work.
  Their licence must be checked before they are published in the
  repository.

### Other

Cup and cup holder; holders built automatically at a searched pose
(two-piece holders); moving fingers and thick handles; tremor; muscles;
fitting to a measured person; a hosted version of the interface;
testing on Windows and macOS.
