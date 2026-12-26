# What easybite does, what it does not, and its known limits

Read this before you trust a result.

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
  ([holder.md](holder.md)), and replay the solved bite with the holder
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

## Known limits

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
  ([sources.md](sources.md)).
- The preset "Wrist fixed at an angle" locks the wrist 20° toward the palm,
  a chosen angle with no source. Splints usually hold the wrist bent back
  (the orthosis study in [validation.md](validation.md) held
  about 30° of extension), so the direction is still to be confirmed;
  until then, change its angle under **edit values** if it does not fit
  (a negative angle bends the wrist back).
- With the bowl ticked, the starting pose (0, 15, 20, 20, 0, 0) has no
  movement for a healthy person; a search for the bowl found poses that
  work, but few that survive a small mounting error ("The bowl" in
  [validation.md](validation.md)).

**What validation found.** The acceptance checks were run on 2026-12-17
and the outcome is mixed. The model's movements have **not** been compared
with published measurements of people eating under matching conditions:
the check meant to do that could not be made (first point below). They
were set beside those measurements only for context, under conditions
that do not match the studies (second and third points). In full in
[validation.md](validation.md); in short:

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
  no movement" in [validation.md](validation.md).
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
  holder number are estimates ([sources.md](sources.md)); none has
  been tried in a printed part yet. The print test is pending
  ([holder-validation.md](holder-validation.md)).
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
