# A holder from a phone clip

easybite can take the eating movement from the person instead of inventing
it. You film a short clip, with a phone, of the person eating one bite with
whatever spoon or fork they use today. easybite follows their upper body and
hand in the clip, on your own computer, fits its body model to the person's
proportions, replays their movement on that model, and looks for where a
holder should fix a utensil to the palm so that the utensil's working end
goes where the food went in the clip: to the place the food was taken from
and to the mouth, level on the way. The pose it finds can then be built into
a holder as in the README's "Make a holder", and the holder is replayed on
the person's movement as easybite adjusted it to the pose (the smallest
change that completes the bite with the new utensil; every report says how
much it changed).

The utensil in the clip is not tracked. The clip is used for how the hand and
body move, not for how the old utensil was held.

Most of this page can also be done in the interface (`easybite gui`, the
VIDEO group): tracking a clip, opening a track or landmarks file, scoring,
searching and building a holder. What cannot (`easybite track-setup`, the
video settings, the frame rate, a typed camera pitch, among others) is listed
under "What the interface does not offer", near the end of this page.

> These results come from a model that uses typical condition values which
> have not been validated on people with these conditions. This is not a
> medical device and does not replace an occupational therapist.

**What has been tried so far.** One clip: a seated child, 115 cm tall,
eating one bite with a spoon in the right hand, filmed on a phone and tracked
on one computer. On that clip the search finds poses that fit the movement,
but **none of them gave a holder that builds and clears the body**: most are
refused because the holder's bridge would pass into the model hand, and the
one that built hits the forearm in the replay (see "Build the holder"
below). Nothing has yet been tried on people: the tests for that are at the
end of this page. Read each result as a starting point to check, not an
answer.

This page assumes you have used easybite from the command line (the README).
Words such as **pose**, **palm frame** and **working end** are explained
there and in [palm-frame.md](palm-frame.md).

## What you need

- **An NVIDIA graphics card**, with its driver installed. Tracking the
  test clip on an RTX 5070 Ti peaked at 3.4 GB of allocated tensors; the
  card's real use is higher (it was not measured), and the design budgets
  8 GB of graphics memory. Without such a card you cannot track a clip, but
  you can still do everything after tracking (search, score, build a holder) with a track file someone else
  made: that part runs on the processor.
- **Linux**, as for the rest of easybite.
- **About 11 GB of disk**: here easybite's `.venv` with the video packages
  took 8.0 GB (6.4 GB of it PyTorch and NVIDIA's libraries), and the
  tracker's files 3.1 GB. uv also keeps a copy of the packages in its cache.
- **A Hugging Face account** (huggingface.co), with access granted to Meta's
  `facebook/sam-3d-body-dinov3`: the tracker's weights are only given to
  accounts that ask for them on that page and accept Meta's terms.

## Install the video packages

From the `easybite` folder:

```
uv sync --extra video
```

This adds PyTorch (with NVIDIA's CUDA libraries), OpenCV, `rtmlib`,
`onnxruntime`, `huggingface_hub` and the small packages the tracker's own
code needs. Their licences are listed in [NOTICE](../NOTICE). Plain `uv sync`
stays as it was: no PyTorch, no graphics card needed. **If you run plain
`uv sync` again later, it removes the video packages**; run
`uv sync --extra video` instead. `uv run easybite ...` leaves them in place.

## Fetch the tracker: `easybite track-setup`

The tracker is Meta's SAM 3D Body. **None of its files is part of easybite.**
`easybite track-setup` downloads them, once, from where their owners publish
them, and you accept each licence yourself:

| what | from | licence |
|---|---|---|
| the SAM 3D Body weights, and the `sam_3d_body` code | Meta: `facebook/sam-3d-body-dinov3` on Hugging Face, `facebookresearch/sam-3d-body` on GitHub | SAM License (the `LICENSE` files fetched with them) |
| the DINOv3 backbone's code | Meta: `facebookresearch/dinov3` on GitHub | DINOv3 License (the `LICENSE.md` fetched with it) |
| the MHR body model (`mhr_model.pt`) | Meta, in the same Hugging Face repository as the weights | SAM License, the only licence file in that repository; `track-setup` asks for it under the SAM License. easybite's design document believed it to be Apache-2.0: that is **not confirmed** |
| the YOLOX person detector | OpenMMLab (download.openmmlab.com) | Apache-2.0 as its source states, **not yet confirmed** by the project's owner |

`track-setup` says the same under each licence it asks for; read what each
comes with before you accept.

Neither SAM License nor DINOv3 License is an open-source licence like
easybite's own; read both before you accept them. First, log in to Hugging
Face on this computer (follow what it asks: a login in your browser, or an
access token made on your Hugging Face account's settings page):

```
uv run hf auth login
uv run easybite track-setup
```

`track-setup` first says (these sentences are from its code):

```
'easybite track' runs the downloaded tracker code and loads a checkpoint that can contain code, with your own user's permissions, so fetch them only if you trust their source.
The tracker's files are not part of easybite. They come from Meta and OpenMMLab under these licences; read each one before you accept it.
```

Then, for each licence, it gives its web address and what it covers, with a
sentence under anything whose licence easybite has not confirmed ("easybite's
design believed the MHR body model to be under Apache-2.0; that is not
confirmed, and its repository's only licence file is the SAM License." and,
under the detector, "Apache-2.0 as its source states; not yet confirmed by
easybite's owner."), and asks `Do you accept the SAM License? [y/N]`.
Anything but `y` stops it, and
nothing is downloaded. Everything is fetched at a fixed version and checked
before it is kept: the two code folders by a fingerprint over all their
files, the detector, the weights, their settings file and the body model
each by its own fingerprint (SHA-256). The weights' licence text is the one
file that is not checked. Anything that does not match is thrown away and
the command stops with a sentence saying so. The files go into
`~/.config/easybite/models/` (or the folder the environment variable
`EASYBITE_MODELS_DIR` names). Running it again fetches only what is
missing.

**Tracking runs code you downloaded.** `easybite track` runs the downloaded
tracker code and loads its checkpoint, a file format that can carry code,
with your own permissions. Fetch them only if you trust their source. After
setup, tracking never connects to the internet, and the clip never leaves
your computer.

Only the `dinov3` backbone works in this version: `--backbone vith` is
refused at once. `track-setup`'s downloads have so far been tested only
against stand-ins for the real servers; if your first run stops with a
message, the message names the file and the reason.

## Film the clip

The clip is everything easybite knows about the person, so how it is filmed
decides what comes out.

- **One bite per clip.** The person, seated at a table, takes one bite with
  their own spoon or fork: from the dish to the mouth and back. Start
  filming before the utensil goes into the food and stop after it has left
  the mouth. 5 to 15 seconds is enough.
- **Trim the clip to that one bite** with `--start` and `--end` (in seconds)
  if it holds more. easybite looks for one bite and does not cut a clip into
  bites. On the project's test clip the child first takes a mouthful bent
  over the bowl, in the opening second, before the bite that was tracked;
  the search's "comes within 1.50 mm of the trunk at 0.13 s" results on that
  clip are in that opening second, not in the bite. The clip also starts with a tenth of a second in another
  camera framing (a cut), which easybite has to leave out (below).
- **Hold the phone upright**: its edge level, not tilted to one side.
  easybite takes the phone's level edge as horizontal to find which way is
  up. The test clip was filmed in portrait (720 × 1280); other ways of
  holding the phone have not been tried.
- **Keep the whole upper body and the eating hand in view** the whole time:
  head, both shoulders, the eating arm and its hand. Hold the phone as
  steady as you can; a camera that turns more than 5° during the clip is
  warned about.
- **One person in the picture.** easybite follows the largest person and
  keeps to them from frame to frame, but nobody else should come between.

Before you film, ask the person (or whoever decides for them) whether they
agree. The clip shows them, and the track file made from it is a record of
how they move (see "The track file" below).

## Track the clip: `easybite track`

```
uv run easybite track my-clip.mp4 --height 115 --out my-track.json
```

`--height` is the person's height in centimetres (standing; for someone who
cannot stand, your best estimate of it). It sets the model's size; the clip
sets its shape. `--arm left` tracks a left-handed eater (the right arm is the
default). `--start 2.5 --end 9` tracks only that part of the clip. Tracking
the test clip's 222 frames took 137 s on an RTX 5070 Ti (145 s with other
work running on the computer); you see `Tracking frame 1 of 222`, and so on,
as it goes, and Ctrl+C stops it.

Before anything else, `track` writes what the tracker found, the
**landmarks**, beside the track file: `my-track.landmarks.json` for
`--out my-track.json`. If the clip is then refused (no bite found, too few
frames with the person, a gap), the refusal ends with "The tracker's
landmarks are kept in my-track.landmarks.json and can be given to 'easybite
track' in place of the clip.": run `easybite track` again on that file, with
`--start` and `--end` (times in the clip, as before) to choose the part to
use, in seconds instead of minutes. The landmarks file is personal data like
the track file (below).

`--sample-fps 12` tracks 12 frames a second instead of every frame. It took
61 s instead of 137 s on the test clip, but it **failed the test** that it
must give the same movement, and its results were wrong: it missed the
camera cut at the start, put the moment the food was taken up inside the
cut, moved the place the food was taken from by 69 mm, and its search found
no pose that works: every pose it listed goes 13 to 18 mm into the trunk in
that opening second ("Video: tracking fewer frames" in
[validation.md](validation.md)). Its instants and poses cannot be trusted:
keep the default, every frame.

What `track` printed for the test clip, `Eating-test.mp4` (child, 115 cm,
right arm):

```
Tracked 222 frames in 145 s; the GPU's peak memory was 3.39 GiB, counting allocated tensors only.
Wrote the tracker's landmarks to my-track.landmarks.json.
The person was found in 100% of the 222 frames.
Camera pitch: 12.5 degrees down, measured from the person.
A lean toward or away from the camera is measured from the person's most upright moment.
Camera drift: roll 1.0, tilt 2.9, pan 5.0 degrees.
Body upper_arm: 0.152 of stature, 17.5 cm.
Body forearm: 0.146 of stature, 16.8 cm.
Body shoulder_half_width: 0.099 of stature, 11.4 cm.
Body hand_length: 0.091 of stature, 10.5 cm.
Body mouth_up: 0.095 of stature, 11.0 cm.
Body mouth_forward: 0.035 of stature, 4.0 cm.
Carry posture, index: MCP 38, PIP 33, DIP 10 degrees.
Carry posture, middle: MCP 42, PIP 63, DIP 23 degrees.
Carry posture, ring: MCP 29, PIP 72, DIP 29 degrees.
Carry posture, little: MCP 9, PIP 64, DIP 39 degrees.
Carry posture, thumb: abduction 13, flexion 31, MCP -6, IP 7 degrees.
Largest spread of a finger angle over the carry: 27 degrees.
Fit error, palm orientation: median 1.1 degrees, 95th percentile 3.6 degrees.
Fit error, wrist to mouth: median 2.0 mm, 95th percentile 13.8 mm.
Fit error, trunk orientation: median 1.1 degrees, 95th percentile 2.7 degrees.
Fit error, upper arm direction: median 4.7 degrees, 95th percentile 10.0 degrees.
Fit error, forearm direction: median 6.4 degrees, 95th percentile 11.5 degrees.
Fit error, wrist to mouth at the mouth instant: 8.1 mm.
Range of trunk_lean_forward: -6 to 33 degrees.
Range of trunk_lean_side: -6 to 1 degrees.
Range of trunk_twist: -8 to 31 degrees.
Range of neck_bend: 8 to 44 degrees.
Range of shoulder_plane: -40 to 65 degrees.
Range of shoulder_lift: 15 to 77 degrees.
Range of shoulder_rotation: -49 to 32 degrees.
Range of elbow_bend: 77 to 126 degrees.
Range of forearm_rotation: -19 to 25 degrees.
Range of wrist_bend: -31 to 13 degrees.
Range of wrist_side: -8 to 23 degrees.
Load instant: 1.27 s.
Mouth instant: 4.77 s.
Table: 14.0 cm above the hips, just under the lowest point the hand or the food reached over it.
The clip's first 0.13 s and last 0.00 s could not be used.
4 frames were left out because the hand jumped between them (a tracking fault).
Wrote my-track.json
```

(The first line is the tracker's own and goes to the error stream; the
landmarks line is printed before the clip is worked out.)

Line by line:

- **Found in 100% of the frames**: the share of frames in which the tracker
  found the person. Under 80% the clip is refused ("The person was found in
  only N% of the frames; at least 80% are needed."), and so is a clip where
  the person is lost for more than half a second ("The person is lost for
  N s at T s; trim the clip with --start and --end."). Film again, or
  trim to the part where the person is in view. Under 100%, a warning at the
  end says how many frames were missed ("The person was not found in N of
  the M frames.").
- **Camera pitch**: how far the phone looked down. It is worked out from the
  moments when the person sits most upright, so **a lean toward or away from
  the camera is measured from that moment**: someone who stoops forward the
  whole time is partly straightened. If you know the phone's angle (a phone
  on a stand with a level), give it with `--camera-pitch DEG`.
- **Camera drift**: how far the phone turned during the clip, roughly
  measured from the background. Nothing is corrected with it. Above 5° of
  roll or tilt you get "The camera turned N degrees during the clip; the
  spill check is less sure." at the end: the check that the food stays level
  depends on knowing which way is up. Film again with the phone steadier, or
  on a stand.
- **Body ...**: the person's proportions as fractions of their height, and
  in centimetres. `shoulder_half_width` is half the distance between the
  shoulder joints; `hand_length` is from the wrist to the tip of the middle
  finger; `mouth_up` and `mouth_forward` are where the mouth is, above and in
  front of the midpoint between the shoulders. A length that differs from
  the usual one for that height by more than 35% (for the mouth, by more
  than 6% of the height) is not trusted: it is replaced by the usual one,
  the line ends "(fell back to the default)", and a warning at the end names
  it ("The body proportion forearm measured from the clip was not trusted;
  the usual value for the height is used."). If you know the person's real
  length, type it: `uv run easybite track my-track.json --set
  body.forearm=0.16 --out my-track-2.json` (the length divided by the
  height; that line then ends "(typed)"). Proportions are measured from a
  phone clip and depend on the tracker's guess of the person's standing
  height, including legs hidden under the table: whether they are right
  within 5% has not been tested on anyone yet (the tape measure test at the
  end of this page).
- **Carry posture**: the fingers' bend while the food was carried to the
  mouth, the middle value over the carry, in degrees for each joint (for the
  thumb, how far it is held out from the palm, its bend, and its two
  knuckles). This is the hand `--hand-posture clip` uses (below). **Largest
  spread**: how much any one finger angle changed over the carry; above 35°
  you get "The hand changed shape while carrying (up to N degrees); the
  finger posture is its middle value." Then the posture is a compromise:
  try `--hand-posture default` as well. If the carry is too short to
  measure, the posture is taken over the whole clip and a warning says so.
- **Fit error**: how closely easybite's model follows the tracked body: the
  palm's angle, the wrist's place relative to the mouth, the trunk, and the
  directions of the upper arm and the forearm. The model's shoulder does not
  move on the trunk and its neck only nods, so the arm's directions give way
  first; the palm and the wrist-to-mouth distance are what matter for the
  holder. These numbers say how well the model follows the tracker, **not
  how well the tracker followed the person**: a phone tracker places a hand
  relative to a face to within centimetres. The movement is also smoothed,
  which rounds off a sharp turn: in a test movement that turned round at the
  scoop at full speed, the scoop point came out 5.7 mm too high; when the
  hand slows into the turn, as people's hands do, the effect was under
  0.5 mm.
- **Range of ...**: each joint's lowest and highest angle in the clip. The
  search may change the movement only a little beyond these (10°): the clip
  is the only evidence of what this person can do.
- **Load instant** and **mouth instant**: when the food was taken up and
  when it reached the mouth, in seconds from the clip's start. The mouth
  instant is when the wrist comes closest to the mouth while the hand is
  raised (in the upper half of its height range); the load instant is,
  before that, when the place the food was carried in is lowest. Check them
  against the clip in a video player. If one is wrong, for example because
  the clip starts with another mouthful, type the right times when you
  search: `--mouth-time 4.8 --load-time 1.3`.
- **Table**: the table is not measured. Its height is **an estimate**: 1 cm
  under the lowest point that the food, the palm or the forearm reached over
  the table at any moment, where "over the table" means more than 10 cm in
  front of the trunk (easybite's usual table edge). The real table is
  assumed to be at or below that. If the person never lowers the hand to the
  table, the estimate is too high, and the utensil may be warned about
  touching a table that is not there. On the test clip it was set by the
  forearm at the elbow, only 2 mm past that assumed edge, so it could easily
  have come out different.
- **The clip's first ... and last ... could not be used**: time at the start
  or end of the clip that could not be used, because the person was not
  found there or its frames were left out. The movement starts and ends
  where the usable part does; if the bite itself was cut, film again with
  more time around it. Times everywhere stay times in the clip: the movement
  above starts at 0.13 s.
- **Frames left out because the hand jumped**: between these frames the
  tracked hand moved faster than 4 m/s relative to the mouth, faster than a
  hand moves. That is a tracking fault (on the test clip, a camera cut in
  its first tenth of a second), and short runs of frames cut off by such a
  jump are left out. A few frames at the very start or end are harmless. If
  frames are left out in the middle of the bite, look at the clip there: a
  blur, a hand hidden behind the dish or the other hand, or a cut. Film
  again if the bite itself is affected. If the hand jumps about all through
  the clip, so that no stretch between two jumps lasts 0.2 s, the clip is
  refused: "The tracked hand jumps about throughout the clip (N jumps); the
  tracking cannot be used. Film again with the whole arm and hand in view."
- These last lines, the warnings about the tracking, are the same sentences
  `search`, `score` and `holder` print for this track, under "About the
  tracking:", and keep in their files: whoever opens the track file later
  sees them too. After them come the bite's own warnings, if any.

If the hand never comes near the mouth, the clip is refused: "No bite was
found in the clip: the hand never comes near the mouth. Trim it with --start
and --end."

**Tracking again without the tracker.** `easybite track` also takes a track
file, or the landmarks file written beside it, in place of a clip and works
everything out again from the landmarks, on the processor, in a few
seconds: for the other arm (`--arm left`), a camera angle you know
(`--camera-pitch`), a proportion you measured (`--set body.KEY=VALUE`),
another height (`--height`), or only part of the clip (`--start`, `--end`,
in seconds of the clip; times stay the clip's). A track file keeps the
camera angle and the proportions that were typed when it was made, unless
you type new ones, and `track` says which it kept ("Kept from my-track.json,
as typed when it was made: camera pitch 12.0 degrees, body.forearm=0.16.").
`--sample-fps` and `--backbone` need the clip itself.

## The track file

The file `--out` names is the **track file**: everything that comes after
the tracker (the landmarks, the proportions, the movement, the bite). Every
other command takes it with `--track`. Its keys are listed in
[files.md](files.md).

**Treat a track file as personal data**, and so the landmarks file beside
it, every result folder (it holds a copy of the track, `track.json`, and
the person's proportions in `result.json`'s `config`) and every holder's
`holder.json` built from one. A track file holds no pictures and no face
shape, but it is a record of how one person moves: their proportions, their
hand's posture and every joint angle through a bite. Keep it, and the clip,
as you would keep a clinical note, and share them only with people the
person has agreed may see them. The file names the clip by its file name
only, so give clips names that do not identify the person.

## Try it on the test clip

The landmarks of the project's test clip are part of easybite
(`tests/data/video/eating_test_landmarks.json`: joint positions only, no
pictures), so you can follow the rest of this page without a graphics card
and without the video packages:

```
uv run easybite track tests/data/video/eating_test_landmarks.json --height 115 --out my-track.json
```

It prints the lines above, without the first two and the camera drift (not
measured for that file), and with 8.2 mm at the mouth instant; it took 2 s.

## Search for poses: `easybite search --track`

```
uv run easybite search --track my-track.json --out my-search
```

It took 4 s here (the search itself about 2 s). It scores 4096 poses along
the recorded movement, keeps those whose utensil clears the hand, refines
the best, and prints a short list of up to five. The person, their
condition and the table come from the clip, and there is no dish, so the
options that describe them (`--height`, `--weight`, `--arm`, `--condition`,
`--dish` and the dish's position, `--seat-height`, `--table-height`, `--edge-distance`,
`--scoop`) are refused with `--track`, with a sentence; so are `--poses`
and `--workers`, and `score`'s `--export-reference`, which the video search
does not use. `--utensil fork` or your
own utensil's STL work as without a clip. It printed (poses B to D cut):

```
pose  mouth gap mm (recorded / adjusted)  carry tilt deg, recorded (RMS / largest)  change deg (RMS / largest)  hand clearance mm  status
----  ----------------------------------  ----------------------------------------  --------------------------  -----------------  ----------
A     16 / 0                              27 / 42                                   1.4 / 7.9                   4.63               feasible
B     22 / 0                              18 / 32                                   0.7 / 5.8                   3.37               infeasible
C     19 / 0                              21 / 36                                   0.9 / 6.0                   4.79               infeasible
D     16 / 0                              26 / 43                                   1.4 / 8.1                   4.78               infeasible

Holders are not checked here; a feasible pose may still be refused when built.

A: toward fingers -27.0 mm, out of palm 18.7 mm, toward thumb 50.9 mm, swing toward fingers 0.0°, tilt up -18.9°, roll 26.0°
  --pose=-27.00090504544183,18.72258090931192,50.915769455024275,0.0,-18.896669694469228,25.951584086474124
  This pose completes the bite when the recorded movement is changed by 1.4 degrees RMS, at most 7.9 degrees (shoulder lift).
  recorded: mouth gap 16.32 mm, scoop gap 16.32 mm, mouth cone 29 deg, tilt at the mouth 22 deg, carry tilt RMS 27 deg, carry tilt largest 42 deg, trunk clearance 2.14 mm, head clearance 25.16 mm, table clearance 45.40 mm
  adjusted: mouth gap 0.00 mm, scoop gap 0.01 mm, mouth cone 29 deg, tilt at the mouth 15 deg, carry tilt RMS 15 deg, carry tilt largest 19 deg, trunk clearance 2.14 mm, head clearance 25.16 mm, table clearance 45.40 mm
  change to the movement: RMS 1.4 deg, largest 7.9 deg (shoulder lift at 1.9 s)
  - After the adjustment the spoon still tilts up to 19.4 degrees while carrying; the limit is 15.0.

B: ...
  The utensil comes within 1.50 mm of the trunk at 0.13 s; the margin is 2 mm.
...

About the tracking:
- The clip's first 0.13 s and last 0.00 s could not be used.
- 4 frames were left out because the hand jumped between them (a tracking fault).

These results come from a model that uses typical condition values which have not been validated on people with these conditions. This is not a medical device and does not replace an occupational therapist.
The numbers say how well the pose fits the tracked movement, not the person: a phone tracker places the hand to within centimetres.
The table's height is estimated from the clip and is on the cautious side.
Up is estimated; a constant stoop toward the camera is partly straightened.

Wrote my-search/result.json, my-search/report.html and my-search/track.json.
```

### Two movements, side by side

Every pose has two sets of numbers, and they are always labelled:

- **recorded**: the person's movement exactly as tracked, with the new
  utensil fixed at the pose. The working end will not land exactly on the
  mouth and the scoop point: the old utensil was held differently.
- **adjusted**: the smallest change to the recorded movement that brings the
  working end to the mouth and to the scoop point (where the food was taken
  up), keeps the food level within its tolerance and the utensil above the
  table, while every joint stays within
  10° of the range it showed in the clip. **change** says how much that
  took: the RMS over all joints and instants, and the largest change of any
  joint, with which joint and when.

The adjusted movement is easybite's guess at how the person would move with
the new holder. It is never shown as if it were the recorded one: a
feasible pose's sentence always says how much the recorded movement had to
change ("This pose completes the bite when the recorded movement is changed
by 1.4 degrees RMS, at most 7.9 degrees (shoulder lift)."), and a holder
says that its replay used the adjusted movement.

The columns: **mouth gap** (how far the working end is from the mouth at the
mouth instant, recorded and adjusted); **carry tilt** (how far the food side
tips from level while carrying and at the mouth, recorded); **change**;
**hand clearance** (how far the utensil keeps from the model hand); and
**status**. A search's table is followed by "Holders are not checked here; a
feasible pose may still be refused when built." Under the table, each pose's
six numbers (to a tenth; its `--pose` option has them exactly), its status
in a sentence, both sets of numbers (with the scoop gap, how far into the
mouth it comes off straight ahead, and the clearances to the trunk, head and
estimated table) and its warnings. The gaps and the clearances are shown to
two decimals, rounded down, so that a clearance under the 2 mm margin never
shows as 2.00. Then, once for the run, what was weak in the tracking
("About the tracking:", the same sentences `track` printed), when anything
was.

### The status

The status is decided by exactly these rules, all on the adjusted movement:

- **feasible**: after the adjustment the working end is within 5 mm of the
  mouth and of the scoop point, the utensil keeps at least 2 mm from the
  trunk and the head, and the change is at most 8° RMS and 20° at any joint.
  The sentence gives this pose's change: "This pose completes the bite when
  the recorded movement is changed by R degrees RMS, at most M degrees
  (JOINT)."
- **needs adjustment**: the same, but the movement had to change more. The
  sentence names the joint, the angle and the moment ("The movement must
  change: JOINT by N degrees at T s."): ask whether the person can
  move that way.
- **infeasible**: the working end cannot be brought to the mouth or the scoop
  point ("The working end stays 14.0 mm from the scoop however the movement
  is adjusted."), or the utensil comes nearer the trunk or the head than the
  2 mm margin ("The utensil comes within 1.50 mm of the trunk at 0.13 s; the
  margin is 2 mm.", or "The utensil goes 13.50 mm into the trunk at 0.60 s."
  for a utensil inside it). Look at the moment named: "0.13 s" on the test
  clip is the opening mouthful bent over the bowl, not the bite.
- **rejected**: the utensil passes through the model hand at this pose.

How level the food stays and how straight the utensil comes into the mouth
are **not** part of the status. When the adjusted movement still tilts the
food more than its limit while carrying (`bite.spoon_level_tolerance_deg`,
15°, for a spoon; `bite.fork_carry_tolerance_deg` for a fork), or still brings
the working end into the mouth more than 60° off straight ahead
(`bite.mouth_cone_half_angle_deg`), the pose
carries a warning ("After the adjustment the spoon still tilts up to 19.4
degrees while carrying; the limit is 15.0."), whatever its status. On the test
clip every listed pose has the tilt warning.

While the working end is in the mouth, the head is not counted (a spoon in
the mouth is inside the head's outline), so a handle touching the face at
that moment is not seen by the search. The built holder is tested against
the head at every moment by the replay (below). The table is only a
warning ("The utensil comes N mm into the estimated table at T s."): it
never changes the status, because the table's height is a guess.

When the short list is empty, it says why: "Every pose tried passes through
the hand. If the fingers were wrapped round a utensil in the clip, try the
default hand posture (--hand-posture default)."

### What the numbers mean, and what they do not

Every table, `report.html` and `result.json` ends with three sentences:

1. *The numbers say how well the pose fits the tracked movement, not the
   person: a phone tracker places the hand to within centimetres.* The
   millimetres in the table (mouth gap 0.00 mm, clearance 2.14 mm) describe how
   the pose fits **the movement as tracked, on the model**. The tracker
   itself can be a centimetre or more off where the hand really was relative
   to the face. A 2 mm clearance on screen is not 2 mm on the person.
2. *The table's height is estimated from the clip and is on the cautious
   side.* It is the estimate described under "Table" above: the real table
   is taken to be at or below the lowest point the hand reached over it.
3. *Up is estimated; a constant stoop toward the camera is partly
   straightened.* Which way is up comes from the phone being held level and
   from the person's most upright moment, so someone who leans forward the
   whole time is modelled as leaning less.

Only a printed holder tried on the person can tell whether a pose works for
them: that is the worn test at the end of this page.

### The hand posture

`--hand-posture clip` (the default) gives the model hand the fingers'
posture the clip showed while carrying the food; `--hand-posture default`
gives it easybite's usual relaxed hand, the one used without a clip. The clip's posture is how the fingers
were held round the old utensil, which the holder will not have; the default
is a typical hand, not this person's. Try both when a pose is refused or the
short list is empty. On the test clip each gave one feasible pose, the two
nearly the same (their working ends 1.9 mm apart).
`score` and `holder` take the same choice: build a pose's holder with the
posture its pose was found with (`holder --result` takes it from the result
by itself).

### Other options

- `--baseline TF,OP,TT,SW,TU,RO` scores your own pose beside the short list,
  as `your pose`.
- `--mouth-time S` and `--load-time S` replace the instants found in the
  clip (in seconds from the clip's start, within its tracked part; the load
  must come before the mouth).
- `--no-hand-check` keeps poses whose utensil passes through the hand.
- `--out DIR` writes `result.json`, `report.html` and a copy of the track
  file, `track.json`, so that the folder alone is enough to build a holder
  later. The layout is in [files.md](files.md) ("The video result").

**The search does not check whether a holder can be built** for the poses it
lists (this is planned for later), and says so after its table. A feasible
pose may still be refused when you build its holder.

## Score one pose: `easybite score --track`

```
uv run easybite score --track my-track.json --pose=-27.00090504544183,18.72258090931192,50.915769455024275,0.0,-18.896669694469228,25.951584086474124
```

It prints the same table for one pose, labelled `your pose`, with what was
weak in the tracking and the four sentences, then its status again:
`Status: feasible. This pose completes the bite when the recorded movement is
changed by 1.4 degrees RMS, at most 7.9 degrees (shoulder lift).` Use
`--pose=` with the equals sign when the first number is negative. `--out DIR`
saves it as the search does.

## Build the holder: `easybite holder --track`

From a search's saved result, by label:

```
uv run easybite holder --result my-search/result.json --label A --out my-holder
```

or for a typed pose on a track:

```
uv run easybite holder --track my-track.json --pose=-27.00090504544183,18.72258090931192,50.915769455024275,0.0,-18.896669694469228,25.951584086474124 --out my-holder
```

The holder is built as in the README's "Make a holder", with the same band
options (`--clip`, `--scale`, `--closed-end`, `--band-position`,
`--no-strap-openings`, `--set holder.KEY=VALUE`), on a hand of the person's
size and the posture chosen, and is then replayed on the bite adjusted to
the pose, against the table, the trunk, the head, the upper arm and the
forearm. The files are those of a holder made without a clip
([files.md](files.md), "Holder files"), with what a clip changes:

- what was weak in the tracking comes first, as "About the tracking:";
- the replay's line says that it used **the adjusted movement** and how far
  that is from the recorded one ("The replay used the adjusted movement,
  which differs from the recorded one by 1.4 degrees RMS, at most 8.1
  degrees (shoulder lift)."); the terminal prints the same line before the
  replay's result. A hit's time is its time in the clip;
- `README.txt` adds "The table's height was estimated from the clip, not
  measured.", gives the command that scores the pose again on the same
  track, with the options the holder was built with ("To score it again on
  the track: easybite score --track my-track.json --pose=...";
  for a holder from a result, the track is the copy `track.json` beside
  `result.json`), and ends with the three sentences on what the numbers
  can claim;
- `holder.json` keeps all of this under `"video"` (in
  [files.md](files.md)).

On the test clip, both commands printed:

```
About the tracking:
- The clip's first 0.13 s and last 0.00 s could not be used.
- 4 frames were left out because the hand jumped between them (a tracking fault).
Status: feasible. This pose completes the bite when the recorded movement is changed by 1.4 degrees RMS, at most 7.9 degrees (shoulder lift).
The bridge goes 4.6 mm into the model hand, deeper than the band's own overlap (1.8 mm).
Warning: The band is 1.4 mm thick in places after scaling; 2.4 mm is the minimum wall.
Warning: The handle seat is 63 mm from the band: a long bridge twists the clip harder on the hand.
The replay was not done: the holder was not built.

The numbers say how well the pose fits the tracked movement, not the person: a phone tracker places the hand to within centimetres.
The table's height is estimated from the clip and is on the cautious side.
Up is estimated; a constant stoop toward the camera is partly straightened.
```

The status line is the pose's status on the movement; the line after it is
the holder's answer. Here the holder was **refused**, and nothing was written.
This is the main thing the test clip showed that is not solved: **no pose
that fits its movement gave a holder that builds and clears the body**. Of
the seven poses the two searches listed (one for each hand posture), six were
refused because the bridge would pass 2.7 to 4.6 mm into the model hand; the
one that built belongs to a pose that does not fit the movement, and its
replay (on that pose's adjusted movement) hits the forearm, 3.1 mm deep,
while taking up the food, at 0.53 s. The child's
hand is 10.5 cm long, and the food sat 15.6 cm toward the thumb from the
centre of the palm, so the handle has to be held beyond the thumb, far from
the band. On a hand that small the example band is also scaled down (to 0.57)
and comes out thinner than the pocket's wall. The record is in
[validation.md](validation.md) ("Video: holders on the test clip").

When `easybite holder` refuses, its sentence names the cause (the list is in
[holder-validation.md](holder-validation.md)). What you can try:

- the other poses of the short list (`--label B`, `--label C`, ...), even
  those that are not feasible, to see what the band needs;
- the other hand posture: search again with `--hand-posture default` (or
  `clip`) and build from that search;
- a different utensil (`--utensil fork`, or your own STL with its
  description): the handle's seat moves with it;
- the band's options: another clip, scale, side of the closed end or band
  position;
- another clip of the same person, filmed and trimmed as above.

A refusal is an answer, not a fault: no setting is changed to make a holder
build. A holder that is built is still only checked for fitting and, by the
replay, for hitting things; it is not checked for strength, and it has not
been tried on anyone.

## In the interface

`uv run easybite gui` (see the README's "First run: the interface") has a
**VIDEO** group in the setup column, under CONDITIONS. It does what the
commands above do, with their sentences and their numbers: the table's cells
come from the same code as the terminal's table, and the files it saves are
the ones `--out` writes. What follows was read off the page with the test
clip's landmarks opened (below), by a test driving the page as a browser
would (nobody has looked at the video mode in a browser yet); the numbers
are those the commands give for the same track.

### Upload a clip, or open a file

- **Upload a clip** takes a `.mp4` or `.mov` file of at most 150 MB ("The
  clip must be at most 150 MB." otherwise). It needs the video packages and
  the tracker's files, as `easybite track` does. Without the video packages
  the button is greyed and the group says "Video tracking needs the video
  extra: run 'uv sync --extra video', then 'easybite track-setup'."; opening
  a track file still works. Missing tracker files are reported when you
  press **Track**, with the tracker's own sentence, which ends "Run
  'easybite track-setup'.".
- A dialog then asks what the clip cannot say: **Height of the person** (in
  centimetres, as `--height`), **Right arm** or **Left arm** (as `--arm`),
  and, if you want only part of the clip, **Start** and **End** in seconds
  (as `--start` and `--end`). **Track** without a height says "Type the
  person's height in centimetres first." and starts nothing. A height the
  rest of the program refuses is refused here too, before any tracking,
  with its sentence ("height_cm must be between 100 and 220, got 0.0" for
  0), and nothing starts.
- Tracking runs in the background, one clip at a time ("A clip is already
  being tracked. Cancel it or wait."), with a progress bar and the
  tracker's words ("Tracking frame 1 of 222", and so on) and **Cancel
  tracking** ("Tracking was cancelled."). Then "Fitting the movement", which
  takes seconds and cannot be cancelled. A page you open while a clip is
  being tracked shows the same progress.
- When the track is made, the page that started it opens it; another page
  opens it only if it has no track loaded. If the clip is refused (no bite
  found, a gap, too few frames with the person), the refusal is shown under
  the group, in `easybite track`'s words, and **Download the tracker's
  landmarks** gives the landmarks the tracker wrote first, as `track` keeps
  them beside its output. Open that file with **Open a track file** and
  choose **Start** and **End** to fit it again without tracking again.
- **The clip stays on this computer.** The page works on a copy in a folder
  of its own inside easybite's temporary folder, and deletes it as soon as
  tracking ends, whether it finished, was refused or was cancelled. It is
  also deleted when the dialog is closed without **Track**, and when the
  page goes away with the dialog still open (a reload or a closed tab: the
  page is gone for good once its browser has not come back within 3
  seconds, the web framework's default). A clip whose copy cannot be
  written in full (a full disk, say) is deleted at once, and the dialog
  says "The clip could not be saved:" with the reason, naming the file by
  its name only, for example "The clip could not be saved: [Errno 28] No
  space left on device: 'dinner.mp4'".
  A clip over 1 MB passes on its way through the web framework's own
  temporary file, which the framework deletes when it lets go of the
  upload. The landmarks and the track are kept in that temporary folder
  only while `easybite gui` runs: the folder is removed when it stops.
  Download what you want to keep (below).
- **Open a track file** takes a track file (`.json`, at most 20 MB), or a
  landmarks file, which it does not open directly: the same dialog asks for
  the height, the arm and the part to use, and the movement is fitted in
  the background, without the graphics card. On this computer, opening
  `tests/data/video/eating_test_landmarks.json` with **Height of the
  person** 115 and **Right arm** showed "Fitting the movement" and opened
  `eating_test_landmarks.track.json` 1.6 s after **Track** was pressed
  (9.1 s in an earlier run, for a reason not looked into; see
  [validation.md](validation.md), "Video: the interface on the test clip").

### What a loaded track changes

With a track loaded the page is in video mode until **Clear video**: the
group shows a **VIDEO MODE** badge with the track file's name and **Download
track file**.

- **PERSON, CONDITIONS and DISH are greyed**, because a run on a track
  takes the person, the body and the table from the clip (the command line
  refuses `--height`, `--condition`, `--dish` and the others with `--track`
  for the same reason). The numbers the track gives are shown: for the test
  clip Height 115, the right arm, Seat height 45, Table height 64.183159
  and Distance to table edge 10. No condition is ticked, the **plate** and
  **bowl** tick boxes are unticked (no dish) and **edit values** is closed.
  The numbers that play no part are hidden: Weight, which only scales the
  model's masses (a run on a track moves the model as recorded), and the
  dish's **From table edge**, **Sideways** and **Variation radius** (there
  is no dish). Your own setup is not changed: **Clear video** brings it
  back as it was, the hidden numbers with your values.
  UTENSIL works as without a clip, except that its "pitch scoop" and "roll
  scoop" tick boxes are hidden (the command line refuses `--scoop` with
  `--track` too); HOLDER and POSE work as without a clip.
- **The 3D view** shows the person's body at the table, no dish, a small
  marker at the place the food was taken from, and the recorded movement
  with the utensil at the typed pose, paused at the playback frame nearest
  the mouth instant (on the test clip at 4.78 s, for a mouth instant of
  4.77 s), with the caption "Recorded movement, utensil at the typed pose
  (not a result): mouth, 4.78 s".
- **Hand posture**: "From the clip" (chosen at first) or "Default", the
  choice `--hand-posture clip` and `--hand-posture default` make. The hand
  and the band in the 3D view follow it.
- **The time line** runs over the tracked part of the clip (on the test
  clip from 0.13 s to 7.37 s) with two markers, "load 1.27 s" and "mouth
  4.77 s": the instants found in the clip. Drag one and let go to type
  that instant, as `--load-time` or `--mouth-time` does: the bite is found
  again and drawn, and if the results shown are a finished score or search
  of this track and nothing is running, the same run starts again with the
  new instants. An instant that cannot be used is refused under the time
  line with the command line's sentence, which names its option (for the
  load marker at 4.7 s: "--load-time (4.7 s) must be before the mouth
  window, which starts at 4.62 s"), and nothing is redrawn. **Use
  the clip's own instants** puts both back.

### Score and search

**Score this pose** and **Search for best poses** run the video score and
search on the loaded track, with the typed pose and the chosen utensil and
hand posture. The search always scores the typed pose too, as `your pose`
(what `--baseline` does), above the short list. "A video search takes seconds
to a few minutes. Cancel keeps nothing." While it runs it shows its steps
("Step 3 of 10: Refined start 1 of 8."; before the first, "Searching along
the tracked movement"); a score says "Scoring this pose along the tracked
movement". On the test clip's landmarks, the search took 2.2 s from the
page, as long as from the command line, and scoring one pose 0.08 s (in an
earlier run 17.0 s and 0.99 s, for a reason not looked into; see
[validation.md](validation.md)). A cancelled search keeps nothing: "The
search was cancelled; a cancelled video search keeps no results."

The table has the terminal's columns and one more, how many warnings each
pose has. On the test clip, with the starting pose typed (0, 15, 20, 20, 0,
0):

| pose | mouth gap mm (recorded / adjusted) | carry tilt deg, recorded (RMS / largest) | change deg (RMS / largest) | hand clearance mm | warnings | status |
|---|---|---|---|---|---|---|
| your pose | 94 / 0 | 54 / 59 | 4.6 / 15.9 | 5.48 | 1 | infeasible |
| A | 16 / 0 | 27 / 42 | 1.4 / 7.9 | 4.63 | 1 | feasible |
| B | 22 / 0 | 18 / 32 | 0.7 / 5.8 | 3.37 | 1 | infeasible |
| C | 19 / 0 | 21 / 36 | 0.9 / 6.0 | 4.79 | 1 | infeasible |
| D | 16 / 0 | 26 / 43 | 1.4 / 8.1 | 4.78 | 1 | infeasible |

Under it, with every video result, what was weak in the tracking, a
search's note and the three sentences on what the numbers can claim:

```
The clip's first 0.13 s and last 0.00 s could not be used. 4 frames were left out because the hand jumped between them (a tracking fault). Holders are not checked here; a feasible pose may still be refused when built. The numbers say how well the pose fits the tracked movement, not the person: a phone tracker places the hand to within centimetres. The table's height is estimated from the clip and is on the cautious side. Up is estimated; a constant stoop toward the camera is partly straightened.
```

Open a row (the arrow at its left) for its six numbers, exactly, with **use
this pose**, then what the terminal prints under the table for that pose:
its reason, both sets of numbers, the change and the warnings. For A:

```
Pose (palm frame): toward fingers -27.00090504544183 mm, out of palm 18.72258090931192 mm, toward thumb 50.915769455024275 mm, swing toward fingers 0.0°, tilt up -18.896669694469228°, roll 25.951584086474124°
This pose completes the bite when the recorded movement is changed by 1.4 degrees RMS, at most 7.9 degrees (shoulder lift).
recorded: mouth gap 16.32 mm, scoop gap 16.32 mm, mouth cone 29 deg, tilt at the mouth 22 deg, carry tilt RMS 27 deg, carry tilt largest 42 deg, trunk clearance 2.14 mm, head clearance 25.16 mm, table clearance 45.40 mm
adjusted: mouth gap 0.00 mm, scoop gap 0.01 mm, mouth cone 29 deg, tilt at the mouth 15 deg, carry tilt RMS 15 deg, carry tilt largest 19 deg, trunk clearance 2.14 mm, head clearance 25.16 mm, table clearance 45.40 mm
change to the movement: RMS 1.4 deg, largest 7.9 deg (shoulder lift at 1.9 s)
After the adjustment the spoon still tilts up to 19.4 degrees while carrying; the limit is 15.0.
```

A rejected pose (the utensil through the model hand) has no numbers and
nothing to play; when the one pose scored is rejected, its reason is also
shown under the table.

### Watch a pose

The first feasible pose plays by itself (A on the test clip); click another
row to watch it. A pose plays its **adjusted** movement first, the one its
status and its holder's replay are about, and the switch under the 3D view
changes to the **recorded** movement and back. The caption always begins
with which is playing: "A, adjusted movement (changed by 1.4 degrees RMS)"
or "A, recorded movement".

### Generate a holder

**Generate holder for A** builds the watched pose's holder as `easybite
holder --track` does, with the HOLDER group's band options and the hand
posture the results were found with, and replays it on the pose's adjusted
movement. Under the buttons come the holder's lines, then the pose's status
as the command line's `holder` prints it. On the test clip, for A (1.5 s;
5.4 s in the earlier run):

```
The bridge goes 4.6 mm into the model hand, deeper than the band's own overlap (1.8 mm).
The band is 1.4 mm thick in places after scaling; 2.4 mm is the minimum wall.
The handle seat is 63 mm from the band: a long bridge twists the clip harder on the hand.
Status: feasible. This pose completes the bite when the recorded movement is changed by 1.4 degrees RMS, at most 7.9 degrees (shoulder lift).
```

The holder was refused, as from the command line ("Build the holder"
above), so **Download holder files** stays greyed. B, C and D were refused
in the same way (the bridge 2.7, 2.9 and 4.4 mm into the model hand): the
search does not yet check that a holder can be built. A holder that is built
is drawn on the hand while its movement plays, and its lines say that the
replay used the adjusted movement and how far that is from the recorded one.

### What you can save

| button | what it gives |
|---|---|
| **Save report** | the three files `--out` writes: `result.json`, `report.html` and `track.json` ([files.md](files.md), "The video result") |
| **Download holder files** | `easybite-holder.zip`, the files of `holder --track --out` ([files.md](files.md), "Holder files") |
| **Download track file** | the loaded track file, under its own name (`eating_test_landmarks.track.json` above), so that the tracking is not lost when the page or `easybite gui` stops |
| **Download the tracker's landmarks** | after a clip was tracked: the landmarks file, to fit again with other instants or another part of the clip (not offered when a landmarks file was opened: you have it) |

All four are personal data, as "The track file" above says.

### What the interface does not offer

- **Video settings.** `--set` and the `[video]` settings stay on the command
  line in this version: "edit values" is closed in video mode. So do
  `--no-hand-check` (the page always checks the hand), `--sample-fps` (the
  page uses the packaged `[video] sample_fps`, 30 frames a second) and
  `track --set body.*` or a typed camera pitch.
- **The scoop styles.** "pitch scoop" and "roll scoop" are hidden in video
  mode: the scoop is the one in the clip, and `--scoop` is refused with
  `--track`.
- **`easybite track-setup`**: fetching the tracker's files is done from the
  command line only.
- **Export reference file** and the ghost pose: a run on a track has one
  movement, and `--export-reference` is refused with `--track` too.
- **The `vith` backbone**, which this version does not support anywhere.

## Tests with people

None of the video feature has been checked against real people yet. These
three tests are the project owner's, to be done before the feature is
trusted. Each is written so that it can be followed at a table with a tape
measure and a phone. Write the results into [validation.md](validation.md),
in the tables under "Video: tests with people", with the date. Ask each
person's consent before filming, keep their clips and track files as
personal data (above), and do not write their names into validation.md.

### Test 1: the tape measure

Does easybite measure a person's proportions from a clip to within 5%?

**Prepare:** one adult who agrees to be measured and filmed; a flexible tape
measure; a table and a chair; the phone; easybite with the video packages
and the tracker (above).

**Do:**

1. Measure the person's standing height, without shoes, in centimetres.
2. With the person standing, arms hanging, measure on the eating side, each
   twice, and write down the middle value:
   - **upper arm**: from the bony point at the top of the shoulder to the
     bony point on the outside of the elbow;
   - **forearm**: from that point on the elbow to the bony point of the
     wrist on the thumb side;
   - **hand length**: from the crease where the wrist meets the palm to the
     tip of the middle finger, hand flat;
   - **shoulder width**: from the bony point at the top of one shoulder to
     the same point on the other.
3. Film the person eating one bite, as in "Film the clip".
4. Track it:
   `uv run easybite track clip.mp4 --height HEIGHT --out tape-test.json`
   (`HEIGHT` as measured).
5. From what it prints, write down `Body upper_arm`, `Body forearm` and
   `Body hand_length` in centimetres, and **twice** `Body
   shoulder_half_width` in centimetres (it is half the shoulder width).

**Write down:** the height, the four tape lengths, the four clip lengths,
and for each the difference as a share of the tape length (clip minus tape,
divided by tape). Note any line ending "(fell back to the default)": that
length did not come from the clip.

**Pass:** all four within 5% of the tape.

The tracker measures between the centres of the joints; the bony points
above are the nearest a tape can reach, so a difference of a few percent may
come from where you measured. Write down which points you used.

**If it fails:** the clip's proportions cannot be trusted at the size the
typed height gives them. The next step is the fallback in the design (spec
5.4), which is not built yet: scale the tracked upper body so that its
total length is the one easybite gives that height, then measure again. Until
then, measured lengths can be typed: `uv run easybite track tape-test.json
--set body.forearm=0.152 --out tape-test-2.json` (the length divided by the
height, one `--set` for each).

### Test 2: a known pose

Does the whole chain find a pose that is known to work? This is the one test
of the whole chain against something real.

**Prepare:** one adult; a utensil (the example spoon printed, or your own,
with its STL and description); a holder for that utensil at a pose you
choose, one with which the adult can take a bite, built and printed without
a clip for the adult's height, for example

```
uv run easybite holder --height 170 --pose=60,36.5,37.7,67.1,-49.7,-23.7 --out known-holder
```

Write down the six pose numbers exactly as you typed them: this is the
**known pose**. Print `pocket-test.stl` and `screw.stl` from that folder
first and check that the utensil goes in and the screw holds it (see the
README's "Make a holder").

**Do:**

1. The adult wears the printed holder with the utensil in it, seated at a
   table, and eats one bite with it while you film, as in "Film the clip".
2. Track the clip with the adult's height:
   `uv run easybite track known.mp4 --height 170 --out known.json`
3. Score the known pose, with the same utensil:
   `uv run easybite score --track known.json --utensil spoon --pose=60,36.5,37.7,67.1,-49.7,-23.7 --out known-score`
4. Search, with the same utensil:
   `uv run easybite search --track known.json --utensil spoon --out known-search`
   and copy the first pose's `--pose=` numbers (pose A).
5. Measure how far apart the two poses put the utensil's working end, with
   this one line (the utensil first: `spoon`, `fork`, or the path of your
   STL; then the known pose; then pose A):

```
uv run python -c "import sys, numpy as np; from pathlib import Path; from easybite.pose import Pose, pose_matrix; from easybite.utensil import example_utensil, load_utensil; u = example_utensil(sys.argv[1]) if sys.argv[1] in ('spoon', 'fork') else load_utensil(Path(sys.argv[1])); end = lambda s: (lambda T: T[:3, :3] @ u.working_point + T[:3, 3])(pose_matrix(Pose(*map(float, s.split(','))))); print(f'{1000 * np.linalg.norm(end(sys.argv[2]) - end(sys.argv[3])):.1f} mm')" spoon 60,36.5,37.7,67.1,-49.7,-23.7 PASTE-POSE-A-HERE
```

It prints the distance in millimetres. If the known pose is `rejected`
(the utensil through the model hand), do steps 3 to 5 again with
`--hand-posture default` and write down both.

**Write down:** the known pose; its status and reason from step 3; pose A;
the distance from step 5; the hand posture used.

**Pass:** the known pose is `feasible`, and the working ends are within
20 mm.

**If it fails:** if the known pose is not feasible, read its reason: it says
which rule the real, working holder broke in the model (a gap at the mouth,
a hit on the trunk, a change too large), and that rule or the tracking
behind it is what to look at next. If it is feasible but pose A is more than
20 mm away, the search prefers poses the person did not use, and its cost
is what to look at. Either way the result goes to the project's owner before
the feature is used for anyone else.

### Test 3: the worn test

Does a holder made this way work for the people it is for? Two or three
people, each with their own utensil.

**Prepare:** for each person, their consent (and their occupational
therapist, where they have one); their own utensil, with its STL and
description; a table and a chair as they usually eat; the phone.

**Do,** for each person:

1. Film them eating one bite with their own utensil, as in "Film the
   clip"; trim with `--start` and `--end` if needed.
2. Track it: `uv run easybite track clip.mp4 --height HEIGHT --arm ARM
   --out person.json`.
3. Search with their utensil: `uv run easybite search --track person.json
   --utensil their-spoon/their-spoon.stl --out person-search`.
4. Build the holder of the first pose: `uv run easybite holder --result
   person-search/result.json --label A --out person-holder`. If it is refused, write down the
   sentence and try the next pose, then the other hand posture, as in
   "Build the holder".
5. Print the pocket test, then the holder and the screw; check the utensil
   goes in and holds.
6. The person puts it on (with help if they need it) and tries to take a
   bite.

**Write down:** the person's height and eating arm (no name); the utensil;
the hand posture; the pose tried (label and six numbers); whether the holder
was built, or each refusal's sentence; the replay's line; whether it went on,
held the utensil and let them take a bite; and what the person and you said
about it (comfort, where it pressed, where the food went).

**Pass:** for each person, the holder of the first pose that builds goes on,
holds the utensil, and lets them take a bite.

**If it fails:** write down where: no holder built (the refusals), a holder
that does not fit the hand, a utensil that does not reach the mouth or the
food, or one that spills. Each points to a different part (the holder
generator, the proportions, the search, the tracking of up). The owner
decides what is changed before the feature is released. On the project's
test clip no holder that fits the movement was built at all, so the first
step may already stop there.

## Where the numbers come from

- [validation.md](validation.md): the test clip ("Video: the test clip", the
  search on it, the holders on it, tracking fewer frames, the interface on
  it) and the tables for the tests with people.
- [files.md](files.md): the track file and the video result, every key.
- [sources.md](sources.md): every video setting (`[video]`, `[video.fit]`,
  `[video.cost]`), with its source.
