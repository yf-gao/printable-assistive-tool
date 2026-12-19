"""Poses shared by the holder test files: each found once by a scan with the example spoon and band, and fixed here."""

from __future__ import annotations

from easybite.pose import Pose

# A pose on the palm side over the band's plate that builds with the example spoon and the example band at its
# default place, and that level 1 accepts (hand clearance +6.3 mm). Found in Task 8b, when level 1 was found to
# reject the earlier BUILDS, (40, 14, 0, 70, 0, 0), whose spoon passes 4.5 mm through the curled fingers: level 1's
# hand clearance (evaluate.build + set_pose + hand_clearance) was mapped over toward_fingers_mm 20–70 (5 mm steps) and
# out_of_palm_mm 4–32 (2 mm steps) at toward_thumb 0, tilt 0, roll 0, for swing 0, 30, 50, 70 and 90°. At swing 70
# and 90 level 1 accepts none of them (the least overlap is 4.5 and 2.2 mm); generate_holder(RunConfig(), pose) then
# built every one of 11 accepted poses tried at swing 0, 30 and 50, all on the plate with the screw away from the
# hand. This one keeps the earlier out_of_palm 14 and stands its pocket 10.5 mm off the plate, as before.
BUILDS = Pose(45.0, 14.0, 0.0, 30.0, 0.0, 0.0)

# A pose behind the hand that builds on the band's arm with the example spoon and band at the default scale 1.00
# (the arm then lies 3.5 mm inside the model hand). Found while fixing Task 7 (the bridge may reach into the hand's
# keep-out within its footprint) by trying out_of_palm_mm −40, −45 and −50 at (40, ·, 0, 70, 0, 0): all built on
# the arm; this is the middle one.
BACK_OF_HAND = Pose(40.0, -45.0, 0.0, 70.0, 0.0, 0.0)

# A pose like BUILDS but low over the palm, so the pocket's wall between the utensil and the palm's skin is too thin:
# refused for want of a pocket wall between the utensil and the hand (0.8 mm where 2.4 mm is needed); level 1
# accepts it (hand clearance +0.3 mm). Found in Task 8b, when level 1 was found to reject the earlier ON_SKIN,
# (60, 5, 0, 70, 0, 0), by 11.2 mm: from the clearance map of BUILDS, accepted poses with clearance under 2 mm were
# tried at swing 30, 50 and 0 (21 poses). Every one at out_of_palm 6 or more builds; at toward_fingers 40,
# out_of_palm 4 is refused for the pocket wall and out_of_palm 3 cuts into the plate first (the band-left-thin
# refusal). This is (40, 4).
ON_SKIN = Pose(40.0, 4.0, 0.0, 30.0, 0.0, 0.0)

# A pose whose way in cuts the band in two: the handle runs toward the fingers (swing 90), flat, behind the hand and
# past its thumb-side edge, level with the inner face of the band's back limb (out_of_palm −24, where the arm meets
# the closed end), so the utensil's path cuts through the closed end's back limb near the arm; level 1 accepts it
# (hand clearance +2.3 mm). Found in Task 8b, when level 1 was found to reject the earlier THROUGH_BAND,
# (40, 0, −34, 90, 0, 90), by 5.8 mm. At the plate's little-finger end the hand's edge (toward_thumb about −40)
# stops an accepted utensil before it can cut a piece off the plate (which ends at −39.2), and the arm lies inside
# the model hand, so the closed end was scanned: toward_fingers 30 and 40, out_of_palm −24, −22, −20, −2, 0 and 2,
# toward_thumb 46–58 (2 mm steps), swing 90, −90 and 75, roll 0, 90, 45 and −45, tilt 0. Of the 532 poses level 1
# accepts, 26 cut the band in two (all but one at out_of_palm −24 to −20 and toward_thumb 46–52, most at swing 90,
# roll 0), 68 leave it thin, 61 have no room for the pocket wall, 345 have no room for the screw and 32 build.
# (30, −24, 46) and (40, −24, 46) at swing 90, roll 0 both cut it in two; this is the pose between them, which does
# too (and out_of_palm −25 there leaves the band thin instead).
THROUGH_BAND = Pose(35.0, -24.0, 46.0, 90.0, 0.0, 0.0)

# A pose like BUILDS but 3 mm out of the palm: the way in runs a channel into the plate (3.5 mm thick), leaving it
# 1.75 mm thick; level 1 accepts it (hand clearance +1.8 mm). Found in Task 8b, when level 1 was found to reject the
# earlier THROUGH_PLATE, (40, 3, 0, 70, 0, 0), by 8.6 mm: out_of_palm 3 at swing 30 and toward_fingers 30, 35 and 40
# are all refused so and accepted by level 1 (clearance +1.8, +1.8 and −0.5 mm); this is 35, clear of the hand.
THROUGH_PLATE = Pose(35.0, 3.0, 0.0, 30.0, 0.0, 0.0)

# A pose toward the fingers and past the little-finger edge of the palm, the handle on edge, whose bridge to the plate
# is cut so thin by the hand's keep-out that it is refused at the default minimum cross-section. Found while writing
# Task 8's tests, in a scan of 96 poses (toward_fingers 35 and 70, out_of_palm 25 and −40, toward_thumb −55, 0 and 55,
# swing 0 and 70, tilt 0 and −50, roll 0 and 90): it was the only one refused for the bridge.
NARROW_BRIDGE = Pose(70.0, 25.0, -55.0, 0.0, 0.0, 90.0)

# Pose A of level 1's owner checkpoint (docs/validation.md, design section 9): it builds on the plate and the
# closed end.
POSE_A = Pose(60.0, 36.5, 37.7, 67.1, -49.7, -23.7)

# A pose, accepted by level 1, whose screw cannot be reached at the default settings: the handle on edge (roll 90), the
# screw's room meeting the hand and the band on both sides (by 6.0 mm on the nearer side). Found in Task 13 for
# acceptance check 4 (the unit tests had only run it with knob_room_mm raised to 60) by building 144 poses at
# toward_fingers 30 and 45, out_of_palm 10, 20 and 30, toward_thumb -20, 0, 20 and 40, swing 0 and 30, tilt 0 and roll
# 90, -90 and 180: 50 built, 32 were refused for the screw (16 at roll 90 and 16 at roll -90, none at roll 180) and 62
# for other reasons. This is one of the 32.
SCREW_UNREACHABLE = Pose(45.0, 20.0, 20.0, 0.0, 0.0, 90.0)
