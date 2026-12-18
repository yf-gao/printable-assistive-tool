"""Poses shared by the holder test files: each found once by a scan with the example spoon and band, and fixed here."""

from __future__ import annotations

from easybite.pose import Pose

# A pose on the palm side over the band's plate that builds with the example spoon and the example band at its
# default place (35 mm toward the fingers). Found once while writing Task 7's tests by scanning toward_fingers_mm
# over 30–50 and out_of_palm_mm over 8–20 (2 mm steps) at toward_thumb 0, swing 70°, tilt 0, roll 0 with
# generate_holder(RunConfig(), pose): every pose of the scan built, with the screw away from the hand. This one is in
# the middle of the scan; its bridge lies on the plate.
BUILDS = Pose(40.0, 14.0, 0.0, 70.0, 0.0, 0.0)

# A pose behind the hand that builds on the band's arm with the example spoon and band at the default scale 1.00
# (the arm then lies 3.5 mm inside the model hand). Found while fixing Task 7 (the bridge may reach into the hand's
# keep-out within its footprint) by trying out_of_palm_mm −40, −45 and −50 at (40, ·, 0, 70, 0, 0): all built on
# the arm; this is the middle one.
BACK_OF_HAND = Pose(40.0, -45.0, 0.0, 70.0, 0.0, 0.0)

# A pose like BUILDS but low and past the plate toward the fingers, so the pocket's mouth end hangs over the palm's
# skin: refused for want of a pocket wall between the utensil and the hand. Found while writing Task 8's tests from
# the hint "BUILDS with out_of_palm_mm = 3, swing 70, away from the plate": at out_of_palm 3, toward_fingers 40–55
# the way in cuts into the plate first (the band-left-thin refusal) and from 60 on the knob room meets the hand, so
# out_of_palm was raised: (50, 5), (60, 5), (60, 8), (60, 9) and (60, 11) are all refused for the pocket wall; this
# is (60, 5).
ON_SKIN = Pose(60.0, 5.0, 0.0, 70.0, 0.0, 0.0)

# A pose whose way in cuts the band in two: the handle runs toward the fingers (swing 90) on edge (roll 90, its width
# out of the palm), its seat in the palm's plane just inside the little-finger end of the plate (the plate ends at
# toward_thumb −39.2 mm), so the utensil's path cuts the plate's end off; the screw points out past the palm's edge,
# clear of the hand and band. Found while writing Task 8's tests: the hint (seat inside the band's gap, handle across
# the arm) puts the knob room inside the hand, refused for the screw first, so the handle was moved to the plate's
# end. Of toward_thumb −30 and −34, out_of_palm 0 and 3, roll ±90 at (40, ·, ·, 90, 0, ·): −30 is refused for the
# screw, every −34 cuts the band in two; this is (40, 0, −34, 90, 0, 90).
THROUGH_BAND = Pose(40.0, 0.0, -34.0, 90.0, 0.0, 90.0)

# A pose like BUILDS but 3 mm out of the palm: the way in runs a channel into the plate (3.5 mm thick), leaving it
# 1.75 mm thick. Found while writing Task 8's tests: out_of_palm 3 at toward_fingers 0, 10, 20, 40 and 55 (swing 70)
# are all refused so; this is 40.
THROUGH_PLATE = Pose(40.0, 3.0, 0.0, 70.0, 0.0, 0.0)

# A pose toward the fingers and past the little-finger edge of the palm, the handle on edge, whose bridge to the plate
# is cut so thin by the hand's keep-out that it is refused at the default minimum cross-section. Found while writing
# Task 8's tests, in a scan of 96 poses (toward_fingers 35 and 70, out_of_palm 25 and −40, toward_thumb −55, 0 and 55,
# swing 0 and 70, tilt 0 and −50, roll 0 and 90): it was the only one refused for the bridge.
NARROW_BRIDGE = Pose(70.0, 25.0, -55.0, 0.0, 0.0, 90.0)

# Pose A of level 1's owner checkpoint (docs/validation.md, design section 9): it builds on the plate and the
# closed end.
POSE_A = Pose(60.0, 36.5, 37.7, 67.1, -49.7, -23.7)
