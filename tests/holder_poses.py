"""Poses shared by the holder test files, each for the example spoon and the example band at the default settings.

Level 1 accepts every one of them (the utensil clears the model hand), so what happens to each is the holder
generator's doing.
"""

from __future__ import annotations

from easybite.pose import Pose

# On the palm side, over the band's plate: builds, with the pocket 10.5 mm off the plate (hand clearance +6.3 mm).
BUILDS = Pose(45.0, 14.0, 0.0, 30.0, 0.0, 0.0)

# Behind the hand: builds on the band's arm, which at scale 1.00 lies 3.5 mm inside the model hand.
BACK_OF_HAND = Pose(40.0, -45.0, 0.0, 70.0, 0.0, 0.0)

# Like BUILDS but low over the palm: refused for want of a pocket wall between the utensil and the hand (0.8 mm where
# 2.4 mm is needed). Hand clearance +0.3 mm.
ON_SKIN = Pose(40.0, 4.0, 0.0, 30.0, 0.0, 0.0)

# The handle runs toward the fingers, flat, behind the hand and past its thumb-side edge, level with the inner face of
# the band's back limb: the way in cuts the band in two, through the closed end near the arm. Hand clearance +2.3 mm.
THROUGH_BAND = Pose(35.0, -24.0, 46.0, 90.0, 0.0, 0.0)

# Like BUILDS but 3 mm out of the palm: the way in runs a channel into the plate (3.5 mm thick), leaving it 1.75 mm
# thick. Hand clearance +1.8 mm.
THROUGH_PLATE = Pose(35.0, 3.0, 0.0, 30.0, 0.0, 0.0)

# Toward the fingers and past the little-finger edge of the palm, the handle on edge: the bridge to the plate is cut
# so thin by the hand's keep-out that it is refused at the default minimum cross-section.
NARROW_BRIDGE = Pose(70.0, 25.0, -55.0, 0.0, 0.0, 90.0)

# Pose A of level 1's maintainer checkpoint (docs/validation.md): builds on the plate and the closed end.
POSE_A = Pose(60.0, 36.5, 37.7, 67.1, -49.7, -23.7)

# The handle on edge (roll 90): the screw cannot be reached, its room meeting the hand and the band on both sides
# (by 6.0 mm on the nearer side).
SCREW_UNREACHABLE = Pose(45.0, 20.0, 20.0, 0.0, 0.0, 90.0)
