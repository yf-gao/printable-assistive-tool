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
