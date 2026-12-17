# The palm frame and the utensil pose

A pose says where the utensil sits on the hand. It is six numbers: three
distances and three angles, all measured in the **palm frame**.

![Relaxed right hand in the palm frame with the example spoon at pose (0, 15, 20, 20, 0, 0)](palm-frame.png)

The picture shows the relaxed right hand of a 1.70 m person and the example
spoon at pose (0, 15, 20, 20, 0, 0). It is drawn by
`uv run python tools/draw_palm_frame.py`.

## The palm frame

- **Origin:** the centre of the palm, on the skin of the palm.
- **Toward fingers (x):** along the palm from the wrist to the knuckles.
- **Out of palm (y):** straight out of the palm skin, the way the fingers curl.
  The opposite way is the back of the hand.
- **Toward thumb (z):** across the palm from the little finger side to the
  thumb side.

The interface draws these three directions as short labelled arrows at the
palm in its 3D view ("palm axes" hides them), from the model's own palm
frame, so they always match this description.

## The three distances

The point on the utensil's handle that the holder grips (the handle seat)
sits at `toward_fingers_mm`, `out_of_palm_mm` and `toward_thumb_mm` from the
origin, along these three directions. Zero for all three puts the handle seat
on the palm skin at the centre of the palm.

## The three angles and their zero

At zero for all three angles the handle lies flat across the palm and points
toward the thumb, and the utensil's up side (the side that carries food, the
open side of a spoon's bowl) faces the back of the hand. The angles place
the handle: "up side" here means the up side made perpendicular to the
handle. A real spoon's bowl is tilted from its handle (the example spoon's
by 12°), so the bowl's own up side leans from it toward the handle's free
end by that much.

- **Swing toward fingers** (`swing_toward_fingers_deg`): turns the handle
  within the plane of the palm, from pointing toward the thumb to pointing
  toward the fingers. At 90° the handle points along the fingers.
  Below 0° it points back toward the wrist; the search does not try those
  poses, but you can score one.
- **Tilt up** (`tilt_up_deg`): lifts the working end away from the palm plane
  toward the back of the hand. At 90° the handle stands straight up from the
  back of the hand.
- **Roll** (`roll_deg`): turns the utensil about its own handle. Positive roll
  turns the up side from facing the back of the hand toward facing the
  fingers.

The angles are applied in this order: swing, then tilt, then roll, each about
the utensil's own axes.

**A left arm.** easybite simulates a right arm and draws a left one as its
mirror image. For a left arm the six numbers mean what they mean above,
measured toward that hand's own fingers, out of its own palm and toward
its own thumb; seen from the same side, each angle turns the opposite way
to the right hand's. The exported files use one right-handed frame for
both, so a left hand's thumb lies on their −z side and `pose.json` says
`"mirrored": true`.

In the picture the spoon is 15 mm out of the palm and 20 mm toward the thumb,
swung 20° toward the fingers. It leaves the hand on the thumb side, and its up
side (the arrow) faces the back of the hand.
