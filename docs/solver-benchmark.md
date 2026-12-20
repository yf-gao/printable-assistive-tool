# Solver benchmark

Written by `tools/bench_solver.py` (x86_64, Python 3.12.14, CasADi 3.8.2, one thread). Four bites with the test
pose `(0, 15, 20, 20, 0, 0)` and the dish 20 cm from the table edge, 5 cm to
the eating side. IPOPT uses a limited-memory Hessian everywhere, stops at
the acceptable level of `[solver]`, and starts stage B as a warm start (see
`src/easybite/problems.py`).

**The target was missed.** The target was one bite, all scoop variants
included, in under 5 s once the problems are built. Solving takes
12 to 50 s per bite here, up to about 10 times the target.

| bite | outcome | build problems (s, once) | stage A (s) | stage B (s) | bite once built (s) | refinements | stage A iterations | stage B iterations |
|---|---|---|---|---|---|---|---|---|
| healthy spoon, plate | found (roll) | 2.4 | 24.9 | 25.2 | 50.3 | 0 | 2923 | 222 |
| healthy spoon, bowl | not_found (-) | 2.4 | 33.8 | 0.0 | 33.8 | 0 | 3600 | 0 |
| wrist fixed straight, spoon, plate | found (pitch) | 2.0 | 28.3 | 9.5 | 37.9 | 0 | 3350 | 100 |
| healthy fork, plate | found (-) | 0.8 | 4.0 | 7.6 | 11.7 | 0 | 549 | 74 |

Stage A is solved from four starts for each variant (three variants for a
spoon, one for a fork); stage B for the pitch variant and the better roll
side, and again after each refinement. The bite time also includes the
fine-grid checks and the final measures.

**The bowl is still not found by the four starts.** With the straight
spoon no start reached a feasible key-instant solution for any variant, at
300, 600 or 3000 iterations; from 18 seeded random starts per variant
(1500 iterations) pitch became feasible once and roll_left never, and
from that pitch attempt stages B and C found a verified bite in 14 s.
Task 11a's spoon, its bowl tilted 12° from the handle, did not change the
verdict. With the four starts no variant is feasible at 300 iterations.
At 3000 iterations two roll_left starts converge, but only with the
stroke's centre 4.9 cm from the bowl's centre where 3.5 cm is allowed
(`in_dish` 0.96); pitch and roll_right stay at 0 of 4. From 18 seeded
random starts per variant, roll_left became feasible twice and pitch
never; from both feasible roll_left attempts stages B and C failed after
3 refinements, the utensil still passing into the rim while loading the
food. These figures come from separate runs, not from this tool.

## Before and after the realistic spoon

Task 11a gave the working end its own axes, replaced the straight example
spoon with one whose bowl is tilted 12° tip-up from its handle, made the
table solid from the floor to its top, and checks the utensil against the
table in every segment. "pitch", "roll_left" and "roll_right" count the
stage A starts (of 4) whose rule values, re-measured with MuJoCo's exact
distances, are all at most `feasible_below`. "Hand–table" is MuJoCo's
distance from the hand to the table at the end of the stroke of the found
movement (the collision margin is 2 mm). The "before" rows were measured
at commit d92147e with the same counting; their times are this document's
at that commit.

| bite | | pitch | roll_left | roll_right | outcome | hand–table at stroke end (mm) | bite once built (s) |
|---|---|---|---|---|---|---|---|
| healthy spoon, plate | before | 2/4 | 3/4 | 0/4 | found (roll) | 2.3 | 40.5 |
| healthy spoon, plate | after | 3/4 | 3/4 | 0/4 | found (roll) | 3.0 | 50.3 |
| healthy spoon, bowl | before | 0/4 | 0/4 | 0/4 | not_found | - | 30.3 |
| healthy spoon, bowl | after | 0/4 | 0/4 | 0/4 | not_found | - | 33.8 |

The healthy fork bite's working end is lowest at z = 0.768 m over
the whole bite, above the 0.74 m table top. With the 3 cm table top
it carried the food under the table (z = 0.66 m at mid-carry, the
forearm under the table's near edge).

The "after" rows are this run, so they include every later change to the
solver, such as Task 17a's starts below.

## Starts that begin clear of the table

Since Task 11a the table is solid below its top, and at the test pose three
of stage A's four starting postures began inside it: MuJoCo's hand–table
distance was −29 mm for `arm_forward`, −140 mm for `lean_in` and −126 mm
for `neutral`; `elbow_out` was 55 mm clear. Task 17a moves each start clear
of the table before stage A uses it: while the hand, forearm, upper arm or
utensil is closer than `start_table_clearance_mm` to the table, the elbow
bend or the shoulder lift, whichever leaves the most room, is raised by 5°
(at most 30 steps, within the joint ranges; a locked joint is not moved).
The columns count the stage A starts (of 4) per variant whose rule values,
re-measured with MuJoCo's exact distances, are all at most
`feasible_below`; "Per solve" below names which starts they were. The
"before" rows are typed in: outcomes, times and the counts of the two
healthy spoon bites are this document's at commit a56c4a1; the counts of
the wrist-fixed and fork bites, which it did not give, were measured at
commit 06d2f8c with this tool's counting. They come from those separate
runs, not from this one.

Feasible starts over the four bites: 10 before, 10 after. No net gain: as many starts are feasible as before.

| bite | | pitch | roll_left | roll_right | fork | feasible starts | outcome | bite once built (s) |
|---|---|---|---|---|---|---|---|---|
| healthy spoon, plate | before | 3/4 | 3/4 | 0/4 | - | 6 | found (roll) | 52.3 |
| healthy spoon, plate | after | 3/4 | 3/4 | 0/4 | - | 6 | found (roll) | 50.3 |
| healthy spoon, bowl | before | 0/4 | 0/4 | 0/4 | - | 0 | not_found | 32.6 |
| healthy spoon, bowl | after | 0/4 | 0/4 | 0/4 | - | 0 | not_found | 33.8 |
| wrist fixed straight, spoon, plate | before | 3/4 | 0/4 | 0/4 | - | 3 | found (pitch) | 36.2 |
| wrist fixed straight, spoon, plate | after | 2/4 | 0/4 | 0/4 | - | 2 | found (pitch) | 37.9 |
| healthy fork, plate | before | - | - | - | 1/4 | 1 | found | 10.7 |
| healthy fork, plate | after | - | - | - | 2/4 | 2 | found | 11.7 |

## Per solve, problems built

### healthy spoon, plate

Movement found with a roll scoop (4 starting guesses, 3 scoop variants, 0 refinements tried).

| solve | variant | start | feasible | step (s) | slots | time (s) | iterations | IPOPT status |
|---|---|---|---|---|---|---|---|---|
| A | pitch | arm_forward | yes |  |  | 2.23 | 267 | Solve_Succeeded |
| A | pitch | elbow_out | yes |  |  | 0.95 | 111 | Solved_To_Acceptable_Level |
| A | pitch | lean_in | yes |  |  | 2.38 | 300 | Maximum_Iterations_Exceeded |
| A | pitch | neutral | no |  |  | 1.29 | 157 | Solved_To_Acceptable_Level |
| A | roll_left | arm_forward | no |  |  | 2.40 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left | elbow_out | yes |  |  | 1.59 | 202 | Solve_Succeeded |
| A | roll_left | lean_in | yes |  |  | 1.45 | 171 | Solved_To_Acceptable_Level |
| A | roll_left | neutral | yes |  |  | 1.87 | 215 | Solved_To_Acceptable_Level |
| A | roll_right | arm_forward | no |  |  | 2.66 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right | elbow_out | no |  |  | 2.55 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right | lean_in | no |  |  | 2.77 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right | neutral | no |  |  | 2.72 | 300 | Maximum_Iterations_Exceeded |
| B | pitch |  |  | 0.1 | 0 | 12.73 | 111 | Solved_To_Acceptable_Level |
| B | roll_left |  |  | 0.1 | 0 | 12.45 | 111 | Solved_To_Acceptable_Level |

### healthy spoon, bowl

No movement found: the target is out of reach during loading the food (4 starting guesses, 3 scoop variants, 0 refinements tried).

| solve | variant | start | feasible | step (s) | slots | time (s) | iterations | IPOPT status |
|---|---|---|---|---|---|---|---|---|
| A | pitch | arm_forward | no |  |  | 2.51 | 300 | Maximum_Iterations_Exceeded |
| A | pitch | elbow_out | no |  |  | 3.35 | 300 | Maximum_Iterations_Exceeded |
| A | pitch | lean_in | no |  |  | 3.17 | 300 | Maximum_Iterations_Exceeded |
| A | pitch | neutral | no |  |  | 2.97 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left | arm_forward | no |  |  | 2.96 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left | elbow_out | no |  |  | 2.74 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left | lean_in | no |  |  | 2.56 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left | neutral | no |  |  | 2.51 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right | arm_forward | no |  |  | 2.86 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right | elbow_out | no |  |  | 2.63 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right | lean_in | no |  |  | 2.89 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right | neutral | no |  |  | 2.60 | 300 | Maximum_Iterations_Exceeded |

### wrist fixed straight, spoon, plate

Movement found with a pitch scoop (4 starting guesses, 3 scoop variants, 0 refinements tried).

| solve | variant | start | feasible | step (s) | slots | time (s) | iterations | IPOPT status |
|---|---|---|---|---|---|---|---|---|
| A | pitch | arm_forward | yes |  |  | 2.03 | 258 | Solve_Succeeded |
| A | pitch | elbow_out | no |  |  | 2.34 | 300 | Maximum_Iterations_Exceeded |
| A | pitch | lean_in | yes |  |  | 1.00 | 118 | Solved_To_Acceptable_Level |
| A | pitch | neutral | no |  |  | 2.26 | 274 | Solved_To_Acceptable_Level |
| A | roll_left | arm_forward | no |  |  | 2.35 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left | elbow_out | no |  |  | 2.44 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left | lean_in | no |  |  | 2.64 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left | neutral | no |  |  | 2.46 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right | arm_forward | no |  |  | 2.92 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right | elbow_out | no |  |  | 2.35 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right | lean_in | no |  |  | 2.39 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right | neutral | no |  |  | 3.09 | 300 | Maximum_Iterations_Exceeded |
| B | pitch |  |  | 0.1 | 0 | 9.48 | 100 | Solved_To_Acceptable_Level |

### healthy fork, plate

Movement found (4 starting guesses, 0 refinements tried).

| solve | variant | start | feasible | step (s) | slots | time (s) | iterations | IPOPT status |
|---|---|---|---|---|---|---|---|---|
| A | fork | arm_forward | yes |  |  | 0.56 | 75 | Solved_To_Acceptable_Level |
| A | fork | elbow_out | no |  |  | 1.12 | 160 | Solve_Succeeded |
| A | fork | lean_in | yes |  |  | 0.34 | 46 | Solved_To_Acceptable_Level |
| A | fork | neutral | no |  |  | 1.93 | 268 | Solve_Succeeded |
| B | fork |  |  | 0.1 | 0 | 7.64 | 74 | Solved_To_Acceptable_Level |

## What stopping at the acceptable level costs

IPOPT stops once its acceptable-level tests (`acceptable_tol` 0.3,
constraint violation and complementarity 10⁻², objective change 10⁻³)
hold for 5 iterations in a row, instead of at `ipopt_tol`. Every result is
still checked on the fine grid, so this costs nothing in correctness. It
costs in optimality. On the healthy pitch bite (measured with the straight
spoon, before Task 11a), stage B stopped after 156 iterations at a total
cost of 0.5375. Run to full convergence (Solve_Succeeded, 480–600
iterations) it reached 0.5222, so the stopped answer is about 3%
dearer than the local optimum. Without the stop, IPOPT spent hundreds of
iterations chasing dual infeasibility while the objective moved 0.2%.
`converged` stays true for an acceptable-level stop.

## Tried and rejected

- **Exact Hessian.** About 47 ms per stage A iteration and 1 s per stage B
  iteration, against 7 ms and 60 ms with limited memory. IPOPT added
  Hessian regularisation up to 10⁷ (the problem is strongly non-convex) and
  still hit 300 iterations. Building stage B with it took 39 s.
- **Exact Hessian without the collision rows** (through MX): 0.93 s per
  iteration, 400+ iterations.
- **Objective-only Hessian:** fails.
- **Squared slacks in stage A** (the first form, Σs²): fails under every
  option set tried; linear slacks (Σs) are used.
- **Warm-start options in stage A:** harmful from an infeasible start
  (values end in the thousands); stage A runs without them.
- **asinh rescaling of the rule values; hard constraints without slacks;
  tightening the tolerance in steps; least-squares reach then polish;
  solving the stroke instants first and chaining the others** (with
  limited-memory or exact SX Hessians): none helped.
- **Raising one collision margin for every pair** when the fine check
  failed on a collision: the failures were the hand passing through the
  rim between grid instants (the smooth clearance agreed with MuJoCo to
  0.5 mm), and a margin raised by 6–7 mm for every pair cannot be met
  during the stroke, where the hand passes 2 mm above the table. Replaced
  by collision slots at the failing instants.
- **Denser palm cover** (13 × 10 spheres): no change; the failures were
  sampling, not the cover.
- **Compiling the problems to C** (CasADi JIT, gcc -O1): 204 s to compile
  stage A, solves only 1.3 times faster, and it needs a C compiler.
- **Other IPOPT options in stage A** (`mu_strategy adaptive`, `mu_init`,
  `nlp_scaling_method none`, `limited_memory_max_history`): no help.
- Collisions are not the bottleneck: all 12 collision functions together
  (13 since Task 11a added utensil–table) cost about 250 µs per posture,
  their Jacobians about 400 µs. The time goes into the number of IPOPT
  iterations.

## Video search

Timed by hand, not by `tools/bench_solver.py` (which rewrites this file:
copy this section back after running it). `easybite.video.search.search`
on the test clip's track, `make_track(read_landmarks("tests/data/video/eating_test_landmarks.json"),
115.0, "right", load_defaults())`, with a spoon and `tracked_config(track)`,
once with the clip's hand posture and once with the default one. AMD Ryzen 9
9900X, Python 3.12, one thread. The packaged settings: 4096 poses sampled,
the 250 cheapest screened for the hand, 8 starts refined, short list of 5.

| hand posture | search (s) | model and kinematics (s) | screened poses through the hand | refined poses after merging |
|---|---|---|---|---|
| clip | 2.4 | 0.03 | 66 of 250 | 3 |
| default | 2.3 | 0.03 | 62 of 250 | 3 |

Both hand postures give the same short list, best first. Pose numbers are
`toward_fingers_mm, out_of_palm_mm, toward_thumb_mm,
swing_toward_fingers_deg, tilt_up_deg, roll_deg`; gaps are the working
end's distances from the mouth and the scoop point, recorded and after
stage 2; carry tilt is the largest and the RMS tilt over the carry and the
mouth window; the change is stage 2's RMS change and its largest joint
change. No pose has a warning.

| pose | status | reason | mouth gap (mm) | scoop gap (mm) | carry tilt, largest / RMS (°) | change RMS (°) | largest change |
|---|---|---|---|---|---|---|---|
| (-34.6, 5.0, 58.4, 0.0, -23.2, 27.1) | feasible | The recorded movement works with this pose. | 11.9 → 0.0 | 14.7 → 0.0 | 38.6 / 23.4 → 18.5 / 15.2 | 1.13 | 6.84° shoulder lift at 1.93 s |
| (-27.6, 16.2, 48.5, 0.0, -20.0, 27.1) | feasible | The recorded movement works with this pose. | 15.7 → 0.0 | 15.7 → 0.0 | 41.3 / 25.7 → 19.3 / 15.3 | 1.35 | 7.68° forearm rotation at 1.93 s |
| (-20.5, 19.6, 46.4, 0.0, -21.9, 27.1) | infeasible | The utensil hits the trunk at 0.1 s. | 17.8 → 0.0 | 22.5 → 0.0 | 39.7 / 24.3 → 18.8 / 15.2 | 1.22 | 7.17° forearm rotation at 1.93 s |

The eight starts converge on three poses (all with the swing at its lower
bound and the roll near 27°), so the short list has three, not five. Level
1's search of one condition takes hours; this takes seconds because a pose
is scored along a movement that is already known.
