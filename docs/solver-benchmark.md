# Solver benchmark

Written by `tools/bench_solver.py` (x86_64, Python 3.12.14, CasADi 3.8.2, one thread). Four bites with the test
pose `(0, 15, 20, 20, 0, 0)` and the dish 20 cm from the table edge, 5 cm to
the eating side. IPOPT uses a limited-memory Hessian everywhere, stops at
the acceptable level of `[solver]`, and starts stage B as a warm start (see
`src/easybite/problems.py`).

**The target was missed.** The target was one bite, all scoop variants
included, in under 5 s once the problems are built. Solving takes
30 to 58 s per bite here, up to about 12 times the target.

| bite | outcome | build problems (s, once) | stage A (s) | stage B (s) | bite once built (s) | refinements | stage A iterations | stage B iterations |
|---|---|---|---|---|---|---|---|---|
| healthy spoon, plate | found (roll) | 2.8 | 24.4 | 15.9 | 40.5 | 0 | 2951 | 144 |
| healthy spoon, bowl | not_found (-) | 2.4 | 30.2 | 0.0 | 30.3 | 0 | 3600 | 0 |
| wrist fixed straight, spoon, plate | found (pitch) | 2.1 | 26.5 | 19.8 | 46.4 | 0 | 3360 | 208 |
| healthy fork, plate | found (-) | 0.8 | 3.8 | 54.4 | 58.4 | 1 | 541 | 553 |

Stage A is solved from four starts for each variant (three variants for a
spoon, one for a fork); stage B for the pitch variant and the better roll
side, and again after each refinement. The bite time also includes the
fine-grid checks and the final measures.

**The bowl is not found by the four starts.** No start reaches a feasible
key-instant solution for any variant, at 300, 600 or 3000 iterations. A
verified bowl bite does exist: from a seeded random start (1 of 18 tried
with pitch), stage A became feasible in 145 iterations, at heading 101°,
with postures close to the `elbow_out` start. From there stage B and the
fine check found it in 14 s. The cause is outside the solver. The example
spoon is perfectly straight and the utensil frame forces `up` perpendicular
to the handle, so a level spoon can hardly clear a bowl's rim (rim 6 cm,
food 4.5 cm). Task 11a gives the working end its own axes and ships a
realistic spoon.

## Per solve, problems built

### healthy spoon, plate

Movement found with a roll scoop (4 starting guesses, 3 scoop variants, 0 refinements tried).

| solve | variant | step (s) | slots | time (s) | iterations | IPOPT status |
|---|---|---|---|---|---|---|
| A | pitch |  |  | 1.07 | 136 | Solved_To_Acceptable_Level |
| A | pitch |  |  | 2.38 | 270 | Solved_To_Acceptable_Level |
| A | pitch |  |  | 2.37 | 300 | Maximum_Iterations_Exceeded |
| A | pitch |  |  | 2.47 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 0.78 | 101 | Solved_To_Acceptable_Level |
| A | roll_left |  |  | 1.33 | 154 | Solved_To_Acceptable_Level |
| A | roll_left |  |  | 2.37 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 1.50 | 190 | Solved_To_Acceptable_Level |
| A | roll_right |  |  | 2.53 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.82 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.40 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.36 | 300 | Maximum_Iterations_Exceeded |
| B | pitch | 0.1 | 0 | 9.14 | 81 | Solved_To_Acceptable_Level |
| B | roll_left | 0.1 | 0 | 6.75 | 63 | Solved_To_Acceptable_Level |

### healthy spoon, bowl

No movement found: the utensil cannot keep clear of the rim during loading the food (4 starting guesses, 3 scoop variants, 0 refinements tried).

| solve | variant | step (s) | slots | time (s) | iterations | IPOPT status |
|---|---|---|---|---|---|---|
| A | pitch |  |  | 2.63 | 300 | Maximum_Iterations_Exceeded |
| A | pitch |  |  | 2.68 | 300 | Maximum_Iterations_Exceeded |
| A | pitch |  |  | 2.42 | 300 | Maximum_Iterations_Exceeded |
| A | pitch |  |  | 2.45 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.67 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.36 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.37 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.35 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.63 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.60 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.66 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.38 | 300 | Maximum_Iterations_Exceeded |

### wrist fixed straight, spoon, plate

Movement found with a pitch scoop (4 starting guesses, 3 scoop variants, 0 refinements tried).

| solve | variant | step (s) | slots | time (s) | iterations | IPOPT status |
|---|---|---|---|---|---|---|
| A | pitch |  |  | 2.06 | 262 | Solved_To_Acceptable_Level |
| A | pitch |  |  | 0.78 | 98 | Solved_To_Acceptable_Level |
| A | pitch |  |  | 2.47 | 300 | Maximum_Iterations_Exceeded |
| A | pitch |  |  | 2.47 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.29 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.38 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.25 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.38 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.42 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.39 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.19 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.45 | 300 | Maximum_Iterations_Exceeded |
| B | pitch | 0.1 | 0 | 19.77 | 208 | Solved_To_Acceptable_Level |

### healthy fork, plate

Movement found (4 starting guesses, 1 refinement tried).

| solve | variant | step (s) | slots | time (s) | iterations | IPOPT status |
|---|---|---|---|---|---|---|
| A | fork |  |  | 0.69 | 101 | Solved_To_Acceptable_Level |
| A | fork |  |  | 0.40 | 51 | Solved_To_Acceptable_Level |
| A | fork |  |  | 2.13 | 300 | Maximum_Iterations_Exceeded |
| A | fork |  |  | 0.60 | 89 | Solved_To_Acceptable_Level |
| B | fork | 0.1 | 0 | 28.81 | 287 | Solved_To_Acceptable_Level |
| B | fork | 0.1 | 13 | 25.63 | 266 | Solved_To_Acceptable_Level |

## What stopping at the acceptable level costs

IPOPT stops once its acceptable-level tests (`acceptable_tol` 0.3,
constraint violation and complementarity 10⁻², objective change 10⁻³)
hold for 5 iterations in a row, instead of at `ipopt_tol`. Every result is
still checked on the fine grid, so this costs nothing in correctness. It
costs in optimality. On the healthy pitch bite, stage B stopped after 156
iterations at a total cost of 0.5375. Run to full convergence (Solve_Succeeded,
480–600 iterations) it reached 0.5222, so the stopped answer is about 3%
dearer than the local optimum. Without the stop, IPOPT spent hundreds of
iterations chasing dual infeasibility while the objective moved 0.2%.
`converged` stays true for an acceptable-level stop.

## Known oddities

- **The fork carries the food under the table.** In the healthy fork bite,
  at mid-carry, the fork tip is at z = 0.66 m, below the 0.74 m table top,
  and the forearm hangs under the table's near edge. The rules allow it:
  the table is only a 3 cm slab, and a fork may tilt 60° in the carry, so
  the comfort terms prefer a hanging arm. The fork's refinements were all
  the hand passing through the slab's edge between grid instants on the
  way back up. The verified movement is legal but not realistic. Task 11a
  makes the table solid below its top.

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
  cost about 250 µs per posture, their Jacobians about 400 µs. The time goes
  into the number of IPOPT iterations.
