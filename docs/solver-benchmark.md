# Solver benchmark

Written by `tools/bench_solver.py` (x86_64, Python 3.12.14, CasADi 3.8.2, one thread). Four bites with the test
pose `(0, 15, 20, 20, 0, 0)` and the dish 20 cm from the table edge, 5 cm to
the eating side. IPOPT uses a limited-memory Hessian everywhere, stops at
the acceptable level of `[solver]`, and starts stage B as a warm start (see
`src/easybite/problems.py`).

**The target was missed.** The target was one bite, all scoop variants
included, in under 5 s once the problems are built. Solving takes
11 to 52 s per bite here, up to about 10 times the target.

| bite | outcome | build problems (s, once) | stage A (s) | stage B (s) | bite once built (s) | refinements | stage A iterations | stage B iterations |
|---|---|---|---|---|---|---|---|---|
| healthy spoon, plate | found (roll) | 2.4 | 24.3 | 27.8 | 52.3 | 0 | 2875 | 248 |
| healthy spoon, bowl | not_found (-) | 2.4 | 32.6 | 0.0 | 32.6 | 0 | 3600 | 0 |
| wrist fixed straight, spoon, plate | found (pitch) | 2.0 | 26.1 | 10.0 | 36.2 | 0 | 3199 | 104 |
| healthy fork, plate | found (-) | 0.8 | 4.2 | 6.4 | 10.7 | 0 | 577 | 63 |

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
| healthy spoon, plate | after | 3/4 | 3/4 | 0/4 | found (roll) | 3.0 | 52.3 |
| healthy spoon, bowl | before | 0/4 | 0/4 | 0/4 | not_found | - | 30.3 |
| healthy spoon, bowl | after | 0/4 | 0/4 | 0/4 | not_found | - | 32.6 |

The healthy fork bite's working end is lowest at z = 0.769 m over
the whole bite, above the 0.74 m table top. With the 3 cm table top
it carried the food under the table (z = 0.66 m at mid-carry, the
forearm under the table's near edge).

## Per solve, problems built

### healthy spoon, plate

Movement found with a roll scoop (4 starting guesses, 3 scoop variants, 0 refinements tried).

| solve | variant | step (s) | slots | time (s) | iterations | IPOPT status |
|---|---|---|---|---|---|---|
| A | pitch |  |  | 1.42 | 177 | Solve_Succeeded |
| A | pitch |  |  | 0.94 | 111 | Solved_To_Acceptable_Level |
| A | pitch |  |  | 1.55 | 197 | Solved_To_Acceptable_Level |
| A | pitch |  |  | 2.81 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 1.98 | 237 | Solve_Succeeded |
| A | roll_left |  |  | 1.60 | 202 | Solve_Succeeded |
| A | roll_left |  |  | 1.19 | 151 | Solved_To_Acceptable_Level |
| A | roll_left |  |  | 2.57 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.74 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.57 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.42 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.52 | 300 | Maximum_Iterations_Exceeded |
| B | pitch | 0.1 | 0 | 15.43 | 137 | Solved_To_Acceptable_Level |
| B | roll_left | 0.1 | 0 | 12.35 | 111 | Solved_To_Acceptable_Level |

### healthy spoon, bowl

No movement found: the target is out of reach during loading the food (4 starting guesses, 3 scoop variants, 0 refinements tried).

| solve | variant | step (s) | slots | time (s) | iterations | IPOPT status |
|---|---|---|---|---|---|---|
| A | pitch |  |  | 2.66 | 300 | Maximum_Iterations_Exceeded |
| A | pitch |  |  | 3.36 | 300 | Maximum_Iterations_Exceeded |
| A | pitch |  |  | 2.53 | 300 | Maximum_Iterations_Exceeded |
| A | pitch |  |  | 2.69 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.53 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.74 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.78 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.80 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.54 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.66 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.73 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.61 | 300 | Maximum_Iterations_Exceeded |

### wrist fixed straight, spoon, plate

Movement found with a pitch scoop (4 starting guesses, 3 scoop variants, 0 refinements tried).

| solve | variant | step (s) | slots | time (s) | iterations | IPOPT status |
|---|---|---|---|---|---|---|
| A | pitch |  |  | 1.88 | 239 | Solve_Succeeded |
| A | pitch |  |  | 2.36 | 300 | Maximum_Iterations_Exceeded |
| A | pitch |  |  | 1.19 | 148 | Solved_To_Acceptable_Level |
| A | pitch |  |  | 0.90 | 112 | Solved_To_Acceptable_Level |
| A | roll_left |  |  | 2.52 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.45 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.36 | 300 | Maximum_Iterations_Exceeded |
| A | roll_left |  |  | 2.56 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.43 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.33 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.36 | 300 | Maximum_Iterations_Exceeded |
| A | roll_right |  |  | 2.72 | 300 | Maximum_Iterations_Exceeded |
| B | pitch | 0.1 | 0 | 10.04 | 104 | Solved_To_Acceptable_Level |

### healthy fork, plate

Movement found (4 starting guesses, 0 refinements tried).

| solve | variant | step (s) | slots | time (s) | iterations | IPOPT status |
|---|---|---|---|---|---|---|
| A | fork |  |  | 1.06 | 139 | Solve_Succeeded |
| A | fork |  |  | 1.13 | 160 | Solve_Succeeded |
| A | fork |  |  | 0.72 | 101 | Solved_To_Acceptable_Level |
| A | fork |  |  | 1.32 | 177 | Solve_Succeeded |
| B | fork | 0.1 | 0 | 6.39 | 63 | Solved_To_Acceptable_Level |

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
