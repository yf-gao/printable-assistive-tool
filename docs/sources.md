# Where easybite's numbers come from

Every number the model uses is written in `src/easybite/data/defaults.toml`
or in a condition preset (`src/easybite/data/conditions/*.toml`) as
`{ value = ..., source = "..." }`. This document lists every one of them,
says where it comes from, and says honestly which ones are only estimates.

Each row has a **status**:

- **verified**: the number was read in a source retrieved and read on
  2026-12-16 (the source is named in the row and listed under
  [References](#references)), or computed from numbers read there by the
  rule the row states. Its `source` in the data is a short citation.
- **estimate**: nobody has checked the number against a source, or no
  readable source gave it. Its `source` in the data is `"estimate"`.
  Most numbers are estimates. A few estimates are informed by a source
  that was retrieved and read, but are not a value it publishes; their
  `source` names it in brackets, as `"estimate (ranks from Kee and
  Karwowski 2003)"` for the joint weights, and they are counted with the
  estimates.
- **definition**: the number is a choice of method (a sample count, a
  solver setting, a lock that defines a preset), with nothing to look up.

A number whose `source` is `"benchmark"` is a run-time setting of the video
feature (a frame rate, a sample count, an iteration limit) that was tried
in the motion spike and kept because it ran in acceptable time. Nothing is
looked up for it; `tests/test_sources.py` counts every source other than
`"estimate"` and `"definition"` as a citation, so its rows carry the status
**verified**, and the row says what was measured.

Any other verified number is a published value for healthy adults. None of the
numbers, verified or not, has been validated on people with the conditions
the presets describe.

`tests/test_sources.py` reads the tables below and checks them against the
data: every number has a row, every row's value and source are the data's,
and every number with a citation is verified here (an `"estimate (...)"`
source is an estimate, not a citation). Each table has exactly
the columns `key | value | source | where in the source | status`; keys
are the dotted path of the number (`joints.elbow_bend.range_max`,
`conditions.stiff-elbow.joint.elbow_bend.range_min`). Lists are written
`[a, b, c]`.

## References

Each was retrieved on 2026-12-16. Books that could not be retrieved
(Norkin and White; Winter) are cited through the retrievable copy or
secondary source named here.

- **[KK]** Kee D., Karwowski W. (2003). Ranking systems for evaluation of
  joint and joint motion stressfulness based on perceived discomforts.
  *Applied Ergonomics* 34(2): 167–176. Read in full from the copy at
  <https://iems.ucf.edu/wp-content/uploads/2015/03/Ranking-systems-for-evaluation-of-joint-and-joint-motion-stressfulness-based-on-perceived-discomforts.pdf>:
  Table 5 (p. 174), Table 6 (p. 175), subjects (§2.1), procedure (§2.3.3).
- **[H]** Holsman Physical Therapy and Wellness, "Range of motion norms"
  pages, <https://holsmanwellness.com/tools/range-of-motion-norms/> —
  `shoulder/`, `elbow-forearm/`, `wrist-hand/`, `cervical-spine/` and
  `thoracolumbar-spine/`. A secondary source: the shoulder, elbow and
  wrist pages cite individual values (the table itself is not reproduced)
  from Norkin C.C., White D.J., *Measurement of Joint Motion: A Guide to
  Goniometry*, 5th ed., F.A. Davis, 2016, Appendix A, Tables A.1 and A.3,
  AAOS column. The cervical page cites Botman M. et al. (2020), *Plastic
  and Reconstructive Surgery Global Open* 8(7): e2907, Supplementary
  Digital Content 1, "Normal ROM values according to AAOS". The
  thoracolumbar page gives no AAOS value.
- **[G]** Goniometer (smartphone app), "Normal Range of Motion (ROM)
  Values — AAOS Chart by Joint", <https://goniometer.io/range-of-motion>.
  A second, independent secondary source, used only as a cross-check of
  [H]; it attributes its values to AAOS, *Joint Motion: Method of
  Measuring and Recording* (1965), and gives no thoracolumbar values.
- **[W]** Winter D.A., *Biomechanics and Motor Control of Human
  Movement*, Wiley: p. 83, Figure 4.1 (segment lengths as fractions of
  height H, after Drillis and Contini 1966) and p. 86, Table 4.1
  (anthropometric data, after Dempster). Read in the two-page excerpt at
  <https://courses.grainger.illinois.edu/me481/sp2021/Anthro-Winter.pdf>;
  the excerpt does not print the edition or year.
- **[BU]** Bundhoo V. (2009). *Design and evaluation of a shape memory
  alloy-based tendon-driven actuation system for biomimetic artificial
  fingers.* MASc thesis, University of Victoria, Table 4.1 (pp. 64–65),
  <https://dspace.library.uvic.ca/bitstreams/8dc1ba23-5b2f-4f15-98dd-310eb4f0c9b4/download>.
  Gives the index finger coefficients of Buchholz B., Armstrong T.J.,
  Goldstein S.A. (1992), Anthropometric data for describing the
  kinematics of the human hand, *Ergonomics* 35(3): 261–273 (not
  retrievable); its lengths (44.8, 26.2, 17.7 mm for a 182.9 mm hand)
  confirm the coefficients' arithmetic.
- **[PA]** Parida P.K., Biswal B.B., Thatoi D.N., "Kinematic Analysis of
  an Anthropomorphic Robot Hand", NIT Rourkela repository,
  <https://dspace.nitrkl.ac.in/dspace/bitstream/2080/1750/1/Kinematic%20Analysis%20of%20an%20Anthropomorphic%20Robot%20Hand.pdf>,
  Tables 4 and 5, attributed to Buchholz et al. 1992 (its reference 7).
  The copy shows no year.
- **[LB]** Leroux M., Brisebois S. (2018). Mathematical Description of
  Functional Motion and Application as a Feeding Mode for General Purpose
  Assistive Robots. Extended abstract, IROS 2018 workshop,
  <https://www.idiap.ch/workshop/iros2018/files/03f-extended-abstract.pdf/@@download/file/03f-extended-abstract.pdf>,
  §II.A–B, equation 7. This is the constant-forward-velocity scooping
  abstract the design names. Its scoop was "chosen empirically ... based
  on our observations of a normal-looking scooping motion" for a robot
  arm; it is not a measurement of people.
  Its numbers are recorded beside the scoop rows but not adopted.

## Values changed by this check

| key | old | new | source |
|---|---|---|---|
| `joints.shoulder_lift.range_max` | 150 | 180 | AAOS [H], [G] |
| `joints.trunk_lean_forward.weight` | 4 | 2 | [KK] |
| `joints.trunk_lean_side.weight` | 4 | 6 | [KK] |
| `joints.trunk_twist.weight` | 4 | 2 | [KK] |
| `joints.neck_bend.weight` | 3 | 2 | [KK] |
| `joints.shoulder_plane.weight` | 3 | 4 | [KK] |
| `joints.shoulder_lift.weight` | 3 | 1.5 | [KK] |
| `joints.shoulder_rotation.weight` | 3 | 4 | [KK] |
| `joints.forearm_rotation.weight` | 1.5 | 1 | [KK] |
| `joints.wrist_side.weight` | 2 | 3.5 | [KK] |

## Joint weights: mapping from Kee and Karwowski 2003

The weights (`[joints.*] weight`) multiply each joint's posture cost. They
are taken from the ranks in [KK] Table 5 ("Comparison of ranking systems
for stressfulness of the joint motions", p. 174), **sitting** column,
because the model's person sits. The ranks are relative to elbow flexion,
which has rank 1, so the elbow keeps weight 1. The paper treats the ranks
as a ratio scale ("hip flexion ... with the rank of 8 has 8 times the
perceived discomfort of the elbow flexion", p. 174), so where a model
joint covers two of the paper's motions, one in each direction, its weight
is the mean of their ranks. A motion with no sitting rank ("NA") is left
out.

| model joint | [KK] Table 5 motions (sitting rank) | weight |
|---|---|---|
| `trunk_lean_forward` | lower back flexion (2); lower back extension not rated sitting (8 standing) | 2 |
| `trunk_lean_side` | lower back lateral bending (6) | 6 |
| `trunk_twist` | lower back rotation (2) | 2 |
| `neck_bend` | neck flexion (2), neck extension (2) | 2 |
| `shoulder_plane` | shoulder adduction, the arm moved across the body (4) | 4 |
| `shoulder_lift` | shoulder flexion (2), shoulder abduction (1) | 1.5 |
| `shoulder_rotation` | shoulder medial rotation (2), lateral rotation (6) | 4 |
| `elbow_bend` | elbow flexion (1) | 1 |
| `forearm_rotation` | elbow supination (1), pronation (1) | 1 |
| `wrist_bend` | wrist flexion (2), wrist extension (2) | 2 |
| `wrist_side` | wrist radial deviation (4), ulnar deviation (3) | 3.5 |

The weights are marked as estimates (`"estimate (ranks from Kee and
Karwowski 2003)"`, status estimate), not as verified numbers: the ranks
are read from the paper, but turning them into the model's eleven weights
is a judgement (below), and the design calls for the weights to stay
estimates for people with arthritis and the other conditions, whatever
their citation.

Caveats, which apply to every weight row:

- **The ratings come from healthy people holding still postures.** Twenty
  healthy male students (§2.1) held each posture for 60 s without a load
  and rated its discomfort (§2.3.3). They say nothing about moving, about
  people with arthritis or other conditions, or about women. For the
  people this tool is for, the weights are a starting point, not a
  measurement.
- **The mapping is a judgement.** The paper's joints are not the model's.
  The model's trunk leans at the hip, so its forward lean also contains
  hip flexion, which the paper ranks 8 when sitting; the lower back's rank
  is used because the model calls the joint the trunk. The paper has no
  motion that changes the plane in which the raised arm moves; shoulder
  adduction (the arm brought across the body, after Chaffin and Andersson
  1991 and Kroemer et al. 1994, which the paper follows for its shoulder
  definitions) is the nearest. Shoulder extension (rank 3) is left out of
  `shoulder_lift` because the model's plane range does not reach behind
  the body.
- One weight is used for both directions of a joint, so a joint whose two
  directions differ (shoulder rotation 2 and 6, wrist deviation 4 and 3)
  is weighted by their mean in both directions.
- The paper's own joint ranking (Table 6: elbow 1, neck 2, wrist 3,
  shoulder 4 and lower back 4 when sitting) was not used: Table 5 ranks
  single motions, which match the model's joints more closely.

## RULA

The RULA tables in `src/easybite/rula.py` are McAtamney L., Corlett E.N.
(1993), RULA: a survey method for the investigation of work-related upper
limb disorders, *Applied Ergonomics* 24(2): 91–99. Tables A, B and C are
transcribed from The Ergonomics Center (NC State University), "RULA Quick
Reference Tables" (2020),
<https://ergocenter.ncsu.edu/wp-content/uploads/sites/358/2025/12/RULA-Quick-Reference-Tables-2020.pdf>,
and the angle bands from the same centre's worksheet
"TEC-RULA-Calculator-2024.xlsx",
<https://ergocenter.ncsu.edu/wp-content/uploads/sites/358/2025/11/TEC-RULA-Calculator-2024.xlsx>
(both retrieved 2026-12-16 in Task 13; see the module docstring). The
thresholds in `[rula]` that decide how the model's angles are read as
RULA's inputs are this project's estimates; they are in the table below.

## Sources tried and not used

- **AAOS norms, other routes.** The F.A. Davis online copy of Norkin and
  White's normative values page and the Physiopedia "Range of Motion
  Normative Values" page both refused the fetch (HTTP 403). Botman et
  al.'s supplementary table (`cdn-links.lww.com`) answered HTTP 402. The
  1965 AAOS booklet is on archive.org for borrowing only; not read.
  Donnelly et al. 2013, "Clinical Assessment of the Shoulder" (Open
  Orthopaedics Journal, PMC3785041, read through Europe PMC) gives
  measured shoulder ranges of a study sample, not the AAOS norms. The CDC
  public-use normal range of motion dataset protocol
  (<https://stacks.cdc.gov/view/cdc/153156/cdc_153156_DS1.pdf>) gives
  measured means, not AAOS norms, and was not used.
- **Thoracolumbar (trunk) ranges.** No retrieved source gave an AAOS
  value: [H] leaves them blank and [G] lists none. Other web charts were
  found in search results but not read.
- **Buchholz et al. 1992 (finger lengths).** The paper itself is
  paywalled. Buchholz and Armstrong 1992, "A kinematic model of the human
  hand to evaluate its prehensile capabilities", *J. Biomechanics* 25(2):
  149–162 (University of Michigan Deep Blue copy) defers the coefficients
  to Buchholz 1989 and prints none. Tsakonas et al. 2026 (Healthcare
  Technology Letters, PMC13058727 via Europe PMC) and Cao et al. 2021
  (Applied Sciences 11: 5857) compare with Buchholz but print only their
  own coefficients.
- **Marler et al. 2005** (SAE 2005-01-2680), the limit-penalty shape: the
  paper is behind SAE's paywall; the University of Iowa record gives only
  the abstract, which confirms a penalty for joints near their limits but
  no numbers. Ma et al. 2009 (arXiv 0911.1685) prints a related
  discomfort function but attributes it to Yang et al. 2004; not used.
- **Cruse et al. 1990** (Biological Cybernetics 62: 519–528), the
  U-shaped cost: the publisher's page redirects to a sign-in; not read.
  The model uses the shape only; no number is taken from it.
- **The Lincoln workshop paper on scooping trajectories** (named in spec
  section 6 without an address): searches did not identify it; not read.

## The numbers

### joints

Joint ranges, neutral postures, strength limits and weights (`[joints.*]`). Angles in degrees, strengths in N·m.

A strength limit is a hard rule, but like every rule it is checked within
the solver's tolerance, `solver.feasible_below` (0.05): a movement counts
as found when each joint's holding torque is at most 1.05 times its
strength. A found movement may therefore use up to 105% of a joint's
strength, and a report's "highest effort" can read up to 105%.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `joints.trunk_lean_forward.range_min` | -25 | estimate | Not checked: no AAOS thoracolumbar value was readable in a retrieved source ([H] leaves it blank). The model leans the trunk at the hip, which mixes hip and spine movement. | estimate |
| `joints.trunk_lean_forward.range_max` | 60 | estimate | As range_min. | estimate |
| `joints.trunk_lean_forward.neutral` | 0 | estimate | Not checked: the cost's preferred angle, chosen for the model. | estimate |
| `joints.trunk_lean_forward.strength_pos` | 150 | estimate | Not checked. | estimate |
| `joints.trunk_lean_forward.strength_neg` | 150 | estimate | Not checked. | estimate |
| `joints.trunk_lean_forward.weight` | 2 | estimate (ranks from Kee and Karwowski 2003) | Table 5 p. 174, sitting: lower back flexion 2 (extension not rated sitting) [KK]. Was 4. Ratings from 20 healthy young men holding still postures; not checked for people with these conditions. | estimate |
| `joints.trunk_lean_side.range_min` | -35 | estimate | As trunk_lean_forward.range_min. | estimate |
| `joints.trunk_lean_side.range_max` | 35 | estimate | As trunk_lean_forward.range_min. | estimate |
| `joints.trunk_lean_side.neutral` | 0 | estimate | Not checked: the cost's preferred angle, chosen for the model. | estimate |
| `joints.trunk_lean_side.strength_pos` | 150 | estimate | Not checked. | estimate |
| `joints.trunk_lean_side.strength_neg` | 150 | estimate | Not checked. | estimate |
| `joints.trunk_lean_side.weight` | 6 | estimate (ranks from Kee and Karwowski 2003) | Table 5 p. 174, sitting: lower back lateral bending 6 [KK]. Was 4. Ratings from 20 healthy young men holding still postures; not checked for people with these conditions. | estimate |
| `joints.trunk_twist.range_min` | -45 | estimate | As trunk_lean_forward.range_min. | estimate |
| `joints.trunk_twist.range_max` | 45 | estimate | As trunk_lean_forward.range_min. | estimate |
| `joints.trunk_twist.neutral` | 0 | estimate | Not checked: the cost's preferred angle, chosen for the model. | estimate |
| `joints.trunk_twist.strength_pos` | 150 | estimate | Not checked. | estimate |
| `joints.trunk_twist.strength_neg` | 150 | estimate | Not checked. | estimate |
| `joints.trunk_twist.weight` | 2 | estimate (ranks from Kee and Karwowski 2003) | Table 5 p. 174, sitting: lower back rotation 2 [KK]. Was 4. Ratings from 20 healthy young men holding still postures; not checked for people with these conditions. | estimate |
| `joints.neck_bend.range_min` | -45 | AAOS, Botman et al. 2020 | Cervical extension 45°, AAOS column [H] (cervical spine page, citing Botman et al. 2020, SDC 1); same on [G]. | verified |
| `joints.neck_bend.range_max` | 45 | AAOS, Botman et al. 2020 | Cervical flexion 45°, AAOS column [H] (cervical spine page); same on [G]. | verified |
| `joints.neck_bend.neutral` | 0 | estimate | Not checked: the cost's preferred angle, chosen for the model. | estimate |
| `joints.neck_bend.strength_pos` | 20 | estimate | Not checked. | estimate |
| `joints.neck_bend.strength_neg` | 20 | estimate | Not checked. | estimate |
| `joints.neck_bend.weight` | 2 | estimate (ranks from Kee and Karwowski 2003) | Table 5 p. 174, sitting: neck flexion 2, extension 2 [KK]. Was 3. Ratings from 20 healthy young men holding still postures; not checked for people with these conditions. | estimate |
| `joints.shoulder_plane.range_min` | -30 | estimate | Not checked: the retrieved pages give no AAOS horizontal abduction or adduction. | estimate |
| `joints.shoulder_plane.range_max` | 130 | estimate | As range_min. | estimate |
| `joints.shoulder_plane.neutral` | 30 | estimate | Not checked. | estimate |
| `joints.shoulder_plane.strength_pos` | 40 | estimate | Not checked. | estimate |
| `joints.shoulder_plane.strength_neg` | 40 | estimate | Not checked. | estimate |
| `joints.shoulder_plane.weight` | 4 | estimate (ranks from Kee and Karwowski 2003) | Table 5 p. 174, sitting: shoulder adduction 4, the arm moved across the body [KK]. Was 3. Ratings from 20 healthy young men holding still postures; not checked for people with these conditions. | estimate |
| `joints.shoulder_lift.range_min` | 0 | estimate | 0 is the arm hanging; the coordinate goes no lower. | estimate |
| `joints.shoulder_lift.range_max` | 180 | AAOS, Norkin and White 2016 | Shoulder flexion 180°, abduction 180°, AAOS column [H] (shoulder page); same on [G]. The model has one shoulder joint, the arm against the trunk, so the whole movement's value is used. Was 150. | verified |
| `joints.shoulder_lift.neutral` | 0 | estimate | Not checked: the cost's preferred angle, chosen for the model. | estimate |
| `joints.shoulder_lift.strength_pos` | 50 | estimate | Not checked. | estimate |
| `joints.shoulder_lift.strength_neg` | 50 | estimate | Not checked. | estimate |
| `joints.shoulder_lift.weight` | 1.5 | estimate (ranks from Kee and Karwowski 2003) | Table 5 p. 174, sitting: shoulder flexion 2, abduction 1; mean 1.5 [KK]. Was 3. Ratings from 20 healthy young men holding still postures; not checked for people with these conditions. | estimate |
| `joints.shoulder_rotation.range_min` | -90 | AAOS, Norkin and White 2016 | Shoulder external (lateral) rotation 90°, AAOS column [H] (shoulder page); same on [G]. | verified |
| `joints.shoulder_rotation.range_max` | 70 | AAOS, Norkin and White 2016 | Shoulder internal (medial) rotation 70°, AAOS column [H] (shoulder page); same on [G]. | verified |
| `joints.shoulder_rotation.neutral` | 0 | estimate | Not checked: the cost's preferred angle, chosen for the model. | estimate |
| `joints.shoulder_rotation.strength_pos` | 30 | estimate | Not checked. | estimate |
| `joints.shoulder_rotation.strength_neg` | 30 | estimate | Not checked. | estimate |
| `joints.shoulder_rotation.weight` | 4 | estimate (ranks from Kee and Karwowski 2003) | Table 5 p. 174, sitting: shoulder medial rotation 2, lateral rotation 6; mean 4 [KK]. Was 3. Ratings from 20 healthy young men holding still postures; not checked for people with these conditions. | estimate |
| `joints.elbow_bend.range_min` | 0 | AAOS, Norkin and White 2016 | Elbow extension 0°, AAOS column [H] (elbow and forearm page); same on [G]. | verified |
| `joints.elbow_bend.range_max` | 150 | AAOS, Norkin and White 2016 | Elbow flexion 150°, AAOS column [H] (elbow and forearm page); same on [G]. | verified |
| `joints.elbow_bend.neutral` | 80 | estimate | Not checked. | estimate |
| `joints.elbow_bend.strength_pos` | 50 | estimate | Not checked. | estimate |
| `joints.elbow_bend.strength_neg` | 50 | estimate | Not checked. | estimate |
| `joints.elbow_bend.weight` | 1 | estimate (ranks from Kee and Karwowski 2003) | Table 5 p. 174, sitting: elbow flexion 1, the reference rank [KK]. Ratings from 20 healthy young men holding still postures; not checked for people with these conditions. | estimate |
| `joints.forearm_rotation.range_min` | -80 | AAOS, Norkin and White 2016 | Supination 80°, AAOS column [H] (elbow and forearm page); same on [G]. | verified |
| `joints.forearm_rotation.range_max` | 80 | AAOS, Norkin and White 2016 | Pronation 80°, AAOS column [H] (elbow and forearm page); same on [G]. | verified |
| `joints.forearm_rotation.neutral` | 0 | estimate | Not checked: the cost's preferred angle, chosen for the model. | estimate |
| `joints.forearm_rotation.strength_pos` | 7 | estimate | Not checked. | estimate |
| `joints.forearm_rotation.strength_neg` | 7 | estimate | Not checked. | estimate |
| `joints.forearm_rotation.weight` | 1 | estimate (ranks from Kee and Karwowski 2003) | Table 5 p. 174, sitting: elbow supination 1, pronation 1 [KK]. Was 1.5. Ratings from 20 healthy young men holding still postures; not checked for people with these conditions. | estimate |
| `joints.wrist_bend.range_min` | -70 | AAOS, Norkin and White 2016 | Wrist extension 70°, AAOS column [H] (wrist and hand page); same on [G]. | verified |
| `joints.wrist_bend.range_max` | 80 | AAOS, Norkin and White 2016 | Wrist flexion 80°, AAOS column [H] (wrist and hand page); same on [G]. | verified |
| `joints.wrist_bend.neutral` | 0 | estimate | Not checked: the cost's preferred angle, chosen for the model. | estimate |
| `joints.wrist_bend.strength_pos` | 8 | estimate | Not checked. | estimate |
| `joints.wrist_bend.strength_neg` | 8 | estimate | Not checked. | estimate |
| `joints.wrist_bend.weight` | 2 | estimate (ranks from Kee and Karwowski 2003) | Table 5 p. 174, sitting: wrist flexion 2, extension 2 [KK]. Ratings from 20 healthy young men holding still postures; not checked for people with these conditions. | estimate |
| `joints.wrist_side.range_min` | -20 | AAOS, Norkin and White 2016 | Radial deviation 20°, AAOS column [H] (wrist and hand page); same on [G]. | verified |
| `joints.wrist_side.range_max` | 30 | AAOS, Norkin and White 2016 | Ulnar deviation 30°, AAOS column [H] (wrist and hand page); same on [G]. | verified |
| `joints.wrist_side.neutral` | 0 | estimate | Not checked: the cost's preferred angle, chosen for the model. | estimate |
| `joints.wrist_side.strength_pos` | 8 | estimate | Not checked. | estimate |
| `joints.wrist_side.strength_neg` | 8 | estimate | Not checked. | estimate |
| `joints.wrist_side.weight` | 3.5 | estimate (ranks from Kee and Karwowski 2003) | Table 5 p. 174, sitting: wrist radial deviation 4, ulnar deviation 3; mean 3.5 [KK]. Was 2. Ratings from 20 healthy young men holding still postures; not checked for people with these conditions. | estimate |

### body

Body proportions (`[body]`): lengths as fractions of stature, masses as fractions of body mass, centres of mass as fractions of segment length.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `body.hip_above_seat` | 0.045 | estimate | Not checked: Winter's figure is of a standing person. | estimate |
| `body.trunk_length` | 0.288 | Winter, Fig. 4.1 | Fig. 4.1 p. 83: shoulder joint 0.818H minus hip joint 0.530H [W]. | verified |
| `body.shoulder_half_width` | 0.129 | Winter, Fig. 4.1 | Fig. 4.1 p. 83: 0.129H from the midline to the shoulder joint [W]. | verified |
| `body.upper_arm` | 0.186 | Winter, Fig. 4.1 | Fig. 4.1 p. 83: 0.186H [W]. | verified |
| `body.forearm` | 0.146 | Winter, Fig. 4.1 | Fig. 4.1 p. 83: 0.146H [W]. | verified |
| `body.hand_length` | 0.108 | Winter, Fig. 4.1 | Fig. 4.1 p. 83: 0.108H, wrist to fingertip [W]. | verified |
| `body.trunk_half_depth` | 0.06 | estimate | Not checked. | estimate |
| `body.trunk_side_offset` | 0.04 | estimate | Not checked. | estimate |
| `body.head_radius` | 0.055 | estimate | Not checked: Fig. 4.1 gives the head 0.130H tall (chin to crown); the model's sphere is not taken from it. | estimate |
| `body.head_centre_up` | 0.105 | estimate | Not checked. | estimate |
| `body.head_centre_forward` | 0.02 | estimate | Not checked. | estimate |
| `body.mouth_up` | 0.078 | estimate | Not checked. | estimate |
| `body.mouth_forward` | 0.085 | estimate | Not checked. | estimate |
| `body.upper_arm_radius` | 0.027 | estimate | Not checked. | estimate |
| `body.forearm_radius` | 0.022 | estimate | Not checked. | estimate |
| `body.trunk_mass` | 0.497 | Winter, Table 4.1 | Table 4.1 p. 86: trunk (greater trochanter to glenohumeral joint) 0.497 M [W]. | verified |
| `body.head_mass` | 0.081 | Winter, Table 4.1 | Table 4.1 p. 86: head and neck 0.081 M [W]. | verified |
| `body.upper_arm_mass` | 0.028 | Winter, Table 4.1 | Table 4.1 p. 86: upper arm 0.028 M [W]. | verified |
| `body.forearm_mass` | 0.016 | Winter, Table 4.1 | Table 4.1 p. 86: forearm 0.016 M [W]. | verified |
| `body.hand_mass` | 0.006 | Winter, Table 4.1 | Table 4.1 p. 86: hand 0.006 M [W]. | verified |
| `body.upper_arm_com` | 0.436 | Winter, Table 4.1 | Table 4.1 p. 86: upper arm, centre of mass 0.436 of the length from the proximal end [W]. | verified |
| `body.forearm_com` | 0.43 | Winter, Table 4.1 | Table 4.1 p. 86: forearm, 0.430 from the proximal end [W]. | verified |
| `body.hand_com` | 0.506 | estimate | Table 4.1 p. 86 gives 0.506, but of the wrist axis to knuckle II of the middle finger [W]; the model applies it to the whole hand length (wrist to fingertip), so it is not the source's quantity. | estimate |

### hand

Hand shape and postures (`[hand]`, `[hand.postures.*]`).

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `hand.palm_length` | 0.56 | estimate | Not checked. | estimate |
| `hand.palm_breadth` | 0.44 | estimate | Not checked. | estimate |
| `hand.palm_thickness` | 0.15 | estimate | Not checked. | estimate |
| `hand.finger_radius` | 0.045 | estimate | Not checked. | estimate |
| `hand.finger_spacing` | 0.11 | estimate | Not checked. | estimate |
| `hand.thumb_base_distal` | 0.2 | estimate | Not checked. | estimate |
| `hand.index` | [0.245, 0.143, 0.097] | Buchholz et al. 1992 | Table 4.1 pp. 64–65 [BU]: proximal 0.245, middle 0.143, distal 0.097, the Buchholz et al. 1992 coefficients. | verified |
| `hand.middle` | [0.266, 0.17, 0.108] | estimate | [PA] Table 5 has the middle and distal values but proximal 0.277; its index proximal (0.265) contradicts [BU] (0.245), so its proximal column is not trusted. Not changed. | estimate |
| `hand.ring` | [0.244, 0.165, 0.107] | estimate | As hand.middle; [PA] gives proximal 0.259. | estimate |
| `hand.little` | [0.204, 0.117, 0.093] | estimate | As hand.middle; [PA] gives proximal 0.206. | estimate |
| `hand.thumb` | [0.251, 0.196, 0.158] | estimate | [PA] Tables 4 and 5 give metacarpal 0.251, proximal 0.196, distal 0.158, attributed to Buchholz et al. 1992; the proximal value is from the column not trusted (see hand.middle), and no other retrieved source gives the thumb. Not relied on. | estimate |
| `hand.postures.flat.fingers` | [0, 0, 0] | estimate | Not checked. | estimate |
| `hand.postures.flat.thumb` | [0, 0, 0, 0] | estimate | Not checked. | estimate |
| `hand.postures.relaxed.fingers` | [30, 40, 20] | estimate | Not checked. | estimate |
| `hand.postures.relaxed.thumb` | [30, 10, 15, 10] | estimate | Not checked. | estimate |
| `hand.postures.gripping.fingers` | [70, 80, 40] | estimate | Not checked. | estimate |
| `hand.postures.gripping.thumb` | [40, 30, 30, 30] | estimate | Not checked. | estimate |

### scene

Chair, table and dishes (`[scene]`, `[scene.plate]`, `[scene.bowl]`).

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `scene.seat_height_cm` | 45 | estimate | Not checked. | estimate |
| `scene.table_height_cm` | 74 | estimate | Not checked. | estimate |
| `scene.edge_distance_cm` | 10 | estimate | Not checked. | estimate |
| `scene.table_depth_cm` | 80 | estimate | Not checked. | estimate |
| `scene.table_width_cm` | 120 | estimate | Not checked. | estimate |
| `scene.from_edge_cm` | 20 | estimate | Not checked. | estimate |
| `scene.sideways_cm` | 5 | estimate | Not checked. | estimate |
| `scene.radius_cm` | 5 | estimate | Not checked. | estimate |
| `scene.ring_points` | 6 | definition | Chosen for the method; nothing to look up. | definition |
| `scene.rim_tube_radius_mm` | 3 | definition | Chosen for the method; nothing to look up. | definition |
| `scene.plate.radius_cm` | 13 | estimate | Not checked; [LB] §III.A only says a plate radius around 10–15 cm can be assumed. | estimate |
| `scene.plate.inner_radius_cm` | 10 | estimate | Not checked. | estimate |
| `scene.plate.rim_height_cm` | 2 | estimate | Not checked. | estimate |
| `scene.plate.floor_thickness_cm` | 0.5 | estimate | Not checked. | estimate |
| `scene.plate.food_surface_cm` | 3 | estimate | Not checked. | estimate |
| `scene.bowl.radius_cm` | 8 | estimate | Not checked. | estimate |
| `scene.bowl.inner_radius_cm` | 6.5 | estimate | Not checked. | estimate |
| `scene.bowl.rim_height_cm` | 6 | estimate | Not checked. | estimate |
| `scene.bowl.floor_thickness_cm` | 0.8 | estimate | Not checked. | estimate |
| `scene.bowl.food_surface_cm` | 4.5 | estimate | Not checked. | estimate |

### bite

The bite task (`[bite]`).

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `bite.clearance_cm` | 5 | estimate | Not checked. | estimate |
| `bite.position_tolerance_mm` | 3 | estimate | Not checked. | estimate |
| `bite.stroke_position_tolerance_mm` | 2 | estimate | Not checked. | estimate |
| `bite.spoon_level_tolerance_deg` | 15 | estimate | Not checked. | estimate |
| `bite.scoop_entry_tilt_deg` | 30 | estimate | Not adopted: [LB] §II.B, eq. 7, y(z) = −0.025z³ + 0.225z² − 0.6z (cm), starts at slope −0.6, a tilt of arctan 0.6 = 30.96° (31°). That is a robot trajectory chosen by eye for another spoon and food, not a measurement of people, so this stays an estimate. | estimate |
| `bite.scoop_stroke_cm` | 4 | estimate | Not adopted: [LB] §II.B gives 'going down 0.5cm while going forward 2cm'. Not a measurement of people, and 2 cm is under half the example spoon's 55 mm bowl, so this stays an estimate. | estimate |
| `bite.scoop_depth_cm` | 1 | estimate | Not adopted: [LB] §II.B gives 0.5 cm (see scoop_stroke_cm), its path ending at its lowest point; this stays an estimate. | estimate |
| `bite.scoop_drag_n` | 1 | estimate | Not checked. | estimate |
| `bite.scoop_tilt_tolerance_deg` | 10 | estimate | Not checked. | estimate |
| `bite.fork_descent_cm` | 2 | estimate | Not checked. | estimate |
| `bite.fork_press_tolerance_deg` | 20 | estimate | Not checked. | estimate |
| `bite.fork_press_force_n` | 5 | estimate | Not checked. | estimate |
| `bite.fork_carry_tolerance_deg` | 60 | estimate | Not checked. | estimate |
| `bite.press_position_tolerance_mm` | 5 | estimate | Not checked. | estimate |
| `bite.fork_press_fraction` | 0.3 | estimate | Not checked. | estimate |
| `bite.scoop_edge_margin_cm` | 1 | estimate | Not checked. | estimate |
| `bite.mouth_cone_half_angle_deg` | 60 | estimate | Not checked. | estimate |
| `bite.food_mass_g` | 15 | estimate | Not checked. | estimate |
| `bite.collision_margin_mm` | 2 | estimate | Not checked. | estimate |
| `bite.reach_in_s` | 0.6 | estimate | Not checked. | estimate |
| `bite.stroke_s` | 1 | estimate | Not checked; [LB] gives bites per minute, not phase durations. | estimate |
| `bite.press_s` | 0.6 | estimate | Not checked. | estimate |
| `bite.lift_s` | 0.6 | estimate | Not checked. | estimate |
| `bite.carry_s` | 1.5 | estimate | Not checked. | estimate |
| `bite.mouth_s` | 0.5 | estimate | Not checked. | estimate |
| `bite.return_s` | 1.5 | estimate | Not checked. | estimate |

### cost

Movement cost (`[cost]`).

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `cost.balance_posture` | 1 | estimate | Not checked. | estimate |
| `cost.balance_effort` | 1 | estimate | Not checked. | estimate |
| `cost.balance_smoothness` | 0.1 | estimate | Not checked. | estimate |
| `cost.balance_spoon_jerk` | 0 | definition | Chosen for the method; nothing to look up. | definition |
| `cost.limit_zone` | 0.1 | estimate | Not checked: the penalty near limits follows Marler et al. 2005 in shape only (abstract read; the paper's numbers were not retrievable). | estimate |
| `cost.limit_penalty` | 1 | estimate | As limit_zone. | estimate |

### search

Pose search (`[search]`).

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `search.n_round1` | 200 | definition | Chosen for the method; nothing to look up. | definition |
| `search.n_round2` | 100 | definition | Chosen for the method; nothing to look up. | definition |
| `search.shortlist` | 5 | definition | Chosen for the method; nothing to look up. | definition |
| `search.pose_timeout_s` | 900 | definition | Chosen for the method; nothing to look up. | definition |
| `search.worker_start_timeout_s` | 120 | definition | Chosen for the method; nothing to look up. | definition |
| `search.round2_spread` | 0.1 | definition | Chosen for the method; nothing to look up. | definition |
| `search.thin_unit_mm` | 100 | definition | Chosen for the method; nothing to look up. | definition |
| `search.thin_unit_deg` | 90 | definition | Chosen for the method; nothing to look up. | definition |
| `search.shift_mm` | 5 | definition | Chosen for the method; nothing to look up. | definition |
| `search.shift_deg` | 5 | definition | Chosen for the method; nothing to look up. | definition |
| `search.toward_fingers_mm` | [-40, 60] | estimate | Not checked. | estimate |
| `search.out_of_palm_mm` | [5, 50] | estimate | Not checked. | estimate |
| `search.toward_thumb_mm` | [-40, 60] | estimate | Not checked. | estimate |
| `search.swing_toward_fingers_deg` | [0, 90] | estimate | Not checked. Below 0 the utensil points back toward the wrist, which the project's owner judged not a natural hold (`docs/validation.md`, "Owner checkpoint"). | estimate |
| `search.tilt_up_deg` | [-60, 60] | estimate | Not checked. | estimate |
| `search.roll_deg` | [-90, 90] | estimate | Not checked. | estimate |
| `search.hand_overlap_mm` | 2 | estimate | Not checked. | estimate |

### solver

The optimiser (`[solver]`). These are numerical settings of the method, not facts about people.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `solver.clearance_softness_mm` | 0.5 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.control_spacing_s` | 0.3 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.dt_solve_s` | 0.1 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.dt_verify_s` | 0.025 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.max_refinements` | 3 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.feasible_below` | 0.05 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.ipopt_max_iter` | 300 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.ipopt_tol` | 0.0001 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.acceptable_tol` | 0.3 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.acceptable_constr_viol_tol` | 0.01 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.acceptable_compl_inf_tol` | 0.01 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.acceptable_obj_change_tol` | 0.001 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.acceptable_iter` | 5 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.mu_init` | 0.0001 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.collision_slots` | 24 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.slot_buffer_mm` | 5 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.stage_a_regularisation` | 0.001 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.near_bound_deg` | 0.5 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.release_deg` | 1 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.start_table_clearance_mm` | 20 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.start_raise_step_deg` | 5 | definition | Chosen for the method; nothing to look up. | definition |
| `solver.start_raise_max_steps` | 30 | definition | Chosen for the method; nothing to look up. | definition |

### holder

Palm-clip holder generator (`[holder]`).

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `holder.clearance_mm` | 0.3 | estimate | Not checked. | estimate |
| `holder.wall_mm` | 2.4 | estimate | Not checked. | estimate |
| `holder.depth_beyond_seat_mm` | 15 | estimate | Not checked. | estimate |
| `holder.screw_diameter_mm` | 10 | estimate | Not checked. | estimate |
| `holder.screw_pitch_mm` | 2.5 | estimate | Not checked. | estimate |
| `holder.thread_clearance_mm` | 0.3 | estimate | Not checked. | estimate |
| `holder.boss_length_mm` | 8 | estimate | Not checked. | estimate |
| `holder.knob_diameter_mm` | 28 | estimate | Not checked. | estimate |
| `holder.knob_height_mm` | 10 | estimate | Not checked. | estimate |
| `holder.knob_room_mm` | 10 | estimate | Not checked. | estimate |
| `holder.skin_clearance_mm` | 2 | estimate | Not checked. | estimate |
| `holder.bridge_min_area_mm2` | 40 | estimate | Not checked. | estimate |
| `holder.footprint_mm` | 25 | estimate | Not checked. | estimate |
| `holder.band_toward_fingers_mm` | 35 | estimate | Not checked. At 25 mm the model's thumb metacarpal passes through the example band; at 35 mm it clears. | estimate |
| `holder.scale_min` | 0.5 | definition | Chosen for the method; nothing to look up. | definition |
| `holder.scale_max` | 2 | definition | Chosen for the method; nothing to look up. | definition |
| `holder.warn_overlap_mm` | 3 | definition | Chosen for the method; nothing to look up. | definition |
| `holder.warn_bridge_mm` | 40 | definition | Chosen for the method; nothing to look up. | definition |
| `holder.density_g_cm3` | 1.24 | estimate | Solid PLA, a typical datasheet figure; not checked against one. | estimate |
| `holder.strap_opening_length_mm` | 18 | estimate | Not checked. The owner's choice, 2026-12-19, for a 16 mm strap; the toast clip's own openings are about 20.4 × 3 mm. | estimate |
| `holder.strap_opening_width_mm` | 3 | estimate | Not checked. The owner's choice, 2026-12-19, for a 16 mm strap; the toast clip's own openings are about 20.4 × 3 mm. | estimate |
| `holder.strap_opening_inset_mm` | 10.5 | estimate | Not checked. Where the owner's toast clip has the opening in its plate (centred about 10.5 mm from the plate's free end, measured 2026-12-19). On the plain clip, whose free ends are rounded, it leaves 3.0 mm of band each side of an 18 mm opening; 6 mm left 0.6 mm. | estimate |
| `holder.strap_room_mm` | 4 | estimate | Not checked. | estimate |
| `holder.band_width_mm` | 25 | estimate | Not checked. The example band's width: an 18 mm strap opening leaves 3.5 mm of band each side. | estimate |
| `holder.band_thickness_mm` | 3.5 | estimate | Not checked. The example band's plate thickness. | estimate |
| `holder.band_clearance_mm` | 0.5 | estimate | Not checked: no print has been tried on a hand yet. | estimate |
| `holder.band_hand_smooth_mm` | 1 | estimate | Not checked. About the size of the bumps in a phone scan. | estimate |
| `holder.band_edge_round_mm` | 1 | estimate | Not checked. | estimate |
| `holder.warn_thickness_scale` | 0.25 | estimate | Not checked. | estimate |

### rula

Reading the model's angles as RULA inputs (`[rula]`). The RULA tables themselves are cited in the RULA section above.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `rula.neutral_deg` | 5 | estimate | Not checked. | estimate |
| `rula.shoulder_abducted_deg` | 20 | estimate | Not checked. | estimate |
| `rula.trunk_twisted_deg` | 10 | estimate | Not checked. | estimate |
| `rula.trunk_side_bent_deg` | 10 | estimate | Not checked. | estimate |
| `rula.wrist_twist_end_deg` | 45 | estimate | Not checked. | estimate |

### video

Video-tracked motion (`[video]`). The motion spike is the exploratory code
that preceded this feature (`external/motion-spike`, kept locally and not in
the repository); its values were tried there on the test clip
`Eating-test.mp4` only.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `video.sample_fps` | 30 | benchmark | Not looked up: the clip's own frame rate. Tracking every frame of the test clip took 208 s on the GPU in the motion spike. | verified |
| `video.retarget_fps` | 30 | definition | Chosen for the method; nothing to look up. | definition |
| `video.min_detection_coverage` | 0.8 | estimate | Not checked. | estimate |
| `video.max_gap_s` | 0.5 | estimate | Not checked. | estimate |
| `video.max_hand_speed_m_s` | 4 | estimate | Not checked. | estimate |
| `video.min_run_s` | 0.2 | estimate | Not checked. | estimate |
| `video.savgol_window_s` | 0.37 | estimate | Not checked; the motion spike's value. | estimate |
| `video.proportion_max_change` | 0.35 | estimate | Not checked. | estimate |
| `video.mouth_max_shift` | 0.06 | estimate | Not checked. | estimate |
| `video.camera_drift_warn_deg` | 5 | estimate | Not checked. | estimate |
| `video.drift_focal_factor` | 0.72 | estimate | Not checked. The camera's focal length as a fraction of the frame's height, for the rough camera movement (a phone's main camera in portrait). | estimate |
| `video.finger_iqr_warn_deg` | 35 | estimate | Not checked. | estimate |
| `video.mouth_window_s` | 0.15 | estimate | Not checked; the motion spike's value. | estimate |
| `video.load_window_s` | 0.3 | estimate | Not checked; the motion spike's value. | estimate |
| `video.table_below_scoop_mm` | 10 | estimate | Not checked. The table plane lies this far under the lowest point over the table of the food, the palm and the forearm. | estimate |
| `video.load_tilt_max_deg` | 45 | estimate | Not checked; the motion spike's value. | estimate |
| `video.n_sobol` | 4096 | benchmark | Not looked up: the motion spike's number of poses, which searched the test clip in minutes. | verified |
| `video.n_hand_screen` | 250 | benchmark | Not looked up: the motion spike's number of poses whose hand clearance is checked, chosen for run time. | verified |
| `video.n_refine_starts` | 8 | benchmark | Not looked up: the motion spike's number of refined starts, chosen for run time. | verified |
| `video.collision_sample_frames` | 16 | estimate | Not checked. | estimate |
| `video.bridge_out_target_mm` | 25 | estimate | Not checked; the motion spike's value. | estimate |
| `video.bridge_thumb_target_mm` | 35 | estimate | Not checked; the motion spike's value. | estimate |
| `video.tube_rom_margin_deg` | 10 | estimate | Not checked. | estimate |
| `video.tube_max_rms_deg` | 8 | estimate | Not checked. | estimate |
| `video.tube_max_joint_deg` | 20 | estimate | Not checked. | estimate |
| `video.tube_max_reach_mm` | 5 | estimate | Not checked. | estimate |
| `video.mouth_zone_mm` | 80 | estimate | Not checked; how far in front of the mouth's plane the mouth's zone reaches. | estimate |
| `video.mouth_depth_mm` | 40 | estimate | Not checked; how far behind the mouth's plane the mouth's zone reaches. | estimate |
| `video.mouth_radius_mm` | 40 | estimate | Not checked; the mouth's zone's radius around the face's forward axis. | estimate |
| `video.bite_max_wrist_mouth` | 0.3 | estimate | Not checked. | estimate |
| `video.raised_palm_fraction` | 0.5 | estimate | Not checked. | estimate |
| `video.min_carry_frames` | 3 | estimate | Not checked. | estimate |
| `video.ik_max_evaluations` | 60 | benchmark | Not looked up: the motion spike's `max_nfev` for its least-squares fits, chosen for run time. | verified |

### video.fit

The retargeting fit's weights (`[video.fit]`), in the order of importance
of spec 5.6. The motion spike fitted limb directions first; these put the
palm and the wrist's position relative to the mouth first instead.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `video.fit.palm_weight` | 3 | estimate | Not checked. | estimate |
| `video.fit.wrist_mouth_weight` | 60 | estimate | Not checked. | estimate |
| `video.fit.trunk_weight` | 2 | estimate | Not checked. | estimate |
| `video.fit.nod_weight` | 2 | estimate | Not checked; the motion spike's value. | estimate |
| `video.fit.arm_direction_weight` | 1 | estimate | Not checked. | estimate |
| `video.fit.previous_weight` | 0.12 | estimate | Not checked; the motion spike's value. | estimate |
| `video.fit.first_frame_previous_weight` | 0.02 | estimate | Not checked; the motion spike's value. | estimate |

### video.cost

The video search's cost (`[video.cost]`): stage 1's weights and scales,
then stage 2's, from the motion spike's `geometry_score`, refinement and
`tracked_tube_verification`.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `video.cost.mouth_gap_scale_mm` | 15 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.scoop_gap_scale_mm` | 15 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.cone_weight` | 2 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.cone_scale_deg` | 10 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.spill_weight` | 1.8 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.spill_scale_deg` | 10 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.carry_rms_weight` | 0.4 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.carry_rms_scale_deg` | 20 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.mouth_tilt_weight` | 0.8 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.mouth_tilt_scale_deg` | 10 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.load_tilt_weight` | 1.5 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.load_tilt_scale_deg` | 15 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.below_table_weight` | 4 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.below_table_scale_mm` | 10 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.offset_weight` | 0.12 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.offset_scale_mm` | 40 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.bridge_weight` | 0.35 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.bridge_out_scale_mm` | 15 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.bridge_thumb_scale_mm` | 20 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.hand_weight` | 8 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.hand_target_mm` | 5 | estimate | Not checked: the room kept beside the hand for the holder's pocket wall (`holder.wall_mm`, 2.4 mm) and its clearances; the motion spike's 2 mm left every short-listed pose on the test clip without room for the pocket. | estimate |
| `video.cost.body_weight` | 3 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.body_target_mm` | 3 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.body_scale_mm` | 4 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.bounds_weight` | 50 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.refine_max_iterations` | 60 | benchmark | Not looked up: the motion spike's Powell `maxiter`, chosen for run time. | verified |
| `video.cost.refine_ftol` | 0.001 | benchmark | Not looked up: the motion spike's Powell `ftol`, chosen for run time. | verified |
| `video.cost.refine_xtol` | 0.01 | benchmark | Not looked up: the motion spike's Powell `xtol`, chosen for run time. | verified |
| `video.cost.merge_distance` | 0.08 | benchmark | Not looked up: the motion spike's distance, in `search.thin_unit_mm` and `search.thin_unit_deg`, under which two refined poses are one. | verified |
| `video.cost.tube_track_weight` | 2 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.tube_mouth_weight` | 400 | estimate | Not checked; ten times the motion spike's value, so that stage 2 reaches its target unless a joint's bound stops it. | estimate |
| `video.cost.tube_scoop_weight` | 250 | estimate | Not checked; ten times the motion spike's value, so that stage 2 reaches its target unless a joint's bound stops it. | estimate |
| `video.cost.tube_level_weight` | 8 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.tube_cone_weight` | 6 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.tube_table_weight` | 30 | estimate | Not checked; the motion spike's value. | estimate |
| `video.cost.tube_key_step` | 3 | benchmark | Not looked up: the motion spike's step between the instants stage 2 solves at, chosen for run time. | verified |
| `video.cost.tube_tolerance` | 0.0001 | estimate | Not checked; the motion spike's `ftol` and `xtol` of stage 2's least squares. | estimate |
| `video.cost.tube_max_evaluations` | 60 | estimate | Not checked; the motion spike's `max_nfev` of stage 2's least squares. | estimate |

### person

The default person (code constants in `src/easybite/person.py`, not in `defaults.toml`).

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `person.height_cm` | 170 | estimate | Not checked: the default person's height, a code constant in `person.py` (`Person`). | estimate |
| `person.weight_kg` | 65 | estimate | Not checked: the default person's weight, a code constant in `person.py` (`Person`). | estimate |

### conditions.healthy

`healthy.toml` sets no numbers.

### conditions.limited-shoulder

`src/easybite/data/conditions/limited-shoulder.toml`.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `conditions.limited-shoulder.joint.shoulder_lift.range_min` | 0 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.limited-shoulder.joint.shoulder_lift.range_max` | 90 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.limited-shoulder.joint.shoulder_plane.range_min` | -10 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.limited-shoulder.joint.shoulder_plane.range_max` | 100 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.limited-shoulder.joint.shoulder_rotation.range_min` | -45 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.limited-shoulder.joint.shoulder_rotation.range_max` | 45 | estimate | Typical value for the condition, not taken from a source. | estimate |

### conditions.limited-wrist-forearm

`src/easybite/data/conditions/limited-wrist-forearm.toml`.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `conditions.limited-wrist-forearm.joint.wrist_bend.range_min` | -30 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.limited-wrist-forearm.joint.wrist_bend.range_max` | 30 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.limited-wrist-forearm.joint.wrist_side.range_min` | -10 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.limited-wrist-forearm.joint.wrist_side.range_max` | 15 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.limited-wrist-forearm.joint.forearm_rotation.range_min` | -40 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.limited-wrist-forearm.joint.forearm_rotation.range_max` | 40 | estimate | Typical value for the condition, not taken from a source. | estimate |

### conditions.stiff-elbow

`src/easybite/data/conditions/stiff-elbow.toml`.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `conditions.stiff-elbow.joint.elbow_bend.range_min` | 30 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.stiff-elbow.joint.elbow_bend.range_max` | 110 | estimate | Typical value for the condition, not taken from a source. | estimate |

### conditions.weak-shoulder

`src/easybite/data/conditions/weak-shoulder.toml`.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `conditions.weak-shoulder.joint.shoulder_lift.strength_scale` | 0.3 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.weak-shoulder.joint.shoulder_plane.strength_scale` | 0.3 | estimate | Typical value for the condition, not taken from a source. | estimate |
| `conditions.weak-shoulder.joint.shoulder_rotation.strength_scale` | 0.3 | estimate | Typical value for the condition, not taken from a source. | estimate |

### conditions.wrist-fixed-angle

`src/easybite/data/conditions/wrist-fixed-angle.toml`.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `conditions.wrist-fixed-angle.joint.wrist_bend.locked_at` | 20 | definition | Part of what the preset is: the description says so. | definition |
| `conditions.wrist-fixed-angle.joint.wrist_side.locked_at` | 0 | definition | Part of what the preset is: the description says so. | definition |

The wrist lock of 20° is toward the palm (flexion, positive `wrist_bend`),
a chosen angle with no source. Splints and fused wrists are usually set
with the wrist bent back: the orthosis study in
[validation.md](validation.md) held about 30° of extension. The direction
is for the project's owner to confirm; the preset has not been changed.

### conditions.wrist-fixed-straight

`src/easybite/data/conditions/wrist-fixed-straight.toml`.

| key | value | source | where in the source | status |
|---|---|---|---|---|
| `conditions.wrist-fixed-straight.joint.wrist_bend.locked_at` | 0 | definition | Part of what the preset is: the description says so. | definition |
| `conditions.wrist-fixed-straight.joint.wrist_side.locked_at` | 0 | definition | Part of what the preset is: the description says so. | definition |

