# Eating Movement Simulation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `easybite`, an open-source tool that simulates a seated person eating with a spoon or fork fixed to the palm at a given pose, reports how much the arm and trunk must move, searches for better poses, and shows it all in a browser interface.

**Architecture:** A Python library builds a joint-driven upper body, table, dish and utensil as one MuJoCo model. A bite is a timeline of segments (reach in, a real scoop or a fork press, lift, carry, mouth, return), each with rules on the utensil's working end that hold at every instant. Each joint follows a smooth B-spline curve over the whole bite. The optimiser is CasADi with IPOPT (the owner's choice): kinematics, torques, rules and cost are CasADi expressions built from the MuJoCo model and tested against it, so IPOPT gets exact derivatives. The solver first solves a few key instants (for a starting guess, and for a named reason when no movement exists), then optimises the curves' control points for the lowest movement cost integrated over time, and finally verifies every rule on a finer time grid with MuJoCo's exact distances. For a spoon it solves a pitch scoop and a roll scoop and keeps the cheaper. Measures, the multi-point evaluation, the search, the reports and the reference export sit on top. A NiceGUI page and a small command line drive the same library.

**Tech Stack:** Python 3.12 managed by `uv`; `mujoco` (>=4.1), `casadi` (>=3.8, with the IPOPT it bundles), `numpy`, `scipy`, `trimesh` + `manifold3d`, `matplotlib`, `nicegui` (>=4.2), `pytest`. Checked on this machine on 2026-12-16: these install under Python 3.12, and `MjSpec`, `mj_geomDistance`, `mj_jacSite`, `qfrc_bias` and `mujoco.viewer.launch_passive` exist and behave as this plan assumes, and CasADi 3.8.2 solves a parametric problem with IPOPT repeatably, with an exact and with a limited-memory Hessian.

**Spec:** `docs/superpowers/specs/2026-12-16-eating-movement-simulation-design.md`. Read it before starting any task. The interface sketch in its section 5.13 is the layout to build.

## Plan decisions for the owner to check

The spec left these to the builder. They are decided here.

1. **The body is built from body-proportion tables,** not borrowed from MyoSuite. That avoids a licence question and stripping muscles from a model with coupled joints.
2. **The shoulder girdle is not modelled.** Shoulder lift is the angle between upper arm and trunk, which is how the eating studies report it.
3. **The hand is built from rounded capsules** sized from hand length, with posable fingers. It is not a scanned hand.
4. **The interface uses NiceGUI.** It gives the tick boxes, number fields, a sortable selectable table and a draggable 3D scene in one Python package.
5. **Each tested point is a dish position.** The dish is moved to the selected position and to each ring point, with the food at the dish's centre. This is how I read "tests are performed over the selected position with a variation of a radius".
6. **The left arm is handled by mirroring.** All computation is for a right arm; "sideways" always means toward the eating arm; the view and the exported files are mirrored. This assumes the utensil is symmetric left to right, which spoons and forks are.
7. **Package and command name: `easybite`.** This one is the owner's choice.
8. **A fork's description has two directions:** `up` (the side that carries food) and `press_direction` (the way the tines push). The spec folded these into one. Two are needed so that one pose means the same thing for a spoon and a fork.
9. **The optimiser is CasADi with IPOPT, the owner's choice.** It needs the model written a second time as CasADi expressions (Task 8). Collisions inside the optimiser use spheres and simple shapes; MuJoCo's exact distances decide the final verdict. A benchmark in Task 11 picks between IPOPT's exact and limited-memory Hessian and measures time per bite against a 5 s target. If the target is missed, you are told before the search is built.
10. **The roll scoop is tried to both sides at the cheap first stage; only the better side is refined.** The pitch scoop is always refined.
11. **Every default number starts as "estimate".** Task 18 checks each against its source and only then gives it a citation.

## Global Constraints

- Python 3.12 in a `uv`-managed environment. Never use the system Python 3.14.
- Linux is the tested platform. Do nothing that prevents Windows or macOS.
- Licence Apache-2.0. Every bundled file must allow redistribution under it. Dependencies are installed, not bundled. CasADi is LGPL-3.0 and IPOPT is EPL-2.0; both are used unmodified as installed dependencies. No borrowed body or hand model.
- Utensils are STL files with a TOML description beside them.
- No simulated muscles. No learned controllers. No GPU.
- A joint's strength limit is a hard limit. The arm never rests on the table; the table is only an obstacle.
- Every number in `defaults.toml`, in a condition file or typed by a user carries a `source`: a citation, `"estimate"`, `"definition"` or `"user"`. A number may carry a citation only after Task 18 has verified it.
- The same input must give byte-identical results on repeated runs. No wall-clock values, unseeded randomness or worker-count dependence may reach a result.
- Solver outcomes are exactly `found`, `not_found` and `error`. `not_found` never carries a score. `error` (crash or timeout) is never shown as `not_found`.
- A movement counts as `found` only when every rule holds on the fine verification grid. The optimiser's own success flag never decides it.
- The joints are the unknowns. The spoon's path only states the task.
- Optimisation is CasADi with IPOPT only. Rules and cost are written once, as CasADi expressions; the numeric functions evaluate those same expressions. `scipy.optimize` is not used for solving bites.
- Worker processes set `OMP_NUM_THREADS=1` so results do not depend on threading.
- A combined score is only ever labelled as a sort order.
- No personal data. The interface listens on `127.0.0.1` only by default.
- Internal units are metres, radians, kilograms, newtons. Files, the command line and the screen use millimetres or centimetres, degrees, grams or kilograms, as each field's name states.
- Exact notice text, shown on every report and on the screen:
  `These results come from a model that uses typical condition values which have not been validated on people with these conditions. This is not a medical device and does not replace an occupational therapist.`
- Exact note, added whenever any strength value is below the healthy default:
  `The arm cannot rest on the table in this version, so shoulder effort is overstated for people who would prop their elbow.`
- Run tests with `uv run pytest`. Commit after every task.

## Review Focus

Conditions the spec implies but does not spell out, most likely first. Each has a test in the task named.

1. **A utensil file in the wrong units or with a bad description** (seat point far from the mesh, `up` parallel to the handle, a mesh that is not closed with only a density given). Expected: a clear error naming the field and the likely fix, not a crash or a silently tiny spoon. Task 5.
2. **Typed values that are out of range or contradict each other** (height typed in metres, a range whose minimum exceeds its maximum after combining conditions, strength scaled to zero). Expected: a clear error naming the value. Tasks 2 and 3.
3. **A dish placed out of reach, off the table or under the body.** Expected: `not_found` with a reason, or a validation error for off-table positions. Never a crash. Tasks 4 and 11.
4. **A search in which no pose is feasible.** Expected: an empty short list, a count of each reason, and no export offered. Task 15.
5. **A second run started, or the page reloaded, while a run is in progress; and a run cancelled halfway.** Expected: the second start is refused with a message, cancel returns the poses solved so far marked as incomplete. Tasks 15 and 20.

---

## File structure

```
pyproject.toml  .python-version  .gitignore  LICENSE  NOTICE  README.md
src/easybite/
  values.py      sourced numbers, units, defaults loading, notice text
  person.py      person, body dimensions from height and weight
  hand.py        hand shape from capsules, finger postures, hand mesh
  condition.py   joint list, condition files, combining, overrides
  body.py        MuJoCo body from dimensions, settings and hand
  scene.py       chair, table, dishes, tested dish positions
  utensil.py     STL and description loading, utensil frame, hull slices
  pose.py        six pose numbers to and from a transform
  model.py       assembles the model; kinematics, torques, distances
  symbolic.py    CasADi copy of the model: kinematics, torques, clearances
  bite.py        timeline, scoop paths, rules
  curve.py       smooth joint curves (B-splines)
  cost.py        movement cost integrated over time
  solver.py      solve one bite
  measures.py    per-joint and headline measures, dominance
  rula.py        RULA score
  evaluate.py    run config; one pose over all dishes and points
  search.py      pose search, short list, pose-error check
  report.py      shared table cells, terminal table, JSON, HTML
  reference.py   reference export
  cli.py         command line
  gui/state.py   interface state and pure helpers
  gui/scene3d.py 3D view, playback, ghost, dish dragging, dots
  gui/panels.py  setup panel
  gui/results.py results list
  gui/app.py     page, run orchestration
  data/defaults.toml
  data/conditions/*.toml
  data/utensils/{spoon,fork}.{stl,toml}
tools/make_example_utensils.py  tools/draw_palm_frame.py
tests/           one test file per module
docs/sources.md  docs/validation.md  docs/palm-frame.md
```

Test helpers live in `tests/conftest.py`, each added by the task that first needs it:

- `build(conditions=(), utensil="spoon", pose=TEST_POSE, dish=("plate", 0.20, 0.05), person=Person(), **overrides) -> SimModel` (Task 7)
- `Q(sim=None, **angles_deg) -> np.ndarray`: all joints at zero except those named. `Qn(...)`: all joints at neutral except those named (Tasks 7, 9)
- `TEST_POSE = Pose(0, 15, 20, 20, 0, 0)` (Task 7)
- `ik(sim, position, axes=None) -> np.ndarray`: a posture that puts the working end at a point, optionally with given utensil axes (Task 9)
- `solve(styles=("pitch", "roll"), **build_args) -> tuple[SimModel, BiteResult]` (Task 11)
- `found(Q, sim=None, dt=0.1) -> BiteResult`: a hand-built `found` result whose rows are postures `dt` apart, with torques from `holding_torque` (Task 12)
- `variant(tmp_path, **changed_fields) -> tuple[Path, Path]`: the example spoon's STL and description copied with fields changed (Task 5)

World frame, used everywhere: x forward (the way the person faces), y to the person's left, z up, origin on the floor under the midpoint of the hips. The eating arm is the right arm, on the −y side.

---

### Task 1: Project scaffold, sourced values and defaults

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `LICENSE`, `NOTICE`, `src/easybite/__init__.py`, `src/easybite/values.py`, `src/easybite/data/defaults.toml`, `tests/test_values.py`

**Interfaces:**
- Produces:
  ```python
  class ConfigError(ValueError)
  @dataclass(frozen=True)
  class Sourced: value: float; source: str
  def read_sourced(table: Mapping, key: str) -> Sourced
  def load_defaults() -> dict          # parsed defaults.toml, every leaf number a Sourced
  def with_overrides(defaults: dict, overrides: Mapping[str, float]) -> dict
      # returns a copy with keys such as "bite.food_mass_g", "cost.balance_smoothness", "scene.plate.radius_cm"
      # replaced, each marked source "user"; keys starting "joint." or "hand_posture" are ignored here
  NOTICE: str                          # exact text from Global Constraints
  TABLE_REST_NOTE: str                 # exact text from Global Constraints
  def deg2rad(x); def rad2deg(x); def mm(x_m) -> float; def from_mm(x_mm) -> float
  ```

- [ ] **Step 1: Initialise the repository and project.** Run `git init -b main`. Write `pyproject.toml` with name `easybite`, `requires-python = ">=3.12,<3.14"`, src layout, the dependencies in Tech Stack, dev dependency `pytest`, and console script `easybite = "easybite.cli:main"`. Write `.python-version` containing `3.12`. Write `.gitignore` with `.venv/`, `__pycache__/`, `results/`, and `models/` (the palm-clip files there derive from another designer's work and must not be published until their licence is checked). Add the Apache-2.0 `LICENSE` text and a `NOTICE` naming the project. Run `uv sync`. Expected: environment created with Python 3.12.

- [ ] **Step 2: Write the failing tests**

  ```python
  def test_read_sourced_requires_source():
      with pytest.raises(ConfigError, match="elbow.*source"):
          read_sourced({"elbow": {"value": 150}}, "elbow")

  def test_read_sourced_ok():
      s = read_sourced({"x": {"value": 2, "source": "estimate"}}, "x")
      assert s == Sourced(2.0, "estimate")

  def test_every_default_has_a_source():
      def walk(node):
          for v in node.values():
              if isinstance(v, dict): walk(v)
              else: assert isinstance(v, (Sourced, str, list)), v
      walk(load_defaults())

  def test_defaults_start_as_estimates_or_definitions():
      # Task 18 replaces this test when it verifies sources.
      seen = set()
      def walk(node):
          for v in node.values():
              if isinstance(v, Sourced): seen.add(v.source)
              elif isinstance(v, dict): walk(v)
      walk(load_defaults())
      assert seen <= {"estimate", "definition"}

  def test_with_overrides_marks_user_and_rejects_unknown_keys():
      d = with_overrides(load_defaults(), {"bite.food_mass_g": 30, "joint.elbow_bend.range_max": 100})
      assert d["bite"]["food_mass_g"] == Sourced(30.0, "user")
      assert load_defaults()["bite"]["food_mass_g"].value == 15      # the original is untouched
      with pytest.raises(ConfigError, match="bite.fod_mass_g"):
          with_overrides(load_defaults(), {"bite.fod_mass_g": 30})

  def test_notice_text_is_exact():
      assert NOTICE.startswith("These results come from a model that uses typical condition values")
      assert NOTICE.endswith("does not replace an occupational therapist.")
  ```

- [ ] **Step 3: Run** `uv run pytest tests/test_values.py -v`. Expected: FAIL, `easybite.values` not found.

- [ ] **Step 4: Write `defaults.toml`.** Every number is `{ value = …, source = "estimate" }` unless marked (d) for `"definition"`. Angles in degrees, torques in N·m, lengths as stated.

  `[joints.<name>]` with `range_min`, `range_max`, `neutral`, `strength_pos`, `strength_neg`, `weight`:

  | joint | min | max | neutral | strength ± | weight |
  |---|---|---|---|---|---|
  | trunk_lean_forward | −25 | 60 | 0 | 150 | 4 |
  | trunk_lean_side | −35 | 35 | 0 | 150 | 4 |
  | trunk_twist | −45 | 45 | 0 | 150 | 4 |
  | neck_bend | −45 | 45 | 0 | 20 | 3 |
  | shoulder_plane | −30 | 130 | 30 | 40 | 3 |
  | shoulder_lift | 0 | 150 | 0 | 50 | 3 |
  | shoulder_rotation | −90 | 70 | 0 | 30 | 3 |
  | elbow_bend | 0 | 150 | 80 | 50 | 1 |
  | forearm_rotation | −80 | 80 | 0 | 7 | 1.5 |
  | wrist_bend | −70 | 80 | 0 | 8 | 2 |
  | wrist_side | −20 | 30 | 0 | 8 | 2 |

  `[body]` as fractions of stature H or body mass M: `hip_above_seat = 0.045`, `trunk_length = 0.288`, `shoulder_half_width = 0.129`, `upper_arm = 0.186`, `forearm = 0.146`, `hand_length = 0.108`, `trunk_half_depth = 0.06`, `head_radius = 0.055`, `head_centre_up = 0.105`, `head_centre_forward = 0.02`, `mouth_up = 0.078`, `mouth_forward = 0.085`, `upper_arm_radius = 0.027`, `forearm_radius = 0.022`; masses `trunk = 0.497`, `head = 0.081`, `upper_arm = 0.028`, `forearm = 0.016`, `hand = 0.006`; centre of mass from the near end `upper_arm_com = 0.436`, `forearm_com = 0.430`, `hand_com = 0.506`.

  `[hand]` as fractions of hand length: `palm_length = 0.56`, `palm_breadth = 0.44`, `palm_thickness = 0.15`, `finger_radius = 0.045`, `finger_spacing = 0.11`, `thumb_base_distal = 0.20`; segment lengths `index = [0.245, 0.143, 0.097]`, `middle = [0.266, 0.170, 0.108]`, `ring = [0.244, 0.165, 0.107]`, `little = [0.204, 0.117, 0.093]`, `thumb = [0.251, 0.196, 0.158]`; `[hand.postures]` finger angles MCP/PIP/DIP and thumb abduction/flexion/MCP/IP in degrees: `flat = [0,0,0 | 0,0,0,0]`, `relaxed = [30,40,20 | 30,10,15,10]`, `gripping = [70,80,40 | 40,30,30,30]`.

  `[scene]`: `seat_height_cm = 45`, `table_height_cm = 74`, `edge_distance_cm = 10`, `table_depth_cm = 80`, `table_width_cm = 120`, `from_edge_cm = 20`, `sideways_cm = 5`, `radius_cm = 5`, `ring_points = 6` (d); `[scene.plate]` `radius_cm = 13`, `inner_radius_cm = 10`, `rim_height_cm = 2`, `floor_thickness_cm = 0.5`, `food_surface_cm = 3`; `[scene.bowl]` `radius_cm = 8`, `inner_radius_cm = 6.5`, `rim_height_cm = 6`, `floor_thickness_cm = 0.8`, `food_surface_cm = 4.5`. `food_surface_cm` is the height of the food's surface above the table.

  `[bite]`: `clearance_cm = 5`, `position_tolerance_mm = 3`, `stroke_position_tolerance_mm = 2`, `spoon_level_tolerance_deg = 15`, `scoop_entry_tilt_deg = 30`, `scoop_stroke_cm = 4`, `scoop_depth_cm = 1`, `scoop_drag_n = 1`, `scoop_tilt_tolerance_deg = 10`, `fork_descent_cm = 2`, `fork_press_tolerance_deg = 20`, `fork_press_force_n = 5`, `fork_carry_tolerance_deg = 60`, `mouth_cone_half_angle_deg = 60`, `food_mass_g = 15`, `collision_margin_mm = 2`; durations `reach_in_s = 0.6`, `stroke_s = 1.0`, `press_s = 0.6`, `lift_s = 0.6`, `carry_s = 1.5`, `mouth_s = 0.5`, `return_s = 1.5`.

  `[cost]`: `balance_posture = 1.0`, `balance_effort = 1.0`, `balance_smoothness = 0.1`, `balance_spoon_jerk = 0` (d), `limit_zone = 0.1` (fraction of range in which the limit penalty acts), `limit_penalty = 1.0`.

  `[search]`: `n_round1 = 200`, `n_round2 = 100`, `shortlist = 5`, `shift_mm = 5`, `shift_deg = 5` (all d); bounds `toward_fingers_mm = [-40, 60]`, `out_of_palm_mm = [5, 50]`, `toward_thumb_mm = [-40, 60]`, `swing_toward_fingers_deg = [-90, 90]`, `tilt_up_deg = [-60, 60]`, `roll_deg = [-90, 90]`.

- [ ] **Step 5: Implement `values.py`.** `load_defaults` reads the packaged file with `tomllib` and `importlib.resources`, converting every `{value, source}` table to `Sourced`.

- [ ] **Step 6: Run** `uv run pytest tests/test_values.py -v`. Expected: PASS.

- [ ] **Step 7: Commit** `chore: project scaffold, sourced values and defaults`.

---

### Task 2: Person and body dimensions

**Files:**
- Create: `src/easybite/person.py`, `tests/test_person.py`

**Interfaces:**
- Consumes: `load_defaults`, `ConfigError`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class Person: height_cm: float = 170.0; weight_kg: float = 65.0; arm: Literal["right", "left"] = "right"
  @dataclass(frozen=True)
  class BodyDims:
      # lengths in metres, each the [body] fraction times stature
      hip_above_seat: float; trunk_length: float; shoulder_half_width: float
      upper_arm: float; forearm: float; hand_length: float; trunk_half_depth: float
      head_radius: float; head_centre_up: float; head_centre_forward: float
      mouth_up: float; mouth_forward: float; upper_arm_radius: float; forearm_radius: float
      # masses in kilograms, each the [body] fraction times body weight
      trunk_mass: float; head_mass: float; upper_arm_mass: float; forearm_mass: float; hand_mass: float
      # centre of mass as a fraction of segment length from the near end, copied unchanged
      upper_arm_com: float; forearm_com: float; hand_com: float
  def body_dims(person: Person, defaults: dict) -> BodyDims
  ```

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_lengths_scale_with_height():
      d = body_dims(Person(170, 65), load_defaults())
      assert d.upper_arm == pytest.approx(0.186 * 1.70)
      assert d.forearm == pytest.approx(0.146 * 1.70)
      assert d.hand_length == pytest.approx(0.108 * 1.70)
      assert d.trunk_length == pytest.approx(0.288 * 1.70)
      assert d.shoulder_half_width == pytest.approx(0.129 * 1.70)

  def test_masses_scale_with_weight():
      d = body_dims(Person(170, 80), load_defaults())
      assert d.upper_arm_mass == pytest.approx(0.028 * 80)
      assert d.trunk_mass == pytest.approx(0.497 * 80)

  @pytest.mark.parametrize("h", [1.7, 99, 221])
  def test_height_out_of_range(h):
      with pytest.raises(ConfigError, match="height_cm must be between 100 and 220"):
          body_dims(Person(h, 65), load_defaults())

  def test_height_in_metres_gets_a_hint():
      with pytest.raises(ConfigError, match="centimetres"):
          body_dims(Person(1.7, 65), load_defaults())

  @pytest.mark.parametrize("w", [0, 19, 201])
  def test_weight_out_of_range(w):
      with pytest.raises(ConfigError, match="weight_kg must be between 20 and 200"):
          body_dims(Person(170, w), load_defaults())

  def test_bad_arm():
      with pytest.raises(ConfigError, match="arm"):
          body_dims(Person(170, 65, arm="both"), load_defaults())
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_person.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `person.py`.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: person and body dimensions`.

---

### Task 3: Conditions

**Files:**
- Create: `src/easybite/condition.py`, `src/easybite/data/conditions/{healthy,wrist-fixed-straight,wrist-fixed-angle,limited-wrist-forearm,stiff-elbow,limited-shoulder,weak-shoulder}.toml`, `tests/test_condition.py`

**Interfaces:**
- Consumes: `Sourced`, `load_defaults`, `ConfigError`.
- Produces:
  ```python
  JOINTS: tuple[str, ...]   # the 11 names in the Task 1 table, in that order
  @dataclass(frozen=True)
  class JointSetting:       # radians and N·m
      lo: float; hi: float; neutral: float; strength_pos: float; strength_neg: float
      weight: float; locked_at: float | None; sources: dict[str, str]
  @dataclass(frozen=True)
  class Settings:
      joints: dict[str, JointSetting]; hand_posture: str | dict
      strength_reduced: bool; condition_names: tuple[str, ...]
  @dataclass(frozen=True)
  class Condition: name: str; description: str; joint: dict[str, dict[str, Sourced]]; hand_posture: str | dict | None
  def list_presets() -> list[str]                      # file stems, "healthy" first
  def load_condition(name_or_path: str | Path) -> Condition
  def save_condition(path: Path, condition: Condition) -> None
  def apply_conditions(defaults: dict, conditions: Sequence[Condition],
                       overrides: Mapping[str, float] | None = None) -> Settings
  ```
  Condition file fields per `[joint.<name>]`: `range_min`, `range_max`, `locked_at` (degrees), `strength_scale` (fraction of healthy, both directions), `weight`. Top level: `name`, `description`, optional `hand_posture`. Override keys are `joint.<name>.<field>` and `hand_posture`; overrides get source `"user"`.

- [ ] **Step 1: Write the preset files.** All numbers `source = "estimate"` except locks, which are `"definition"`.
  - `healthy`: no joint tables.
  - `wrist-fixed-straight`: `wrist_bend.locked_at = 0`, `wrist_side.locked_at = 0`.
  - `wrist-fixed-angle`: `wrist_bend.locked_at = 20`, `wrist_side.locked_at = 0`.
  - `limited-wrist-forearm`: `wrist_bend` −30..30, `wrist_side` −10..15, `forearm_rotation` −40..40.
  - `stiff-elbow`: `elbow_bend` 30..110.
  - `limited-shoulder`: `shoulder_lift` 0..90, `shoulder_plane` −10..100, `shoulder_rotation` −45..45.
  - `weak-shoulder`: `strength_scale = 0.3` on the three shoulder joints.

- [ ] **Step 2: Write the failing tests**

  ```python
  D = load_defaults()
  def S(*names, **ov): return apply_conditions(D, [load_condition(n) for n in names], ov or None)

  def test_presets_listed():
      assert list_presets()[0] == "healthy"
      assert set(list_presets()) == {"healthy", "wrist-fixed-straight", "wrist-fixed-angle",
          "limited-wrist-forearm", "stiff-elbow", "limited-shoulder", "weak-shoulder"}

  def test_healthy_matches_defaults():
      s = S("healthy")
      assert s.joints["elbow_bend"].hi == pytest.approx(math.radians(150))
      assert s.joints["elbow_bend"].locked_at is None
      assert s.strength_reduced is False and s.hand_posture == "relaxed"

  def test_lock():
      j = S("wrist-fixed-straight").joints["wrist_bend"]
      assert j.locked_at == 0.0 and j.lo == j.hi == 0.0

  def test_combining_later_overrides_earlier():
      s = S("limited-wrist-forearm", "wrist-fixed-angle")
      assert s.joints["wrist_bend"].locked_at == pytest.approx(math.radians(20))
      assert s.joints["forearm_rotation"].hi == pytest.approx(math.radians(40))

  def test_strength_scale_and_flag():
      s = S("weak-shoulder")
      assert s.joints["shoulder_lift"].strength_pos == pytest.approx(15.0)
      assert s.strength_reduced is True

  def test_override_is_marked_user():
      s = S("healthy", **{"joint.elbow_bend.range_max": 120})
      assert s.joints["elbow_bend"].hi == pytest.approx(math.radians(120))
      assert s.joints["elbow_bend"].sources["range_max"] == "user"

  def test_no_preset_changes_weights():
      for n in list_presets():
          for j in JOINTS:
              assert S(n).joints[j].weight == S("healthy").joints[j].weight

  def test_min_above_max_is_an_error():
      with pytest.raises(ConfigError, match="elbow_bend.*range_min.*range_max"):
          S("stiff-elbow", **{"joint.elbow_bend.range_max": 20})

  def test_zero_strength_is_an_error():
      with pytest.raises(ConfigError, match="strength_scale must be greater than 0"):
          S("healthy", **{"joint.shoulder_lift.strength_scale": 0})

  def test_unknown_joint_or_field():
      with pytest.raises(ConfigError, match="knee"):
          S("healthy", **{"joint.knee.range_max": 10})

  def test_condition_number_without_source(tmp_path):
      p = tmp_path / "c.toml"; p.write_text('name="x"\ndescription=""\n[joint.elbow_bend]\nrange_max={value=100}\n')
      with pytest.raises(ConfigError, match="source"): load_condition(p)

  def test_save_round_trip(tmp_path):
      c = load_condition("stiff-elbow"); save_condition(tmp_path / "mine.toml", c)
      assert load_condition(tmp_path / "mine.toml") == c
  ```

- [ ] **Step 3: Run** `uv run pytest tests/test_condition.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement `condition.py`.** A lock sets `lo == hi == locked_at` even if it lies outside a reduced range. Write TOML by hand-formatting; no extra dependency.
- [ ] **Step 5: Run the tests.** Expected: PASS.
- [ ] **Step 6: Commit** `feat: conditions, presets and overrides`.

---

### Task 4: Scene and tested dish positions

**Files:**
- Create: `src/easybite/scene.py`, `tests/test_scene.py`

**Interfaces:**
- Consumes: `load_defaults`, `ConfigError`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class Dish: kind: Literal["plate", "bowl"]; radius_m: float; inner_radius_m: float; rim_height_m: float; floor_thickness_m: float; food_surface_m: float
  @dataclass(frozen=True)
  class SceneSetup:
      dishes: tuple[str, ...] = ("plate",)
      from_edge_cm: float = 20.0; sideways_cm: float = 5.0; radius_cm: float = 5.0
      seat_height_cm: float = 45.0; table_height_cm: float = 74.0; edge_distance_cm: float = 10.0
  def dish(kind: str, defaults: dict) -> Dish
  def dish_points(setup: SceneSetup, defaults: dict) -> list[tuple[float, float]]
      # (from_edge_m, sideways_m): the selected position first, then the ring
  def validate_scene(setup: SceneSetup, defaults: dict) -> None
  ```
  `from_edge` is the distance from the near table edge to the dish centre. `sideways` is positive toward the eating arm.

- [ ] **Step 1: Write the failing tests**

  ```python
  D = load_defaults()
  def test_radius_zero_gives_one_point():
      assert dish_points(SceneSetup(radius_cm=0), D) == [(0.20, 0.05)]

  def test_ring_is_centre_plus_six_starting_far():
      pts = dish_points(SceneSetup(), D)
      assert len(pts) == 7 and pts[0] == (0.20, 0.05)
      assert pts[1] == pytest.approx((0.25, 0.05))                 # first ring point is straight away
      assert pts[2] == pytest.approx((0.20 + 0.05 * math.cos(math.pi / 3),
                                      0.05 + 0.05 * math.sin(math.pi / 3)))  # then toward the eating arm
      for p in pts[1:]:
          assert math.dist(p, pts[0]) == pytest.approx(0.05)

  def test_points_are_repeatable():
      assert dish_points(SceneSetup(), D) == dish_points(SceneSetup(), D)

  def test_no_dish_ticked():
      with pytest.raises(ConfigError, match="at least one dish"): validate_scene(SceneSetup(dishes=()), D)

  def test_dish_off_the_table():
      with pytest.raises(ConfigError, match="off the table"): validate_scene(SceneSetup(from_edge_cm=90), D)
      with pytest.raises(ConfigError, match="off the table"): validate_scene(SceneSetup(from_edge_cm=5), D)  # rim overhangs the near edge

  def test_ring_point_off_the_table():
      with pytest.raises(ConfigError, match="radius"): validate_scene(SceneSetup(from_edge_cm=16, radius_cm=10), D)

  def test_negative_radius():
      with pytest.raises(ConfigError, match="radius_cm"): validate_scene(SceneSetup(radius_cm=-1), D)
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_scene.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `scene.py`.** A dish is on the table when its whole rim circle lies within the table top, for every ticked dish and every point.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: scene setup and tested dish positions`.

---

### Task 5: Utensil loading and pose

**Files:**
- Create: `src/easybite/utensil.py`, `src/easybite/pose.py`, `tools/make_example_utensils.py`, `src/easybite/data/utensils/{spoon,fork}.{stl,toml}`, `tests/test_utensil.py`, `tests/test_pose.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class Utensil:
      name: str; kind: Literal["spoon", "fork"]
      mesh: trimesh.Trimesh          # utensil frame, metres
      working_point: np.ndarray      # (3,) utensil frame
      press_direction: np.ndarray | None   # unit, utensil frame; fork only
      mass_kg: float; com: np.ndarray
      hulls: list[trimesh.Trimesh]   # 4 convex slices along the handle axis
  def load_utensil(stl_path: Path, description_path: Path | None = None) -> Utensil
  def example_utensil(name: Literal["spoon", "fork"]) -> Utensil

  @dataclass(frozen=True)
  class Pose:
      toward_fingers_mm: float; out_of_palm_mm: float; toward_thumb_mm: float
      swing_toward_fingers_deg: float; tilt_up_deg: float; roll_deg: float
  POSE_FIELDS: tuple[str, ...]
  def pose_matrix(pose: Pose) -> np.ndarray        # 4x4, utensil frame expressed in the palm frame, metres
  def pose_from_matrix(T: np.ndarray) -> Pose
  def shifted(pose: Pose, field: str, delta: float) -> Pose
  ```
  Description file: `kind`, `units` (`"mm"`, `"cm"`, `"m"` or `"inch"`), `handle_seat = [x,y,z]`, `handle_direction = [x,y,z]` (toward the working end), `working_end = [x,y,z]`, `up = [x,y,z]`, `press_direction` (fork only), and `mass_g` or `density_g_cm3`.

  **Utensil frame:** origin at `handle_seat`; x along `handle_direction`; z is `up` made perpendicular to x; y = z × x.

  **Palm frame:** origin at the centre of the palm on the skin; x toward the fingers; y out of the palm; z toward the thumb. Right-handed for a right hand.

  **Pose formula:** with `R0` having columns `x_u = (0,0,1)`, `y_u = (−1,0,0)`, `z_u = (0,−1,0)` in palm coordinates (utensil pointing toward the thumb, its up side toward the back of the hand):
  `R = R0 · Rz(−swing) · Ry(−tilt_up) · Rx(roll)`, translation `(toward_fingers, out_of_palm, toward_thumb)`.

- [ ] **Step 1: Write `tools/make_example_utensils.py` and generate the examples.** With `trimesh`, build a spoon (handle bar 120 × 8 × 2.5 mm, shallow oval bowl 55 × 38 × 9 mm, 180 mm long overall) and a fork (same handle, head 60 mm with four tines), each a single closed mesh in millimetres with its handle along +x and its up side along +z. Write the two STL files and their TOML descriptions with `handle_seat` 40 mm from the handle's free end and `mass_g = 35` and `30`. Run `uv run python tools/make_example_utensils.py`. Expected: four files written.

- [ ] **Step 2: Write the failing tests**

  ```python
  def test_examples_load():
      s = example_utensil("spoon")
      assert s.kind == "spoon" and s.mass_kg == pytest.approx(0.035)
      assert s.working_point[0] > 0.08 and abs(s.working_point[1]) < 1e-6   # ahead of the seat, on the axis
      assert len(s.hulls) == 4 and all(h.is_convex for h in s.hulls)
      assert example_utensil("fork").press_direction is not None

  def test_units_are_applied(tmp_path):
      a = example_utensil("spoon")
      b = load_utensil(*variant(tmp_path, scale_mesh=0.001, units="m", scale_points=0.001))
      assert np.allclose(a.mesh.extents, b.mesh.extents, atol=1e-6)

  def test_wrong_units_are_caught(tmp_path):       # a millimetre file described as metres
      with pytest.raises(ConfigError, match="units"): load_utensil(*variant(tmp_path, units="m"))

  def test_seat_far_from_mesh(tmp_path):
      with pytest.raises(ConfigError, match="handle_seat is .* mm from the mesh"):
          load_utensil(*variant(tmp_path, handle_seat=[0, 80, 0]))

  def test_up_parallel_to_handle(tmp_path):
      with pytest.raises(ConfigError, match="up .* handle_direction"):
          load_utensil(*variant(tmp_path, up=[1, 0, 0]))

  def test_open_mesh_needs_mass(tmp_path):
      with pytest.raises(ConfigError, match="mass_g"):
          load_utensil(*variant(tmp_path, remove_face=0, mass_g=None, density_g_cm3=7.9))

  def test_fork_needs_press_direction(tmp_path):
      with pytest.raises(ConfigError, match="press_direction"):
          load_utensil(*variant(tmp_path, kind="fork"))

  def test_missing_description(tmp_path):
      with pytest.raises(ConfigError, match="description file"): load_utensil(tmp_path / "x.stl")
  ```
  ```python
  Z = Pose(0, 0, 0, 0, 0, 0)
  def x_axis(p): return pose_matrix(p)[:3, 0]
  def test_zero_pose_points_toward_thumb_with_up_at_back_of_hand():
      T = pose_matrix(Z)
      assert np.allclose(T[:3, 0], [0, 0, 1]) and np.allclose(T[:3, 2], [0, -1, 0])
  def test_swing_90_points_toward_fingers():
      assert np.allclose(x_axis(replace(Z, swing_toward_fingers_deg=90)), [1, 0, 0], atol=1e-9)
  def test_tilt_up_90_points_out_of_back_of_hand():
      assert np.allclose(x_axis(replace(Z, tilt_up_deg=90)), [0, -1, 0], atol=1e-9)
  def test_roll_keeps_the_handle_direction():
      assert np.allclose(x_axis(replace(Z, roll_deg=70)), [0, 0, 1])
  def test_offsets_are_millimetres():
      assert np.allclose(pose_matrix(Pose(10, 20, 30, 0, 0, 0))[:3, 3], [0.010, 0.020, 0.030])
  def test_matrix_is_a_rotation():
      R = pose_matrix(Pose(3, 9, -4, 35, -20, 50))[:3, :3]
      assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1)
  def test_round_trip():
      p = Pose(3, 9, -4, 35, -20, 50)
      assert astuple(pose_from_matrix(pose_matrix(p))) == pytest.approx(astuple(p))
  def test_shifted():
      assert shifted(Z, "roll_deg", 5).roll_deg == 5
  ```

- [ ] **Step 3: Run** `uv run pytest tests/test_utensil.py tests/test_pose.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement `utensil.py` and `pose.py`.** Unit sanity: after conversion the longest side must be between 50 and 400 mm, otherwise raise naming `units`. The seat must lie within 5 mm of the mesh surface. `up` must be more than 5° from the handle direction. Slices: cut the mesh into four equal lengths along x with `trimesh.intersections.slice_mesh_plane` and take each piece's convex hull.
- [ ] **Step 5: Run the tests.** Expected: PASS.
- [ ] **Step 6: Commit** `feat: utensil loading, example utensils and pose`.

---

### Task 6: Hand shape

**Files:**
- Create: `src/easybite/hand.py`, `tools/draw_palm_frame.py`, `docs/palm-frame.md`, `docs/palm-frame.png`, `tests/test_hand.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class HandCapsule: name: str; p0: np.ndarray; p1: np.ndarray; radius: float   # palm frame, metres
  @dataclass(frozen=True)
  class HandShape:
      palm_spheres: np.ndarray       # (8, 3) centres whose rounded hull is the palm slab
      palm_sphere_radius: float
      capsules: list[HandCapsule]    # 4 fingers x 3 segments, thumb x 3
      wrist_in_palm: np.ndarray      # (3,) wrist joint centre in the palm frame
      com_in_palm: np.ndarray
  def hand_shape(hand_length_m: float, posture: str | Mapping, defaults: dict) -> HandShape
  def palm_mesh(shape: HandShape) -> trimesh.Trimesh
  def hand_mesh(shape: HandShape) -> trimesh.Trimesh    # one closed mesh, palm frame, metres
  ```
  The palm slab lies from x = −palm_length/2 to +palm_length/2, z = ±palm_breadth/2, y from −palm_thickness to 0, so the palm skin is the plane y = 0 and the origin is its centre. The wrist is at `(−palm_length/2, −palm_thickness/2, 0)`. Fingers start at the far edge, spaced `finger_spacing` apart about z = 0 with the index on the +z side, and bend toward +y. The thumb starts on the +z edge at `thumb_base_distal` from the wrist end.

- [ ] **Step 1: Write the failing tests**

  ```python
  D = load_defaults(); HL = 0.108 * 1.70
  def test_palm_skin_is_the_plane_y_zero():
      m = palm_mesh(hand_shape(HL, "flat", D))
      assert m.bounds[1][1] == pytest.approx(0.0, abs=1e-4)
      assert m.bounds[0][1] == pytest.approx(-0.15 * HL, abs=1e-4)
      assert m.bounds[1][0] - m.bounds[0][0] == pytest.approx(0.56 * HL, abs=1e-4)

  def test_flat_fingers_point_forward():
      s = hand_shape(HL, "flat", D)
      tip = next(c for c in s.capsules if c.name == "middle_distal").p1
      assert tip[0] == pytest.approx(0.28 * HL + (0.266 + 0.170 + 0.108) * HL, rel=1e-3)
      assert abs(tip[1] + 0.075 * HL) < 0.02 * HL       # level with the middle of the slab

  def test_curled_fingers_come_out_of_the_palm():
      flat = hand_shape(HL, "flat", D); rel = hand_shape(HL, "relaxed", D); grip = hand_shape(HL, "gripping", D)
      t = lambda s: next(c for c in s.capsules if c.name == "index_distal").p1
      assert t(flat)[1] < t(rel)[1] < t(grip)[1] or t(grip)[0] < t(rel)[0] < t(flat)[0]
      assert t(rel)[1] > 0                                 # fingertip is on the palm side

  def test_index_is_on_the_thumb_side():
      s = hand_shape(HL, "flat", D)
      z = lambda n: next(c for c in s.capsules if c.name == n).p0[2]
      assert z("index_proximal") > z("middle_proximal") > z("ring_proximal") > z("little_proximal")
      assert z("thumb_metacarpal") >= 0.2 * HL

  def test_fifteen_capsules():
      assert len(hand_shape(HL, "relaxed", D).capsules) == 15

  def test_custom_posture():
      s = hand_shape(HL, {"fingers": [90, 0, 0], "thumb": [0, 0, 0, 0]}, D)
      tip = next(c for c in s.capsules if c.name == "middle_distal").p1
      assert tip[1] > 0.4 * HL                             # fingers stick straight out of the palm

  def test_unknown_posture():
      with pytest.raises(ConfigError, match="hand_posture"): hand_shape(HL, "claw", D)

  def test_hand_mesh_is_one_closed_body():
      m = hand_mesh(hand_shape(HL, "relaxed", D))
      assert m.is_watertight and m.body_count == 1
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_hand.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `hand.py`.** `hand_mesh` is the union of the palm hull and the capsules with `trimesh.boolean.union(..., engine="manifold")`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Draw the palm reference.** `tools/draw_palm_frame.py` renders the relaxed hand mesh with matplotlib with the three axes labelled "toward fingers", "out of palm", "toward thumb" and the example spoon at pose `(0, 15, 20, 20, 0, 0)`, saving `docs/palm-frame.png`. `docs/palm-frame.md` states the origin, the three directions, the three angles and their zero, in plain words, and embeds the picture. Run the tool and look at the picture: the spoon must leave the hand on the thumb side with its bowl facing the back of the hand.
- [ ] **Step 6: Commit** `feat: hand shape, postures and palm reference`.

---

### Task 7: Body and assembled model

**Files:**
- Create: `src/easybite/body.py`, `src/easybite/model.py`, `tests/test_body.py`, `tests/test_model.py`
- Modify: `src/easybite/scene.py` (add `add_scene`)

**Interfaces:**
- Consumes: `BodyDims`, `Settings`, `JOINTS`, `HandShape`, `SceneSetup`, `Dish`, `Utensil`, `Pose`, `pose_matrix`.
- Produces:
  ```python
  # body.py
  def add_body(spec: mujoco.MjSpec, dims: BodyDims, settings: Settings, hand: HandShape, seat_height_m: float) -> None
  # scene.py
  def add_scene(spec: mujoco.MjSpec, setup: SceneSetup, dims: BodyDims, defaults: dict) -> None
  # model.py
  @dataclass(frozen=True)
  class VisualGeom: name: str; kind: Literal["capsule", "sphere", "box", "mesh"]; size: tuple; mesh: trimesh.Trimesh | None; rgba: tuple
  class SimModel:
      model: mujoco.MjModel; data: mujoco.MjData; settings: Settings; utensil: Utensil
      lo: np.ndarray; hi: np.ndarray; free: np.ndarray        # per JOINTS; free is False for locked joints
      cap_pos: np.ndarray; cap_neg: np.ndarray; weight: np.ndarray; neutral: np.ndarray
      def neutral_q(self) -> np.ndarray
      def set_pose(self, pose: Pose) -> None
      def set_dish(self, kind: str, from_edge_m: float, sideways_m: float) -> None
      def dish_centre(self) -> np.ndarray                     # world; the active dish's centre at the height of the food's surface
      def dish_inner_radius(self) -> float
      def rim_height_z(self) -> float                         # world z of the active dish's rim
      def working_point(self, q) -> tuple[np.ndarray, np.ndarray]   # world position, 3x3 utensil axes in world
      def mouth(self, q) -> tuple[np.ndarray, np.ndarray]     # world position, unit forward direction of the face
      def holding_torque(self, q, ext_force=None, food_mass_kg=0.0) -> np.ndarray   # per JOINTS, N·m
      def palm_wrench(self, q, ext_force=None, food_mass_kg=0.0) -> np.ndarray      # (6,) force then torque, palm frame
      def distances(self, q, pairs: Sequence[tuple[str, str]]) -> np.ndarray        # smallest signed distance per group pair
      def hand_clearance(self) -> float                       # utensil against hand and forearm; negative means overlap
      def shoulder_lift_angle(self, q) -> float               # upper arm against the trunk's downward axis
      def trunk_lean_angle(self, q) -> float                  # trunk axis against vertical
      def visual_geoms(self) -> list[VisualGeom]
      def frame(self, q) -> dict[str, tuple[np.ndarray, np.ndarray]]   # geom name -> world position, 3x3 rotation
  def build_sim(person: Person, settings: Settings, setup: SceneSetup, utensil: Utensil, defaults: dict) -> SimModel
  ```
  Geom groups, used in `distances`: `"utensil"`, `"hand"`, `"forearm"`, `"upper_arm"`, `"trunk"`, `"head"`, `"table"`, `"rim"`, `"dish_floor"`. Sites: `shoulder`, `elbow`, `wrist`, `palm`, `mouth`, `working_point`.

  Joint meanings, positive direction: `trunk_lean_forward` forward; `trunk_lean_side` toward the eating arm; `trunk_twist` chest turns away from the eating arm; `neck_bend` chin down; `shoulder_plane` 0 is out to the side and 90 is straight ahead; `shoulder_lift` arm rises from hanging; `shoulder_rotation` inward; `elbow_bend` from straight; `forearm_rotation` palm turns down, 0 is thumb up; `wrist_bend` palm toward forearm; `wrist_side` toward the little finger.

- [ ] **Step 1: Write the failing body tests.** Build with `healthy`, `Person(170, 65)`, the default scene and the example spoon. `P(name, **angles_deg)` sets the named joints, runs forward kinematics and returns a site's world position; `sh = P("shoulder")`.

  ```python
  def test_joints_and_ranges_are_radians():
      names = [sim.model.joint(i).name for i in range(sim.model.njnt)]
      assert tuple(names) == JOINTS
      assert sim.hi[JOINTS.index("elbow_bend")] == pytest.approx(math.radians(150))
      assert sim.model.jnt_range[JOINTS.index("elbow_bend")][1] == pytest.approx(math.radians(150))

  def test_arm_hangs_down_at_neutral_zero():
      assert P("elbow") == pytest.approx(sh + [0, 0, -UA], abs=1e-6)
  def test_lift_in_forward_plane():
      assert P("elbow", shoulder_plane=90, shoulder_lift=90) == pytest.approx(sh + [UA, 0, 0], abs=1e-6)
  def test_lift_out_to_the_side_is_minus_y():
      assert P("elbow", shoulder_plane=0, shoulder_lift=90) == pytest.approx(sh + [0, -UA, 0], abs=1e-6)
  def test_elbow_bend_brings_forearm_forward():
      assert P("wrist", elbow_bend=90) == pytest.approx(P("elbow", elbow_bend=90) + [FA, 0, 0], abs=1e-6)
  def test_inward_rotation_swings_forearm_across_the_body():
      assert P("wrist", elbow_bend=90, shoulder_rotation=90) == pytest.approx(P("elbow") + [0, FA, 0], abs=1e-6)
  def test_palm_faces_inward_with_thumb_up_at_zero_forearm_rotation():
      R = palm_axes(elbow_bend=90)                       # columns: toward fingers, out of palm, toward thumb
      assert R[:, 0] == pytest.approx([1, 0, 0], abs=1e-6)
      assert R[:, 1] == pytest.approx([0, 1, 0], abs=1e-6)
      assert R[:, 2] == pytest.approx([0, 0, 1], abs=1e-6)
  def test_forearm_rotation_turns_palm_down():
      assert palm_axes(elbow_bend=90, forearm_rotation=90)[:, 1] == pytest.approx([0, 0, -1], abs=1e-6)
  def test_wrist_bend_moves_fingers_toward_the_palm_side():
      assert palm_axes(elbow_bend=90, wrist_bend=90)[:, 0] == pytest.approx([0, 1, 0], abs=1e-6)
  def test_wrist_side_moves_fingers_toward_the_little_finger():
      assert palm_axes(elbow_bend=90, wrist_side=90)[:, 0] == pytest.approx([0, 0, -1], abs=1e-6)
  def test_trunk_lean_moves_shoulder_forward():
      assert P("shoulder", trunk_lean_forward=30)[0] - sh[0] == pytest.approx(TL * math.sin(math.radians(30)), abs=1e-6)
  def test_trunk_side_lean_is_toward_the_eating_arm():
      assert P("shoulder", trunk_lean_side=20)[1] < sh[1]
  def test_neck_bend_lowers_the_mouth():
      assert P("mouth", neck_bend=30)[2] < P("mouth")[2]
  def test_mouth_faces_forward():
      assert sim.mouth(sim.neutral_q() * 0)[1] == pytest.approx([1, 0, 0], abs=1e-6)
  def test_shoulder_position():
      assert sh == pytest.approx([0, -0.129 * 1.70, 0.45 + (0.045 + 0.288) * 1.70], abs=1e-6)
  def test_total_mass():
      assert sum_of_body_masses(sim) == pytest.approx((0.497 + 0.081 + 0.028 + 0.016 + 0.006) * 65 + 0.035, rel=1e-3)
  def test_locked_joint_has_equal_bounds():
      s = build(conditions=["wrist-fixed-straight"]); i = JOINTS.index("wrist_bend")
      assert s.lo[i] == s.hi[i] == 0.0 and not s.free[i]
  ```

- [ ] **Step 2: Write the failing model tests**

  ```python
  def test_holding_torque_of_a_straight_horizontal_arm():
      q = Q(shoulder_plane=90, shoulder_lift=90)
      expected = 9.81 * (m_ua * 0.436 * UA + m_fa * (UA + 0.430 * FA) + m_hand_and_utensil_moment)
      assert abs(sim.holding_torque(q)[JOINTS.index("shoulder_lift")]) == pytest.approx(expected, rel=0.03)
  def test_food_adds_torque():
      q = Q(shoulder_plane=90, shoulder_lift=60, elbow_bend=60); i = JOINTS.index("shoulder_lift")
      assert abs(sim.holding_torque(q, food_mass_kg=0.5)[i]) > abs(sim.holding_torque(q)[i])
  def test_upward_push_on_the_tip_reduces_shoulder_torque():
      q = Q(shoulder_plane=90, shoulder_lift=60, elbow_bend=60); i = JOINTS.index("shoulder_lift")
      assert abs(sim.holding_torque(q, ext_force=np.array([0, 0, 5.0]))[i]) < abs(sim.holding_torque(q)[i])
  def test_palm_wrench_force_equals_weight_carried():
      w = sim.palm_wrench(Q(elbow_bend=90), food_mass_kg=0.015)
      assert np.linalg.norm(w[:3]) == pytest.approx(9.81 * (0.035 + 0.015), rel=1e-3)
  def test_set_pose_moves_the_working_point():
      sim.set_pose(Pose(0, 15, 20, 0, 0, 0)); a, _ = sim.working_point(Q(elbow_bend=90))
      sim.set_pose(Pose(0, 15, 20, 90, 0, 0)); b, _ = sim.working_point(Q(elbow_bend=90))
      assert np.linalg.norm(a - b) > 0.05
  def test_hand_clearance_sign():
      sim.set_pose(Pose(0, 15, 20, 20, 0, 0)); assert sim.hand_clearance() > 0
      sim.set_pose(Pose(0, -15, 0, 0, 0, 0)); assert sim.hand_clearance() < -0.002   # through the palm
  def test_dish_centre_follows_the_dish():
      sim.set_dish("plate", 0.20, 0.05); p = sim.dish_centre()
      assert p[2] == pytest.approx(0.74 + 0.03) and p[1] == pytest.approx(-0.05) and sim.dish_inner_radius() == pytest.approx(0.10)
      assert p[0] == pytest.approx(0.06 * 1.70 + 0.10 + 0.20)
      sim.set_dish("bowl", 0.30, 0.0); assert sim.dish_centre()[2] == pytest.approx(0.74 + 0.045)
  def test_dish_floor_is_an_obstacle():
      sim.set_dish("plate", 0.20, 0.05); q = Q(shoulder_plane=90, shoulder_lift=45, elbow_bend=60)
      assert np.isfinite(sim.distances(q, [("utensil", "dish_floor")])[0])
      assert sim.rim_height_z() == pytest.approx(0.74 + 0.02)
  def test_distance_to_table_is_positive_at_rest():
      assert sim.distances(sim.neutral_q(), [("forearm", "table")])[0] > -0.5   # finite, no crash
  def test_frame_has_every_visual_geom():
      assert set(sim.frame(sim.neutral_q())) == {g.name for g in sim.visual_geoms()}
  ```

- [ ] **Step 3: Run** `uv run pytest tests/test_body.py tests/test_model.py -v`. Expected: FAIL.

- [ ] **Step 4: Implement `add_body`, `add_scene`, `SimModel` and `build_sim`.** Points the tests do not settle:
  - `MjSpec` reads joint ranges in degrees by default (checked on this machine: a range of ±1 compiled to ±0.01745). Make the compiler read radians.
  - Each segment is one body with one capsule (sphere for the head, the palm hull and 15 capsules for the hand); give masses on the capsule or by an explicit inertial so each segment's centre of mass matches the `_com` fractions.
  - The three shoulder joints are hinges on the upper-arm body in the order plane, lift, rotation. The body tests above fix their axes.
  - The utensil is a body under the hand whose position and orientation `set_pose` writes straight into `model.body_pos` and `model.body_quat`; no recompile. Its four hulls are mesh geoms in group `utensil`.
  - Both dishes exist in the model. `set_dish` places the active one and parks the other at z = −10. A dish is a ring of 24 small spheres at rim height and outer radius (group `rim`), plus a flat cylinder of the inner radius and the floor thickness resting on the table (group `dish_floor`). The food is not a geom.
  - No actuators and no contacts are needed: holding torque is `qfrc_bias` at zero velocity minus `Jᵀf` for a force at the working point, with the food as an added weight there.
  - `distances` uses `mj_geomDistance` over every geom pair in the two groups and returns the smallest.

- [ ] **Step 5: Run the tests.** Expected: PASS.
- [ ] **Step 6: Look at it.** Add a function `view(sim, q)` in `model.py` that opens `mujoco.viewer.launch_passive`. Run it once by hand at the neutral posture and confirm: a seated figure at a table with a plate, right arm hanging, spoon leaving the hand on the thumb side.
- [ ] **Step 7: Commit** `feat: body, scene and assembled model`.

---

### Task 8: Symbolic copy of the model for the optimiser

The owner chose CasADi with IPOPT as the optimiser. IPOPT needs exact derivatives to work well, and CasADi can only differentiate what is written in CasADi. So the body's kinematics and holding torques are written a second time as CasADi expressions, built by walking the compiled MuJoCo model, and tested to agree with MuJoCo. MuJoCo stays the reference: it is what verifies a result and what is drawn.

**Files:**
- Create: `src/easybite/symbolic.py`, `tests/test_symbolic.py`
- Modify: `pyproject.toml` (add `casadi>=3.8`)

**Interfaces:**
- Consumes: `SimModel`, `JOINTS`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class Params:                      # everything that may change between solves without rebuilding a problem
      pose: np.ndarray               # (4, 4) utensil frame in the palm frame
      dish_centre: np.ndarray        # (3,) world, at food-surface height
      rim_z: float; rim_radius: float; inner_radius: float; floor_top_z: float
      food_mass_kg: float; collision_margin_m: float
      N: ClassVar[int]               # length of vector()
      def vector(self) -> np.ndarray
  def params_of(sim: SimModel, defaults: dict) -> Params     # reads the pose and dish currently set on sim
  class SymModel:
      def __init__(self, sim: SimModel, defaults: dict) -> None   # person, condition and hand are fixed in; pose and dish are parameters
      def site(self, name: str, q: cs.SX) -> tuple[cs.SX, cs.SX]                    # world position (3), rotation (3x3)
      def working_point(self, q: cs.SX, p: cs.SX) -> tuple[cs.SX, cs.SX]            # position, utensil axes
      def mouth(self, q: cs.SX) -> tuple[cs.SX, cs.SX]                              # position, the face's forward direction
      def holding_torque(self, q, p, ext_force: cs.SX, food_on: bool) -> cs.SX      # (11,)
      def palm_wrench(self, q, p, ext_force: cs.SX, food_on: bool) -> cs.SX         # (6,)
      def clearance(self, q, p, pair: tuple[str, str]) -> cs.SX                     # smooth smallest distance for a group pair
      def unpack(self, p: cs.SX) -> dict[str, cs.SX]                                # the Params fields as expressions
  def sym_of(sim: SimModel, defaults: dict) -> SymModel       # built once per SimModel and remembered on it
  ```

- [ ] **Step 1: Write the failing tests.** `num(expr, q, p)` evaluates a CasADi expression at numbers; `random_q(sim, n)` draws postures inside the joint ranges with `numpy.random.default_rng(0)`.

  ```python
  def test_sites_match_mujoco():
      sym = sym_of(sim, D)
      for q in random_q(sim, 20):
          sim.set_q(q)
          for name in ("shoulder", "elbow", "wrist", "palm", "mouth"):
              pos, R = sym.site(name, sym_q)
              assert num(pos, q) == pytest.approx(sim.site_pos(name), abs=1e-9)
              assert num(R, q) == pytest.approx(sim.site_mat(name), abs=1e-9)
  def test_working_point_follows_the_pose_parameter_without_rebuilding():
      sym = sym_of(sim, D)
      for pose in (TEST_POSE, Pose(10, 25, -5, 60, -20, 40), Pose(-20, 10, 30, -45, 30, -70)):
          sim.set_pose(pose); p = params_of(sim, D).vector()
          for q in random_q(sim, 5):
              pos, R = sym.working_point(sym_q, sym_p); pw, Rw = sim.working_point(q)
              assert num(pos, q, p) == pytest.approx(pw, abs=1e-9) and num(R, q, p) == pytest.approx(Rw, abs=1e-9)
      assert sym_of(sim, D) is sym
  def test_mouth_matches():
      for q in random_q(sim, 5):
          pos, fwd = sym.mouth(sym_q); pm, fm = sim.mouth(q)
          assert num(pos, q) == pytest.approx(pm, abs=1e-9) and num(fwd, q) == pytest.approx(fm, abs=1e-9)
  def test_holding_torque_matches_mujoco():
      f = np.array([0.5, -1.0, 5.0]); p = params_of(sim, D).vector()
      for q in random_q(sim, 20):
          assert num(sym.holding_torque(sym_q, sym_p, cs.DM(f), True), q, p) == pytest.approx(
              sim.holding_torque(q, ext_force=f, food_mass_kg=0.015), abs=1e-8)
          assert num(sym.holding_torque(sym_q, sym_p, cs.DM.zeros(3), False), q, p) == pytest.approx(sim.holding_torque(q), abs=1e-8)
  def test_palm_wrench_matches_mujoco():
      p = params_of(sim, D).vector()
      for q in random_q(sim, 5):
          assert num(sym.palm_wrench(sym_q, sym_p, cs.DM.zeros(3), True), q, p) == pytest.approx(sim.palm_wrench(q, food_mass_kg=0.015), abs=1e-8)
  def test_other_bodies_and_conditions_match_too():
      s2 = build(conditions=["wrist-fixed-angle"], person=Person(185, 90)); y2 = sym_of(s2, D)
      for q in random_q(s2, 10):
          assert num(y2.site("palm", sym_q)[0], q) == pytest.approx(s2.site_pos_at(q, "palm"), abs=1e-9)
  def test_dish_parameters_follow_the_dish():
      sim.set_dish("bowl", 0.30, 0.0); p = params_of(sim, D)
      assert p.dish_centre == pytest.approx(sim.dish_centre()) and p.rim_z == pytest.approx(sim.rim_height_z())
      assert p.inner_radius == pytest.approx(0.065) and p.collision_margin_m == pytest.approx(0.002)
  PAIRS = [("hand", "table"), ("forearm", "table"), ("hand", "trunk"), ("hand", "head"), ("utensil", "dish_floor"), ("utensil", "rim"), ("utensil", "head")]
  def test_clearance_is_close_to_mujoco_where_it_matters():
      sim.set_pose(TEST_POSE); sim.set_dish("plate", 0.20, 0.05); p = params_of(sim, D).vector(); checked = 0
      for q in random_q(sim, 400):
          exact = sim.distances(q, PAIRS)
          for pair, d in zip(PAIRS, exact):
              if d < 0.05:
                  c = num(sym.clearance(sym_q, sym_p, pair), q, p); checked += 1
                  assert d - 0.010 <= c <= d + 0.005, (pair, d, c)
      assert checked > 50
  def test_hand_under_the_table_top_is_negative():
      q = ik(sim, np.array([0.40, -0.05, 0.70]))            # working end inside the table
      assert num(sym.clearance(sym_q, sym_p, ("hand", "table")), q, params_of(sim, D).vector()) < 0
  ```
  Add the small numeric helpers these use (`set_q`, `site_pos`, `site_mat`, `site_pos_at`) to `SimModel` if Task 7 did not already provide them.

- [ ] **Step 2: Run** `uv run pytest tests/test_symbolic.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement `symbolic.py`.** What the tests do not settle:
  - **Kinematics.** Walk the bodies from the root using the compiled model's `body_parentid`, `body_pos`, `body_quat`, `jnt_bodyid`, `jnt_pos` and `jnt_axis`. Each hinge is a rotation about its axis through its anchor, in the order the joints are defined. The utensil's frame is the palm site's frame times the pose from `p`.
  - **Holding torque.** It is the gradient with respect to `q` of `V = g · Σ_b m_b · z_b(q) + [food_on] · g · food_mass · z_wp(q) − ext_force · p_wp(q)`, where `z_b` is the height of body b's centre of mass, taken with `cs.jacobian`, treating `ext_force` as constant.
  - **Clearance.** Moving groups are covered with spheres: a capsule by spheres of its radius spaced at most one radius apart; a sphere by itself; the palm by a 5 × 4 grid of spheres of half the palm's thickness in its mid-plane; each utensil hull by its vertices (at most 40, by farthest-point sampling starting from vertex 0) with radius 1 mm. Obstacles are exact shapes: the table a box, the trunk a capsule that moves with the trunk joints, the head a sphere, the rim a torus through the rim spheres, the dish floor a flat cylinder. Rim, floor and dish position come from `p`.
    `clearance = −σ · log Σ_i exp(−d_i / σ)` over the group's spheres, with `d_i` the distance from sphere i's surface to the obstacle and `σ = 0.5 mm` (`[solver] clearance_softness_mm`, a definition).
  - This model is close to MuJoCo's exact distances but not identical. Task 11's verification uses MuJoCo's exact distances and tightens the margin when the two disagree.
  - Use `cs.SX` throughout.

- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: CasADi copy of the model, checked against MuJoCo`.

---

### Task 9: Bite timeline, scoop paths and rules

**Files:**
- Create: `src/easybite/bite.py`, `tests/test_bite.py`

**Interfaces:**
- Consumes: `SimModel`, `SymModel`, `sym_of`, `params_of`, `load_defaults`.
- Produces:
  ```python
  ScoopStyle = Literal["pitch", "roll_left", "roll_right"]
  @dataclass(frozen=True)
  class Segment:
      name: Literal["reach_in", "stroke", "press", "lift", "carry", "mouth", "return"]
      phase: Literal["load", "carry", "mouth", "return"]
      t0: float; t1: float
      up_tolerance_deg: float | None        # utensil up against vertical, for the whole segment
      food_on: bool
      pairs: tuple[tuple[str, str], ...]    # group pairs that must stay apart
  @dataclass(frozen=True)
  class Timeline:
      kind: Literal["spoon", "fork"]; style: ScoopStyle | None
      segments: tuple[Segment, ...]; T: float
      def segment_at(self, t: float) -> Segment       # an instant on a boundary belongs to the earlier segment
      def key_instants(self) -> list[float]           # 0, every segment boundary, and the middle of stroke/press and carry
  @dataclass(frozen=True)
  class ScoopChoice: heading: float = 0.0; offset_x: float = 0.0; offset_y: float = 0.0
      # heading: direction of the stroke about vertical, radians from world x.
      # offset: stroke centre relative to the dish centre, metres. All three are free for the solver.
  @dataclass(frozen=True)
  class ConstraintValue: name: str; group: Literal["task", "strength", "collision"]; subject: str; value: float
  def timeline(kind: Literal["spoon", "fork"], style: ScoopStyle | None, defaults: dict) -> Timeline
  def scoop_target(sim: SimModel, tl: Timeline, choice: ScoopChoice, t: float, defaults: dict) -> tuple[np.ndarray, np.ndarray] | None
      # world position of the working end and the 3x3 axes the utensil must have; None outside the stroke
  def press_target(sim: SimModel, tl: Timeline, t: float, defaults: dict) -> np.ndarray | None      # fork; None outside press
  def external_force(sim: SimModel, tl: Timeline, choice: ScoopChoice, t: float, defaults: dict) -> np.ndarray   # world, on the working end
  def rule_values(sim: SimModel, tl: Timeline, choice: ScoopChoice, t: float, q: np.ndarray, defaults: dict,
                  *, exact_collisions: bool = True) -> list[ConstraintValue]
  def choice_values(sim: SimModel, choice: ScoopChoice, defaults: dict) -> list[ConstraintValue]
  # the same rules as CasADi expressions, for the optimiser; each item is (name, group, subject, value)
  def rule_expressions(sym: SymModel, tl: Timeline, t: float, q: cs.SX, choice: cs.SX, p: cs.SX, defaults: dict) -> list[tuple[str, str, str, cs.SX]]
  def choice_expressions(sym: SymModel, choice: cs.SX, p: cs.SX, defaults: dict) -> list[tuple[str, str, str, cs.SX]]
  ```
  Every rule is written once, in `rule_expressions`. `rule_values`, `scoop_target`, `press_target` and `external_force` evaluate those expressions at numbers. The one difference: with `exact_collisions` (the default) the collision values come from MuJoCo's exact `sim.distances`, not from `sym.clearance`.

  **Segments and durations.**

  | spoon | fork | phase | seconds | utensil up within | food on |
  |---|---|---|---|---|---|
  | reach_in | reach_in | load | 0.6 | — | no |
  | stroke | press | load | 1.0 / 0.6 | — | no |
  | lift | lift | load | 0.6 | 15° / 60° | yes |
  | carry | carry | carry | 1.5 | 15° / 60° | yes |
  | mouth | mouth | mouth | 0.5 | 15° / 60° | yes |
  | return | return | return | 1.5 | — | no |

  So `T` is 5.7 s for a spoon and 5.3 s for a fork.

  Pairs kept apart in every segment: utensil–trunk, utensil–rim, utensil–dish_floor, hand–table, hand–trunk, hand–head, hand–rim, forearm–table, forearm–trunk, forearm–rim, upper_arm–table; plus utensil–head in every segment except `mouth`.

  **The scoop.** With `s = (t − t0) / (t1 − t0)` along the stroke, `L` the stroke length (4 cm), `D` the depth (1 cm), `θ_in` the entry tilt (30°), `ẑ` up, `d = (cos heading, sin heading, 0)` and `c` the dish centre at food-surface height plus the offset:

  - position of the working end: `p(s) = c + d · L · (s − ½) − ẑ · D · sin(π s)`
  - tilt: `θ(s) = θ_in · (1 + cos(π s)) / 2`, so it is `θ_in` on entry and zero at the end
  - **pitch** axes (columns: handle direction toward the tip, left, up): `x = cos θ · d − sin θ · ẑ`, `y = ẑ × d`, `z = x × y`
  - **roll** axes, with `σ = +1` for `roll_left` (the bowl sweeps toward its own left) and `−1` for `roll_right`: `y_h = σ · d`, `x = y_h × ẑ`, `α = −σ · θ`, `y = cos α · y_h + sin α · ẑ`, `z = x × y`. The edge of the bowl that leads is the lower one.

  **The fork's press.** Along the press segment the working end is at `f + ẑ · 2 cm · (1 − s)`, where `f` is the dish centre at food-surface height, and the press direction stays within 20° of straight down.

  **Forces on the working end.** During the stroke: `−1 N · d` (the food's drag). During the last 30% of the press: `(0, 0, +5 N)`. Otherwise none.

  **Rule values.** A value at or below 0 means satisfied. They are smooth, so IPOPT can use them, and scaled so that about 1 means "clearly off". Three forms are used:
  - *distance* between points `a`, `b` with tolerance `τ`: `(‖a − b‖² − τ²) / τ²`
  - *angle* between unit vectors `u`, `v` with tolerance `α`: `(cos α − u·v) / (cos α − cos(α + 5°))`
  - *turn* between rotations `R` and `R*` with tolerance `α`: the same with `u·v` replaced by `(trace(R*ᵀ R) − 1) / 2`

  The rules:
  - `start` at `t = 0` and `end` at `t = T`: distance, working end to the dish centre raised `clearance_cm` above the rim, `τ` = 3 mm
  - `stroke_position`: distance to `p(s)`, `τ` = 2 mm (tight on purpose: with a loose tolerance the optimiser would flatten the dip and the scoop would stop being real); `stroke_tilt`: turn between the utensil's axes and the target axes, `α` = 10°
  - `press_position`: distance, `τ` = 5 mm; `press_direction`: angle from straight down, `α` = 20°
  - `up`: angle between the utensil's up and vertical, `α` = the segment's tolerance
  - `mouth_position` and `mouth_cone` at the last instant of `mouth`: distance to the mouth, `τ` = 3 mm; angle between the face's forward direction and the direction from the working end back along the handle, `α` = 60°
  - strength: as expressions, two per free joint, `torque / cap_pos − 1` and `−torque / cap_neg − 1`, with the forces above and the food's weight when `food_on`; `rule_values` reports the larger of the two as one value per joint
  - collision, one per pair: `(margin − clearance) / 2 mm`, with the margin read from `p` (2 mm unless the verifier has raised it)

  `choice_values`: the whole stroke stays in the dish: `(‖offset‖² − r²) / r²` with `r = inner radius − 1 cm − L/2`.

- [ ] **Step 1: Add to `tests/conftest.py`** the fixtures `sim` (healthy, example spoon, default scene, `TEST_POSE`) and `fork_sim` (the same with the example fork), and the helper `ik(sim, position, axes=None) -> np.ndarray`: a small IPOPT problem on the `SymModel`, started from the `arm_forward` posture, solved until the working end is at `position` (and the utensil has `axes`, if given) within 0.5 mm and 0.5°. It raises if it cannot.

- [ ] **Step 2: Write the failing tests**

  ```python
  def test_spoon_timeline():
      tl = timeline("spoon", "pitch", D)
      assert [s.name for s in tl.segments] == ["reach_in", "stroke", "lift", "carry", "mouth", "return"]
      assert [s.phase for s in tl.segments] == ["load", "load", "load", "carry", "mouth", "return"]
      assert tl.T == pytest.approx(5.7) and tl.segments[1].t0 == pytest.approx(0.6) and tl.segments[1].t1 == pytest.approx(1.6)
      assert [s.food_on for s in tl.segments] == [False, False, True, True, True, False]
      assert [s.up_tolerance_deg for s in tl.segments] == [None, None, 15, 15, 15, None]
      assert ("utensil", "head") not in tl.segments[4].pairs and ("utensil", "head") in tl.segments[3].pairs
      assert ("utensil", "dish_floor") in tl.segments[1].pairs
  def test_fork_timeline():
      tl = timeline("fork", None, D)
      assert [s.name for s in tl.segments][1] == "press" and tl.T == pytest.approx(5.3)
      assert tl.segments[3].up_tolerance_deg == 60
  def test_boundary_belongs_to_the_earlier_segment():
      tl = timeline("spoon", "pitch", D); assert tl.segment_at(0.6).name == "reach_in" and tl.segment_at(0.61).name == "stroke"
  def test_key_instants():
      assert timeline("spoon", "pitch", D).key_instants() == pytest.approx([0, 0.6, 1.1, 1.6, 2.2, 2.95, 3.7, 4.2, 5.7])

  C = lambda: sim.dish_centre()                       # heading 0, no offset in the tests below
  def at(style, s): return scoop_target(sim, timeline("spoon", style, D), ScoopChoice(), 0.6 + s * 1.0, D)
  def test_stroke_path_dips_and_travels():
      assert at("pitch", 0.0)[0] == pytest.approx(C() + [-0.02, 0, 0], abs=1e-9)
      assert at("pitch", 0.5)[0] == pytest.approx(C() + [0, 0, -0.01], abs=1e-9)
      assert at("pitch", 1.0)[0] == pytest.approx(C() + [0.02, 0, 0], abs=1e-9)
  def test_pitch_scoop_enters_tip_down_and_ends_level():
      a0 = at("pitch", 0.0)[1]; a1 = at("pitch", 1.0)[1]
      assert a0[:, 0] == pytest.approx([math.cos(math.radians(30)), 0, -math.sin(math.radians(30))], abs=1e-9)
      assert a1[:, 0] == pytest.approx([1, 0, 0], abs=1e-9) and a1[:, 2] == pytest.approx([0, 0, 1], abs=1e-9)
  def test_roll_left_leads_with_its_left_edge_down():
      a0 = at("roll_left", 0.0)[1]; a1 = at("roll_left", 1.0)[1]
      assert a0[:, 0] == pytest.approx([0, -1, 0], abs=1e-9)                    # handle level, across the travel
      assert a0[:, 1] == pytest.approx([math.cos(math.radians(30)), 0, -math.sin(math.radians(30))], abs=1e-9)
      assert a1[:, 2] == pytest.approx([0, 0, 1], abs=1e-9)
  def test_roll_right_leads_with_its_right_edge_down():
      a0 = at("roll_right", 0.0)[1]; right = -a0[:, 1]
      assert a0[:, 0] == pytest.approx([0, 1, 0], abs=1e-9) and right[0] > 0 and right[2] < 0
  def test_axes_are_rotations():
      for style in ("pitch", "roll_left", "roll_right"):
          R = at(style, 0.3)[1]; assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1)
  def test_heading_and_offset_move_the_stroke():
      tl = timeline("spoon", "pitch", D)
      p, _ = scoop_target(sim, tl, ScoopChoice(heading=math.pi / 2, offset_x=0.01), 0.6, D)
      assert p == pytest.approx(C() + [0.01, -0.02, 0], abs=1e-9)
  def test_no_target_outside_the_stroke():
      tl = timeline("spoon", "pitch", D); assert scoop_target(sim, tl, ScoopChoice(), 3.0, D) is None
  def test_press_target_descends_two_centimetres():
      tl = timeline("fork", None, D)
      assert press_target(fork_sim, tl, 0.6, D) == pytest.approx(fork_sim.dish_centre() + [0, 0, 0.02])
      assert press_target(fork_sim, tl, 1.2, D) == pytest.approx(fork_sim.dish_centre())
  def test_forces():
      tl = timeline("spoon", "pitch", D)
      assert external_force(sim, tl, ScoopChoice(), 1.1, D) == pytest.approx([-1, 0, 0])
      assert external_force(sim, tl, ScoopChoice(), 3.0, D) == pytest.approx([0, 0, 0])
      tf = timeline("fork", None, D)
      assert external_force(fork_sim, tf, ScoopChoice(), 1.15, D) == pytest.approx([0, 0, 5])
      assert external_force(fork_sim, tf, ScoopChoice(), 0.7, D) == pytest.approx([0, 0, 0])

  def vals(t, q, style="pitch"): return {v.name: v for v in rule_values(sim, timeline("spoon", style, D), ScoopChoice(), t, q, D)}
  def test_stroke_rules_are_met_on_the_target_and_broken_off_it():
      p, axes = at("pitch", 0.5); q = ik(sim, p, axes); v = vals(1.1, q)
      assert v["stroke_position"].value <= 0 and v["stroke_tilt"].value <= 0
      q2 = q.copy(); q2[JOINTS.index("forearm_rotation")] += math.radians(30)
      assert vals(1.1, q2)["stroke_tilt"].value > 0
  def test_rules_appear_only_where_they_apply():
      q = sim.neutral_q()
      assert "start" in vals(0.0, q) and "start" not in vals(0.3, q) and "end" in vals(5.7, q)
      assert "up" in vals(3.0, q) and "up" not in vals(5.0, q) and "stroke_position" not in vals(3.0, q)
      assert {"mouth_position", "mouth_cone"} <= set(vals(4.2, q)) and "mouth_position" not in vals(4.0, q)
  def test_strength_values_one_per_free_joint():
      vs = [v for v in rule_values(sim, timeline("spoon", "pitch", D), ScoopChoice(), 3.0, sim.neutral_q(), D) if v.group == "strength"]
      assert {v.subject for v in vs} == set(JOINTS)
      locked = build(conditions=["wrist-fixed-straight"])
      vs = [v for v in rule_values(locked, timeline("spoon", "pitch", D), ScoopChoice(), 3.0, locked.neutral_q(), D) if v.group == "strength"]
      assert "wrist_bend" not in {v.subject for v in vs}
  def test_food_weight_counts_only_when_food_is_on():
      DH = with_overrides(D, {"bite.food_mass_g": 500}); tl = timeline("spoon", "pitch", D)
      q = Q(shoulder_plane=90, shoulder_lift=70, elbow_bend=40)
      s = lambda t: next(v.value for v in rule_values(sim, tl, ScoopChoice(), t, q, DH) if v.subject == "shoulder_lift")
      assert s(3.0) > s(5.0)                            # carrying food against returning empty
  def test_tip_through_the_dish_floor_is_a_collision():
      p = C() + [0, 0, -0.03]; q = ik(sim, p)
      assert max(v.value for v in rule_values(sim, timeline("spoon", "pitch", D), ScoopChoice(), 1.1, q, D) if v.group == "collision") > 0
  def test_stroke_must_stay_in_the_dish():
      assert choice_values(sim, ScoopChoice(), D)[0].value <= 0
      assert choice_values(sim, ScoopChoice(offset_x=0.09), D)[0].value > 0
  ```
- [ ] **Step 3: Run** `uv run pytest tests/test_bite.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement `bite.py`.** Write the scoop path, the forces and the rules as CasADi expressions of `q`, `choice` and `p`; build one `cs.Function` per timeline and instant kind for the numeric wrappers and remember it on the `SymModel`.
- [ ] **Step 5: Run the tests.** Expected: PASS.
- [ ] **Step 6: Commit** `feat: bite timeline, scoop paths and rules`.

---

### Task 10: Joint curves and integrated movement cost

**Files:**
- Create: `src/easybite/curve.py`, `src/easybite/cost.py`, `tests/test_curve.py`, `tests/test_cost.py`

**Interfaces:**
- Consumes: `SimModel`, `load_defaults`.
- Produces:
  ```python
  # curve.py — clamped uniform cubic B-splines, one per joint, sharing one set of knots
  def n_control(T: float, spacing_s: float) -> int                       # max(6, round(T / spacing_s) + 3)
  def basis(T: float, n: int, times: np.ndarray) -> np.ndarray            # (len(times), n)
  def basis_derivative(T: float, n: int, times: np.ndarray) -> np.ndarray # (len(times), n), per second
  @dataclass(frozen=True)
  class JointCurve:
      T: float; control: np.ndarray            # (n, 11) radians
      def at(self, times: np.ndarray) -> np.ndarray          # (len(times), 11)
      def velocity(self, times: np.ndarray) -> np.ndarray    # (len(times), 11) rad/s
  def fit_curve(T: float, n: int, times: np.ndarray, Q: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> JointCurve
      # least-squares fit of control points to postures Q at times, each control point clipped to [lo, hi]
  # cost.py
  @dataclass(frozen=True)
  class CostParts: posture: float; effort: float; smoothness: float; spoon_jerk: float; total: float
  def posture_expression(sim: SimModel, q: cs.SX, defaults: dict) -> cs.SX              # (11,) per joint, weighted
  def cost_expression(sim: SimModel, times: np.ndarray, Q: Sequence[cs.SX], Qdot: Sequence[cs.SX], torques: Sequence[cs.SX],
                      defaults: dict, working_points: Sequence[cs.SX] | None = None) -> dict[str, cs.SX]
      # keys: posture, effort, smoothness, spoon_jerk, total
  def posture_cost(sim: SimModel, q: np.ndarray, defaults: dict) -> np.ndarray         # evaluates posture_expression
  def movement_cost(sim: SimModel, times: np.ndarray, Q: np.ndarray, Qdot: np.ndarray, torques: np.ndarray,
                    defaults: dict, working_points: np.ndarray | None = None) -> CostParts
  ```

  **Why control points can simply be bounded:** a B-spline lies inside the range of its control points, so bounding every control point of a joint by that joint's range keeps the whole curve in range.

  **Movement cost.** For joint j with range `[lo, hi]`, `Δ = (q − neutral) / (hi − lo)`, `m = min(q − lo, hi − q) / (hi − lo)`:
  `posture_j = weight_j · (Δ² + limit_penalty · max(0, 1 − m / limit_zone)²)`. Locked joints contribute 0.
  With `∫` the trapezoid rule over `times`:
  - `posture = (1/T) ∫ Σ_j posture_j dt`
  - `effort = (1/T) ∫ Σ_j (torque_j / cap_j)² dt` over free joints, with `cap` chosen by the torque's sign
  - `smoothness = ∫ Σ_j (q̇_j / (hi_j − lo_j))² dt` over free joints
  - `spoon_jerk = ∫ ‖d³p/dt³‖² dt` of the working end by finite differences, computed only when `balance_spoon_jerk > 0` and `working_points` is given, else 0
  - `total = balance_posture · posture + balance_effort · effort + balance_smoothness · smoothness + balance_spoon_jerk · spoon_jerk`

- [ ] **Step 1: Write the failing tests**

  ```python
  T = 5.7; n = n_control(T, 0.3); ts = np.linspace(0, T, 400)
  def test_n_control(): assert n == 22 and n_control(1.0, 0.3) == 6
  def test_basis_is_a_partition_of_unity():
      B = basis(T, n, ts); assert B.shape == (400, n) and np.allclose(B.sum(axis=1), 1) and np.all(B >= -1e-12)
  def test_curve_starts_and_ends_on_its_end_control_points():
      c = JointCurve(T, rng.uniform(-1, 1, (n, 11)))
      assert np.allclose(c.at(np.array([0.0]))[0], c.control[0]) and np.allclose(c.at(np.array([T]))[0], c.control[-1])
  def test_curve_stays_inside_its_control_points():
      c = JointCurve(T, rng.uniform(-1, 1, (n, 11))); q = c.at(ts)
      assert np.all(q <= c.control.max(axis=0) + 1e-12) and np.all(q >= c.control.min(axis=0) - 1e-12)
  def test_velocity_matches_finite_differences():
      c = JointCurve(T, rng.uniform(-1, 1, (n, 11))); h = 1e-5; t = np.array([1.234])
      assert np.allclose(c.velocity(t), (c.at(t + h) - c.at(t - h)) / (2 * h), atol=1e-5)
  def test_velocity_is_continuous():
      c = JointCurve(T, rng.uniform(-1, 1, (n, 11))); v = c.velocity(ts); assert np.abs(np.diff(v, axis=0)).max() < 0.5
  def test_fit_reproduces_a_straight_ramp_and_respects_bounds():
      Qs = np.outer(ts / T, np.ones(11)) * 0.5; c = fit_curve(T, n, ts, Qs, -np.ones(11), np.ones(11))
      assert np.allclose(c.at(ts), Qs, atol=1e-6)
      c2 = fit_curve(T, n, ts, Qs, -np.ones(11), 0.3 * np.ones(11)); assert c2.control.max() <= 0.3 + 1e-12
  ```
  ```python
  def test_posture_cost_is_zero_at_neutral():
      assert posture_cost(sim, sim.neutral_q(), D) == pytest.approx(np.zeros(11))
  def test_posture_cost_is_u_shaped_and_steep_at_the_limit():
      i = JOINTS.index("elbow_bend"); c = lambda deg: posture_cost(sim, Qn(elbow_bend=deg), D)[i]
      assert c(80) < c(110) < c(140) < c(150) and c(150) - c(140) > c(140) - c(130)
      assert c(150) == pytest.approx(1 * (((150 - 80) / 150) ** 2 + 1.0))
  def test_weights_multiply():
      assert posture_cost(sim, Qn(trunk_lean_forward=20), D)[0] == pytest.approx(4 * (20 / 85) ** 2)
  def test_locked_joint_costs_nothing():
      s = build(conditions=["wrist-fixed-angle"]); assert posture_cost(s, s.neutral_q(), D)[JOINTS.index("wrist_bend")] == 0
  def test_holding_still_at_neutral_costs_nothing():
      t = np.linspace(0, 2, 21); Qs = np.tile(sim.neutral_q(), (21, 1)); Z = np.zeros_like(Qs)
      assert movement_cost(sim, t, Qs, Z, Z, D) == CostParts(0, 0, 0, 0, 0)
  def test_smoothness_of_a_steady_ramp():
      t = np.linspace(0, 2, 201); Qs = np.tile(sim.neutral_q(), (201, 1)); i = JOINTS.index("elbow_bend")
      Qs[:, i] += np.radians(15) * t / 2; Qd = np.zeros_like(Qs); Qd[:, i] = np.radians(15) / 2
      c = movement_cost(sim, t, Qs, Qd, np.zeros_like(Qs), D)
      assert c.smoothness == pytest.approx((15 / 150) ** 2 / 2, rel=1e-6)
      assert c.total == pytest.approx(1.0 * c.posture + 1.0 * c.effort + 0.1 * c.smoothness) and c.spoon_jerk == 0
  def test_effort_is_torque_share_squared():
      t = np.linspace(0, 1, 11); Qs = np.tile(sim.neutral_q(), (11, 1)); Tq = np.zeros_like(Qs); i = JOINTS.index("shoulder_lift")
      Tq[:, i] = 0.5 * sim.cap_pos[i]; assert movement_cost(sim, t, Qs, np.zeros_like(Qs), Tq, D).effort == pytest.approx(0.25)
  def test_spoon_jerk_counts_only_when_switched_on():
      DJ = with_overrides(D, {"cost.balance_spoon_jerk": 1.0}); t = np.linspace(0, 1, 101)
      wp = np.stack([np.sin(8 * t), 0 * t, 0 * t], axis=1); Qs = np.tile(sim.neutral_q(), (101, 1)); Z = np.zeros_like(Qs)
      assert movement_cost(sim, t, Qs, Z, Z, D, wp).spoon_jerk == 0 and movement_cost(sim, t, Qs, Z, Z, DJ, wp).spoon_jerk > 0
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_curve.py tests/test_cost.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `curve.py` and `cost.py`.** Build the basis with `scipy.interpolate.BSpline.design_matrix` on a clamped uniform knot vector; the basis matrices are plain numbers. The cost formulas are written once, in the two `_expression` functions, with `cs.fmax` for the limit penalty; `posture_cost` and `movement_cost` evaluate them.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: joint curves and integrated movement cost`.

---

### Task 11: Solver

**Files:**
- Create: `src/easybite/solver.py`, `tools/bench_solver.py`, `docs/solver-benchmark.md`, `tests/test_solver.py`

**Interfaces:**
- Consumes: `SimModel`, `SymModel`, `sym_of`, `params_of`, `Params`, `Timeline`, `timeline`, `ScoopChoice`, `rule_expressions`, `choice_expressions`, `rule_values`, `choice_values`, `JointCurve`, `n_control`, `basis`, `basis_derivative`, `fit_curve`, `posture_expression`, `cost_expression`, `movement_cost`, `CostParts`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class Blocker:
      kind: Literal["range", "strength", "collision", "unknown"]
      phase: str; subject: str; detail: str      # subject: a joint name or "hand–table"
  @dataclass(frozen=True)
  class StyleAttempt:
      style: Literal["pitch", "roll_left", "roll_right", "fork"]
      outcome: Literal["found", "not_found", "not_refined"]   # not_refined: feasible at the key instants, not taken further
      total_cost: float | None; reason: str
  @dataclass(frozen=True)
  class BiteResult:
      outcome: Literal["found", "not_found", "error"]
      kind: Literal["spoon", "fork"]
      scoop_style: Literal["pitch", "roll"] | None      # which way the simulated person scooped; None for a fork
      timeline: Timeline | None; scoop: ScoopChoice | None
      curve: JointCurve | None
      times: np.ndarray | None           # the fine grid used for verification, seconds
      Q: np.ndarray | None               # (len(times), 11) radians
      torques: np.ndarray | None         # (len(times), 11)
      palm_wrenches: np.ndarray | None   # (len(times), 6)
      cost: CostParts | None
      converged: bool                    # False: verified feasible, but the optimiser stopped early, so the cost may not be the lowest
      blocker: Blocker | None
      attempts: tuple[StyleAttempt, ...]
      n_starts: int; n_refinements: int
      message: str                       # one plain sentence
  START_POSTURES: dict[str, dict[str, float]]   # name -> joint angles in degrees, in a fixed order
  def solve_bite(sim: SimModel, kind: Literal["spoon", "fork"], defaults: dict, *,
                 styles: Sequence[str] = ("pitch", "roll"), n_starts: int = 4,
                 warm_start: BiteResult | None = None) -> BiteResult
  def phase_at(result: BiteResult, t: float) -> str
  def all_rule_values(sim, tl, choice, times, Q, defaults) -> list[tuple[float, ConstraintValue]]   # exact collisions; used by the tests and the verifier
  PROBLEMS_BUILT: int        # how many CasADi problems have been built in this process, for the reuse test
  ```
  Add to `defaults.toml` section `[solver]`, all `"definition"`: `control_spacing_s = 0.3`, `dt_solve_s = 0.1`, `dt_verify_s = 0.025`, `max_refinements = 2`, `feasible_below = 0.05`, `ipopt_max_iter = 300`, `ipopt_tol = 1e-4`.

- [ ] **Step 1: Write the failing tests.** `solve(...)` takes the same arguments as `build`, plus `styles`, and returns the model and the result.

  ```python
  def test_healthy_spoon_bite_is_found_and_verified():
      sim, r = solve()
      assert r.outcome == "found" and r.blocker is None and r.n_starts == 4 and r.scoop_style in {"pitch", "roll"}
      assert r.times[1] - r.times[0] == pytest.approx(0.025) and r.Q.shape == (len(r.times), 11) and np.all(np.isfinite(r.Q))
      assert max(v.value for _, v in all_rule_values(sim, r.timeline, r.scoop, r.times, r.Q, D)) <= 0.05
      assert np.all(r.Q >= sim.lo - 1e-9) and np.all(r.Q <= sim.hi + 1e-9) and r.cost.total > 0
  def test_the_movement_is_one_smooth_curve():
      _, r = solve(); assert np.allclose(r.curve.at(r.times), r.Q)
      assert np.abs(np.diff(r.Q, axis=0)).max() < math.radians(6)          # no jumps between fine time steps
  def test_the_scoop_is_real():
      sim, r = solve(styles=("pitch",)); seg = r.timeline.segments[1]
      wp = lambda t: sim.working_point(r.curve.at(np.array([t]))[0])
      (p0, a0), (pm, _), (p1, a1) = wp(seg.t0), wp((seg.t0 + seg.t1) / 2), wp(seg.t1)
      tilt = lambda a: math.degrees(math.acos(np.clip(a[:, 2] @ [0, 0, 1], -1, 1)))
      assert 20 <= tilt(a0) <= 40 and tilt(a1) <= 10                       # enters tilted, leaves level
      assert np.linalg.norm((p1 - p0)[:2]) >= 0.03                          # travels through the food
      assert pm[2] <= min(p0[2], p1[2]) - 0.005                             # dips in the middle
      assert a0[2, 0] < 0                                                   # pitch scoop: the tip is the low end on entry
  def test_roll_scoop_leads_with_an_edge():
      sim, r = solve(styles=("roll",)); seg = r.timeline.segments[1]
      _, a0 = sim.working_point(r.curve.at(np.array([seg.t0]))[0])
      assert r.scoop_style == "roll" and abs(a0[2, 0]) < math.sin(math.radians(12)) and abs(a0[2, 1]) > math.sin(math.radians(18))
  def test_the_person_uses_the_cheaper_scoop():
      _, both = solve(); _, pitch = solve(styles=("pitch",)); _, roll = solve(styles=("roll",))
      assert both.cost.total <= min(pitch.cost.total, roll.cost.total) + 1e-6
      assert {a.style for a in both.attempts} == {"pitch", "roll_left", "roll_right"}
      assert sum(a.outcome == "found" for a in both.attempts) >= 1
  def test_healthy_fork_bite_is_found():
      _, r = solve(utensil="fork"); assert r.outcome == "found" and r.scoop_style is None
  def test_bowl_is_found():
      assert solve(dish=("bowl", 0.20, 0.05))[1].outcome == "found"
  def test_same_input_same_output():
      (_, a), (_, b) = solve(), solve(); assert np.array_equal(a.Q, b.Q) and a.cost == b.cost and a.scoop_style == b.scoop_style
  def test_locked_straight_elbow_is_not_found_and_named():
      _, r = solve(**{"joint.elbow_bend.locked_at": 0})
      assert r.outcome == "not_found" and r.Q is None and r.cost is None and r.curve is None
      assert r.blocker.kind == "range" and r.blocker.subject == "elbow_bend" and "elbow" in r.message
      assert "starting guesses" in r.message
  def test_very_weak_shoulder_is_not_found_and_named():
      _, r = solve(**{f"joint.{j}.strength_scale": 0.01 for j in ("shoulder_plane", "shoulder_lift", "shoulder_rotation")})
      assert r.outcome == "not_found" and r.blocker.kind == "strength" and r.blocker.subject.startswith("shoulder")
  def test_dish_out_of_reach_is_not_found_not_a_crash():
      _, r = solve(dish=("plate", 1.50, 0.0))        # beyond any reach; set directly, past scene validation
      assert r.outcome == "not_found" and r.blocker.phase == "load"
  def test_wrist_fixed_still_solves_or_reports():
      assert solve(conditions=["wrist-fixed-straight"])[1].outcome in {"found", "not_found"}
  def test_internal_failure_is_an_error_not_not_found(monkeypatch):
      monkeypatch.setattr("easybite.solver.rule_values", boom)
      _, r = solve(); assert r.outcome == "error" and r.blocker is None and "boom" in r.message
  def test_loads_at_the_palm_are_recorded():
      _, r = solve(); assert r.palm_wrenches.shape == (len(r.times), 6)
      i = np.searchsorted(r.times, 3.0)                                     # mid carry: spoon plus food
      assert np.linalg.norm(r.palm_wrenches[i, :3]) == pytest.approx(9.81 * 0.050, rel=1e-2)
  def test_warm_start_gives_the_same_outcome():
      sim, r = solve(); assert solve_bite(sim, "spoon", D, warm_start=r).outcome == "found"
  def test_phase_at():
      _, r = solve(); assert [phase_at(r, t) for t in (0.3, 1.0, 3.0, 4.0, 5.0)] == ["load", "load", "carry", "mouth", "return"]
  def test_problems_are_built_once_and_reused_across_poses_and_dishes():
      sim, _ = solve(); built = easybite.solver.PROBLEMS_BUILT
      sim.set_pose(Pose(10, 25, -5, 40, -10, 20)); sim.set_dish("plate", 0.25, 0.0)
      solve_bite(sim, "spoon", D); assert easybite.solver.PROBLEMS_BUILT == built
  def test_no_style_allowed_is_an_error_in_the_call():
      with pytest.raises(ConfigError, match="at least one scoop style"): solve(styles=())
  ```
  If the healthy bite is not found, that is a bug in the model, the bite or the solver. Debug it. Do not change `TEST_POSE` unless the viewer shows that pose is physically impossible.

- [ ] **Step 2: Run** `uv run pytest tests/test_solver.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement `solve_bite`.** The algorithm, which the tests do not determine:

  1. **Variants.** A spoon has up to three: `pitch` if allowed, and `roll_left` and `roll_right` if `roll` is allowed. A fork has one. Each has its own timeline.
  2. **Problems are built once and reused.** Each CasADi problem is built for one `SymModel`, one variant and one time step, with the pose, the dish and the collision margin as parameters (`Params`), and remembered on the `SymModel`. A new pose or dish position only changes the parameter vector. Count builds in `PROBLEMS_BUILT`.
     IPOPT options for every problem: `print_level 0`, `sb yes`, `print_time 0`, `linear_solver mumps`, `max_iter` and `tol` from `[solver]`, `acceptable_tol 1e-3`, `acceptable_iter 5`, and the Hessian option chosen in Step 4. `converged` is true when IPOPT's return status is `Solve_Succeeded` or `Solved_To_Acceptable_Level`.
  3. **Unknowns.** Free joints only. Locked joints stay at their lock.
  4. **Stage A, key instants, for every variant.** One problem per variant. Unknowns: the free joints at each key instant, the three scoop numbers, and one slack `s_i ≥ 0` per rule value. It minimises `Σ s_i² + 10⁻³ · Σ_k Σ_j posture_j(q_k) + 10⁻³ · Σ_k Σ_j ((q_{k+1,j} − q_{k,j}) / (hi_j − lo_j))²` subject to `value_i ≤ s_i`, with joints bounded by their ranges. The slacks make it always solvable; the two small terms pick a comfortable and consistent answer among the feasible ones.
     It is solved from four fixed starts, in this order, each a posture used at every key instant paired with a stroke heading: (`arm_forward`, 0°), (`elbow_out`, 90°), (`lean_in`, 180°), (`neutral`, 270°). `START_POSTURES` holds the postures: `neutral` (the neutral angles), `arm_forward` (shoulder_plane 80, shoulder_lift 45, elbow_bend 90, forearm_rotation 45), `elbow_out` (shoulder_plane 30, shoulder_lift 60, elbow_bend 100, forearm_rotation 60), `lean_in` (as `arm_forward` plus trunk_lean_forward 20, neck_bend 15). Use the first `n_starts`. A `warm_start` result replaces the first start with its own postures at the key instants and its scoop numbers.
     An attempt is feasible when every rule value, re-evaluated with exact collisions, is at most `feasible_below`.
     A variant with no feasible attempt is `not_found`. Its blocker comes from the attempt with the smallest largest value, at the earliest key instant where a value exceeds `feasible_below`:
     - any strength value above it: kind `strength`, subject the joint with the largest;
     - else any collision value above it: kind `collision`, subject the pair;
     - else among joints that are locked or within 0.5° of a bound, move each 1° past its bound in turn and re-measure that instant's largest value: kind `range`, subject the joint whose release lowers it most;
     - else kind `unknown`, detail "target out of reach".
  5. **Which variants go on.** Rank each variant's feasible attempts by that problem's objective. Take the best attempt of `pitch`, and the best attempt of whichever roll side ranks better. The other roll side is recorded as `not_refined`.
  6. **Stage B, the curve.** For each variant taken on: fit a curve through the key-instant postures (`fit_curve`, straight lines between instants sampled at `dt_solve_s`), with `n_control(T, control_spacing_s)` control points. Unknowns: the free joints' control points and the three scoop numbers. With `q(t_i)` and `q̇(t_i)` formed from the control points and the rows of `basis` and `basis_derivative`, it minimises `cost_expression(...)["total"]` subject to every `rule_expressions` value at every instant of a grid of step `dt_solve_s` (always including the instants where point rules apply) and `choice_expressions`, all `≤ 0`. Control points are bounded by the joint ranges; heading is unbounded; offsets are bounded by the dish's inner radius.
  7. **Stage C, verification.** Evaluate every rule value on a grid of step `dt_verify_s` with exact collisions (`all_rule_values`). If the largest is at most `feasible_below`, the variant is `found`. Otherwise, up to `max_refinements` times in total:
     - if the worst value is a collision, raise `collision_margin_m` in the parameters by how far the exact distance fell short plus 1 mm, and solve stage B again from the current curve (same problem, new parameters);
     - otherwise halve the solving step and solve stage B again from the current curve.
     If it still fails, the variant is `not_found`, with the blocker named by the rule in step 4 from the worst instant, and a reason that says how many refinements were tried.
  8. **Choice.** The result is the `found` variant with the lowest total cost. `scoop_style` is `pitch` or `roll`. If none is found, the result is `not_found`, with the blocker of the variant that came closest (smallest worst value). `message` is one sentence, for example: "No movement found: the elbow cannot bend far enough during the carry (4 starting guesses, 3 scoop variants, 2 refinements tried)."
  9. **Outputs.** `times` is the verification grid; `Q`, `torques` and `palm_wrenches` are evaluated on it with MuJoCo; `cost` is `movement_cost` on it.
  10. **Errors.** Any exception inside becomes outcome `error` with the exception text in `message`. Nothing here reads a clock.

- [ ] **Step 4: Benchmark.** `tools/bench_solver.py` solves four bites (healthy spoon on a plate, healthy spoon in a bowl, fixed-wrist spoon on a plate, healthy fork) with IPOPT's `hessian_approximation` set to `exact` and to `limited-memory`. For each it writes to `docs/solver-benchmark.md`: the one-off time to build the problems, the time to solve a bite once they are built, the iteration counts and the verified outcome. Keep the option that gives a verified result on all four in the least solving time, and make it the only one in `solver.py`. Target: one bite, all variants included, in under 5 s once the problems are built. If the target is missed, record the times and report the figure to the owner before Task 15, because the search time in the design depends on it.

- [ ] **Step 5: Run the tests.** Expected: PASS.
- [ ] **Step 6: Look at it.** Extend `view(sim, q)` from Task 7 to play a `BiteResult` in the MuJoCo viewer. Watch a healthy pitch scoop and a healthy roll scoop: the spoon must enter the food tilted, travel through it, come out level, go to the mouth and return, without passing through the table, the dish or the body.
- [ ] **Step 7: Commit** `feat: bite solver with joint curves, real scoops and named reasons for failure`.

---

### Task 12: Measures and RULA

**Files:**
- Create: `src/easybite/measures.py`, `src/easybite/rula.py`, `tests/test_measures.py`, `tests/test_rula.py`

**Interfaces:**
- Consumes: `SimModel`, `BiteResult`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class JointMeasure: travel_deg: float; min_deg: float; peak_deg: float; margin_deg: float | None; effort_share: float | None
  @dataclass(frozen=True)
  class Headline:
      shoulder_lift_deg: float; trunk_lean_deg: float; neck_bend_deg: float
      margin_deg: float; margin_joint: str; effort_share: float; effort_joint: str
  @dataclass(frozen=True)
  class BiteMeasures: joints: dict[str, JointMeasure]; headline: Headline; score: float; rula: int
  def measure_bite(sim: SimModel, result: BiteResult) -> BiteMeasures       # raises ValueError unless outcome == "found"
  def worst(headlines: Sequence[Headline]) -> Headline
  def dominates(a: Headline, b: Headline) -> bool
  # rula.py
  def rula_score(upper_arm_deg, lower_arm_deg, wrist_deg, wrist_side_deg, forearm_rotation_deg,
                 neck_deg, trunk_deg, *, shoulder_abducted: bool, trunk_twisted: bool, trunk_side_bent: bool) -> int
  ```
  `margin_deg` and `effort_share` are `None` for locked joints. `worst` takes the largest of lift, lean, neck and effort and the smallest margin, each with its joint. `a` dominates `b` when `a` is no worse on all five and better on at least one. `score` is `result.cost.total`.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_measures_from_a_hand_built_result():
      Qs = np.stack([Q(elbow_bend=60), Q(elbow_bend=100), Q(elbow_bend=90)])
      m = measure_bite(sim, found(Qs)).joints["elbow_bend"]
      assert (m.travel_deg, m.min_deg, m.peak_deg, m.margin_deg) == pytest.approx((50, 60, 100, 50))
  def test_headline_shoulder_and_trunk():
      Qs = np.stack([Q(shoulder_plane=90, shoulder_lift=70), Q(trunk_lean_forward=12), Q(neck_bend=-9)])
      h = measure_bite(sim, found(Qs)).headline
      assert h.shoulder_lift_deg == pytest.approx(70, abs=0.1)
      assert h.trunk_lean_deg == pytest.approx(12, abs=0.1) and h.neck_bend_deg == pytest.approx(9, abs=0.1)
  def test_margin_names_the_joint_and_skips_locked():
      s = build(conditions=["wrist-fixed-straight"]); Qs = np.stack([Qs_(s, forearm_rotation=78)])
      h = measure_bite(s, found(Qs, s)).headline
      assert h.margin_joint == "forearm_rotation" and h.margin_deg == pytest.approx(2)
  def test_effort_share_uses_the_strength_limit():
      r = found(np.stack([Q(shoulder_plane=90, shoulder_lift=90)])); h = measure_bite(sim, r).headline
      assert h.effort_joint.startswith("shoulder") and 0 < h.effort_share < 1
  def test_not_found_cannot_be_measured():
      with pytest.raises(ValueError): measure_bite(sim, not_found_result)
  def test_worst_and_dominates():
      a = Headline(30, 3, 5, 18, "elbow_bend", 0.3, "shoulder_lift"); b = Headline(60, 10, 9, 2, "wrist_side", 0.6, "shoulder_lift")
      w = worst([a, b]); assert (w.shoulder_lift_deg, w.margin_deg, w.margin_joint) == (60, 2, "wrist_side")
      assert dominates(a, b) and not dominates(b, a) and not dominates(a, a)
      trade = replace(a, shoulder_lift_deg=10, trunk_lean_deg=20)        # better on one, worse on another
      assert not dominates(a, trade) and not dominates(trade, a)
  ```
  ```python
  def test_rula_lowest():
      assert rula_score(10, 80, 0, 0, 0, 5, 0, shoulder_abducted=False, trunk_twisted=False, trunk_side_bent=False) == 1
  def test_rula_rises_with_arm_elevation():
      f = lambda a: rula_score(a, 80, 0, 0, 0, 5, 0, shoulder_abducted=False, trunk_twisted=False, trunk_side_bent=False)
      assert f(10) <= f(40) <= f(80) <= f(100)
  def test_rula_range():
      assert rula_score(100, 20, 40, 20, 75, 30, 70, shoulder_abducted=True, trunk_twisted=True, trunk_side_bent=True) == 7
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_measures.py tests/test_rula.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `measures.py`.** Every measure is taken over all rows of `result.Q`, which is the fine verification grid. RULA for a bite is the highest score over those rows, with legs scored 1 (seated, supported) and no muscle-use or force additions.
- [ ] **Step 4: Implement `rula.py`.** Transcribe the angle bands and Tables A, B and C from McAtamney and Corlett 1993 using the NC State quick-reference tables (`https://www.ergocenter.ncsu.edu/wp-content/uploads/sites/18/2020/07/RULA-Quick-Reference-Tables-2020.pdf`). Record the source in a comment at the top of the file. If the tables cannot be retrieved, stop and report; do not write them from memory.
- [ ] **Step 5: Run the tests.** Expected: PASS.
- [ ] **Step 6: Commit** `feat: measures, dominance and RULA`.

---

### Task 13: Evaluating a pose over dishes and points

**Files:**
- Create: `src/easybite/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  ```python
  @dataclass(frozen=True)
  class RunConfig:
      person: Person = Person(); conditions: tuple[str, ...] = ("healthy",)
      overrides: tuple[tuple[str, float], ...] = (); utensil: str = "spoon"     # "spoon", "fork" or a path
      scene: SceneSetup = SceneSetup(); n_starts: int = 4; check_hand: bool = True
      scoop_styles: tuple[str, ...] = ("pitch", "roll")
  @dataclass(frozen=True)
  class PointResult: dish: str; from_edge_m: float; sideways_m: float; bite: BiteResult; measures: BiteMeasures | None
  @dataclass(frozen=True)
  class PoseResult:
      pose: Pose; status: Literal["feasible", "infeasible", "rejected", "error"]
      points: tuple[PointResult, ...]; worst: Headline | None; score: float | None; rula: int | None; reason: str
      scoops_used: tuple[str, ...]      # the scoop styles used across the points, in order of first use; empty for a fork
  def build(cfg: RunConfig) -> SimModel
  def evaluate_pose(cfg: RunConfig, pose: Pose, sim: SimModel | None = None, *, stop_at_first_failure: bool = False) -> PoseResult
  def config_to_dict(cfg: RunConfig) -> dict; def config_from_dict(d: dict) -> RunConfig
  ```
  `status`: `rejected` when the utensil overlaps the hand or forearm by more than 2 mm (no bites are solved); `error` if any point's outcome is `error`; otherwise `infeasible` if any point is `not_found`; otherwise `feasible`. `worst`, `score` (the largest point score) and `rula` (the largest) are set only when `feasible`. `reason` is one sentence: for `infeasible`, the first failing point's message with its dish and position; for `rejected`, "The utensil passes through the hand at this pose."

  `build` passes `joint.*` and `hand_posture` overrides to `apply_conditions` and every other override to `with_overrides`.

  Points are solved in the order of `dish_points`, dishes in the order ticked. Every ring point is warm-started from the centre point's result for the same dish. With `stop_at_first_failure`, points after the first `not_found` or `error` are not solved; the search uses this, scoring a single pose does not. An empty `scoop_styles` is a `ConfigError` ("at least one scoop style").

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_seven_points_per_dish():
      r = evaluate_pose(RunConfig(), TEST_POSE)
      assert r.status == "feasible" and len(r.points) == 7 and r.points[0].sideways_m == pytest.approx(0.05)
  def test_both_dishes():
      r = evaluate_pose(RunConfig(scene=SceneSetup(dishes=("plate", "bowl"))), TEST_POSE)
      assert [p.dish for p in r.points] == ["plate"] * 7 + ["bowl"] * 7
  def test_worst_is_worst_over_points():
      r = evaluate_pose(RunConfig(), TEST_POSE)
      assert r.worst.shoulder_lift_deg == max(p.measures.headline.shoulder_lift_deg for p in r.points)
      assert r.worst.margin_deg == min(p.measures.headline.margin_deg for p in r.points)
      assert r.score == max(p.measures.score for p in r.points)
  def failing_on_call(n):               # a solve_bite stand-in whose n-th call reports "not found"
      real = easybite.evaluate.solve_bite; calls = []
      def stand_in(sim, kind, defaults, **kw):
          calls.append(1); r = real(sim, kind, defaults, **kw)
          if len(calls) != n: return r
          return replace(r, outcome="not_found", curve=None, times=None, Q=None, torques=None, palm_wrenches=None, cost=None,
                         scoop_style=None, blocker=Blocker("range", "carry", "elbow_bend", ""), message="No movement found: test.")
      return stand_in
  def test_one_failed_point_makes_the_pose_infeasible(monkeypatch):
      monkeypatch.setattr("easybite.evaluate.solve_bite", failing_on_call(3))
      r = evaluate_pose(RunConfig(), TEST_POSE)
      assert r.status == "infeasible" and r.worst is None and r.score is None and len(r.points) == 7
      assert "plate" in r.reason and "No movement found" in r.reason
  def test_stop_at_first_failure(monkeypatch):
      monkeypatch.setattr("easybite.evaluate.solve_bite", failing_on_call(3))
      assert len(evaluate_pose(RunConfig(), TEST_POSE, stop_at_first_failure=True).points) == 3
  def test_scoops_used_and_restriction():
      r = evaluate_pose(RunConfig(scene=SceneSetup(radius_cm=0)), TEST_POSE); assert r.scoops_used in {("pitch",), ("roll",)}
      only = evaluate_pose(RunConfig(scene=SceneSetup(radius_cm=0), scoop_styles=("roll",)), TEST_POSE)
      assert only.scoops_used in {("roll",), ()} and (only.status != "feasible" or only.score >= r.score - 1e-6)
      with pytest.raises(ConfigError, match="at least one scoop style"): evaluate_pose(RunConfig(scoop_styles=()), TEST_POSE)
  def test_bite_and_cost_values_can_be_overridden():
      heavy = evaluate_pose(RunConfig(scene=SceneSetup(radius_cm=0), overrides=(("bite.food_mass_g", 400.0),)), TEST_POSE)
      light = evaluate_pose(RunConfig(scene=SceneSetup(radius_cm=0)), TEST_POSE)
      assert heavy.status != "feasible" or heavy.worst.effort_share > light.worst.effort_share
  def test_rejected_pose_solves_nothing():
      r = evaluate_pose(RunConfig(), Pose(0, -15, 0, 0, 0, 0))
      assert r.status == "rejected" and r.points == () and "passes through the hand" in r.reason
  def test_check_hand_off():
      assert evaluate_pose(RunConfig(check_hand=False), Pose(0, -15, 0, 0, 0, 0)).status != "rejected"
  def test_error_is_kept_apart(monkeypatch):
      monkeypatch.setattr("easybite.solver.constraint_values", boom)
      assert evaluate_pose(RunConfig(), TEST_POSE).status == "error"
  def test_repeatable():
      assert evaluate_pose(RunConfig(), TEST_POSE) == evaluate_pose(RunConfig(), TEST_POSE)   # dataclass eq with arrays: compare via to-dict helper
  def test_config_round_trip():
      c = RunConfig(conditions=("stiff-elbow",), overrides=(("joint.elbow_bend.range_max", 100.0),))
      assert config_from_dict(config_to_dict(c)) == c
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_evaluate.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `evaluate.py`.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: evaluate a pose over dishes and positions`.

---

### Task 14: Reports

**Files:**
- Create: `src/easybite/report.py`, `tests/test_report.py`

**Interfaces:**
- Consumes: `PoseResult`, `Headline`, `RunConfig`, `NOTICE`, `TABLE_REST_NOTE`, `Settings`.
- Produces:
  ```python
  SCHEMA_VERSION = 1
  COLUMNS: tuple[tuple[str, str], ...]   # (key, heading): pose label, shoulder lift, trunk lean, neck bend, margin, effort, scoop, sort order, RULA
  def result_cells(label: str, r: PoseResult) -> dict[str, str]     # the one formatter for terminal, HTML and screen
  def notices(settings: Settings) -> list[str]
  def terminal_table(rows: Sequence[tuple[str, PoseResult]]) -> str
  def result_dict(cfg: RunConfig, rows: Sequence[tuple[str, PoseResult]], extra: dict | None = None) -> dict
  def write_result_json(path: Path, cfg: RunConfig, rows, extra: dict | None = None) -> None
  def write_report_html(path: Path, cfg: RunConfig, rows, extra: dict | None = None) -> None
  ```
  Cell formats: angles as whole degrees with `°`; margin as `2° (forearm rotation)`; effort as `61% (shoulder lift)`; the sort-order column heading is exactly `sort order (not a verdict)`; the RULA column heading is exactly `RULA (coarse; made for healthy workers)`. For any status other than `feasible`, the five measure cells and the sort-order cell are empty and a `status` cell holds the reason; an `error` reason is prefixed `Error:` and never begins with "No movement found". The `scoop` cell lists the styles in `scoops_used`, joined by a comma, and is empty for a fork. A feasible row with any point whose `converged` is false carries the status text `Cost may not be the lowest: the optimiser stopped early.`

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_cells_for_a_feasible_pose():
      c = result_cells("A", feasible)
      assert c["shoulder_lift"] == "31°" and c["margin"] == "18° (elbow bend)" and c["effort"] == "34% (shoulder lift)"
  def test_infeasible_has_no_numbers():
      c = result_cells("C", infeasible)
      assert c["shoulder_lift"] == c["sort_order"] == "" and c["status"].startswith("No movement found")
  def test_error_is_worded_differently():
      c = result_cells("D", errored); assert c["status"].startswith("Error:") and "No movement found" not in c["status"]
  def test_scoop_cell():
      assert result_cells("A", feasible)["scoop"] in {"pitch", "roll", "pitch, roll", "roll, pitch"} and result_cells("F", fork_feasible)["scoop"] == ""
  def test_unconverged_result_is_flagged():
      assert "may not be the lowest" in result_cells("A", feasible_unconverged)["status"]
  def test_sort_order_heading():
      assert dict(COLUMNS)["sort_order"] == "sort order (not a verdict)"
  def test_notices():
      assert notices(healthy_settings) == [NOTICE]
      assert notices(weak_shoulder_settings) == [NOTICE, TABLE_REST_NOTE]
  def test_terminal_table_carries_the_notice():
      assert NOTICE in terminal_table([("your pose", feasible)])
  def test_json_is_complete_and_stable(tmp_path):
      write_result_json(tmp_path / "a.json", cfg, rows); write_result_json(tmp_path / "b.json", cfg, rows)
      assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
      d = json.loads((tmp_path / "a.json").read_text())
      assert d["schema_version"] == 1 and d["notices"][0] == NOTICE and d["config"]["utensil"] == "spoon"
      p = d["poses"][0]["points"][0]
      assert {"dish", "from_edge_cm", "sideways_cm", "outcome", "n_starts", "n_refinements", "converged", "scoop_style", "scoop_heading_deg",
              "attempts", "times_s", "phases", "joint_angles_deg", "torques_nm", "palm_wrench", "measures"} <= set(p)
      assert p["times_s"][1] - p["times_s"][0] == pytest.approx(0.1)        # stored at 0.1 s, not at the fine grid
      assert isinstance(d["sources"]["joints"]["elbow_bend"]["range_max"], str)
  def test_html_has_table_plots_and_notice(tmp_path):
      write_report_html(tmp_path / "r.html", cfg, rows); h = (tmp_path / "r.html").read_text()
      assert NOTICE in h and "sort order (not a verdict)" in h and h.count("<img") >= 11 and "http" not in h.split("<body")[1]
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_report.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `report.py`.** The HTML is one self-contained file: the results table, then for each pose one matplotlib plot per joint of angle against time for the centre point, with the phases shaded and named and the scoop style in the title, embedded as base64 PNG, then every value's source. Write JSON with sorted keys and numbers rounded to 6 decimals so it is byte-stable. No timestamps.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: terminal, JSON and HTML reports`.

---

### Task 15: Search

**Files:**
- Create: `src/easybite/search.py`, `tests/test_search.py`

**Interfaces:**
- Consumes: `RunConfig`, `evaluate_pose`, `PoseResult`, `dominates`, `shifted`, `POSE_FIELDS`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class SearchSettings: n_round1: int = 200; n_round2: int = 100; shortlist: int = 5; workers: int | None = None; timeout_s: float = 120.0
  @dataclass(frozen=True)
  class Robustness: holds: bool; n_feasible: int; n_tried: int; worst: Headline | None
  @dataclass(frozen=True)
  class SearchProgress: done: int; total: int; latest: PoseResult | None
  @dataclass(frozen=True)
  class SearchResult:
      tried: int; counts: dict[str, int]        # by status
      shortlist: tuple[PoseResult, ...]; robustness: tuple[Robustness, ...]
      baseline: PoseResult | None; all_results: tuple[PoseResult, ...]
      cancelled: bool; caveat: str
  def sample_poses(n: int, defaults: dict, seed: int = 0) -> list[Pose]
  def nondominated(results: Sequence[PoseResult]) -> list[PoseResult]
  def thin(results: Sequence[PoseResult], k: int, defaults: dict) -> list[PoseResult]
  def check_pose_error(cfg: RunConfig, pose: Pose, defaults: dict) -> Robustness
  def search(cfg: RunConfig, settings: SearchSettings = SearchSettings(), *, baseline: Pose | None = None,
             progress: Callable[[SearchProgress], None] | None = None,
             cancel: threading.Event | None = None) -> SearchResult
  ```
  `caveat` is exactly `"{tried} poses were tried. A better pose outside those tried may exist."`, with ` The search was cancelled before it finished.` appended when cancelled.

- [ ] **Step 1: Write the failing tests.** Use `SearchSettings(n_round1=16, n_round2=8, shortlist=3, workers=2)` for speed.

  ```python
  def test_samples_are_repeatable_and_in_bounds():
      a = sample_poses(50, D); assert a == sample_poses(50, D)
      assert all(5 <= p.out_of_palm_mm <= 50 and -90 <= p.roll_deg <= 90 for p in a)
  def test_nondominated_and_thin():
      rs = [fake(30, 3), fake(60, 1), fake(70, 5), fake(31, 3.1)]      # fake(shoulder, trunk), rest equal
      assert {id(r) for r in nondominated(rs)} == {id(rs[0]), id(rs[1])}
      assert len(thin(spread_of_ten, 5, D)) == 5 and thin(spread_of_ten, 5, D)[0] is min(spread_of_ten, key=lambda r: r.score)
      assert thin(rs[:1], 5, D) == rs[:1]
  def test_search_end_to_end():
      r = search(RunConfig(conditions=("wrist-fixed-straight",)), SMALL, baseline=TEST_POSE)
      assert r.tried == 24 and sum(r.counts.values()) == 24 and r.baseline.pose == TEST_POSE
      assert 1 <= len(r.shortlist) <= 3 and all(p.status == "feasible" for p in r.shortlist)
      assert len(r.robustness) == len(r.shortlist) and r.robustness[0].n_tried == 12
      assert r.caveat == "24 poses were tried. A better pose outside those tried may exist."
  def test_search_is_repeatable_and_independent_of_workers():
      a = search(CFG, replace(SMALL, workers=1)); b = search(CFG, replace(SMALL, workers=3))
      assert [p.pose for p in a.shortlist] == [p.pose for p in b.shortlist]
      assert [p.score for p in a.all_results] == [p.score for p in b.all_results]
  def test_no_feasible_pose_gives_an_empty_shortlist():
      r = search(RunConfig(overrides=(("joint.elbow_bend.locked_at", 0.0),)), SMALL)
      assert r.shortlist == () and r.robustness == () and r.counts.get("feasible", 0) == 0 and r.counts["infeasible"] > 0
  def test_progress_is_reported():
      seen = []; search(CFG, SMALL, progress=seen.append)
      assert seen[-1].done == seen[-1].total and [s.done for s in seen] == sorted(s.done for s in seen)
  def test_cancel_returns_what_was_solved():
      ev = threading.Event(); search_started = lambda s: ev.set() if s.done >= 3 else None
      r = search(CFG, SMALL, progress=search_started, cancel=ev)
      assert r.cancelled and 3 <= r.tried < 24 and r.caveat.endswith("cancelled before it finished.")
  def test_a_pose_that_times_out_is_an_error():
      r = search(CFG, replace(SMALL, timeout_s=0.001)); assert r.counts.get("error", 0) > 0 and r.counts.get("infeasible", 0) == 0
  def test_pose_error_check_shifts_each_number_both_ways():
      rb = check_pose_error(RunConfig(), TEST_POSE, D); assert rb.n_tried == 12 and rb.holds == (rb.n_feasible == 12)
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_search.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement `search.py`.**
  - `sample_poses` uses `scipy.stats.qmc.Sobol(d=6, seed=seed)` scaled to the `[search]` bounds.
  - Round 1 evaluates `n_round1` samples. Round 2 evaluates `n_round2` poses made by perturbing the round 1 nondominated poses in turn with `numpy.random.default_rng(1)`, standard deviation 10% of each bound's width, clipped to the bounds. If round 1 has no feasible pose, round 2 draws `n_round2` further Sobol samples.
  - Poses are evaluated with `stop_at_first_failure=True`; the short list and the baseline are then re-evaluated in full so every point is reported.
  - Poses run in a `ProcessPoolExecutor` (`workers` default: CPU count minus 2, at least 1). Each worker builds its own model once. Results are stored by pose index, so the order of completion never matters.
  - A pose whose future exceeds `timeout_s` becomes a `PoseResult` with status `error` and reason `Error: timed out after {timeout_s:g} s`.
  - `thin`: start with the lowest score; repeatedly add the pose farthest (by pose distance with offsets divided by 100 mm and angles by 90°) from those chosen.
  - `check_pose_error` shifts each of the six numbers by `+shift` and `−shift` (5 mm or 5°), one at a time.
  - On `cancel`, stop submitting, drop unfinished poses, and build the result from those finished.

- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: pose search with short list and pose-error check`.

---

### Task 16: Reference export

**Files:**
- Create: `src/easybite/reference.py`, `tests/test_reference.py`

**Interfaces:**
- Consumes: `RunConfig`, `Pose`, `hand_mesh`, `hand_shape`, `Utensil`, `pose_matrix`.
- Produces: `def export_reference(folder: Path, cfg: RunConfig, pose: Pose, label: str = "pose") -> list[Path]`
  writing `hand.stl`, `utensil.stl`, `reference.stl` (both together), `pose.json` and `README.txt`. All meshes are in the palm frame, in millimetres. `pose.json` holds the six numbers, the person, the conditions, the hand posture and the notice. For a left arm every mesh is mirrored in z (toward-thumb) and `pose.json` says `"arm": "left"`.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_files_written(tmp_path):
      paths = export_reference(tmp_path, RunConfig(), TEST_POSE)
      assert {p.name for p in paths} == {"hand.stl", "utensil.stl", "reference.stl", "pose.json", "README.txt"}
  def test_millimetres_and_palm_frame(tmp_path):
      export_reference(tmp_path, RunConfig(), TEST_POSE)
      hand = trimesh.load(tmp_path / "hand.stl"); ut = trimesh.load(tmp_path / "utensil.stl")
      assert 150 < hand.extents.max() < 260 and 170 < ut.extents.max() < 190
      seat = closest_point(ut, np.array([0.0, 15.0, 20.0])); assert np.linalg.norm(seat - [0, 15, 20]) < 6
  def test_pose_json(tmp_path):
      export_reference(tmp_path, RunConfig(conditions=("stiff-elbow",)), TEST_POSE)
      d = json.loads((tmp_path / "pose.json").read_text())
      assert d["pose"]["out_of_palm_mm"] == 15 and d["conditions"] == ["stiff-elbow"] and d["notice"] == NOTICE and d["units"] == "mm"
  def test_left_arm_is_mirrored(tmp_path):
      export_reference(tmp_path / "r", RunConfig(), TEST_POSE); export_reference(tmp_path / "l", RunConfig(person=Person(arm="left")), TEST_POSE)
      r = trimesh.load(tmp_path / "r" / "hand.stl"); l = trimesh.load(tmp_path / "l" / "hand.stl")
      assert r.bounds[1][2] == pytest.approx(-l.bounds[0][2], abs=1e-3) and l.volume > 0
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_reference.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `reference.py`.** Mirroring flips face winding so volumes stay positive. `README.txt` explains the three files, the frame and the units in a few plain lines.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: reference export for the designer`.

---

### Task 17: Command line

**Files:**
- Create: `src/easybite/cli.py`, `tests/test_cli.py`

**Interfaces:**
- Produces `main(argv: Sequence[str] | None = None) -> int` with subcommands:
  - `easybite score --pose TF,OP,TT,SW,TU,RO [common] [--out DIR] [--export-reference DIR]`
  - `easybite search [--baseline TF,OP,TT,SW,TU,RO] [--poses N1,N2] [--workers N] [common] [--out DIR]`
  - `easybite view [--pose …] [common]` (opens the MuJoCo viewer at the neutral posture)
  - `easybite gui [--port 8080] [--host 127.0.0.1]` (Task 19)
  - `easybite presets` (lists condition presets)
  Common options: `--condition NAME` (repeatable), `--set KEY=VALUE` (repeatable), `--utensil spoon|fork|PATH`, `--scoop pitch|roll` (repeatable; both when omitted), `--dish plate|bowl` (repeatable), `--from-edge CM`, `--sideways CM`, `--radius CM`, `--seat-height CM`, `--table-height CM`, `--edge-distance CM`, `--height CM`, `--weight KG`, `--arm right|left`, `--no-hand-check`.
  Exit codes: 0 on success (including "no movement found", which is a result), 2 for a `ConfigError` (message on stderr, no traceback), 1 for an internal error.
  `--out DIR` writes `result.json` and `report.html`.

- [ ] **Step 1: Write the failing tests**

  ```python
  def run(*a): return subprocess.run(["uv", "run", "easybite", *a], capture_output=True, text=True)
  def test_presets(): assert "wrist-fixed-straight" in run("presets").stdout
  def test_score_prints_table_and_notice(tmp_path):
      r = run("score", "--pose", "0,15,20,20,0,0", "--radius", "0", "--out", str(tmp_path))
      assert r.returncode == 0 and "shoulder lift" in r.stdout and NOTICE in r.stdout
      assert (tmp_path / "result.json").exists() and (tmp_path / "report.html").exists()
  def test_score_twice_is_identical(tmp_path):
      for n in "ab": run("score", "--pose", "0,15,20,20,0,0", "--radius", "0", "--out", str(tmp_path / n))
      assert (tmp_path / "a/result.json").read_bytes() == (tmp_path / "b/result.json").read_bytes()
  def test_no_movement_found_is_exit_zero():
      r = run("score", "--pose", "0,15,20,20,0,0", "--radius", "0", "--set", "joint.elbow_bend.locked_at=0")
      assert r.returncode == 0 and "No movement found" in r.stdout and "elbow" in r.stdout
  def test_bad_input_is_exit_two_without_traceback():
      r = run("score", "--pose", "0,15,20,20,0,0", "--height", "1.7")
      assert r.returncode == 2 and "centimetres" in r.stderr and "Traceback" not in r.stderr
  def test_bad_pose_string():
      assert run("score", "--pose", "1,2,3").returncode == 2
  def test_weak_shoulder_adds_table_note():
      assert TABLE_REST_NOTE in run("score", "--pose", "0,15,20,20,0,0", "--radius", "0", "--condition", "weak-shoulder").stdout
  def test_search_small(tmp_path):
      r = run("search", "--poses", "8,4", "--workers", "2", "--radius", "0", "--condition", "wrist-fixed-straight", "--out", str(tmp_path))
      assert r.returncode == 0 and "12 poses were tried" in r.stdout and "sort order (not a verdict)" in r.stdout
  def test_scoop_style_is_shown_and_can_be_restricted():
      r = run("score", "--pose", "0,15,20,20,0,0", "--radius", "0", "--scoop", "roll")
      assert r.returncode == 0 and "roll" in r.stdout
      assert run("score", "--pose", "0,15,20,20,0,0", "--scoop", "sideways").returncode == 2
  def test_export_reference(tmp_path):
      run("score", "--pose", "0,15,20,20,0,0", "--radius", "0", "--export-reference", str(tmp_path / "ref"))
      assert (tmp_path / "ref" / "reference.stl").exists()
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_cli.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `cli.py`** with `argparse`. `search` prints a one-line progress count to stderr. The search table lists the baseline (labelled `your pose`) then the short list (`A`, `B`, …) with each one's pose numbers and whether it held under the pose-error check, then the counts by status and the caveat.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: command line`.

---

### Task 18: Sources and validation against published data

This task produces evidence, and its outcome is not known in advance. If a check fails, record the failure and stop for the owner. Do not tune values to make a check pass.

**Files:**
- Create: `docs/sources.md`, `docs/validation.md`, `tests/data/eating_rom.toml`, `tests/test_sources.py`, `tests/test_validation.py`
- Modify: `src/easybite/data/defaults.toml`, `src/easybite/data/conditions/*.toml`, `tests/test_values.py`

- [ ] **Step 1: Verify sources.** For every number in `defaults.toml` and the presets, find it in a source and record in `docs/sources.md` a row: key, value, source, where in the source (table or page), and "verified" or "estimate". Sources to check first:
  - joint ranges: AAOS norms as tabulated in Norkin and White, *Measurement of Joint Motion*
  - body proportions and segment masses: Winter, *Biomechanics and Motor Control of Human Movement*, the anthropometric table
  - finger segment lengths: Buchholz, Armstrong and Goldstein 1992
  - joint weights: Kee and Karwowski 2003, Applied Ergonomics 34(2), Table 5 (`https://iems.ucf.edu/wp-content/uploads/2015/03/Ranking-systems-for-evaluation-of-joint-and-joint-motion-stressfulness-based-on-perceived-discomforts.pdf`). Map its joint ranks onto the 11 joints, keep the elbow at 1, and write the mapping into `docs/sources.md`.
  - the limit-penalty shape: Marler et al. 2005; U-shaped cost: Cruse et al. 1990
  - the scoop's entry tilt, stroke length and depth: the Lincoln workshop paper on scooping trajectories and the IROS 2018 abstract on constant-forward-velocity scooping (both listed in spec section 6). If they give no usable numbers, these stay estimates.
  Where the source gives a different value, change the value to the source's. Where no source can be read, the value stays and its source stays `"estimate"`. Joint strength limits, bite tolerances, the scoop's drag force, phase durations, furniture sizes and the cost balances are expected to stay estimates. Even with a citation, the joint weights' row in `docs/sources.md` must say that the ratings come from healthy people holding still postures.

- [ ] **Step 2: Replace `test_defaults_start_as_estimates_or_definitions`** with `tests/test_sources.py`:

  ```python
  def test_every_cited_number_is_listed_as_verified():
      rows = parse_sources_md()                      # key -> (value, source, status)
      for key, s in all_sourced_numbers():           # defaults and every preset
          if s.source not in {"estimate", "definition"}:
              assert rows[key][2] == "verified" and float(rows[key][0]) == pytest.approx(s.value)
  def test_every_number_is_listed():
      assert {k for k, _ in all_sourced_numbers()} <= set(parse_sources_md())
  ```
  Run `uv run pytest`. Expected: PASS, including every earlier test. Earlier tests that hard-code a default which Step 1 changed must be updated to the new value, and only those.

- [ ] **Step 3: Collect the published eating ranges.** Read Inagaki et al. 2025 (Frontiers in Sports and Active Living, doi 10.3389/fspor.2025.1646326), Gates et al. 2016 (PMC4690598), the 2019 inertial-sensor study (PubMed 30875600), the four-phase eating study (PMC8553040: reaching, spooning, transport, returning) and the spoon-feeding study with a wrist orthosis (PMC7365217). Where the four-phase study gives angles per phase, record them per phase: its phases map onto return, load, carry and mouth here. From the orthosis study record which joints moved more with the wrist restricted, and by how much. Write `tests/data/eating_rom.toml` with, per study and per joint motion they report for eating with a spoon, the mean and standard deviation of the minimum, maximum or range as published, and the page or table. Write in `docs/validation.md` how each study's joint definitions map to shoulder lift, elbow bend, forearm rotation and wrist bend here, and which do not map. If none of the first four can be read, stop and report.

- [ ] **Step 4: Fix the ordinary-grip pose before running anything.** Hold a spoon in an ordinary grip, estimate the six pose numbers against `docs/palm-frame.md`, and write them with a one-line justification into `docs/validation.md` and as `ORDINARY_GRIP` in `tests/test_validation.py`. This pose is not changed after the comparison is run.

- [ ] **Step 5: Write the validation tests** (marked `@pytest.mark.validation`, registered in `pyproject.toml`):

  ```python
  def test_healthy_eating_ranges_fall_inside_published_ranges():       # acceptance 1
      r = evaluate_pose(RunConfig(scene=SceneSetup(radius_cm=0), check_hand=False), ORDINARY_GRIP)
      assert r.status == "feasible"
      for joint, (mean, sd) in published_peak_or_range().items():
          assert abs(model_value(r, joint) - mean) <= 2 * sd, joint
  def test_fixing_the_wrist_increases_other_movement():                # acceptance 2
      h = evaluate_pose(RunConfig(scene=S0), TEST_POSE); w = evaluate_pose(RunConfig(conditions=("wrist-fixed-straight",), scene=S0), TEST_POSE)
      if w.status == "feasible":
          assert (w.worst.shoulder_lift_deg > h.worst.shoulder_lift_deg or w.worst.trunk_lean_deg > h.worst.trunk_lean_deg
                  or travel(w, "elbow_bend") > travel(h, "elbow_bend"))
          # docs/validation.md compares the direction of each change with the orthosis study's findings
  def test_the_scoop_is_real_and_the_cheaper_style_is_used():          # acceptance 2a
      both = evaluate_pose(RunConfig(scene=S0), TEST_POSE); used = both.scoops_used[0]; other = "roll" if used == "pitch" else "pitch"
      alt = evaluate_pose(RunConfig(scene=S0, scoop_styles=(other,)), TEST_POSE)
      assert alt.status != "feasible" or alt.score >= both.score - 1e-6
  def test_search_beats_the_ordinary_grip_for_a_fixed_wrist():         # acceptance 3
      cfg = RunConfig(conditions=("wrist-fixed-straight",)); r = search(cfg, baseline=ORDINARY_GRIP)
      assert r.shortlist and (r.baseline.status != "feasible" or any(dominates(p.worst, r.baseline.worst) for p in r.shortlist))
  def test_impossible_bite_is_reported_honestly():                     # acceptance 4
      r = evaluate_pose(RunConfig(scene=S0, overrides=(("joint.elbow_bend.locked_at", 0.0),)), TEST_POSE)
      b = r.points[0].bite.blocker
      assert r.status == "infeasible" and r.score is None and (b.kind, b.subject) == ("range", "elbow_bend")
      weak = tuple((f"joint.{j}.strength_scale", 0.01) for j in ("shoulder_plane", "shoulder_lift", "shoulder_rotation"))
      r = evaluate_pose(RunConfig(scene=S0, overrides=weak), TEST_POSE)
      assert r.status == "infeasible" and r.points[0].bite.blocker.kind == "strength"
  def test_search_speed():                                             # acceptance 6
      t = time.perf_counter(); search(RunConfig()); assert time.perf_counter() - t < 900
  ```

- [ ] **Step 6: Run** `uv run pytest -m validation -v` and write the outcome of each check into `docs/validation.md`: the model's numbers beside the published ones, pass or fail, and for the healthy reference a paragraph on the expected difference because an ordinary grip is not truly fixed. If check 1 fails, say by how much and on which joint, and stop for the owner. For check 2a also watch both scoop styles in the viewer and note what was seen. If the search takes longer than 15 minutes, lower `n_round1` and `n_round2` in `defaults.toml` in proportion until it fits, record the numbers used, and report it; do not weaken the solver.

- [ ] **Step 7: Commit** `docs: verified sources and validation against published eating data`.

---

### Task 19: Interface, part 1: setup panel and 3D view

**Files:**
- Create: `src/easybite/gui/__init__.py`, `gui/state.py`, `gui/scene3d.py`, `gui/panels.py`, `gui/app.py`, `tests/test_gui_state.py`, `tests/test_gui_scene.py`
- Modify: `src/easybite/cli.py` (the `gui` subcommand calls `easybite.gui.app.run`)

**Interfaces:**
- Consumes: `RunConfig`, `SceneSetup`, `Person`, `Pose`, `list_presets`, `load_condition`, `apply_conditions`, `build`, `SimModel.visual_geoms`, `SimModel.frame`, `dish_points`, `validate_scene`, `NOTICE`.
- Produces:
  ```python
  # state.py — no NiceGUI imports; plain data and pure functions
  @dataclass
  class GuiState:
      height_cm: float = 170.0; weight_kg: float = 65.0; arm: str = "right"
      ticked_conditions: list[str] = field(default_factory=list)
      edits: dict[str, float] = field(default_factory=dict)      # override key -> value
      utensil: str = "spoon"; dishes: list[str] = field(default_factory=lambda: ["plate"])
      from_edge_cm: float = 20.0; sideways_cm: float = 5.0; radius_cm: float = 5.0
      seat_height_cm: float = 45.0; table_height_cm: float = 74.0; edge_distance_cm: float = 10.0
      scoop_pitch: bool = True; scoop_roll: bool = True
      pose: Pose = Pose(0, 15, 20, 20, 0, 0)
  def to_config(state: GuiState) -> RunConfig                     # raises ConfigError with the same messages as the CLI
  def editable_values(state: GuiState) -> list[EditRow]           # key, label, value, unit, source for every joint field of the ticked conditions, weights included
  def clamp_dish(state: GuiState, from_edge_cm: float, sideways_cm: float, defaults: dict) -> tuple[float, float]
  def view_transform(arm: str, pos: np.ndarray, R: np.ndarray) -> tuple[list, list]   # mirrors for the left arm
  # scene3d.py
  class SceneView:
      def __init__(self, on_dish_moved: Callable[[float, float], None]) -> None
      def rebuild(self, sim: SimModel, arm: str) -> None          # create one scene object per visual geom, plus a ghost copy
      def show(self, frame: dict, ghost: dict | None = None) -> None
      def show_dish(self, kind_positions: dict[str, tuple[float, float]]) -> None
      def show_points(self, points: list[tuple[float, float]], states: list[str] | None = None) -> None   # "untested", "found", "not_found", "error"
  # app.py
  def run(host: str = "127.0.0.1", port: int = 8080, show: bool = True) -> None
  ```

- [ ] **Step 1: Write the failing state tests**

  ```python
  def test_to_config():
      s = GuiState(ticked_conditions=["wrist-fixed-angle"], edits={"joint.wrist_bend.locked_at": 10.0}, dishes=["plate", "bowl"])
      c = to_config(s)
      assert c.conditions == ("wrist-fixed-angle",) and c.overrides == (("joint.wrist_bend.locked_at", 10.0),)
      assert c.scene.dishes == ("plate", "bowl")
  def test_nothing_ticked_means_healthy(): assert to_config(GuiState()).conditions == ("healthy",)
  def test_scoop_tick_boxes():
      assert to_config(GuiState()).scoop_styles == ("pitch", "roll") and to_config(GuiState(scoop_pitch=False)).scoop_styles == ("roll",)
      with pytest.raises(ConfigError, match="at least one scoop style"): to_config(GuiState(scoop_pitch=False, scoop_roll=False))
  def test_bad_height_message_matches_cli():
      with pytest.raises(ConfigError, match="centimetres"): to_config(GuiState(height_cm=1.7))
  def test_editable_values_show_sources_and_weights():
      rows = editable_values(GuiState(ticked_conditions=["stiff-elbow"], edits={"joint.elbow_bend.range_max": 100.0}))
      r = next(r for r in rows if r.key == "joint.elbow_bend.range_max"); assert (r.value, r.source) == (100.0, "user")
      assert any(r.key == "joint.shoulder_lift.weight" for r in rows)
  def test_clamp_keeps_the_dish_and_its_ring_on_the_table():
      fe, sw = clamp_dish(GuiState(radius_cm=5), 500, 0, D)
      validate_scene(SceneSetup(from_edge_cm=fe, sideways_cm=sw, radius_cm=5), D)       # does not raise
  def test_left_arm_view_is_mirrored():
      p, R = view_transform("left", np.array([0.3, -0.2, 0.9]), np.eye(3)); assert p == [0.3, 0.2, 0.9]
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_gui_state.py -v`. Expected: FAIL. Implement `state.py`. Expected: PASS.

- [ ] **Step 3: Build the page.** Follow the sketch in spec section 5.13: a setup column on the left (Person, Conditions with "edit values", Utensil with "+ add" upload of an STL and its description, Dish, Pose, the two buttons), the 3D view top right, the results area below it (filled in Task 20). Use `ui.scene` with capsule, sphere, box and STL objects (write each mesh geom to a temporary static folder once and load it by URL), `ui.checkbox`, `ui.number`, `ui.radio`, `ui.expansion`, `ui.upload`. Before writing calls, read the installed NiceGUI version's documentation for `ui.scene` and its test fixture; this plan was written against 4.2 by inspecting signatures only.
  - Any change in the setup column rebuilds the model through `to_config` and `build` and redraws the body at the neutral posture with the utensil at the typed pose. A `ConfigError` is shown beside the field that caused it and nothing is redrawn.
  - The dish objects are draggable, constrained to the table plane. On drop, `clamp_dish` corrects the position, the two number fields update, and the tested points are redrawn as dots.
  - Under Utensil, two tick boxes "pitch scoop" and "roll scoop", both on by default and shown only for a spoon. Unticking both shows the "at least one scoop style" message.
  - Seat height, table height and distance to the table edge are three number fields in a collapsed "Table and chair" group under Dish.
  - "edit values" also lists the bite values (tolerances, fork press force, food weight) and the three cost balances, each with its source.
  - The joint weights appear under "edit values" in a group headed "Movement preference" with the note: "Changing these changes how the simulated person moves, not only the order of the list."
  - An edited condition can be saved with a name, through `save_condition`, into a user folder (`~/.config/easybite/conditions`) which `list_presets` also reads. Add that folder to `list_presets` and `load_condition` in `condition.py` with a test.
  - The notice is shown at the foot of the page.

- [ ] **Step 4: Write the page tests** with NiceGUI's own pytest `user` fixture:

  ```python
  async def test_page_loads_with_setup_and_notice(user):
      await user.open("/"); await user.should_see("PERSON"); await user.should_see("CONDITIONS")
      await user.should_see("Variation radius"); await user.should_see(NOTICE)
      for name in ("Wrist fixed straight", "Stiff elbow", "Weak shoulder"): await user.should_see(name)
  async def test_bad_height_shows_message_not_crash(user):
      await user.open("/"); set_number(user, "Height", 1.7); await user.should_see("centimetres")
  async def test_edit_values_shows_movement_preference(user):
      await user.open("/"); tick(user, "Stiff elbow"); open_expansion(user, "edit values")
      await user.should_see("Movement preference"); await user.should_see("estimate")
  ```

- [ ] **Step 5: Run** `uv run pytest tests/test_gui_state.py tests/test_gui_scene.py -v`. Expected: PASS.
- [ ] **Step 6: Look at it.** Run `uv run easybite gui`. Confirm in the browser: the seated body, table and plate are drawn; ticking "Wrist fixed" and typing an angle changes the hand; typing a pose moves the spoon; dragging the plate moves it and updates the numbers; the dots follow; switching to the left arm mirrors the view.
- [ ] **Step 7: Commit** `feat: interface setup panel and 3D view`.

---

### Task 20: Interface, part 2: runs, results, playback, comparison, export

**Files:**
- Create: `src/easybite/gui/results.py`, `tests/test_gui_results.py`, `tests/test_gui_run.py`
- Modify: `src/easybite/gui/state.py`, `gui/scene3d.py`, `gui/app.py`

**Interfaces:**
- Consumes: `evaluate_pose`, `search`, `SearchProgress`, `SearchResult`, `PoseResult`, `result_cells`, `COLUMNS`, `BiteResult`, `export_reference`, `write_result_json`, `write_report_html`.
- Produces:
  ```python
  # state.py additions
  @dataclass
  class RunState:
      running: bool = False; progress: tuple[int, int] = (0, 0)
      rows: list[tuple[str, PoseResult]] = field(default_factory=list)   # label, result
      caveat: str = ""; watching: str | None = None; ghost: str | None = None; point_index: int = 0
  def table_rows(rows, sort_key: str = "sort_order", descending: bool = False) -> list[dict]   # result_cells plus "label"; non-feasible rows always last
  def point_rows(result: PoseResult) -> list[dict]
  def first_to_watch(rows) -> str | None            # the best feasible row by the default sort, else None
  def frames_for(sim: SimModel, point: PointResult, fps: int = 20) -> list[dict]     # the solved curve sampled every 1/fps seconds, last instant included
  def can_start(run: RunState) -> tuple[bool, str]  # (False, "A run is already in progress. Cancel it or wait.") when running
  ```

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_table_rows_use_the_shared_formatter():
      rows = table_rows([("A", feasible)]); assert rows[0]["shoulder_lift"] == result_cells("A", feasible)["shoulder_lift"]
  def test_failed_rows_sort_last_and_keep_their_reason():
      rows = table_rows([("C", infeasible), ("A", feasible), ("D", errored), ("B", feasible_worse)], sort_key="shoulder_lift")
      assert [r["label"] for r in rows] == ["A", "B", "C", "D"] and rows[2]["status"].startswith("No movement found") and rows[3]["status"].startswith("Error:")
  def test_first_to_watch():
      assert first_to_watch([("your pose", feasible_worse), ("A", feasible)]) == "A" and first_to_watch([("C", infeasible)]) is None
  def test_point_rows_one_per_tested_point():
      assert len(point_rows(feasible)) == 7 and point_rows(feasible)[0]["dish"] == "plate"
  def test_frames_for_a_point():
      f = frames_for(sim, feasible.points[0]); assert len(f) == round(5.7 * 20) + 1 and set(f[0]) == {g.name for g in sim.visual_geoms()}
  def test_second_start_is_refused():
      assert can_start(RunState(running=True)) == (False, "A run is already in progress. Cancel it or wait.")
  ```
  ```python
  async def test_score_then_rows_appear(user):
      await user.open("/"); set_number(user, "Variation radius", 0); click(user, "Score this pose")
      await user.should_see("your pose", retries=60); await user.should_see("sort order (not a verdict)")
  async def test_screen_numbers_equal_command_line_numbers(user):
      await user.open("/"); set_number(user, "Variation radius", 0); click(user, "Score this pose"); await user.should_see("your pose", retries=60)
      expected = result_cells("your pose", evaluate_pose(to_config(GuiState(radius_cm=0)), GuiState().pose))
      for key in ("shoulder_lift", "trunk_lean", "neck_bend", "margin", "effort"): await user.should_see(expected[key])
  async def test_no_movement_found_row(user):
      await user.open("/"); tick(user, "Stiff elbow"); edit(user, "joint.elbow_bend.locked_at", 0); set_number(user, "Variation radius", 0)
      click(user, "Score this pose"); await user.should_see("No movement found", retries=60)
  async def test_second_start_refused_and_cancel_keeps_results(user):
      await user.open("/"); click(user, "Search for best poses"); click(user, "Search for best poses")
      await user.should_see("A run is already in progress"); click(user, "Cancel")
      await user.should_see("cancelled before it finished", retries=60)
  async def test_export_is_offered_only_for_feasible_rows(user):
      await user.open("/"); tick(user, "Stiff elbow"); edit(user, "joint.elbow_bend.locked_at", 0); set_number(user, "Variation radius", 0)
      click(user, "Score this pose"); await user.should_see("No movement found", retries=60)
      assert button(user, "Export reference file").enabled is False
  ```

- [ ] **Step 2: Run** `uv run pytest tests/test_gui_results.py tests/test_gui_run.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement.**
  - **Runs.** "Score this pose" and "Search for best poses" run through `run.io_bound` so the page stays responsive; `search` gets a `progress` callback that puts progress on a thread-safe queue and a `cancel` event. A `ui.timer` drains the queue, updates a `ui.linear_progress` and adds rows as poses finish. A "Cancel" button sets the event. While running, both start buttons call `can_start` and show its message.
  - **Results.** A `ui.table` with `COLUMNS` (which include the scoop style each pose used), sortable columns, single selection. Selecting a row plays it. Each row expands to `point_rows`. The caveat and status counts are shown under the table. "Export reference file" is enabled only when the watched row is feasible and downloads a zip of `export_reference`. "Save report" downloads `result.json` and `report.html`.
  - **Playback.** While a bite plays, a small label names the current phase (`phase_at`) and, for a spoon, the scoop style. A `ui.timer` at 20 frames a second steps through `frames_for` for the watched pose and point, with play, pause, a scrub slider and a speed choice (0.25×, 0.5×, 1×, 2×; 1× plays the bite in its own time, 5.7 s for a spoon). After a run, `first_to_watch` plays first. A menu, and a click on a dot, switch the point. Dots are coloured by each point's outcome for the watched pose.
  - **Ghost.** A tick box and a menu choose a second pose, drawn with opacity 0.3, in step with the first.
  - After a page reload during a run, the page shows the run still in progress, because `RunState` lives on the server, not in the page.

- [ ] **Step 4: Run** `uv run pytest tests/test_gui_results.py tests/test_gui_run.py -v`. Expected: PASS.

- [ ] **Step 5: Walk through acceptance check 8 by hand.** Run `uv run easybite gui` and, without the command line: tick a condition, edit one of its values, pick the fork, drag the dish, set the radius, run a search, watch the best pose, click another row and watch it, show it as a ghost against the first, export a reference file, save the report. Then run the same setup with `easybite score` for one of the short-listed poses and confirm the numbers match the screen. Write what was done and seen into `docs/validation.md` under "Whole flow on screen".
- [ ] **Step 6: Commit** `feat: interface runs, results, playback, comparison and export`.

---

### Task 21: Packaging, README and the stranger test

**Files:**
- Create: `README.md`, `docs/files.md`
- Modify: `pyproject.toml` (metadata, licence, classifiers), `NOTICE`

- [ ] **Step 1: Write `README.md`** for someone who has never seen the project: what it is and is not (with the notice text), a screenshot of the interface, install (`git clone`, `uv sync`), first run (`uv run easybite gui`), the same example from the command line, how to describe your own utensil (link to `docs/files.md` and `docs/palm-frame.md`), what the measures mean, the known limits (no table rest, no shoulder girdle, capsule hand, typical values not validated on people with the conditions), where the numbers come from (`docs/sources.md`, `docs/validation.md`), and the licence.
- [ ] **Step 2: Write `docs/files.md`:** the utensil description file, condition files, the result JSON, the reference export, each with a complete example.
- [ ] **Step 3: List dependency licences in `NOTICE`** (MuJoCo Apache-2.0, CasADi LGPL-3.0, IPOPT EPL-2.0 as bundled inside CasADi, NiceGUI MIT, trimesh MIT, manifold3d Apache-2.0, NumPy and SciPy BSD, Matplotlib PSF-style). Confirm each from its installed metadata with `uv pip show`. Confirm `models/` is not tracked: `git ls-files models` prints nothing.
- [ ] **Step 4: Stranger test (acceptance 7).** In a fresh temporary folder: `git clone` the repository, run exactly the README's install command and first command-line example, then start `easybite gui --port 8099` and fetch `http://127.0.0.1:8099/` with `curl`. Expected: the example prints its table; `curl` returns HTTP 200. Fix the README, not the test, if a step was missing.
- [ ] **Step 5: Run everything:** `uv run pytest` then `uv run pytest -m validation`. Expected: all pass, or the failures already recorded for the owner in Task 18.
- [ ] **Step 6: Commit** `docs: README, file formats and packaging`.

---

### Task 22: Owner checkpoint

Not a coding task. Work pauses here.

- [ ] **Step 1:** Run a search for `wrist-fixed-straight` with the spoon. Pick two feasible poses the tool ranks far apart on shoulder lift and trunk lean. Export a reference file for each.
- [ ] **Step 2:** Give the owner: the two reference folders, the report, `docs/validation.md`, and this request: wear a wrist brace, hold a spoon at each pose with a printed or improvised holder, eat a few spoonfuls at the position used in the run, and say which felt easier at the shoulder and trunk and whether that matches the ranking.
- [ ] **Step 3:** Record the owner's report in `docs/validation.md` under "Owner checkpoint", stating that it is a stand-in and not evidence for a person with the condition.
