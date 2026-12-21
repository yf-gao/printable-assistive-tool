"""Shared test helpers. Each is added by the task that first needs it.

The thread-count variables are set to one before anything else here, so
NumPy, SciPy, CasADi and MuJoCo are loaded with one numerical thread in
every test, as every ``easybite`` command runs (``easybite.threads``).
"""

from __future__ import annotations

from easybite.threads import one_numerical_thread

one_numerical_thread()      # before the imports below load the numerical libraries

import multiprocessing
import os
import re
import tomllib
from importlib import resources
from pathlib import Path

import numpy as np
import pytest
import trimesh
from nicegui import ui

import standins
from easybite.condition import JOINTS, apply_conditions, load_condition
from easybite.evaluate import PoseResult
from easybite.gui import app as gui_app
from easybite.gui.results import ResultsTable
from easybite.person import Person
from easybite.pose import Pose
from easybite.scene import SceneSetup
from easybite.search import SearchSettings
from easybite.search import search as real_search
from easybite.utensil import example_utensil
from easybite.values import load_defaults, with_overrides

TEST_POSE = Pose(0, 15, 20, 20, 0, 0)
# The committed landmarks of the test clip, Eating-test.mp4 (a seated child, 115 cm, right arm).
TEST_CLIP_LANDMARKS = Path(__file__).resolve().parent / "data" / "video" / "eating_test_landmarks.json"
CONFIG_DIR_ENV = "EASYBITE_CONFIG_DIR"


@pytest.fixture(autouse=True, scope="session")
def _temporary_user_folder(tmp_path_factory):
    """The user's folder (saved conditions, uploaded utensils) is a temporary one for the whole test session.

    No test reads or writes the real ``~/.config/easybite``. A test that needs
    an empty folder of its own sets the variable again with ``monkeypatch``.
    """
    before = os.environ.get(CONFIG_DIR_ENV)
    os.environ[CONFIG_DIR_ENV] = str(tmp_path_factory.mktemp("easybite-config"))
    yield
    if before is None:
        os.environ.pop(CONFIG_DIR_ENV, None)
    else:
        os.environ[CONFIG_DIR_ENV] = before


def pytest_collection_modifyitems(config, items):
    """Leave the validation tests (about 5.5 hours) and the gpu tests out unless the -m expression names them."""
    expression = config.getoption("markexpr") or ""
    unnamed = [marker for marker in ("validation", "gpu") if marker not in expression]
    if not unnamed:
        return
    kept = [item for item in items if not any(item.get_closest_marker(m) is not None for m in unnamed)]
    left_out = [item for item in items if any(item.get_closest_marker(m) is not None for m in unnamed)]
    if left_out:
        config.hook.pytest_deselected(items=left_out)
        items[:] = kept


def build(conditions=(), utensil="spoon", pose=TEST_POSE, dish=("plate", 0.20, 0.05),
          person=Person(), **overrides):
    """A ``SimModel`` with the example utensil at ``pose`` and one dish ``(kind, from_edge_m, sideways_m)``.

    ``utensil`` names an example utensil, or is a loaded ``Utensil``.

    Overrides are dotted keys, passed as ``**{"joint.elbow_bend.range_max": 90}``.
    Keys starting ``joint.`` or equal to ``hand_posture`` go to ``apply_conditions``;
    the rest go to ``values.with_overrides``. Chair, table and edge come from
    the (overridden) ``[scene]`` defaults.
    """
    from easybite.model import build_sim

    condition_keys = {k: v for k, v in overrides.items() if k.startswith("joint.") or k == "hand_posture"}
    default_keys = {k: v for k, v in overrides.items() if k not in condition_keys}
    defaults = with_overrides(load_defaults(), default_keys)
    settings = apply_conditions(defaults, [load_condition(c) for c in conditions], condition_keys)
    kind, from_edge_m, sideways_m = dish
    scene = defaults["scene"]
    setup = SceneSetup(dishes=(kind,), from_edge_cm=from_edge_m * 100.0, sideways_cm=sideways_m * 100.0,
                       radius_cm=0.0,
                       seat_height_cm=scene["seat_height_cm"].value,
                       table_height_cm=scene["table_height_cm"].value,
                       edge_distance_cm=scene["edge_distance_cm"].value)
    held = example_utensil(utensil) if isinstance(utensil, str) else utensil
    sim = build_sim(person, settings, setup, held, defaults)
    sim.set_pose(pose)
    return sim


def _angles(base: np.ndarray, angles_deg: dict) -> np.ndarray:
    q = np.array(base, dtype=float)
    for name, deg in angles_deg.items():
        if name not in JOINTS:
            raise KeyError(f"unknown joint {name!r}")
        q[JOINTS.index(name)] = np.radians(deg)
    return q


def Q(sim=None, **angles_deg) -> np.ndarray:
    """A posture with every joint at zero except those named (degrees)."""
    return _angles(np.zeros(len(JOINTS)), angles_deg)


_default_sim = None


def Qn(sim=None, **angles_deg) -> np.ndarray:
    """A posture with every joint at ``sim``'s neutral except those named (degrees)."""
    global _default_sim
    if sim is None:
        if _default_sim is None:
            _default_sim = build()
        sim = _default_sim
    return _angles(sim.neutral_q(), angles_deg)


def random_q(sim, n: int) -> list[np.ndarray]:
    """``n`` postures drawn uniformly inside ``sim``'s joint ranges (locked joints at their lock), always the same ones."""
    rng = np.random.default_rng(0)
    return [rng.uniform(sim.lo, sim.hi) for _ in range(n)]


# Where ik starts: the arm forward and raised, the elbow bent, the palm half turned down.
_IK_START_DEG = {"shoulder_plane": 80, "shoulder_lift": 45, "elbow_bend": 90, "forearm_rotation": 45}
_IK_POSITION_TOLERANCE_M = 0.0005
_IK_AXES_TOLERANCE_DEG = 0.5


def ik(sim, position, axes=None) -> np.ndarray:
    """A posture that puts the working end at ``position`` (world, m), and the working end's axes at ``axes`` if given.

    Solved with IPOPT on ``sim``'s symbolic model, within the joint ranges,
    for the pose and dish currently set on ``sim``. Raises ``RuntimeError``
    if MuJoCo puts the working end more than 0.5 mm from ``position`` (or
    the axes more than 0.5° from ``axes``).
    """
    import casadi as cs

    from easybite.symbolic import params_of, sym_of

    defaults = load_defaults()
    position = np.asarray(position, dtype=float)
    q = cs.SX.sym("q", len(JOINTS))
    tip, R = sym_of(sim, defaults).working_point(q, cs.DM(params_of(sim, defaults).vector()))
    cost = cs.sumsqr(tip - position)
    if axes is not None:
        cost += cs.sumsqr(R - np.asarray(axes, dtype=float))
    solver = cs.nlpsol("ik", "ipopt", {"x": q, "f": cost},
                       {"ipopt.print_level": 0, "ipopt.sb": "yes", "print_time": 0})
    start = np.clip(Q(**_IK_START_DEG), sim.lo, sim.hi)
    result = solver(x0=start, lbx=sim.lo, ubx=sim.hi)
    q_found = np.clip(result["x"].full().ravel(), sim.lo, sim.hi)
    reached, R_reached = sim.working_point(q_found)
    miss = float(np.linalg.norm(reached - position))
    if miss > _IK_POSITION_TOLERANCE_M:
        raise RuntimeError(f"ik: the working end stays {miss * 1000:.2f} mm from {position}")
    if axes is not None:
        cos_angle = (np.trace(R_reached.T @ np.asarray(axes, dtype=float)) - 1.0) / 2.0
        angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
        if angle > _IK_AXES_TOLERANCE_DEG:
            raise RuntimeError(f"ik: the working end's axes stay {angle:.2f}° from the ones asked for")
    return q_found


_solve_sims: dict = {}
_solve_results: dict = {}


def solve(styles=("pitch", "roll"), fresh=False, **build_args):
    """``build(**build_args)``, then ``solve_bite`` with the defaults those arguments override.

    Returns ``(sim, result)``. Models are remembered between calls with the
    same arguments (apart from pose and dish), so their problems are built
    once; the pose and dish are set on every call. The dish is set directly
    with ``set_dish``, past scene validation, so a test may put it anywhere.
    Results are remembered too, so tests share solves; ``fresh=True`` solves
    again and does not remember the result.
    """
    from easybite.solver import solve_bite

    pose = build_args.pop("pose", TEST_POSE)
    dish = build_args.pop("dish", ("plate", 0.20, 0.05))
    key = repr(sorted(build_args.items()))
    if key not in _solve_sims:
        _solve_sims[key] = build(**build_args)
    sim = _solve_sims[key]
    sim.set_pose(pose)
    sim.set_dish(*dish)
    named = {"conditions", "utensil", "person"}
    overrides = {k: v for k, v in build_args.items()
                 if k not in named and not k.startswith("joint.") and k != "hand_posture"}
    defaults = with_overrides(load_defaults(), overrides)
    result_key = (key, repr(pose), repr(dish), tuple(styles))
    if fresh:
        return sim, solve_bite(sim, build_args.get("utensil", "spoon"), defaults, styles=styles)
    if result_key not in _solve_results:
        _solve_results[result_key] = solve_bite(sim, build_args.get("utensil", "spoon"), defaults, styles=styles)
    return sim, _solve_results[result_key]


_FOUND_COST_TOTAL = 2.5


def found(Q, sim=None, dt=0.1):
    """A hand-built ``found`` ``BiteResult`` whose rows are the postures ``Q`` (radians), ``dt`` seconds apart.

    Torques are ``sim.holding_torque`` at each row (no food, no external
    force); the cost's total is a fixed positive number. ``sim`` defaults to
    ``build()``.
    """
    from easybite.cost import CostParts
    from easybite.solver import BiteResult

    global _default_sim
    if sim is None:
        if _default_sim is None:
            _default_sim = build()
        sim = _default_sim
    Q = np.array(Q, dtype=float)
    torques = np.stack([sim.holding_torque(q) for q in Q])
    cost = CostParts(posture=1.0, effort=1.0, smoothness=0.5, spoon_jerk=0.0, total=_FOUND_COST_TOTAL)
    return BiteResult("found", "spoon", "pitch", None, None, None, np.arange(len(Q)) * dt, Q, torques, None, cost,
                      True, None, (), 1, 0, "A hand-built movement.")


def _not_found_result():
    from easybite.solver import BiteResult, Blocker

    return BiteResult("not_found", "spoon", None, None, None, None, None, None, None, None, None, False,
                      Blocker("range", "load", "elbow_bend", "a hand-built blocker"), (), 1, 0,
                      "No movement found: a hand-built result.")


not_found_result = _not_found_result()


class StandInSolver:
    """A stand-in for ``solver.solve_bite`` (same signature) that returns a hand-built ``found`` result at once.

    The result's postures depend on where the active dish is on the model,
    so each tested point gives different measures. Every call is recorded in
    ``calls`` as a dict: ``dish``, ``from_edge_m``, ``sideways_m`` (the
    active dish's position), ``kind``, ``defaults`` and the keyword arguments
    ``styles``, ``n_starts`` and ``warm_start``; ``results`` holds what each
    call returned. Install with
    ``monkeypatch.setattr("easybite.evaluate.solve_bite", StandInSolver())``.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.results: list = []

    def __call__(self, sim, kind, defaults, *, styles=("pitch", "roll"), n_starts=4, warm_start=None):
        from easybite.scene import dish_origin

        edge = dish_origin(sim.setup, sim.dims, 0.0, 0.0)
        centre = sim.dish_centre()
        from_edge_m, sideways_m = float(centre[0] - edge[0]), float(edge[1] - centre[1])
        self.calls.append({"dish": sim.active_dish, "from_edge_m": from_edge_m, "sideways_m": sideways_m,
                           "kind": kind, "defaults": defaults, "styles": styles, "n_starts": n_starts,
                           "warm_start": warm_start})
        bowl = 10.0 if sim.active_dish == "bowl" else 0.0
        lift = 100.0 * from_edge_m + bowl                 # 20 cm from the edge: 20°
        elbow = 60.0 + 200.0 * sideways_m                 # 5 cm sideways: 70°
        rows = np.stack([Qn(sim, shoulder_plane=60, shoulder_lift=lift * k, elbow_bend=elbow + 10 * k,
                            wrist_bend=20 * k, trunk_lean_forward=8 * k, neck_bend=15 * k)
                         for k in (0.0, 0.5, 1.0)])
        result = found(rows, sim)
        self.results.append(result)
        return result


def _toml_value(v) -> str:
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, (list, tuple, np.ndarray)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, bool):
        return "true" if v else "false"
    return repr(float(v)) if isinstance(v, float) else repr(v)


def variant(tmp_path: Path, base: str = "spoon", **changes) -> tuple[Path, Path]:
    """The example spoon's (or ``base``'s) STL and description copied into ``tmp_path`` with changes.

    A change named after a description field sets it (``None`` removes it).
    ``scale_mesh=f`` scales the mesh vertices, ``scale_points=f`` scales
    ``handle_seat`` and ``working_end``, ``remove_face=i`` deletes face ``i``
    so the mesh is no longer closed. Returns ``(stl_path, description_path)``.
    """
    folder = resources.files("easybite").joinpath("data/utensils")
    mesh = trimesh.load_mesh(trimesh.util.wrap_as_stream(folder.joinpath(f"{base}.stl").read_bytes()),
                             file_type="stl")
    desc = tomllib.loads(folder.joinpath(f"{base}.toml").read_text(encoding="utf-8"))

    scale_mesh = changes.pop("scale_mesh", None)
    scale_points = changes.pop("scale_points", None)
    remove_face = changes.pop("remove_face", None)
    if scale_mesh is not None:
        mesh.apply_scale(scale_mesh)
    if remove_face is not None:
        keep = np.ones(len(mesh.faces), dtype=bool)
        keep[remove_face] = False
        mesh.update_faces(keep)
    if scale_points is not None:
        for key in ("handle_seat", "working_end"):
            desc[key] = [x * scale_points for x in desc[key]]
    for key, value in changes.items():
        if value is None:
            desc.pop(key, None)
        else:
            desc[key] = value

    stl_path = tmp_path / f"{base}.stl"
    description_path = tmp_path / f"{base}.toml"
    mesh.export(stl_path, file_type="stl")
    description_path.write_text(
        "".join(f"{k} = {_toml_value(v)}\n" for k, v in desc.items()), encoding="utf-8")
    return stl_path, description_path


_LINK = re.compile(r"""\b(?:src|href)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""", re.IGNORECASE)
_CSS_URL = re.compile(r"""url\(\s*["']?([^"')]*)""", re.IGNORECASE)


def assert_no_network_references(html: str) -> None:
    """Fail if a browser showing ``html`` would fetch anything.

    No ``<script``, ``<link`` or ``@import``; every ``src=`` and ``href=``
    value starts with ``data:`` or ``#``; every CSS ``url(`` is a ``data:`` URL.
    Text that merely mentions an address, such as an escaped citation, passes.
    """
    lowered = html.lower()
    for marker in ("<script", "<link", "@import"):
        assert marker not in lowered, f"the page has {marker}"
    for match in _LINK.finditer(html):
        value = next(v for v in match.groups() if v is not None).strip()
        assert value.lower().startswith(("data:", "#")), f"the page refers to {value[:80]!r}"
    for match in _CSS_URL.finditer(html):
        assert match.group(1).strip().lower().startswith("data:"), f"the page's CSS refers to {match.group(1)[:80]!r}"


# --- the interface, through NiceGUI's ``user`` fixture --------------------------------------------------

def _element(user, kind_name: str, label: str):
    """The one element of the NiceGUI kind ``kind_name`` whose label or text is exactly ``label``."""
    from nicegui import ui
    kind = getattr(ui, kind_name)
    found = [e for e in user.find(kind=kind, content=label).elements
             if label in (e.props.get("label"), getattr(e, "text", None))]
    assert len(found) == 1, f"expected one {kind_name} labelled {label!r}, found {len(found)}"
    return found[0]


def set_number(user, label: str, value) -> None:
    """Type ``value`` into the number field labelled ``label``."""
    element = _element(user, "number", label)
    with user:
        element.value = value


def tick(user, label: str) -> None:
    """Tick (or untick) the tick box labelled ``label``."""
    element = _element(user, "checkbox", label)
    with user:
        element.value = not element.value


def open_expansion(user, label: str) -> None:
    """Open the collapsed group headed ``label``."""
    element = _element(user, "expansion", label)
    with user:
        element.value = True


def choose(user, option: str) -> None:
    """Choose ``option`` (shown as written) in the one radio group that offers it."""
    from nicegui import ui
    radios = [r for r in user.find(kind=ui.radio, content=option).elements
              if option in (r.options.values() if isinstance(r.options, dict) else r.options)]
    assert len(radios) == 1, f"expected one radio group offering {option!r}, found {len(radios)}"
    (radio,) = radios
    options = radio.options if isinstance(radio.options, dict) else {o: o for o in radio.options}
    with user:
        radio.value = next(value for value, label in options.items() if label == option)


def button(user, label: str):
    """The one button whose text starts with ``label``."""
    from nicegui import ui
    buttons = [b for b in user.find(kind=ui.button, content=label).elements if b.text.startswith(label)]
    assert len(buttons) == 1, f"expected one button labelled {label!r}, found {len(buttons)}"
    return buttons[0]


def click(user, label: str) -> None:
    """Click the button whose text starts with ``label``, as the simulated user does (a disabled one does nothing)."""
    from nicegui.testing.user_interaction import UserInteraction
    target = button(user, label)
    UserInteraction(user, {target}, target.text).click()


def edit(user, key: str, value) -> None:
    """Type ``value`` into the "edit values" field of the override ``key`` (such as ``joint.elbow_bend.range_max``)."""
    from nicegui import ui
    fields = [e for e in user.find(kind=ui.number, marker=key).elements]
    assert len(fields) == 1, f"expected one field for {key!r} under edit values, found {len(fields)}"
    with user:
        fields[0].value = value


# --- the holder group -----------------------------------------------------------------------------------

def example_clip_files() -> tuple[bytes, bytes]:
    """The example band's STL and description, as an upload brings them."""
    from importlib import resources
    folder = resources.files("easybite").joinpath("data/clips")
    return folder.joinpath("example-band.stl").read_bytes(), folder.joinpath("example-band.toml").read_bytes()


def holder_object_count(user) -> int:
    """How many objects in the 3D view are the holder's band."""
    from nicegui import ui
    (scene,) = user.find(kind=ui.scene).elements
    return sum(o.name == "holder" for o in scene.objects.values())


# --- the video group ------------------------------------------------------------------------------------

async def open_track_file(user, path: Path) -> None:
    """Open the file at ``path`` with "Open a track file", as an upload brings it, and wait until it is handled."""
    import asyncio

    from nicegui import background_tasks, ui
    from nicegui.elements.upload_files import SmallFileUpload

    from easybite.gui.videopanel import TRACK_FILE_UPLOAD
    (upload,) = user.find(kind=ui.upload, marker=TRACK_FILE_UPLOAD).elements
    before = set(background_tasks.running_tasks)
    with user:
        await upload.handle_uploads([SmallFileUpload(path.name, "application/json", path.read_bytes())])
    await asyncio.gather(*(background_tasks.running_tasks - before))     # the upload is handled in the background


# --- the page's runs, through NiceGUI's ``user`` fixture ------------------------------------------------

SMALL = SearchSettings(n_round1=8, n_round2=4, shortlist=3, workers=2)


class StandIns:
    """What the stand-ins were given and gave back; ``result`` and ``evaluator`` choose what they do."""

    def __init__(self) -> None:
        self.scored: list[tuple] = []           # (cfg, pose, sim) for each scored pose
        self.results: list[PoseResult] = []
        self.result = lambda cfg, pose: standins.played_evaluate(cfg, pose)
        self.evaluator = standins.played_evaluate


@pytest.fixture
def stand_ins(monkeypatch):
    s = StandIns()

    def evaluate_pose_stand_in(cfg, pose, sim=None, *, stop_at_first_failure=False):
        s.scored.append((cfg, pose, sim))
        r = s.result(cfg, pose)
        s.results.append(r)
        return r

    def search_stand_in(cfg, settings=None, **kwargs):
        return real_search(cfg, SMALL, evaluate=s.evaluator, **kwargs)

    monkeypatch.setattr(gui_app, "evaluate_pose", evaluate_pose_stand_in)
    monkeypatch.setattr(gui_app, "search", search_stand_in)
    yield s
    assert multiprocessing.active_children() == []


def runs() -> gui_app.Runs:
    assert gui_app._runs is not None
    return gui_app._runs


def table(user) -> ResultsTable:
    (found,) = user.find(kind=ResultsTable).elements
    return found


@pytest.fixture
def downloaded_names(monkeypatch):
    """The file names the page asked the browser to download, oldest first (the simulated user keeps only bytes)."""
    names: list[str] = []
    real = ui.download.content

    def recording(content, filename=None, media_type=""):
        names.append(filename)
        real(content, filename, media_type)

    monkeypatch.setattr(ui.download, "content", recording)
    return names
