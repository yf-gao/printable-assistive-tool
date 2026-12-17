import math
import tomllib

import numpy as np
import pytest
import trimesh
from conftest import variant

from easybite.utensil import example_utensil, load_utensil
from easybite.values import ConfigError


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


# --- the working end's own axes (Task 11a) --------------------------------------------------------

def write_spoon(tmp_path, up):
    """The example spoon's STL and its description with ``up`` replaced, written into ``tmp_path``."""
    return variant(tmp_path, up=up)

def test_working_axes_keep_up_exactly(tmp_path):
    u = load_utensil(*write_spoon(tmp_path, up=[-0.2079, 0, 0.9781]))      # bowl tilted 12° tip-up from the handle
    z = u.working_axes[:, 2]
    assert math.degrees(math.acos(z @ [0, 0, 1])) == pytest.approx(12, abs=0.01)   # utensil frame z is up made perpendicular
    assert abs(u.working_axes[:, 0] @ z) < 1e-12 and np.allclose(np.cross(z, u.working_axes[:, 0]), u.working_axes[:, 1])
    assert np.linalg.det(u.working_axes) == pytest.approx(1) and not u.working_axes.flags.writeable
def test_perpendicular_up_gives_identity_axes():
    assert np.allclose(example_utensil("fork").working_axes, np.eye(3))
def test_example_spoon_has_a_raised_handle():
    u = example_utensil("spoon")
    tilt = math.degrees(math.acos(u.working_axes[:, 2] @ [0, 0, 1]))
    assert tilt == pytest.approx(12, abs=0.5)
    # with the bowl level, the seat is above the working end
    seat_above = -(u.working_axes.T @ u.working_point)[2]
    assert 0.015 <= seat_above <= 0.035
    assert u.mesh.is_watertight and len(u.mesh.split()) == 1


# --- checks added in the final fix wave --------------------------------------------------------------------

def test_working_end_far_from_mesh(tmp_path):
    # Final review M3: a typo in working_end was reported later as "target out of reach".
    with pytest.raises(ConfigError, match=r"working_end is \d+\.\d mm from the mesh; it must lie within 15 mm"):
        load_utensil(*variant(tmp_path, working_end=[1523, 0, 5.562]))


def test_the_examples_working_ends_lie_close_to_their_surfaces(tmp_path):
    for base in ("spoon", "fork"):
        (tmp_path / base).mkdir()
        load_utensil(*variant(tmp_path / base, base=base))         # does not raise


def test_a_missing_description_says_only_what_can_be_done(tmp_path):
    # Final review M7: "or give its path" could not be acted on; neither the command line nor the page takes one.
    with pytest.raises(ConfigError) as e:
        load_utensil(tmp_path / "x.stl")
    assert "give its path" not in str(e.value) and "x.toml" in str(e.value)


@pytest.mark.parametrize("base", ["spoon", "fork"])
def test_a_rotated_and_moved_utensil_loads_the_same(tmp_path, base):
    # Deferred [85]: the STL and every description vector moved by one rigid motion give the same utensil.
    from scipy.spatial.transform import Rotation
    R = Rotation.from_euler("zyx", [37.0, -21.0, 64.0], degrees=True).as_matrix()
    t = np.array([12.5, -40.0, 7.25])
    plain_stl, plain_desc = variant(tmp_path, base=base)
    a = load_utensil(plain_stl, plain_desc)
    desc = tomllib.loads(plain_desc.read_text(encoding="utf-8"))
    moved = {key: (R @ np.array(desc[key]) + t).tolist() for key in ("handle_seat", "working_end")}
    moved |= {key: (R @ np.array(desc[key])).tolist() for key in ("handle_direction", "up", "press_direction")
              if key in desc}
    (tmp_path / "moved").mkdir()
    stl, description = variant(tmp_path / "moved", base=base, **moved)
    mesh = trimesh.load_mesh(stl)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    mesh.apply_transform(T)
    mesh.export(stl, file_type="stl")
    b = load_utensil(stl, description)
    assert np.allclose(b.working_point, a.working_point, atol=1e-9)
    assert np.allclose(b.working_axes, a.working_axes, atol=1e-9)
    if a.press_direction is not None:
        assert np.allclose(b.press_direction, a.press_direction, atol=1e-9)
    # The mesh passes through the STL's single-precision numbers: within a micrometre.
    assert np.allclose(b.com, a.com, atol=1e-6) and np.allclose(b.mesh.bounds, a.mesh.bounds, atol=1e-6)
    assert b.mass_kg == a.mass_kg
