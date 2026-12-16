import numpy as np
import pytest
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
