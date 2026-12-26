"""Clips: description checks, repair, cut and split into parts."""

from __future__ import annotations

import json
import tomllib
from importlib import resources
from pathlib import Path

import manifold3d as m3
import numpy as np
import pytest

from easybite.holder.clip import PARTS, example_clip, load_clip
from easybite.values import ConfigError

MODELS = Path(__file__).resolve().parent.parent / "models"
MAINTAINER_CLIPS = pytest.mark.skipif(not (MODELS / "hand-support-for-fork-and-spoon.toml").exists(),
                                 reason="the maintainer's clip files are not in this checkout")


def _toml(value) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {_toml(v)}" for k, v in value.items()) + " }"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    return json.dumps(value)


def write_clip(folder: Path, **replace) -> None:
    """The example band's STL and description in ``folder`` as c.stl and c.toml, with some fields replaced."""
    data = resources.files("easybite").joinpath("data/clips")
    (folder / "c.stl").write_bytes(data.joinpath("example-band.stl").read_bytes())
    desc = tomllib.loads(data.joinpath("example-band.toml").read_text(encoding="utf-8"))
    desc.update(replace)
    lines = [f"{k} = {_toml(v)}" for k, v in desc.items() if k != "parts"]
    lines.append("[parts]")
    lines += [f"{k} = {_toml(v)}" for k, v in desc["parts"].items()]
    (folder / "c.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_example_band():
    c = example_clip()
    assert c.hand_length_mm == 183.6 and c.attach == PARTS and len(c.band.decompose()) == 1
    assert set(c.parts) == set(PARTS) and sum(p.volume() for p in c.parts.values()) == pytest.approx(c.band.volume(), rel=1e-6)
    lo, hi = np.array(c.band.bounding_box()[:3]), np.array(c.band.bounding_box()[3:])
    assert lo[1] < -20 and hi[1] > 0 and hi[2] > 0          # arm behind the palm, plate in front, closed end at +z


@MAINTAINER_CLIPS
@pytest.mark.parametrize("name", ["hand-support-for-fork-and-spoon", "hand-support-for-fork-and-spoon-toast"])
def test_maintainer_clips_load(name):
    c = load_clip(MODELS / f"{name}.stl")
    assert len(c.band.decompose()) == 1 and c.band.status() == m3.Error.NoError
    assert set(c.parts) == set(PARTS)
    # no band material is left inside the cut boxes (the toast clip's strap-slot block lies outside its box and stays)
    desc = tomllib.loads((MODELS / f"{name}.toml").read_text(encoding="utf-8"))
    y = np.array(desc["out_of_palm"], float)
    z = np.array(desc["toward_closed_end"], float)
    y, z = y / np.linalg.norm(y), z / np.linalg.norm(z)
    rotation = np.stack([np.cross(y, z), y, z])
    shift = -rotation @ np.array(desc["palm_point"], float)
    matrix = np.hstack([rotation, shift[:, None]])
    for box in desc["cut"]:
        lo, hi = np.array(box["min"], float), np.array(box["max"], float)
        cube = m3.Manifold.cube(tuple(hi - lo)).translate(tuple(lo)).transform(matrix)
        assert (c.band ^ cube).volume() == pytest.approx(0.0, abs=1e-6)


def test_clip_in_other_axes_and_units_loads_into_the_clip_frame(tmp_path):
    """The example band written with its axes permuted (file x = clip y, y = clip z, z = clip x), in cm, off the origin."""
    import trimesh
    example = example_clip()
    offset = np.array([5.0, 6.0, 7.0])                                    # cm, where the palm point lies in the file
    to_file = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)           # clip (x, y, z) -> file (x, y, z) = (y, z, x)
    data = resources.files("easybite").joinpath("data/clips")
    mesh = trimesh.load_mesh(data.joinpath("example-band.stl").as_posix(), file_type="stl")
    mesh = trimesh.Trimesh((np.asarray(mesh.vertices) @ to_file.T) / 10.0 + offset, mesh.faces, process=False)
    mesh.export(tmp_path / "c.stl")
    desc = tomllib.loads(data.joinpath("example-band.toml").read_text(encoding="utf-8"))
    parts = {k: {"min": (to_file @ np.array(b["min"], float) / 10 + offset).tolist(),
                 "max": (to_file @ np.array(b["max"], float) / 10 + offset).tolist()} for k, b in desc["parts"].items()}
    for box in parts.values():                                             # a permutation keeps min below max
        assert all(lo < hi for lo, hi in zip(box["min"], box["max"]))
    (tmp_path / "c.toml").write_text("\n".join([
        'units = "cm"', "hand_length = 18.36", f"palm_point = {_toml(offset.tolist())}", "out_of_palm = [1, 0, 0]",
        "toward_closed_end = [0, 1, 0]", "cut = []", 'attach = ["plate", "arm"]', "[parts]",
        *[f"{k} = {_toml(v)}" for k, v in parts.items()]]) + "\n", encoding="utf-8")
    c = load_clip(tmp_path / "c.stl")
    assert c.hand_length_mm == pytest.approx(183.6) and c.attach == ("plate", "arm")
    assert c.band.volume() == pytest.approx(example.band.volume(), rel=1e-4)
    assert np.allclose(c.band.bounding_box(), example.band.bounding_box(), atol=1e-3)
    assert (c.band ^ example.band).volume() == pytest.approx(example.band.volume(), rel=1e-3)   # the same shape, in place
    assert {k: p.volume() for k, p in c.parts.items()} == pytest.approx({k: p.volume() for k, p in example.parts.items()}, rel=1e-3)


def test_cut_removing_everything_is_refused(tmp_path):
    write_clip(tmp_path, cut=[{"min": [-100] * 3, "max": [100] * 3}])
    with pytest.raises(ConfigError, match="cut: removes the whole clip"):
        load_clip(tmp_path / "c.stl")


def test_cut_removing_nothing_is_refused(tmp_path):
    write_clip(tmp_path, cut=[{"min": [500] * 3, "max": [600] * 3}])
    with pytest.raises(ConfigError, match="cut: removes nothing"):
        load_clip(tmp_path / "c.stl")


def test_cut_removes_the_boxes_and_parts_still_add_up(tmp_path):
    whole = example_clip().band.volume()
    write_clip(tmp_path, cut=[{"min": [-100, -100, 51.5], "max": [100, 100, 100]}])     # the top of the closed end
    c = load_clip(tmp_path / "c.stl")
    assert c.band.volume() < whole and sum(p.volume() for p in c.parts.values()) == pytest.approx(c.band.volume(), rel=1e-3)


def test_directions_must_be_perpendicular(tmp_path):
    write_clip(tmp_path, out_of_palm=[0, 1, 1])      # 45° from toward_closed_end = [0, 0, 1]
    with pytest.raises(ConfigError, match="out_of_palm .* toward_closed_end"):
        load_clip(tmp_path / "c.stl")


def test_units_sanity(tmp_path):
    write_clip(tmp_path, units="m")
    with pytest.raises(ConfigError, match='units = "m" makes the clip'):
        load_clip(tmp_path / "c.stl")


def test_unknown_attach_part(tmp_path):
    write_clip(tmp_path, attach=["strap"])
    with pytest.raises(ConfigError, match="attach: unknown part 'strap'"):
        load_clip(tmp_path / "c.stl")


def test_parts_that_overlap_or_miss_band_are_refused(tmp_path):
    parts = {"plate": {"min": [-20, -12, -50], "max": [20, 10, 39]},
             "closed_end": {"min": [-20, -40, 30], "max": [20, 10, 70]},                 # overlaps the plate
             "arm": {"min": [-20, -40, -50], "max": [20, -12, 39]}}
    write_clip(tmp_path, parts=parts)
    with pytest.raises(ConfigError, match=r"parts: the boxes leave \d+ mm³ of the band in no part or in two"):
        load_clip(tmp_path / "c.stl")


@pytest.mark.parametrize("field, value, message", [
    ("hand_length", -1, "hand_length: must be greater than zero"),
    ("palm_point", [1, 2], "palm_point: must be three finite numbers"),
    ("toward_closed_end", [0, 0, 0], "toward_closed_end: must not be"),
    ("units", "yard", "units: must be one of"),
    ("cut", "all", "cut: must be a list"),
    ("cut", [{"min": [0, 0, 0], "max": [0, 5, 5]}], "cut: box 1 has min not below max"),
    ("attach", [], "attach: must name at least one part"),
    ("parts", {"plate": {"min": [0, 0, 0], "max": [1, 1, 1]}}, "parts: missing"),
])
def test_description_errors_name_the_field(tmp_path, field, value, message):
    write_clip(tmp_path, **{field: value})
    with pytest.raises(ConfigError, match=message):
        load_clip(tmp_path / "c.stl")


def test_unexpected_field_and_missing_files(tmp_path):
    write_clip(tmp_path, colour="red")
    with pytest.raises(ConfigError, match="unexpected fields"):
        load_clip(tmp_path / "c.stl")
    with pytest.raises(ConfigError, match="not found"):
        load_clip(tmp_path / "nothing.stl")
