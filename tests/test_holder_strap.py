"""The strap openings: two slots near the free ends of the plate and the arm."""

from __future__ import annotations

import tomllib
from importlib import resources
from pathlib import Path

import manifold3d as m3
import numpy as np
import pytest
import trimesh

from easybite.evaluate import RunConfig, build
from easybite.holder.band import BandPlacement, place_band
from easybite.holder.clip import example_clip, load_clip
from easybite.holder.settings import holder_settings
from easybite.holder.solid import to_manifold, to_trimesh
from easybite.holder.strap import STRAP_TOO_NARROW, strap_openings
from easybite.values import ConfigError, load_defaults

S = holder_settings(load_defaults())


@pytest.fixture(scope="module")
def sim():
    return build(RunConfig())


def _toml(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml(x)}" for k, x in v.items()) + " }"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml(x) for x in v) + "]"
    return repr(v)


def _plain_example_stl(dest: Path) -> None:
    """The example band's STL with its own two strap slots filled in, written to ``dest``."""
    data = resources.files("easybite").joinpath("data/clips")
    with resources.as_file(data.joinpath("example-band.stl")) as stl:
        band = to_manifold(trimesh.load_mesh(stl, file_type="stl"))
    for y0, y1 in ((0.0, 3.5), (-26.5, -24.0)):              # tools/make_example_band.py: 18 x 3 slots, 8 mm from the ends
        band = band + m3.Manifold.cube((18.0, y1 - y0, 3.0)).translate((-9.0, y0, -39.0 + 8.0 - 1.5))
    assert len(band.decompose()) == 1
    to_trimesh(band).export(dest)


def strap_clip(tmp_path, plain: bool = False, **fields) -> Path:
    """The example band copied to ``tmp_path`` as c.stl and c.toml with description fields replaced (None removes one).

    The example band has a strap slot through each free end; ``plain=True`` fills them so the clip has no openings.
    """
    data = resources.files("easybite").joinpath("data/clips")
    if plain:
        _plain_example_stl(tmp_path / "c.stl")
    else:
        (tmp_path / "c.stl").write_bytes(data.joinpath("example-band.stl").read_bytes())
    desc = tomllib.loads(data.joinpath("example-band.toml").read_text(encoding="utf-8"))
    for key, value in fields.items():
        if value is None:
            desc.pop(key, None)
        else:
            desc[key] = value
    lines = [f"{k} = {_toml(v)}" for k, v in desc.items() if k != "parts"]
    lines.append("[parts]")
    lines += [f"{k} = {_toml(v)}" for k, v in desc["parts"].items()]
    (tmp_path / "c.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path / "c.stl"


def band_free_end_z(part, side: str) -> float:
    """The z of a part's free end: its smallest z with the closed end toward +z (thumb), else its largest."""
    box = part.bounding_box()
    return box[2] if side == "thumb" else box[5]


def test_settings_and_description_default(tmp_path):
    s = holder_settings(load_defaults())
    assert (s.strap_opening_length_mm, s.strap_opening_width_mm, s.strap_opening_inset_mm, s.strap_room_mm) == (18, 3, 6, 4)
    assert example_clip().strap_openings is False
    assert load_clip(strap_clip(tmp_path, strap_openings=None)).strap_openings is True


def test_strap_openings_must_be_a_boolean(tmp_path):
    with pytest.raises(ConfigError, match="strap_openings: must be true or false"):
        load_clip(strap_clip(tmp_path, strap_openings="yes"))
    with pytest.raises(ConfigError, match="strap_openings: must be true or false"):
        load_clip(strap_clip(tmp_path, strap_openings=1))


@pytest.mark.parametrize("side", ["thumb", "little_finger"])
def test_two_openings_near_the_free_ends(tmp_path, sim, side):
    clip = load_clip(strap_clip(tmp_path, plain=True))          # the example band's own slots filled
    band = place_band(clip, BandPlacement(1.0, side), sim, S)
    o = strap_openings(band, S, enabled=True)
    pieces = sorted(o.openings.decompose(), key=lambda p: p.bounding_box()[1])         # arm (lower y) first
    assert o.count == 2 and len(pieces) == 2 and not o.too_narrow
    assert o.band_width_mm == pytest.approx(25.0, abs=0.1)
    for piece, part in zip(pieces, ("arm", "plate")):
        lo, hi = np.array(piece.bounding_box()[:3]), np.array(piece.bounding_box()[3:])
        assert hi[0] - lo[0] == pytest.approx(18, abs=0.05) and hi[2] - lo[2] == pytest.approx(3, abs=0.05)
        assert (piece - band.parts[part]).volume() < 1e-6                              # only through its own part
        free = band_free_end_z(band.parts[part], side)
        assert abs((lo[2] + hi[2]) / 2 - free) == pytest.approx(6, abs=0.05)
        # toward the closed end from the free end
        assert ((lo[2] + hi[2]) / 2 - free) * (1 if side == "thumb" else -1) > 0
    # the room is each opening's footprint, 4 mm deeper each side of its part
    room = o.room.bounding_box()
    assert o.room.volume() > o.openings.volume()
    assert room[1] == pytest.approx(o.openings.bounding_box()[1] - 4, abs=0.05)
    assert room[4] == pytest.approx(o.openings.bounding_box()[4] + 4, abs=0.05)


def test_disabled_gives_none(sim):
    o = strap_openings(place_band(example_clip(), BandPlacement(1.0), sim, S), S, enabled=False)
    assert o.count == 0 and o.openings.is_empty() and o.room.is_empty() and not o.too_narrow


def test_too_narrow(sim):
    o = strap_openings(place_band(example_clip(), BandPlacement(0.6), sim, S), S, enabled=True)
    assert o.too_narrow and o.count == 0 and o.band_width_mm == pytest.approx(15.0, abs=0.1)
    assert o.openings.is_empty() and o.room.is_empty()
    assert STRAP_TOO_NARROW.format(w=o.band_width_mm) == "The band is too narrow for the strap openings (15.0 mm wide); none were cut."
