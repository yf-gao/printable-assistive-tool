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
from easybite.holder.strap import STRAP_TOO_NARROW, STRAP_TOO_SHORT, strap_openings
from easybite.values import ConfigError, load_defaults

S = holder_settings(load_defaults())
MODELS = Path(__file__).resolve().parent.parent / "models"
PLAIN_CLIP = MODELS / "hand-support-for-fork-and-spoon.stl"
OWNER_CLIPS = pytest.mark.skipif(not (MODELS / "hand-support-for-fork-and-spoon.toml").exists(),
                                 reason="the owner's clip files are not in this checkout")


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


def _chamfer_free_ends(stl: Path, leg_mm: float = 7.0) -> None:
    """Cut a 45° chamfer ``leg_mm`` long off each corner of the plate's and the arm's free ends (z = -39.22)."""
    band = to_manifold(trimesh.load_mesh(stl, file_type="stl"))
    side = leg_mm * np.sqrt(2.0)
    for x in (-12.5, 12.5):
        prism = m3.Manifold.cube((side, 40.0, side), center=True).rotate((0.0, 45.0, 0.0))
        band = band - prism.translate((x, -11.5, -39.22))
    assert len(band.decompose()) == 1
    to_trimesh(band).export(stl)


def strap_clip(tmp_path, plain: bool = False, chamfered: bool = False, **fields) -> Path:
    """The example band copied to ``tmp_path`` as c.stl and c.toml with description fields replaced (None removes one).

    The example band has a strap slot through each free end; ``plain=True`` fills them so the clip has no openings.
    ``chamfered=True`` (with ``plain``) also cuts 7 mm chamfers off the free ends' corners, so that the band is narrower
    near its free ends than its 25 mm.
    """
    data = resources.files("easybite").joinpath("data/clips")
    if plain:
        _plain_example_stl(tmp_path / "c.stl")
        if chamfered:
            _chamfer_free_ends(tmp_path / "c.stl")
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
    assert (s.strap_opening_length_mm, s.strap_opening_width_mm, s.strap_opening_inset_mm, s.strap_room_mm) == (18, 3, 10.5, 4)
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
    for piece, part, other in zip(pieces, ("arm", "plate"), ("plate", "arm")):
        lo, hi = np.array(piece.bounding_box()[:3]), np.array(piece.bounding_box()[3:])
        assert hi[0] - lo[0] == pytest.approx(18, abs=0.05) and hi[2] - lo[2] == pytest.approx(3, abs=0.05)
        # straight through its own part, 1 mm past each face, and through no other part
        pb = (band.parts[part] ^ piece).bounding_box()
        assert lo[1] == pytest.approx(pb[1] - 1, abs=1e-6) and hi[1] == pytest.approx(pb[4] + 1, abs=1e-6)
        assert (piece ^ band.parts[other]).is_empty() and (piece ^ band.parts["closed_end"]).is_empty()
        free = band_free_end_z(band.parts[part], side)
        assert abs((lo[2] + hi[2]) / 2 - free) == pytest.approx(S.strap_opening_inset_mm, abs=0.05)
        # toward the closed end from the free end
        assert ((lo[2] + hi[2]) / 2 - free) * (1 if side == "thumb" else -1) > 0
        # the room holds the opening's footprint, 4 mm past each face of its part
        footprint = m3.Manifold.cube((hi[0] - lo[0], pb[4] - pb[1] + 16, hi[2] - lo[2])).translate((lo[0], pb[1] - 8, lo[2]))
        room = (o.room ^ footprint).bounding_box()
        assert room[1] == pytest.approx(pb[1] - 4, abs=0.05) and room[4] == pytest.approx(pb[4] + 4, abs=0.05)
    assert o.room.volume() > o.openings.volume()


def test_disabled_gives_none(sim):
    o = strap_openings(place_band(example_clip(), BandPlacement(1.0), sim, S), S, enabled=False)
    assert o.count == 0 and o.openings.is_empty() and o.room.is_empty() and not o.too_narrow


def test_too_narrow(sim):
    o = strap_openings(place_band(example_clip(), BandPlacement(0.6), sim, S), S, enabled=True)
    assert o.too_narrow and o.count == 0 and o.band_width_mm == pytest.approx(15.0, abs=0.1)
    assert o.openings.is_empty() and o.room.is_empty()
    assert STRAP_TOO_NARROW.format(w=o.band_width_mm) == "The band is too narrow for the strap openings (15.0 mm wide); none were cut."


def side_walls(part: m3.Manifold, opening: m3.Manifold) -> list[float]:
    """The band beside an opening (mm), each side, at the opening's two ends and its centre along the band.

    As the final review measured it: the part, less the opening, cut across at each z; the material each side of the
    slot is the width in x of the piece of the cross-section on that side.
    """
    lo, hi = opening.bounding_box()[2], opening.bounding_box()[5]
    walls = []
    for z in (lo + 0.025, (lo + hi) / 2, hi - 0.025):
        pieces = sorted((part - opening).slice(z).decompose(), key=lambda c: c.bounds()[0])
        assert len(pieces) == 2, f"the opening does not cut the part in two across at z = {z:.2f}"
        walls += [p.bounds()[2] - p.bounds()[0] for p in pieces]
    return walls


@OWNER_CLIPS
@pytest.mark.parametrize("side", ["thumb", "little_finger"])
def test_walls_beside_the_openings_on_the_plain_clip(sim, side):
    """The plain clip's free ends are rounded: the openings sit where the part is wide enough, centred on it."""
    band = place_band(load_clip(PLAIN_CLIP), BandPlacement(1.0, side), sim, S)
    o = strap_openings(band, S, enabled=True)
    assert o.count == 2 and not o.too_narrow
    for part in ("plate", "arm"):
        opening = [p for p in o.openings.decompose() if (p ^ band.parts[part]).volume() > 1.0]
        assert len(opening) == 1
        walls = side_walls(band.parts[part], opening[0])
        assert min(walls) >= S.wall_mm, f"{part}: walls {np.round(walls, 2)}"
        # centred on the part where it is cut: the two walls at the centre are equal
        assert walls[2] == pytest.approx(walls[3], abs=0.05)


@pytest.mark.parametrize("side", ["thumb", "little_finger"])
def test_a_part_too_narrow_where_its_opening_would_be_gets_none(tmp_path, sim, side):
    """The band is 25 mm wide, but chamfered near its free ends: no opening, and the warning names the width there."""
    s = holder_settings(load_defaults(), {"holder.strap_opening_inset_mm": 6.0})
    band = place_band(load_clip(strap_clip(tmp_path, plain=True, chamfered=True)), BandPlacement(1.0, side), sim, s)
    assert band.solid.bounding_box()[3] - band.solid.bounding_box()[0] == pytest.approx(25.0, abs=0.01)
    o = strap_openings(band, s, enabled=True)
    assert o.too_narrow and o.count == 0 and o.openings.is_empty() and o.room.is_empty()
    assert o.band_width_mm < s.strap_opening_length_mm + 2 * s.wall_mm
    # at the default inset the chamfers are behind the openings, and the walls are the band's own
    o = strap_openings(band, S, enabled=True)
    assert o.count == 2 and not o.too_narrow


def test_the_strap_path_runs_past_the_free_end_on_the_outer_side(tmp_path, sim):
    """The room holds each opening's footprint and a channel on the part's outer side from it past the free end."""
    band = place_band(load_clip(strap_clip(tmp_path, plain=True)), BandPlacement(1.0), sim, S)
    o = strap_openings(band, S, enabled=True)
    for part, outward in (("plate", 1.0), ("arm", -1.0)):
        pb = band.parts[part].bounding_box()
        outer = pb[4] if outward > 0 else pb[1]
        free = pb[2]
        # a point 2.5 mm above the outer face, over the band's middle, between the opening and the free end
        for z in (free + 1.0, free + S.strap_opening_inset_mm, free - 1.0):
            point = np.array([[35.0, outer + outward * 2.5, z]])
            assert o.room.winding_number(point)[0] != 0, (part, z)
        # but not 3.5 mm above it, beside the opening
        assert o.room.winding_number(np.array([[35.0, outer + outward * 3.5, free + 2.0]]))[0] == 0


def test_a_part_too_short_for_its_opening(sim):
    """An opening past a part's far end: no openings, and the warning names the part, not a width of 0.0 mm."""
    s = holder_settings(load_defaults(), {"holder.strap_opening_inset_mm": 200.0})
    o = strap_openings(place_band(example_clip(), BandPlacement(1.0), sim, S), s, enabled=True)
    assert o.too_narrow and o.count == 0 and o.room.is_empty()
    assert o.warning == STRAP_TOO_SHORT.format(part="plate") == "The band's plate is too short for the strap openings; none were cut."
    o = strap_openings(place_band(example_clip(), BandPlacement(0.6), sim, S), S, enabled=True)
    assert o.warning == "The band is too narrow for the strap openings (15.0 mm wide); none were cut."
