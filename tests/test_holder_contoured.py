"""The band shaped to an uploaded hand: it slides on, keeps its wall and has the parts the holder needs."""

from __future__ import annotations

import re

import manifold3d as m3
import numpy as np
import pytest

from easybite.holder.contoured import NO_PALM_AT_POSITION, TOO_SHARP, build_contoured_band
from easybite.holder.hand_mesh import load_hand
from easybite.holder.settings import holder_settings
from easybite.holder.solid import canonical, part_contacts, reads_back_closed, surface_points, thickness, to_trimesh
from easybite.holder.strap import strap_openings
from easybite.values import ConfigError, load_defaults
from hand_fixtures import HOLLOW_DEPTH, HandFile, bumpy, distance_to, open_wrist, refined, right_hand

S = holder_settings(load_defaults())
ENDS = ("thumb", "little_finger")
X = 35.0


@pytest.fixture(scope="module")
def make_hand(tmp_path_factory):
    folder, kept = tmp_path_factory.mktemp("hands"), {}

    def make(name="plain", **shape):
        if name not in kept:
            kept[name] = load_hand(HandFile(refined(right_hand(**shape))).write(folder, name))
        return kept[name]
    return make


@pytest.fixture(scope="module")
def hand(tmp_path_factory):
    """A scan with an arched back, a hollow palm, a thumb held away, bumps and an open wrist."""
    mesh = open_wrist(bumpy(refined(right_hand(), 3.0)), -55.0)
    return load_hand(HandFile(mesh).write(tmp_path_factory.mktemp("scan")))


@pytest.fixture(scope="module", params=ENDS)
def placed(request, hand):
    return build_contoured_band(hand, request.param, X, S)


def _side(placed) -> float:
    return 1.0 if placed.placement.closed_end == "thumb" else -1.0


def _palm_body(hand, width=S.band_width_mm + 4.0, x=X) -> m3.Manifold:
    """The hand's palm where the band sits: without its thumb."""
    slab = hand.solid ^ m3.Manifold.cube((width, 200.0, 200.0)).translate((x - width / 2, -100.0, -100.0))
    return max(slab.decompose(), key=lambda p: p.volume())


def test_the_band_is_one_closed_solid_in_three_parts(placed):
    assert placed.solid.status() == m3.Error.NoError and len(placed.solid.decompose()) == 1
    assert reads_back_closed(canonical(to_trimesh(part_contacts(placed.solid))))
    assert set(placed.parts) == {"plate", "closed_end", "arm"}
    assert all(len(p.decompose()) == 1 and p.volume() > 500 for p in placed.parts.values())
    assert sum(p.volume() for p in placed.parts.values()) == pytest.approx(placed.solid.volume(), rel=1e-4)


def test_the_parts_lie_round_the_palm(placed):
    side, box = _side(placed), {n: np.array(p.bounding_box()).reshape(2, 3) for n, p in placed.parts.items()}
    assert box["plate"][0, 1] > -12 and box["plate"][1, 1] > HOLLOW_DEPTH                      # over the palm
    assert box["arm"][1, 1] < -5 and box["arm"][0, 1] < -22                                   # over the back
    ends = side * box["closed_end"][:, 2]
    assert ends.min() > 38 and ends.max() == pytest.approx(41 + S.band_clearance_mm + S.band_thickness_mm, abs=0.6)
    free = [min(side * box[n][:, 2]) for n in ("plate", "arm")]
    assert free[0] == pytest.approx(free[1], abs=1e-3) and free[0] == pytest.approx(-41.0, abs=0.6)
    assert (placed.placement.scale, placed.placement.toward_fingers_mm) == (1.0, X)


def test_the_band_is_as_wide_and_as_thick_as_set(placed):
    box = placed.solid.bounding_box()
    assert (box[0], box[3]) == (pytest.approx(X - 12.5, abs=1e-3), pytest.approx(X + 12.5, abs=1e-3))
    points, normals = surface_points(placed.solid, 3000)
    middle = (np.abs(points[:, 0] - X) < 10) & (_side(placed) * points[:, 2] > -35) & (np.abs(normals[:, 0]) < 0.3)
    walls = thickness(placed.solid, points[middle], -normals[middle])
    assert np.percentile(walls, 1) > S.band_thickness_mm - 0.1 and np.median(walls) < S.band_thickness_mm + 0.4


@pytest.mark.parametrize("thick", [2.4, 6.0])
def test_the_settings_shape_the_band(hand, thick):
    settings = holder_settings(load_defaults(), {"holder.band_thickness_mm": thick, "holder.band_width_mm": 32.0,
                                                 "holder.band_clearance_mm": 1.5})
    placed = build_contoured_band(hand, "thumb", 30.0, settings)
    box = placed.solid.bounding_box()
    assert (box[0], box[3]) == (pytest.approx(14.0, abs=1e-3), pytest.approx(46.0, abs=1e-3))
    assert placed.fit.thinnest_mm == pytest.approx(thick, abs=0.5)
    assert placed.fit.gap_mm == pytest.approx(placed.fit.palm_thickness_mm + 3.0, abs=0.01)


def test_the_band_stays_its_clearance_off_the_skin(hand, placed):
    points = surface_points(placed.solid, 4000)[0]
    off = distance_to(_palm_body(hand), points[np.abs(points[:, 0] - X) < 12])
    assert off.min() > S.band_clearance_mm - 0.12
    assert placed.fit.overlap_mm == 0.0


def test_the_palm_slides_out_and_in_without_touching(hand, placed):
    palm, side = _palm_body(hand), _side(placed)
    for shift in np.arange(0.0, 120.5, 1.5):
        assert (placed.solid ^ palm.translate((0.0, 0.0, -side * float(shift)))).volume() <= 1e-3, shift


def test_the_plate_follows_the_palm_from_the_closed_end_and_bridges_its_hollow(hand, placed):
    side = _side(placed)
    inner = [min(h.position[1] for h in placed.solid.ray_cast((X, 3.0 - 6.0, side * z), (X, 40.0, side * z)))
             for z in (30.0, 0.0, -30.0)]
    palm = [max(h.position[1] for h in _palm_body(hand).ray_cast((X, 40.0, side * z), (X, -40.0, side * z)))
            for z in (30.0, 0.0, -30.0)]
    assert inner[1] >= inner[0] - 0.05 and inner[2] >= inner[1] - 0.05          # only ever wider toward the open side
    assert palm[1] < 3.0 < inner[1]                                        # the hollow is under the plate, not in it


def test_the_rims_are_rounded(hand):
    def volume_near_rim(edge):
        s = holder_settings(load_defaults(), {"holder.band_edge_round_mm": edge})
        band = build_contoured_band(hand, "thumb", X, s).solid
        return (band ^ m3.Manifold.cube((0.2, 200, 200)).translate((X - 12.5, -100, -100))).volume()
    sharp, rounded = volume_near_rim(0.01), volume_near_rim(1.0)
    assert 0.4 < rounded / sharp < 0.75                                    # 3.5 mm of wall ends in about 1.5 to 2.5 mm
    assert volume_near_rim(50.0) > 0.05 * sharp                            # more than the wall holds is held back


def test_the_fit_numbers(hand, placed):
    fit = placed.fit
    section, = hand.palm_component_slices([X])
    y0, z0, y1, z1 = section.bounds()
    assert fit.palm_thickness_mm == pytest.approx(y1 - y0) and fit.palm_breadth_mm == pytest.approx(z1 - z0)
    assert fit.gap_mm == pytest.approx(fit.palm_thickness_mm + 2 * S.band_clearance_mm, abs=0.01)
    assert fit.inner_length_mm == pytest.approx(fit.palm_breadth_mm + S.band_clearance_mm, abs=0.6)
    assert fit.thinnest_mm > S.wall_mm


def test_two_strap_openings_fit(placed):
    strap = strap_openings(placed, S, enabled=True)
    assert strap.count == 2 and strap.warning is None
    assert strap.band_width_mm == pytest.approx(S.band_width_mm, abs=0.1)
    cut = placed.solid - strap.openings
    assert len(cut.decompose()) == 1 and cut.volume() == pytest.approx(placed.solid.volume() - 2 * 18 * 3 * 3.5, rel=0.01)


def test_a_thumb_across_the_palm_overlaps_the_band(make_hand):
    placed = build_contoured_band(make_hand("across", thumb="across"), "thumb", X, S)
    assert placed.fit.overlap_mm > 0.5 and len(placed.solid.decompose()) == 1


def test_a_thumb_pressed_on_the_palm_gives_no_band_round_the_thumb(make_hand):
    with pytest.raises(ConfigError) as refused:
        build_contoured_band(make_hand("pressed", thumb="pressed"), "thumb", X, S)
    assert str(refused.value) == TOO_SHARP.format(x=X)


def test_a_thumb_resting_on_the_palms_edge_is_not_taken_for_the_palm(make_hand):
    hand = make_hand("beside", thumb="beside")
    assert hand.palm_breadth_mm == pytest.approx(82.0, abs=2.0)
    toward_little = build_contoured_band(hand, "little_finger", X, S)
    assert toward_little.fit.overlap_mm == 0.0 and toward_little.fit.inner_length_mm < 85
    assert build_contoured_band(hand, "thumb", X, S).fit.overlap_mm > 2.0        # the closed end would go through it


def test_a_left_hand_gets_the_same_band_as_its_mirror_image(tmp_path):
    left = load_hand(HandFile(refined(right_hand()), hand="left").write(tmp_path, "left"))
    right = load_hand(HandFile(refined(right_hand())).write(tmp_path, "right"))
    a, b = (build_contoured_band(h, "thumb", X, S) for h in (left, right))
    assert a.solid.volume() == pytest.approx(b.solid.volume(), rel=2e-3)


@pytest.mark.parametrize("x", [70.0, 130.0, -75.0, 200.0])
def test_a_band_off_the_palm_is_refused(hand, x):
    with pytest.raises(ConfigError) as refused:
        build_contoured_band(hand, "thumb", x, S)
    assert str(refused.value).startswith(NO_PALM_AT_POSITION.format(x=x))
    assert NO_PALM_AT_POSITION.format(x=x) == (f"No continuous palm cross-section at {x:.0f} mm toward the fingers; move "
                                               "the band position onto the palm.")
    low, high = map(float, re.search(r"On this hand it fits from (-?\d+) to (-?\d+) mm\.$", str(refused.value)).groups())
    for fits in (low, high):
        assert len(build_contoured_band(hand, "little_finger", fits, S).solid.decompose()) == 1


def test_an_unknown_closed_end_is_refused(hand):
    with pytest.raises(ConfigError, match="closed end: must be 'thumb' or 'little_finger'"):
        build_contoured_band(hand, "wrist", X, S)


def test_the_same_hand_gives_the_same_band(hand, placed):
    again = build_contoured_band(hand, placed.placement.closed_end, X, S)
    np.testing.assert_array_equal(to_trimesh(again.solid).vertices, to_trimesh(placed.solid).vertices)
    np.testing.assert_array_equal(to_trimesh(again.solid).faces, to_trimesh(placed.solid).faces)
