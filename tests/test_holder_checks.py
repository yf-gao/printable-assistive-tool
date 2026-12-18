"""The checks at the pose, measured on simple shapes whose answers are known, and the warnings' sentences."""

from __future__ import annotations

import manifold3d as m3
import numpy as np
import pytest

from easybite.holder.band import BandFit
from easybite.holder.checks import (
    BAND_OVERLAPS, BAND_THIN, LONG_BRIDGE, ON_THE_ARM, ON_THE_ARM_MOVES, SCREW_TOWARD_HAND, band_cut,
    bridge_narrowest, depth_into, pocket_wall, warnings)


def _fit(thinnest: float = 2.5, overlap: float = 0.0) -> BandFit:
    return BandFit(gap_mm=24.0, palm_thickness_mm=27.0, inner_length_mm=90.0, palm_breadth_mm=80.0,
                   overlap_mm=overlap, thinnest_mm=thinnest)


def _box(lo, hi) -> m3.Manifold:
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    return m3.Manifold.cube((hi - lo).tolist()).translate(lo.tolist())


def test_warnings_in_order_with_their_numbers():
    w = warnings(_fit(thinnest=1.96, overlap=5.94), 2.4, 3.0, 40.0, 41.6, ("plate", "arm"), "toward the hand")
    assert w == (
        "The band is 2.0 mm thick in places after scaling; 2.4 mm is the minimum wall.",
        "The band overlaps the model hand by 5.9 mm: a real clip would spring open by about that much. Raising the "
        "scale factor removes it.",
        "The pocket is fused to the clip's springy arm: the clip will open less easily, and a strap is recommended. "
        "The utensil may sit up to 5.9 mm from the scored pose, because the arm springs open by that much on the hand.",
        "The handle seat is 42 mm from the band: a long bridge twists the clip harder on the hand.",
        "The screw is on the handle's side toward the hand, because there was no room on the other side.",
    )
    assert w[0] == BAND_THIN.format(t=1.96, wall=2.4) and w[1] == BAND_OVERLAPS.format(o=5.94)
    assert w[2] == ON_THE_ARM + ON_THE_ARM_MOVES.format(o=5.94)
    assert w[3] == LONG_BRIDGE.format(d=41.6) and w[4] == SCREW_TOWARD_HAND


def test_no_warnings_below_the_limits():
    assert warnings(_fit(thinnest=2.4, overlap=3.0), 2.4, 3.0, 40.0, 40.0, ("plate",), "away from the hand") == ()
    # numbers that do not exist give no warning
    assert warnings(_fit(), 2.4, 3.0, 40.0, None, (), None) == ()


def test_arm_without_overlap_says_nothing_of_moving():
    assert warnings(_fit(overlap=0.0), 2.4, 3.0, 40.0, 10.0, ("arm",), "away from the hand") == (ON_THE_ARM,)


def test_depth_into():
    obstacle = _box([0, 0, 0], [10, 10, 10])
    # a wide face 3 mm in: the depth is at the face's middle, not at a vertex
    assert depth_into(obstacle, _box([7, -5, -5], [20, 15, 15])) == pytest.approx(3.0, abs=0.05)
    assert depth_into(obstacle, _box([7, 2, 2], [20, 8, 8])) == pytest.approx(3.0, abs=0.05)
    assert depth_into(obstacle, _box([11, 2, 2], [20, 8, 8])) == 0.0


def test_band_cut_in_two():
    band = _box([0, 0, 0], [40, 10, 3])
    assert band_cut(band, _box([18, -1, -1], [22, 11, 4])).in_two


def test_band_cut_leaves_a_floor():
    band = _box([0, 0, 0], [40, 10, 3])
    cut = band_cut(band, _box([18, -1, 1.8], [22, 11, 4]))         # a channel 1.2 mm deep
    assert not cut.in_two and cut.thinnest_mm == pytest.approx(1.8, abs=1e-6)


def test_band_not_cut():
    band = _box([0, 0, 0], [40, 10, 3])
    assert band_cut(band, _box([50, 0, 0], [60, 10, 3])).thinnest_mm is None


def test_bridge_narrowest_is_the_rods_section():
    block, band = _box([0, -5, -5], [10, 5, 5]), _box([30, -20, -20], [34, 20, 20])
    rod = _box([5, -2, -3], [31, 2, 3])                             # 4 × 6 = 24 mm²
    solid = block + band + rod
    assert bridge_narrowest(solid, block, band, np.array([5.0, 0, 0]), np.array([30.0, 0, 0])) == \
        pytest.approx(24.0, rel=1e-6)


def test_bridge_on_the_band_passes():
    block, band = _box([0, -5, -5], [10, 5, 5]), _box([8, -20, -20], [12, 20, 20])
    assert bridge_narrowest(block + band, block, band, np.array([5.0, 0, 0]), np.array([8.0, 0, 0])) is None


def _pocket(wall_below: float):
    """A square way in along x (utensil frame = palm frame), its walls 2.4 mm but ``wall_below`` underneath."""
    way_in = _box([0, -2, -5], [100, 2, 5])
    block = _box([-2.4, -2 - wall_below, -7.4], [50, 4.4, 7.4])
    return block - way_in, way_in


def test_pocket_wall_thin_near_the_hand():
    solid, way_in = _pocket(1.0)
    near_hand = _box([-50, -40, -50], [150, -2.5, 50])               # the hand grown: it reaches the thin wall
    t = pocket_wall(solid, way_in, np.eye(4), 50.0, np.array([25.0, 2.0, 0.0]), np.array([0.0, 1.0, 0.0]),
                    10.0, 2.4, lambda: near_hand)
    assert t == pytest.approx(1.0, abs=1e-6)


def test_pocket_wall_thin_far_from_the_hand_passes():
    solid, way_in = _pocket(1.0)
    far = _box([-50, -80, -50], [150, -60, 50])
    assert pocket_wall(solid, way_in, np.eye(4), 50.0, np.array([25.0, 2.0, 0.0]), np.array([0.0, 1.0, 0.0]),
                       10.0, 2.4, lambda: far) is None


def test_pocket_wall_full_passes():
    solid, way_in = _pocket(2.4)
    hand = _box([-50, -40, -50], [150, -4.9, 50])
    assert pocket_wall(solid, way_in, np.eye(4), 50.0, np.array([25.0, 2.0, 0.0]), np.array([0.0, 1.0, 0.0]),
                       10.0, 2.4, lambda: hand) is None
