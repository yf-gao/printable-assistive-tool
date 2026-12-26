"""The band placed on the hand: scale, fit numbers, keep-out."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from easybite.evaluate import RunConfig, build
from easybite.hand import hand_mesh, palm_mesh
from easybite.holder.band import BandPlacement, _Body, check_scale, keep_out, place_band, prefill_scale
from easybite.holder.clip import example_clip, load_clip
from easybite.holder.settings import holder_settings
from easybite.holder.solid import to_manifold, to_trimesh
from easybite.person import Person, body_dims
from easybite.values import ConfigError, load_defaults

D = load_defaults()
S = holder_settings(D)
MODELS = Path(__file__).resolve().parent.parent / "models"
MAINTAINER_CLIPS = pytest.mark.skipif(not (MODELS / "hand-support-for-fork-and-spoon.toml").exists(),
                                 reason="the maintainer's clip files are not in this checkout")


@pytest.fixture(scope="module")
def sim():
    return build(RunConfig())


def mm_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    return trimesh.Trimesh(np.asarray(mesh.vertices) * 1000.0, mesh.faces, process=False)


def test_prefilled_scale_is_one_for_the_default_person():
    assert prefill_scale(example_clip(), body_dims(Person(), D).hand_length) == 1.0
    assert prefill_scale(example_clip(), 0.2) == pytest.approx(round(200 / 183.6, 2))


@pytest.mark.parametrize("bad", [0, -1, 2.5, float("nan"), "1.1", True])
def test_scale_out_of_bounds_is_refused(bad):
    with pytest.raises(ConfigError, match=r"scale factor: must be a number from 0.5 to 2"):
        check_scale(bad, S)


def test_scale_in_bounds_is_returned():
    assert check_scale(1, S) == 1.0 and check_scale(0.5, S) == 0.5 and check_scale(2.0, S) == 2.0


def test_band_sits_on_the_palm(sim):
    b = place_band(example_clip(), BandPlacement(1.0), sim, S)
    lo, hi = np.array(b.solid.bounding_box()[:3]), np.array(b.solid.bounding_box()[3:])
    assert lo[0] == pytest.approx(22.5, abs=0.2) and hi[0] == pytest.approx(47.5, abs=0.2)
    assert b.fit.gap_mm == pytest.approx(24.0, abs=0.1) and b.fit.palm_thickness_mm == pytest.approx(27.5, abs=0.1)
    assert b.fit.overlap_mm > 0                               # a 24 mm gap on a 27.5 mm palm


def _palm_distance(part, sim) -> float:
    """The smallest distance from a vertex of ``part`` to the palm slab's surface, mm (0 when a vertex is on it)."""
    palm = mm_mesh(palm_mesh(sim.hand))
    best = np.inf
    for v in np.asarray(to_trimesh(part).vertices):
        nearest = trimesh.triangles.closest_point(palm.triangles, np.broadcast_to(v, (len(palm.triangles), 3)))
        best = min(best, float(np.linalg.norm(nearest - v, axis=1).min()))
    return best


@pytest.mark.parametrize("side, sign", [("thumb", 1.0), ("little_finger", -1.0)])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_band_touches_the_palm_skin_and_closed_end_rests_on_the_palm_edge(sim, side, sign, scale):
    b = place_band(example_clip(), BandPlacement(scale, side, 30.0), sim, S)
    assert b.fit.palm_breadth_mm == pytest.approx(80.8, abs=0.1)
    assert b.parts["plate"].bounding_box()[1] == pytest.approx(0.0, abs=1e-6)          # plate's inner face on y = 0
    y = -b.fit.palm_thickness_mm / 2
    hit = b.solid.ray_cast((30.0, y, 0.0), (30.0, y, sign * 200.0))[0]
    assert sign * hit.position[2] >= b.fit.palm_breadth_mm / 2 - 1e-6                    # inside of the closed end: at or beyond the edge
    palm = _Body(mm_mesh(palm_mesh(sim.hand)))
    assert palm.depth(b.parts["closed_end"]) <= 0.05 + 1e-9                              # no more than 0.05 mm into the palm slab
    assert _palm_distance(b.parts["closed_end"], sim) <= 0.1                             # and touching it
    lo, hi = np.array(b.solid.bounding_box()[:3]), np.array(b.solid.bounding_box()[3:])
    assert (lo[0] + hi[0]) / 2 == pytest.approx(30.0, abs=0.2)
    assert set(b.parts) == set(example_clip().parts)


def test_scaling_scales_the_gap(sim):
    assert place_band(example_clip(), BandPlacement(1.2), sim, S).fit.gap_mm == pytest.approx(28.8, abs=0.1)


def test_little_finger_side_mirrors_the_closed_end(sim):
    t = place_band(example_clip(), BandPlacement(1.0, "thumb"), sim, S)
    l = place_band(example_clip(), BandPlacement(1.0, "little_finger"), sim, S)
    assert np.array(t.solid.bounding_box())[5] > 40 and np.array(l.solid.bounding_box())[2] < -40


def test_keep_out_contains_the_hand(sim):
    k = keep_out(sim, 2.0)
    hand = to_manifold(mm_mesh(hand_mesh(sim.hand)))
    assert (hand - k).volume() == pytest.approx(0.0, abs=1.0)


def test_keep_out_is_bigger_when_grown_and_reaches_the_forearm(sim):
    small, big = keep_out(sim, 0.0), keep_out(sim, 2.0)
    assert big.volume() > small.volume()
    assert small.bounding_box()[0] < -150           # the forearm runs back from the wrist


@MAINTAINER_CLIPS
@pytest.mark.parametrize("name", ["hand-support-for-fork-and-spoon", "hand-support-for-fork-and-spoon-toast"])
def test_maintainer_clips_place(sim, name):
    clip = load_clip(MODELS / f"{name}.stl")
    b = place_band(clip, BandPlacement(1.0), sim, S)
    assert b.fit.gap_mm > 0 and b.fit.inner_length_mm > 0 and b.fit.thinnest_mm > 0


def test_no_overlap_when_a_square_band_clears_the_palm(sim):
    """A box-shaped band with a 30 mm gap on the 27.5 mm palm: nothing of it is inside the hand.

    (The example band's half-round closed end cuts the palm's corners at any scale, so it cannot show this.)
    """
    import manifold3d as m3
    from easybite.holder.clip import PARTS, Clip

    def box(lo, hi):
        return m3.Manifold.cube(tuple(np.subtract(hi, lo))).translate(tuple(lo))

    parts = {"plate": box((-12.5, 0, -50), (12.5, 3.5, 12)), "closed_end": box((-12.5, -33, 12), (12.5, 3.5, 15)),
             "arm": box((-12.5, -33, -50), (12.5, -30, 12))}
    band = m3.Manifold.batch_boolean(list(parts.values()), m3.OpType.Add)
    b = place_band(Clip("box", band, parts, PARTS, 183.6), BandPlacement(1.0), sim, S)
    assert b.fit.gap_mm == pytest.approx(30.0, abs=0.1) and b.fit.gap_mm > b.fit.palm_thickness_mm
    assert b.fit.overlap_mm == pytest.approx(0.0, abs=1e-3)


def test_overlap_depth_is_the_distance_to_the_skin(sim):
    """A 4 mm cube in the middle of the palm, its deepest corner 6 mm below the palm skin (y = 0)."""
    from easybite.holder.band import _overlap
    import manifold3d as m3
    cube = m3.Manifold.cube((4.0, 4.0, 4.0)).translate((-2.0, -6.0, -2.0))        # y from -6 to -2
    assert _overlap(cube, sim) == pytest.approx(6.0, abs=1e-3)
    clear = m3.Manifold.cube((4.0, 4.0, 4.0)).translate((-2.0, 1.0, -2.0))        # wholly off the skin
    assert _overlap(clear, sim) == 0.0


def test_example_band_overlap_follows_the_gap(sim):
    """Gap 24 mm on a 27.5 mm palm: the arm is in the hand. Gap 31.2 mm: nothing of the band is, once it is
    clear of the thumb (the default 35 mm toward the fingers; at 25 mm the thumb's metacarpal passes through the band's far side)."""
    assert place_band(example_clip(), BandPlacement(1.0), sim, S).fit.overlap_mm > 1.0
    clear = place_band(example_clip(), BandPlacement(1.3), sim, S)
    assert clear.fit.gap_mm > clear.fit.palm_thickness_mm
    assert clear.fit.overlap_mm < 0.1
    assert place_band(example_clip(), BandPlacement(1.3, "thumb", 25.0), sim, S).fit.overlap_mm > 1.0   # the thumb


def test_the_closed_end_is_moved_off_the_palm_edge(sim):
    """The half-round closed end cuts the palm's corners where it first touches the edge: it is moved out of them."""
    b = place_band(example_clip(), BandPlacement(1.0, "little_finger", 30.0), sim, S)
    y = -b.fit.palm_thickness_mm / 2
    hit = b.solid.ray_cast((30.0, y, 0.0), (30.0, y, -200.0))[0]
    assert -hit.position[2] > b.fit.palm_breadth_mm / 2 + 1.0
