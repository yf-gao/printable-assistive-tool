"""An uploaded hand: read, aligned to the palm frame, closed, scaled, smoothed and grown."""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pytest
import trimesh

from easybite.evaluate import RunConfig, build
from easybite.holder.hand_mesh import (AlignedPalm, HandFrame, align_from_two_points, auto_align_hand, flip_palm,
                                       format_hand_toml, load_hand, load_raw_hand, measure_palm_at_band, palm_axes,
                                       reverse_fingers)
from easybite.holder.settings import holder_settings
from easybite.holder.solid import to_trimesh
from easybite.values import ConfigError, load_defaults
from hand_fixtures import (HOLLOW_DEPTH, WRIST_X, HandFile, bumpy, distance_to, holed, open_wrist, palm_only_sheet, refined,
                           right_hand, with_debris)

S = holder_settings(load_defaults())
BREADTH, THICKNESS = 82.0, 27.2          # the synthetic palm 35 mm toward the fingers


@pytest.fixture(scope="module")
def sim():
    return build(RunConfig())


@pytest.fixture(scope="module")
def scan():
    """A phone scan: 3 mm triangles, 0.3 mm bumps, a ragged open wrist."""
    return open_wrist(bumpy(refined(right_hand(), 3.0)), -55.0)


@pytest.fixture(scope="module")
def loaded(tmp_path_factory, scan):
    return load_hand(HandFile(scan).write(tmp_path_factory.mktemp("hands")))


def _angle(a, b) -> float:
    a, b = np.asarray(a) / np.linalg.norm(a), np.asarray(b) / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


# --- reading and closing -----------------------------------------------------------------------------

@pytest.mark.parametrize("suffix", [".stl", ".obj", ".glb"])
def test_each_format_becomes_one_closed_hand_in_the_palm_frame(tmp_path, scan, suffix):
    hand = load_hand(HandFile(scan).write(tmp_path, suffix=suffix))
    assert len(hand.solid.decompose()) == 1 and hand.mesh_mm.is_watertight and hand.solid.volume() > 200_000
    assert (hand.name, hand.hand, hand.units) == ("my-hand", "right", "mm")
    assert hand.palm_breadth_mm == pytest.approx(BREADTH, abs=1.0)
    assert hand.palm_thickness_mm == pytest.approx(THICKNESS, abs=1.0)
    assert hand.thickness_scale_ratio == 1.0
    box = hand.solid.bounding_box()
    assert box[3] == pytest.approx(right_hand().bounding_box()[3], abs=1.0)          # the fingertips, along +x


def test_the_hand_is_the_scanned_shape_without_its_bumps(loaded):
    points = trimesh.sample.sample_surface(to_trimesh(right_hand().trim_by_plane((1.0, 0.0, 0.0), -45.0)), 1500, seed=1)[0]
    points = points[points[:, 0] > -40.0]
    off = np.abs(distance_to(loaded.solid, points))
    assert np.percentile(off, 90) < 0.35 and off.max() < 3.0           # the creases between the fingers fill a little
    # the noise is gone: neighbouring faces of the flat back of the hand point the same way
    mesh = loaded.mesh_mm
    c, n = mesh.triangles_center, mesh.face_normals
    back = (np.abs(c[:, 2]) < 25) & (c[:, 0] > 5) & (c[:, 0] < 40) & (n[:, 1] < -0.5)
    assert np.percentile([_angle(v, [0, -1, 0]) for v in n[back]], 90) < 8.0


def test_an_open_wrist_is_closed_with_a_flat_cut_and_said(loaded):
    assert loaded.wrist_x_mm == pytest.approx(-55.0, abs=3.0)
    notice, = [w for w in loaded.warnings if "wrist" in w]
    assert "open" in notice and "flat cut" in notice
    mesh = loaded.mesh_mm
    end = mesh.triangles_center[:, 0] < loaded.wrist_x_mm + 0.3
    assert mesh.area_faces[end].sum() > 500 and np.all(mesh.face_normals[end][:, 0] < -0.8)


def test_a_closed_mesh_is_not_cut(tmp_path):
    hand = load_hand(HandFile(refined(right_hand())).write(tmp_path))
    assert hand.warnings == () and hand.wrist_x_mm == pytest.approx(WRIST_X, abs=0.3)


def test_a_cut_into_the_palm_is_warned_about(tmp_path):
    hand = load_hand(HandFile(open_wrist(refined(right_hand()), -12.0)).write(tmp_path))
    assert any("reaches into the palm" in w for w in hand.warnings)


@pytest.mark.parametrize(("x", "across", "wrist"), [(-25.0, 14.0, False), (-20.0, 28.0, False), (-45.0, 20.0, False),
                                                    (-20.0, 28.0, True)])
def test_a_hole_in_the_back_of_the_hand_is_filled_not_taken_for_the_wrist(tmp_path, x, across, wrist):
    whole = refined(right_hand(), 2.0)
    mesh = holed(open_wrist(whole, -55.0) if wrist else whole, (x, -23.0, 0.0), across)
    assert len(mesh.faces) < len(whole.faces) - 20
    hand = load_hand(HandFile(mesh).write(tmp_path))
    end = -51.0 if wrist else WRIST_X
    assert hand.wrist_x_mm == pytest.approx(end, abs=5.0 if wrist else 0.5)              # the heel of the palm is there
    assert hand.solid.winding_number(np.array([[22.0, -4.0, 68.0]]))[0] != 0             # and the thumb
    assert any("wrist" in w for w in hand.warnings) == wrist
    if across > 20:
        said, = [re.search(r"A hole about (\d+) mm across", w) for w in hand.warnings if "hole" in w]
        assert int(said[1]) == pytest.approx(across, abs=4)


def test_an_opening_that_would_cost_the_thumb_is_refused(tmp_path):
    # the scan ends in the middle of the palm: the thumb beside it would come loose
    with pytest.raises(ConfigError, match="cut off .* thumb"):
        load_hand(HandFile(open_wrist(refined(right_hand(), 2.0), -5.0)).write(tmp_path))


def test_a_small_hole_is_filled_without_a_word(tmp_path):
    mesh = refined(right_hand())
    hole = np.linalg.norm(mesh.triangles_center - [0.0, -18.0, 10.0], axis=1) < 6.0
    assert hole.sum() > 3
    hand = load_hand(HandFile(trimesh.Trimesh(mesh.vertices, mesh.faces[~hole], process=True)).write(tmp_path))
    assert hand.warnings == () and hand.mesh_mm.is_watertight
    assert hand.palm_thickness_mm == pytest.approx(THICKNESS, abs=0.5)


def test_an_open_sheet_of_one_side_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="The hand mesh is open and cannot be closed into a solid hand; capture both "
                                          "the palm and the back of the hand."):
        load_hand(HandFile(palm_only_sheet()).write(tmp_path))


def test_a_mesh_with_an_edge_of_four_faces_is_repaired(tmp_path):
    mesh = refined(right_hand())
    a, b = mesh.faces[100][:2]
    tip = len(mesh.vertices)
    fin = mesh.vertices[a] + 3.0 * mesh.face_normals[100]
    faces = np.vstack([mesh.faces, [[a, b, tip], [b, a, tip]]])              # a fin standing on one edge
    hand = load_hand(HandFile(trimesh.Trimesh(np.vstack([mesh.vertices, fin]), faces, process=False)).write(tmp_path))
    assert hand.mesh_mm.is_watertight and hand.palm_breadth_mm == pytest.approx(BREADTH, abs=0.3)


def test_faces_that_run_both_ways_round_are_turned(tmp_path):
    mesh = refined(right_hand())
    faces = np.asarray(mesh.faces).copy()
    faces[::3] = faces[::3, ::-1]
    hand = load_hand(HandFile(trimesh.Trimesh(mesh.vertices, faces, process=False)).write(tmp_path, suffix=".obj"))
    assert hand.mesh_mm.is_watertight and hand.solid.volume() > 200_000


def test_an_inside_out_mesh_is_turned(tmp_path):
    mesh = refined(right_hand())
    hand = load_hand(HandFile(trimesh.Trimesh(mesh.vertices, mesh.faces[:, ::-1], process=False)).write(tmp_path))
    assert hand.solid.volume() > 200_000


def test_loose_pieces_are_dropped_and_large_ones_said(tmp_path):
    small, _ = load_raw_hand(HandFile(with_debris(refined(right_hand()), 3.0)).write(tmp_path, "small"))
    mesh, warnings = load_raw_hand(HandFile(with_debris(refined(right_hand()), 25.0)).write(tmp_path, "large"))
    assert len(small.faces) == len(mesh.faces)
    np.testing.assert_allclose(small.extents, HandFile(refined(right_hand())).file_mesh.extents, atol=1e-3)
    assert load_raw_hand(tmp_path / "small.stl")[1] == ()
    assert len(warnings) == 1 and "Loose pieces" in warnings[0] and "%" in warnings[0]


def test_files_that_are_not_a_hand_mesh_are_refused(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_raw_hand(tmp_path / "none.stl")
    (tmp_path / "hand.ply").write_bytes(b"ply")
    with pytest.raises(ConfigError, match=r"\.stl, \.obj or \.glb"):
        load_raw_hand(tmp_path / "hand.ply")
    (tmp_path / "hand.glb").write_bytes(b"not a glb")
    with pytest.raises(ConfigError, match="could not be read"):
        load_raw_hand(tmp_path / "hand.glb")
    (tmp_path / "hand.obj").write_text("v 0 0 0\n")
    with pytest.raises(ConfigError, match="no triangles|could not be read"):
        load_raw_hand(tmp_path / "hand.obj")


# --- the description ---------------------------------------------------------------------------------

@pytest.mark.parametrize(("fields", "message"), [
    ({"hand": "both"}, "hand: must be 'right' or 'left'"),
    ({"units": "feet"}, "units: must be one of"),
    ({"palm_point": None}, "palm_point: missing"),
    ({"out_of_palm": [0.0, 0.0, 0.0]}, "out_of_palm: must not be"),
    ({"palm_breadth_mm": -3.0}, "palm_breadth_mm: must be"),
    ({"palm_thickness_mm": "thin"}, "palm_thickness_mm: must be"),
    ({"colour": "blue"}, "unexpected fields"),
    ({"palm_point": [0.0, 0.0, 0.0]}, "palm_point: .* from the hand's surface"),
])
def test_a_description_that_cannot_be_used_is_refused(tmp_path, fields, message):
    with pytest.raises(ConfigError, match=message):
        load_hand(HandFile(refined(right_hand(), 8.0)).write(tmp_path, **fields))


def test_a_missing_description_is_refused(tmp_path):
    path = HandFile(refined(right_hand(), 8.0)).write(tmp_path)
    path.with_suffix(".toml").unlink()
    with pytest.raises(ConfigError, match="description file .* not found"):
        load_hand(path)


def test_a_palm_frame_that_does_not_fit_the_hand_is_refused(tmp_path):
    file = HandFile(refined(right_hand(), 8.0))
    with pytest.raises(ConfigError, match="out_of_palm does not point out of the hand surface at palm_point"):
        load_hand(file.write(tmp_path, out_of_palm=-file.out_of_palm))
    with pytest.raises(ConfigError, match="toward_fingers .* 45° of out_of_palm"):
        load_hand(file.write(tmp_path, toward_fingers=file.out_of_palm + 0.5 * file.toward_fingers))


def test_toward_fingers_need_not_be_square_to_the_palm(tmp_path):
    file = HandFile(refined(right_hand()))
    hand = load_hand(file.write(tmp_path, toward_fingers=5 * file.toward_fingers + 2 * file.out_of_palm))
    assert hand.palm_breadth_mm == pytest.approx(BREADTH, abs=0.3)


def test_a_left_hand_is_mirrored_into_the_right_arms_frame(tmp_path):
    right = load_hand(HandFile(refined(right_hand())).write(tmp_path, "right"))
    left = load_hand(HandFile(refined(right_hand()), hand="left").write(tmp_path, "left"))
    assert left.hand == "left" and left.solid.volume() > 200_000
    np.testing.assert_allclose(left.solid.bounding_box(), right.solid.bounding_box(), atol=0.05)
    assert left.solid.bounding_box()[5] > 80                         # the thumb is at +z


def test_the_description_round_trips(tmp_path, scan):
    file = HandFile(scan)
    path = file.write(tmp_path)
    first = load_hand(path)
    frame = HandFrame("right", file.palm_point, file.out_of_palm, file.toward_fingers)
    path.with_suffix(".toml").write_text(format_hand_toml(frame, "mm", 90.0, 28.0))
    second = load_hand(path)
    assert second.palm_breadth_mm == pytest.approx(90.0, abs=1e-3)
    assert second.palm_thickness_mm == pytest.approx(28.0, abs=1e-3)
    path.with_suffix(".toml").write_text(format_hand_toml(frame, "mm"))
    np.testing.assert_allclose(load_hand(path).solid.bounding_box(), first.solid.bounding_box(), atol=1e-3)


# --- scale and thickness -----------------------------------------------------------------------------

def test_file_units_set_the_size(tmp_path):
    hand = load_hand(HandFile(refined(right_hand()), units="m", mm_per_unit=1000.0).write(tmp_path))
    assert hand.palm_breadth_mm == pytest.approx(BREADTH, abs=0.2)
    with pytest.raises(ConfigError, match="palm .* must be 40 to 140 mm; check units or palm_breadth_mm"):
        load_hand(HandFile(refined(right_hand()), units="cm").write(tmp_path))


def test_a_hand_without_units_is_scaled_to_the_measured_palm_breadth(tmp_path):
    file = HandFile(refined(right_hand()), units="unknown", mm_per_unit=97.0)
    hand = load_hand(file.write(tmp_path, palm_breadth_mm=74.0))
    assert hand.palm_breadth_mm == pytest.approx(74.0, abs=1e-3)
    assert hand.palm_thickness_mm == pytest.approx(THICKNESS * 74.0 / BREADTH, abs=0.2)
    section, = hand.palm_component_slices([S.band_toward_fingers_mm])
    assert section.bounds()[3] - section.bounds()[1] == pytest.approx(74.0, abs=0.4)     # the smoothed hand too
    with pytest.raises(ConfigError, match='palm_breadth_mm: .* units = "unknown"'):
        load_hand(file.write(tmp_path))
    with pytest.raises(ConfigError, match="palm_breadth_mm: must be 40 to 140 mm"):
        load_hand(file.write(tmp_path, palm_breadth_mm=8.2))


def test_the_band_position_may_be_past_a_small_palm(tmp_path):
    # a child's 52 mm palm ends about 32 mm toward the fingers: its breadth is measured where the palm ends
    hand = load_hand(HandFile(refined(right_hand()), units="unknown", mm_per_unit=97.0).write(tmp_path, palm_breadth_mm=52.0))
    assert hand.palm_breadth_mm == pytest.approx(52.0, abs=1e-3)
    assert hand.palm_component_slices([S.band_toward_fingers_mm + 5])[0].is_empty()


def test_the_hands_size_does_not_change_with_the_bands_place(tmp_path):
    path = HandFile(refined(right_hand())).write(tmp_path, palm_breadth_mm=85.0)
    moved = replace(S, band_toward_fingers_mm=5.0)                       # nearer the wrist, where the palm is narrower
    plain, other = load_hand(path), load_hand(path, settings=moved)
    assert other.solid.bounding_box() == plain.solid.bounding_box() and other.palm_breadth_mm == plain.palm_breadth_mm


def test_a_measured_thickness_stretches_the_hand_off_the_palms_skin(tmp_path):
    file = HandFile(refined(right_hand()))
    hand = load_hand(file.write(tmp_path, palm_thickness_mm=31.0))
    assert hand.palm_thickness_mm == pytest.approx(31.0, abs=1e-3) and hand.palm_breadth_mm == pytest.approx(BREADTH, abs=0.2)
    assert hand.thickness_scale_ratio == pytest.approx(31.0 / THICKNESS, abs=0.01) and hand.warnings == ()
    skin = [h.position[1] for h in hand.solid.ray_cast((0.0, 5.0, 0.0), (0.0, -5.0, 0.0))]
    assert skin[0] == pytest.approx(0.0, abs=0.25)                         # y = 0 stays on the palm's skin


@pytest.mark.parametrize(("thickness", "said"), [(36.0, "stretched"), (18.0, "compressed")])
def test_a_large_thickness_correction_is_warned_about(tmp_path, thickness, said):
    hand = load_hand(HandFile(refined(right_hand())).write(tmp_path, palm_thickness_mm=thickness))
    warning, = hand.warnings
    pct = re.match(rf"Palm thickness calibration {said} the hand mesh by (\d+)% along the palm normal; check", warning)
    assert int(pct[1]) == pytest.approx(abs(thickness / THICKNESS - 1) * 100, abs=1.0)


def test_an_extreme_thickness_correction_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="palm_thickness_mm: .* 0.5 to 2"):
        load_hand(HandFile(refined(right_hand())).write(tmp_path, palm_thickness_mm=12.0))


def test_the_palm_can_be_measured_before_saving(scan):
    file = HandFile(scan)
    frame = HandFrame("right", file.palm_point, file.out_of_palm, file.toward_fingers)
    breadth, thickness, ratio, warnings = measure_palm_at_band(file.file_mesh, frame, "mm", None, None, S)
    assert (breadth, thickness, ratio) == (pytest.approx(BREADTH, abs=1.0), pytest.approx(THICKNESS, abs=1.0), 1.0)
    assert any("wrist" in w for w in warnings)
    breadth, thickness, ratio, _ = measure_palm_at_band(file.file_mesh, frame, "unknown", 90.0, 30.0, S)
    assert (breadth, thickness) == (pytest.approx(90.0, abs=1e-3), pytest.approx(30.0, abs=1e-3)) and ratio < 1.05


# --- aligning ----------------------------------------------------------------------------------------

def _assert_aligned(frame, file, *, point_mm=14.0, normal_deg=15.0, toward_deg=12.0):
    assert frame.hand == file.hand
    assert _angle(frame.out_of_palm, file.out_of_palm) < normal_deg
    assert _angle(frame.toward_fingers, file.toward_fingers) < toward_deg
    assert abs(frame.out_of_palm @ frame.toward_fingers) < 1e-9 and np.linalg.norm(frame.out_of_palm) == pytest.approx(1)
    assert np.linalg.norm(frame.palm_point - file.palm_point) * file.mm_per_unit < point_mm


@pytest.mark.parametrize("hand", ["right", "left"])
def test_an_aligned_palm_is_measured_and_ringed_without_closing_it_again(scan, hand):
    file = HandFile(scan, hand=hand, units="cm", mm_per_unit=10.0)
    frame = HandFrame(hand, file.palm_point, file.out_of_palm, file.toward_fingers)
    palm = AlignedPalm(file.file_mesh, frame)
    for sizes in (("cm", None, None), ("unknown", 90.0, 30.0)):
        assert palm.measure(*sizes, S) == measure_palm_at_band(file.file_mesh, frame, *sizes, S)
    ring = palm.ring("cm", None)                     # in the file's coordinates, round the palm where the band sits
    assert ring.is_watertight and ring.volume > 0 and ring.euler_number == 0
    at = (ring.vertices - frame.palm_point) @ palm_axes(frame).T * 10.0
    assert at[:, 0].mean() == pytest.approx(S.band_toward_fingers_mm, abs=0.2) and np.ptp(at[:, 0]) < 6
    assert BREADTH < np.ptp(at[:, 2]) < BREADTH + 12 and THICKNESS < np.ptp(at[:, 1]) < THICKNESS + 12


def test_the_ring_is_shown_before_the_size_is_known(scan):
    file = HandFile(scan, units="unknown", mm_per_unit=105.0)
    frame = HandFrame("right", file.palm_point, file.out_of_palm, file.toward_fingers)
    ring = AlignedPalm(file.file_mesh, frame).ring("unknown", None)
    at = (ring.vertices - frame.palm_point) @ palm_axes(frame).T * 105.0
    assert at[:, 0].mean() == pytest.approx(S.band_toward_fingers_mm, abs=3.0)


ALIGNS = {
    "scan": (lambda: open_wrist(bumpy(refined(right_hand(), 3.0)), -55.0), "right"),
    "left": (lambda: refined(right_hand()), "left"),
    "forearm": (lambda: open_wrist(refined(right_hand(forearm=True)), -200.0), "right"),
    "curled": (lambda: refined(right_hand(curl_deg=25.0)), "right"),
    "flat-right": (lambda: refined(right_hand(curl_deg=0.0)), "right"),
    "flat-left": (lambda: refined(right_hand(curl_deg=0.0)), "left"),
    "bent-back": (lambda: refined(right_hand(curl_deg=-4.0)), "right"),
    "folded": (lambda: refined(right_hand(curl_deg=70.0)), "right"),
    "no-thumb": (lambda: refined(right_hand(thumb="none")), "right"),
    "no-little-finger": (lambda: refined(right_hand(missing_fingers=(3,))), "right"),
    "no-index-finger": (lambda: refined(right_hand(missing_fingers=(0,))), "left"),
}


@pytest.mark.parametrize("case", ALIGNS)
def test_a_hand_is_aligned_by_its_shape(case):
    make, hand = ALIGNS[case]
    file = HandFile(make(), hand=hand, mm_per_unit=97.0)
    frame = auto_align_hand(file.file_mesh, hand)
    _assert_aligned(frame, file)


def test_an_aligned_hand_loads(tmp_path, scan):
    file = HandFile(scan)
    path = file.write(tmp_path)
    mesh, _ = load_raw_hand(path)
    path.with_suffix(".toml").write_text(format_hand_toml(auto_align_hand(mesh, "right"), "mm"))
    assert load_hand(path).palm_breadth_mm == pytest.approx(BREADTH, abs=3.0)


def test_flip_palm_moves_to_the_back_of_the_hand(tmp_path):
    file = HandFile(refined(right_hand()))
    frame = HandFrame("right", file.palm_point, file.out_of_palm, file.toward_fingers)
    flipped = flip_palm(file.file_mesh, frame)
    np.testing.assert_allclose(flipped.out_of_palm, -frame.out_of_palm)
    np.testing.assert_allclose(flipped.toward_fingers, frame.toward_fingers)
    back = right_hand().ray_cast((0.0, -100.0, 0.0), (0.0, 100.0, 0.0))[0].position[1]
    assert (flipped.palm_point - frame.palm_point) @ frame.out_of_palm == pytest.approx(back, abs=0.05)
    again = flip_palm(file.file_mesh, flipped)
    np.testing.assert_allclose(again.palm_point, frame.palm_point, atol=0.05)
    path = file.write(tmp_path)
    path.with_suffix(".toml").write_text(format_hand_toml(flipped, "mm"))
    assert load_hand(path).palm_thickness_mm == pytest.approx(THICKNESS, abs=0.5)       # its normal check passes too


def test_reverse_fingers_turns_only_the_direction(scan):
    file = HandFile(scan)
    frame = HandFrame("right", file.palm_point, file.out_of_palm, file.toward_fingers)
    back = reverse_fingers(file.file_mesh, frame)
    np.testing.assert_allclose(back.toward_fingers, -frame.toward_fingers)
    np.testing.assert_allclose(back.out_of_palm, frame.out_of_palm)
    np.testing.assert_allclose(back.palm_point, frame.palm_point)


@pytest.mark.parametrize("hand", ["right", "left"])
def test_two_points_set_the_palm_frame(hand):
    file = HandFile(refined(right_hand(hollow=False)), hand=hand, mm_per_unit=97.0)
    # clicked a little above the skin, and toward a curled fingertip well off the palm's plane
    frame = align_from_two_points(file.file_mesh, file._to_file([2.0, 0.6, 1.0]), file._to_file([120.0, 25.0, 3.0]), hand)
    _assert_aligned(frame, file, point_mm=3.0, normal_deg=3.0, toward_deg=3.0)


@pytest.mark.parametrize("forearm", [False, True])
@pytest.mark.parametrize("aside", [15.0, -15.0, 20.0])
def test_a_click_beside_the_hollows_middle_hardly_tilts_the_palm(aside, forearm):
    # the skin slopes there, and a palm frame tilted 10 degrees reads a 28 mm thick palm as 40
    file = HandFile(refined(right_hand(forearm=forearm), 3.0))
    frame = align_from_two_points(file.file_mesh, file._to_file([0.0, 0.0, aside]), file._to_file([60.0, -5.0, aside]),
                                  "right")
    assert _angle(frame.out_of_palm, file.out_of_palm) < 8.0


def test_two_points_that_give_no_direction_are_refused():
    file = HandFile(refined(right_hand()))
    with pytest.raises(ConfigError, match="second point"):
        align_from_two_points(file.file_mesh, file.palm_point, file._to_file([1.0, 40.0, 0.0]), "right")


# --- the keep-out solid ------------------------------------------------------------------------------

def test_keep_out_grows_the_hand(loaded):
    grown = loaded.keep_out(2.0)
    points = trimesh.sample.sample_surface(to_trimesh(grown), 800, seed=2)[0]
    off = distance_to(loaded.solid, points)
    assert np.median(off) == pytest.approx(2.0, abs=0.1)
    assert np.percentile(off, 5) > 1.7 and np.percentile(off, 95) < 2.3
    assert loaded.keep_out(2.0) is grown                                   # kept: a preview asks for it again and again


def test_keep_out_far_past_the_grids_edge_is_still_a_grown_hand(loaded):
    box, hand = loaded.keep_out(14.0).bounding_box(), loaded.solid.bounding_box()
    assert box[3] - hand[3] == pytest.approx(14.0, abs=0.5) and hand[1] - box[1] == pytest.approx(14.0, abs=0.5)


def test_the_models_forearm_follows_a_scan_that_stops_at_the_wrist(tmp_path, sim, loaded):
    with_arm = loaded.keep_out(2.0, sim)
    assert with_arm.bounding_box()[0] < -200 and len(with_arm.decompose()) == 1
    assert loaded.keep_out(2.0).bounding_box()[0] == pytest.approx(loaded.wrist_x_mm - 2.0, abs=0.5)
    # behind the wrist only: the model's forearm does not reach into the scanned hand
    ahead = (with_arm - loaded.keep_out(2.0)).bounding_box()
    assert ahead[3] <= loaded.wrist_x_mm + 5.01
    long_scan = load_hand(HandFile(refined(right_hand(forearm=True))).write(tmp_path))
    assert long_scan.keep_out(2.0, sim).volume() == pytest.approx(long_scan.keep_out(2.0).volume())


def test_the_same_files_give_the_same_hand(tmp_path, scan):
    path = HandFile(scan).write(tmp_path)
    a, b = load_hand(path), load_hand(path)
    np.testing.assert_array_equal(a.mesh_mm.vertices, b.mesh_mm.vertices)
    np.testing.assert_array_equal(a.mesh_mm.faces, b.mesh_mm.faces)
    np.testing.assert_array_equal(to_trimesh(a.keep_out(2.0)).vertices, to_trimesh(b.keep_out(2.0)).vertices)


# --- palm sections -----------------------------------------------------------------------------------

def test_the_palms_sections_leave_the_thumb_out(loaded):
    for section in loaded.palm_component_slices([20.0, 35.0, 45.0]):
        y0, z0, y1, z1 = section.bounds()
        assert len(section.decompose()) == 1 and z1 < 42.5 and z0 > -42.5
        assert y1 == pytest.approx(HOLLOW_DEPTH, abs=0.6)


def test_there_is_no_palm_section_across_the_fingers(loaded):
    fingers, beyond = loaded.palm_component_slices([75.0, 400.0])
    assert fingers.is_empty() and beyond.is_empty()
