"""A holder on an uploaded hand: which hand the checks measure against, the two kinds of band, and what is written."""

from __future__ import annotations

import json
import re
from dataclasses import fields, replace

import manifold3d as m3
import numpy as np
import pytest
import trimesh

from easybite.evaluate import REJECTED_REASON, RunConfig, build
from easybite.holder.assemble import (BAND_OVERLAPS, BRIDGE_IN_HAND, BUILT, CONTOURED_CLIP, HolderRequest,
                                      generate_holder)
from easybite.holder.band import BandPlacement, _palm_dimensions, keep_out, model_hand, place_band, prefill_scale
from easybite.holder.checks import warnings
from easybite.holder.clip import example_clip
from easybite.holder.contoured import NO_PALM_AT_POSITION, build_contoured_band
from easybite.holder.hand_mesh import auto_align_hand, format_hand_toml, load_hand
from easybite.holder.output import _readme, holder_report, holder_zip, write_holder
from easybite.holder.settings import CUSTOM_HAND_SETTINGS, HolderSettings, holder_settings
from easybite.holder.solid import reads_back_closed
from easybite.person import Person
from easybite.pose import Pose
from easybite.values import ConfigError, load_defaults
from hand_fixtures import HandFile, distance_to, holed, refined, right_hand
from holder_poses import BUILDS
from test_holder_assemble import thread_handedness

S = holder_settings(load_defaults())
RIGHT, LEFT = RunConfig(), RunConfig(person=Person(arm="left"))
# Found by measuring the example spoon against the synthetic hands and, with level 1's own hand clearance, against the
# capsule hand (144 poses). At THUMB the spoon goes 3.1 mm into the outstretched thumb and touches nothing else of the
# synthetic hand. At CAPSULES_HIT it clears the synthetic hand and goes 6.2 mm into the capsule hand.
THUMB = Pose(30.0, 0.0, 60.0, 60.0, -40.0, 0.0)
# Over the plate of a band shaped to the hand, clear of the strap's path (at BUILDS the pocket is in it).
OVER_PLATE = Pose(45.0, 20.0, 10.0, 30.0, 0.0, 0.0)
CAPSULES_HIT = Pose(40.0, 20.0, 20.0, 30.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def hands(tmp_path_factory):
    """``hands(name, hand=..., description fields..., shape=...)``: the path of a synthetic hand's file."""
    folder, kept = tmp_path_factory.mktemp("hands"), {}

    def path(name="plain", hand="right", shape=None, **fields):
        if name not in kept:
            kept[name] = str(HandFile(refined(right_hand(**(shape or {}))), hand).write(folder, name, **fields))
        return kept[name]
    return path


@pytest.fixture(scope="module")
def hand(hands):
    return load_hand(hands())


def _contoured(path, **more) -> HolderRequest:
    return HolderRequest(clip=CONTOURED_CLIP, hand=path, **more)


@pytest.fixture(scope="module")
def built(hands):
    return generate_holder(RIGHT, OVER_PLATE, _contoured(hands()))


@pytest.fixture(scope="module")
def on_clip(hands):
    """The example clip on the uploaded hand."""
    return generate_holder(RIGHT, BUILDS, HolderRequest(hand=hands()))


@pytest.fixture(scope="module")
def default():
    """No uploaded hand."""
    return generate_holder(RIGHT, BUILDS)


# --- no uploaded hand --------------------------------------------------------------------------------

def test_a_holder_without_an_uploaded_hand_says_nothing_of_one(default):
    assert HolderRequest().hand is None and default.outcome == "built" and default.hand_info is None
    report = holder_report(default, None)
    assert set(report["request"]) == {"clip", "scale", "closed_end", "toward_fingers_mm", "overrides", "strap_openings"}
    assert "custom_hand" not in report and not set(report["settings"]) & set(CUSTOM_HAND_SETTINGS)
    text = _readme(report)
    assert "uploaded" not in text and "overlap with the model hand" in text and "example clip at scale 1," in text


def test_the_model_hand_is_used_unless_another_is_given(hand):
    sim, clip = build(RIGHT), example_clip()
    assert keep_out(sim, 2.0, None).volume() == keep_out(sim, 2.0).volume()
    assert model_hand(sim, None).volume() == model_hand(sim).volume()
    assert prefill_scale(clip, 0.2, None) == prefill_scale(clip, 0.2)
    placement = BandPlacement(1.0)
    assert place_band(clip, placement, sim, S, None).fit == place_band(clip, placement, sim, S).fit
    assert model_hand(sim, hand).volume() == hand.solid.volume()
    assert keep_out(sim, 2.0, hand).volume() == hand.keep_out(2.0, sim).volume()


# --- the contoured band ------------------------------------------------------------------------------

def test_a_contoured_holder_builds_on_the_uploaded_hand(built, hand):
    assert (built.outcome, built.reason, built.warnings) == ("built", BUILT, ())
    assert built.strap_openings == 2 and built.attaches_to and built.mass_g > 5
    for mesh in (built.holder, built.screw, built.test_piece):
        assert reads_back_closed(mesh)
    assert len(built.right_solid.decompose()) == 1
    assert built.band.fit.palm_breadth_mm == pytest.approx(82.0, abs=0.5) and built.band.fit.overlap_mm == 0.0
    assert built.hand_info == {"name": "plain", "side": "right", "units": "mm", "thickness_scale_ratio": 1.0,
                               "palm_breadth_mm": hand.palm_breadth_mm, "palm_thickness_mm": hand.palm_thickness_mm}


def test_the_holder_keeps_its_distance_from_the_uploaded_hand(built, hand):
    """The skin clearance away from the footprint, and the band's own clearance within it."""
    added = [p for p in (built.right_solid - built.band.solid).decompose() if p.volume() > 0.01]    # no dust on the band
    points = np.concatenate([np.asarray(p.to_mesh().vert_properties)[:, :3] for p in added])
    away = distance_to(hand.solid, points)
    near_band = np.linalg.norm(points - built.footprint_centre, axis=1) <= S.footprint_mm / 2 + 0.1
    assert (~near_band).any() and away[~near_band].min() > S.skin_clearance_mm - 0.15
    assert away.min() > S.band_clearance_mm - 0.15


@pytest.mark.parametrize("pose", [Pose(45.0, 5.0, 60.0, 90.0, 0.0, 0.0), Pose(45.0, -12.0, 70.0, 90.0, 0.0, 0.0),
                                  Pose(40.0, -45.0, 0.0, 70.0, 0.0, 0.0)])
def test_a_bridge_to_a_curved_part_of_the_band_stays_off_the_hand(hands, pose):
    """Where the bridge joins the closed end or the arched arm, the band is curved round the hand."""
    path = hands("no-thumb", shape=dict(thumb="none"))
    h = generate_holder(RIGHT, pose, _contoured(path))
    assert h.outcome == "built" and set(h.attaches_to) & {"closed_end", "arm"}
    assert distance_to(load_hand(path).solid, np.asarray(h.right_solid.to_mesh().vert_properties)[:, :3]).min() \
        > S.band_clearance_mm - 0.15


def test_strap_openings_can_be_turned_off(built, hands):
    h = generate_holder(RIGHT, OVER_PLATE, _contoured(hands(), strap_openings=False))
    assert (h.outcome, h.strap_openings, h.warnings) == ("built", 0, ())
    assert h.right_solid.volume() > built.right_solid.volume() + 100


def test_a_left_hand_gets_a_left_holder_with_a_right_handed_thread(built, hands):
    h = generate_holder(LEFT, OVER_PLATE, _contoured(hands("lefty", hand="left")))
    assert h.outcome == "built" and h.hand_info["side"] == "left" and reads_back_closed(h.holder)
    np.testing.assert_allclose(h.holder.bounds[:, :2], built.holder.bounds[:, :2], atol=0.1)
    np.testing.assert_allclose(h.holder.bounds[:, 2], -built.holder.bounds[::-1, 2], atol=0.1)
    np.testing.assert_array_equal(h.screw.vertices, built.screw.vertices)       # one screw fits both
    assert np.linalg.det(h.thread_placement[:3, :3]) == pytest.approx(1.0)
    assert thread_handedness(h) == thread_handedness(built) == "right"


@pytest.mark.parametrize("cfg, side, arm", [(LEFT, "right", "left"), (RIGHT, "left", "right")])
def test_a_hand_of_the_other_side_is_refused(hands, cfg, side, arm):
    path = hands() if side == "right" else hands("lefty", hand="left")
    with pytest.raises(ConfigError, match=f"This hand model is a {side} hand, but the run is for the {arm} arm."):
        generate_holder(cfg, BUILDS, _contoured(path))


@pytest.mark.parametrize("change, words", [(dict(hand=None), "hand"), (dict(scale=1.0), "scale"),
                                           (dict(hand="no-such-hand.stl"), "not found")])
def test_a_contoured_band_needs_a_hand_and_takes_no_scale(hands, change, words):
    with pytest.raises(ConfigError, match=words):
        generate_holder(RIGHT, BUILDS, replace(_contoured(hands()), **change))


def test_a_band_position_off_the_palm_is_refused(hands):
    for clip in (CONTOURED_CLIP, "example"):
        with pytest.raises(ConfigError) as e:
            generate_holder(RIGHT, BUILDS, HolderRequest(clip=clip, hand=hands(), toward_fingers_mm=110.0))
        assert str(e.value).startswith(NO_PALM_AT_POSITION.format(x=110.0))


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """A hand with a 66 mm broad palm, aligned by its shape: the default position is past where the band fits."""
    file = HandFile(refined(right_hand()), units="unknown", mm_per_unit=97.0)
    path = file.write(tmp_path_factory.mktemp("small"), "small")
    path.with_suffix(".toml").write_text(format_hand_toml(auto_align_hand(file.file_mesh, "right"), "unknown", 66.0, None))
    return str(path)


def test_the_default_band_position_follows_a_small_palm(small):
    h = generate_holder(RIGHT, Pose(25.0, 24.0, 5.0, 30.0, 0.0, 0.0), _contoured(small))
    place = h.band.placement.toward_fingers_mm
    assert h.outcome == "built" and 20.0 < place < S.band_toward_fingers_mm
    said, = [w for w in h.warnings if "default" in w]
    assert f"{place:.0f} mm toward the fingers" in said and "35 mm" in said
    assert holder_report(h, None)["request"]["toward_fingers_mm"] == place
    with pytest.raises(ConfigError, match=rf"at 35 mm .* On this hand it fits from -?\d+ to {place:.0f} mm\."):
        generate_holder(RIGHT, OVER_PLATE, _contoured(small, toward_fingers_mm=35.0))      # a position asked for is kept


def test_the_default_band_position_is_kept_where_it_fits(built):
    assert built.band.placement.toward_fingers_mm == S.band_toward_fingers_mm
    assert not any("default" in w for w in built.warnings)


def test_the_bands_own_settings_are_used(hands, built):
    h = generate_holder(RIGHT, OVER_PLATE, _contoured(hands(), overrides=(("holder.band_width_mm", 30.0),)))
    box, plain = h.band.solid.bounding_box(), built.band.solid.bounding_box()
    assert box[3] - box[0] == pytest.approx(30.0) and plain[3] - plain[0] == pytest.approx(25.0)


# --- which hand the utensil must miss ----------------------------------------------------------------

@pytest.mark.parametrize("clip", [CONTOURED_CLIP, "example"])
def test_a_utensil_through_the_uploaded_thumb_is_refused(hands, clip):
    h = generate_holder(RIGHT, THUMB, HolderRequest(clip=clip, hand=hands()))
    assert (h.outcome, h.reason) == ("refused", REJECTED_REASON)
    without = generate_holder(RIGHT, THUMB, HolderRequest(clip=clip, hand=hands("no-thumb", shape=dict(thumb="none"))))
    assert without.reason != REJECTED_REASON


def test_a_hole_in_the_scans_back_does_not_cost_the_thumb(tmp_path):
    # the spoon goes 8 mm into the thumb; taken for an open wrist, this hole once cut the thumb off and this was built
    mesh = holed(refined(right_hand(), 2.0), (-20.0, -23.0, 0.0), 28.0)
    h = generate_holder(RIGHT, Pose(30.0, 7.0, 45.0, 7.0, 28.0, 0.0), _contoured(str(HandFile(mesh).write(tmp_path))))
    assert (h.outcome, h.reason) == ("refused", REJECTED_REASON)


def test_a_utensil_through_an_uploaded_curled_finger_is_refused(hands, default):
    assert default.outcome == "built"                                 # the capsule hand's fingers leave room there
    path = hands("curled", shape=dict(curl_deg=45.0))
    h = generate_holder(RIGHT, BUILDS, _contoured(path))
    assert (h.outcome, h.reason, h.right_solid) == ("refused", REJECTED_REASON, None)
    unchecked = generate_holder(replace(RIGHT, check_hand=False), BUILDS, _contoured(path))
    assert unchecked.reason != REJECTED_REASON


def test_a_pose_clear_of_the_uploaded_hand_builds_where_the_model_hand_is_in_the_way(hands):
    assert generate_holder(RIGHT, CAPSULES_HIT).reason == REJECTED_REASON
    assert generate_holder(RIGHT, CAPSULES_HIT, _contoured(hands())).outcome == "built"


def test_the_forearm_behind_a_scan_that_ends_at_the_wrist_is_still_kept_clear(hands):
    along_the_arm = Pose(-110.0, -10.0, 0.0, 180.0, 0.0, 0.0)
    assert generate_holder(RIGHT, along_the_arm, _contoured(hands())).reason == REJECTED_REASON


# --- a clip file on an uploaded hand -----------------------------------------------------------------

def test_the_example_clip_builds_on_the_uploaded_hand(on_clip):
    assert (on_clip.outcome, on_clip.reason) == ("built", BUILT) and on_clip.hand_info["name"] == "plain"
    assert reads_back_closed(on_clip.holder)
    assert on_clip.strap_openings == 0 and not example_clip().strap_openings       # the clip's own choice still counts


def test_the_prefilled_scale_follows_the_uploaded_palms_breadth(hands):
    clip, sim = example_clip(), build(RIGHT)
    suited = _palm_dimensions(sim)[1] * clip.hand_length_mm / (sim.dims.hand_length * 1000.0)
    for name, breadth in (("small", 60.0), ("large", 100.0)):
        hand = load_hand(hands(name, palm_breadth_mm=breadth))
        assert prefill_scale(clip, 0.2, hand) == pytest.approx(breadth / suited, abs=0.0051)
    small = generate_holder(RIGHT, BUILDS, HolderRequest(hand=hands("small")))
    assert small.band.placement.scale == prefill_scale(clip, 0.2, load_hand(hands("small")))


@pytest.mark.parametrize("closed_end, thumb", [("thumb", "out"), ("thumb", "none"), ("little_finger", "out")])
def test_a_clip_sits_on_the_uploaded_palm_whatever_the_thumb_does(hands, closed_end, thumb):
    """The plate on the palm's highest skin under it, the closed end against the palm's own edge."""
    hand = load_hand(hands() if thumb == "out" else hands("no-thumb", shape=dict(thumb="none")))
    placed = place_band(example_clip(), BandPlacement(1.2, closed_end), build(RIGHT), S, hand)
    side = 1.0 if closed_end == "thumb" else -1.0
    under = [p for p in hand.palm_component_slices(np.linspace(23.0, 47.0, 13)) if not p.is_empty()]
    assert placed.parts["plate"].bounding_box()[1] == pytest.approx(max(p.bounds()[2] for p in under), abs=0.3)
    y0, z0, y1, z1 = hand.palm_component_slices([35.0])[0].bounds()
    assert placed.fit.palm_thickness_mm == pytest.approx(y1 - y0) and placed.fit.palm_breadth_mm == pytest.approx(z1 - z0)
    closed = placed.parts["closed_end"] - m3.Manifold.cube((400.0, 400.0, 400.0)).translate((-200.0, -400.0 + y0, -200.0))
    inner = closed.trim_by_plane((0.0, 1.0, 0.0), (y0 + y1) / 2 - 1.0).trim_by_plane((0.0, -1.0, 0.0), -(y0 + y1) / 2 - 1.0)
    edge = side * (z1 if side > 0 else z0)
    nearest = inner.bounding_box()[2] if side > 0 else -inner.bounding_box()[5]
    assert -0.1 < nearest - edge < 8.0                                # at the edge, not pushed off past a thumb
    # the plate's far end is that much short of the inside of the closed end
    box = placed.parts["plate"].bounding_box()
    assert placed.fit.inner_length_mm == pytest.approx(nearest - side * (box[2] if side > 0 else box[5]), abs=0.6)


def test_a_clip_too_small_for_the_uploaded_hand_warns_of_that_hand(hands, on_clip):
    tight = generate_holder(RIGHT, BUILDS, HolderRequest(hand=hands(), scale=0.8))
    assert tight.band.fit.overlap_mm > S.warn_overlap_mm
    words = [w for w in tight.warnings if "overlaps" in w]
    assert len(words) == 1 and "the uploaded hand" in words[0] and "Raising the scale factor" in words[0]
    assert BAND_OVERLAPS.format(o=1.0).startswith("The band overlaps the model hand by 1.0 mm")
    assert not any("model hand" in w for w in tight.warnings) and "model hand" in BRIDGE_IN_HAND


def test_a_thumb_in_a_contoured_band_is_warned_about_without_a_scale_factor(hands):
    h = generate_holder(replace(RIGHT, check_hand=False), OVER_PLATE, _contoured(
        hands("across", shape=dict(thumb="across")), overrides=(("holder.warn_overlap_mm", 1.0),)))
    assert h.band.fit.overlap_mm > 1.0
    words = [w for w in h.warnings if "overlaps" in w]
    assert len(words) == 1 and "the uploaded hand" in words[0] and "scale" not in words[0]
    assert "band position" in words[0] and "closed end" in words[0]


@pytest.mark.parametrize("overlap", [0.8, 2.9])
def test_a_band_shaped_to_the_hand_warns_of_a_smaller_overlap_than_a_springy_clip(hand, overlap):
    fit = replace(build_contoured_band(hand, "thumb", 35.0, S).fit, overlap_mm=overlap)
    said = warnings(fit, S.wall_mm, S.warn_overlap_mm, S.warn_bridge_mm, None, (), None, uploaded=True, contoured=True)
    assert len(said) == 1 and f"overlaps the uploaded hand by {overlap} mm" in said[0]
    assert warnings(replace(fit, overlap_mm=0.3), S.wall_mm, S.warn_overlap_mm, S.warn_bridge_mm, None, (), None,
                    uploaded=True, contoured=True) == ()
    assert warnings(fit, S.wall_mm, S.warn_overlap_mm, S.warn_bridge_mm, None, (), None, uploaded=True) == ()


# --- putting the holder on ---------------------------------------------------------------------------

def _in_the_way(h, hand) -> float:
    """The most of the holder (mm³), band aside, that the palm meets on its way in from the band's open side."""
    slab = m3.Manifold.cube((29.0, 200.0, 200.0)).translate((35.0 - 14.5, -100.0, -100.0))
    palm = max((hand.solid ^ slab).decompose(), key=lambda p: p.volume())
    side = 1.0 if h.request.closed_end == "thumb" else -1.0
    rest = h.right_solid - h.band.solid
    return max((palm.translate((0.0, 0.0, -side * t)) ^ rest).volume() for t in np.arange(0.0, 100.0, 4.0))


def test_the_palm_slides_into_a_built_holder(built, hand):
    assert built.outcome == "built" and _in_the_way(built, hand) < 1.0


@pytest.mark.parametrize("pose", [(45.0, 5.0, 60.0, 90.0, 0.0, 0.0), (45.0, -12.0, 70.0, 90.0, 0.0, 0.0)])
def test_a_holder_whose_pocket_closes_the_open_side_is_refused(hands, pose):
    path = hands("no-thumb", shape=dict(thumb="none"))
    h = generate_holder(RIGHT, Pose(*pose), _contoured(path, closed_end="little_finger"))
    assert _in_the_way(h, load_hand(path)) > 1000
    assert h.outcome == "refused" and "could not be put on" in h.reason and "other closed end" in h.reason
    other = generate_holder(RIGHT, Pose(*pose), _contoured(path, closed_end="thumb"))
    assert "could not be put on" not in other.reason


def test_a_holder_the_palm_only_brushes_past_is_warned_about(hands):
    h = generate_holder(RIGHT, Pose(32.0, 12.0, 48.0, 67.0, 20.0, 0.0), _contoured(hands(), closed_end="little_finger"))
    said = [w for w in h.warnings if "slides" in w]
    assert h.outcome == "built" and len(said) == 1 and re.search(r"by 1\.[4-8] mm", said[0])


@pytest.mark.parametrize("out", [-44.0, -45.0])
def test_a_sliver_beside_the_bridge_does_not_spoil_a_holder(hands, out):
    h = generate_holder(RIGHT, Pose(40.0, out, 0.0, 70.0, 0.0, 0.0), _contoured(hands()))
    assert (h.outcome, h.reason) == ("built", BUILT) and reads_back_closed(h.holder)


# --- what is written ---------------------------------------------------------------------------------

def test_the_files_name_the_uploaded_hand_and_no_folder(built, hands, tmp_path):
    paths = write_holder(tmp_path / "out", built, None)
    assert [p.name for p in paths] == ["holder.stl", "screw.stl", "pocket-test.stl", "holder.json", "README.txt"]
    assert reads_back_closed(trimesh.load(paths[0]))
    report, text = json.loads(paths[3].read_text(encoding="utf-8")), paths[4].read_text(encoding="utf-8")
    assert report["request"]["hand"] == "plain.stl" and report["request"]["clip"] == "contoured"
    assert report["request"]["scale"] is None
    assert report["custom_hand"] == {k: round(v, 6) if isinstance(v, float) else v for k, v in built.hand_info.items()}
    assert set(report["settings"]) == {f.name for f in fields(HolderSettings)}
    assert "uploaded hand" in text and "plain.stl" in text and "82.0 mm" in text and "band_clearance_mm" in text
    assert "model hand" not in text and "scale" not in text.split("Settings")[0]
    folder = str(hands()).rsplit("/", 1)[0]
    assert folder not in text and folder not in json.dumps(report)


def test_a_calibrated_thickness_is_reported(hands):
    path = hands("calibrated", palm_breadth_mm=90.0, palm_thickness_mm=40.0)
    h = generate_holder(RIGHT, Pose(45.0, 18.0, 0.0, 30.0, 0.0, 0.0), _contoured(path))
    assert h.warnings and "calibration stretched" in h.warnings[0]
    assert h.hand_info["palm_breadth_mm"] == pytest.approx(90.0) and h.hand_info["thickness_scale_ratio"] > 1.25
    text = _readme(holder_report(h, None))
    assert "90.0 mm" in text and "40.0 mm" in text and f"{h.hand_info['thickness_scale_ratio']:.2f}" in text


def test_a_clip_on_an_uploaded_hand_is_reported_with_its_scale(on_clip):
    report = holder_report(on_clip, None)
    text = _readme(report)
    assert report["request"]["hand"] == "plain.stl" and report["request"]["scale"] == on_clip.band.placement.scale
    assert f"example clip at scale {on_clip.band.placement.scale:g}" in text and "overlap with the uploaded hand" in text


def test_the_same_hand_gives_the_same_files(built, hands):
    again = generate_holder(RIGHT, OVER_PLATE, _contoured(hands()))
    assert holder_zip(again, None) == holder_zip(built, None) != b""
