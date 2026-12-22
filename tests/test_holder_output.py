"""The holder's files: the STL parts, holder.json, README.txt and the zip."""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import replace
from io import BytesIO

import pytest

from easybite.condition import load_condition, save_condition, save_user_condition
from easybite.evaluate import RunConfig, run_settings, saved_config
from easybite.gui.state import GuiState, condition_to_save
from easybite.holder.assemble import HolderRequest, generate_holder
from easybite.holder.output import (DEPTH_NOTE, HOLDER_FILE, HOLDER_ZIP, README_FILE, REPORT_FILE, TABLE_ESTIMATED,
                                    _readme, holder_report, holder_zip, pose_from_result_file, write_holder)
from easybite.holder.replay import Hit, Replay
from easybite.holder.settings import CUSTOM_HAND_SETTINGS
from easybite.person import Person
from easybite.report import write_result_json
from easybite.scene import SceneSetup
from easybite.values import NOTICE, ConfigError
from holder_poses import BUILDS, ON_SKIN
from standins import played_pose
from video_fixtures import synthetic_track_file  # noqa: F401  (a fixture)
from video_standins import KNOWN_POSE

SMALL = SceneSetup(radius_cm=0)


@pytest.fixture(scope="module")
def built():
    return generate_holder(RunConfig(), BUILDS)


@pytest.fixture(scope="module")
def refused():
    return generate_holder(RunConfig(), ON_SKIN)


HIT = Hit("rim", "plate", 20.0, 5.0, "load", 1.25, 3.4)
HITS = Replay("hits", (HIT,), "The holder hits rim at 1 of 1 food positions; the deepest is 3.4 mm, in the load phase.")


def test_written_files(tmp_path, built):
    paths = write_holder(tmp_path, built, None)
    assert [p.name for p in paths] == ["holder.stl", "screw.stl", "pocket-test.stl", "holder.json", "README.txt"]
    data = json.loads((tmp_path / "holder.json").read_text())
    assert data["outcome"] == "built" and "Nothing here is checked for strength." in data["notices"]
    assert data["replay"] is None and data["settings"]["wall_mm"] == {"value": 2.4, "source": "estimate"}


def test_refused_writes_nothing(tmp_path, refused):
    assert write_holder(tmp_path, refused, None) == [] and not any(tmp_path.iterdir())


def test_same_bytes(built):
    assert holder_zip(built, None) == holder_zip(built, None)


def test_zip_has_the_files_with_a_fixed_date(built):
    with zipfile.ZipFile(BytesIO(holder_zip(built, None))) as z:
        assert z.namelist() == ["holder.stl", "screw.stl", "pocket-test.stl", "holder.json", "README.txt"]
        assert {i.date_time for i in z.infolist()} == {(1980, 1, 1, 0, 0, 0)}
    assert HOLDER_ZIP == "easybite-holder.zip" and (HOLDER_FILE, REPORT_FILE, README_FILE) == (
        "holder.stl", "holder.json", "README.txt")


def test_zip_of_a_refused_holder_is_empty(refused):
    assert holder_zip(refused, None) == b""


def test_report_content(built):
    r = holder_report(built, None)
    assert r["pose"]["toward_fingers_mm"] == 45.0 and r["config"]["person"]["arm"] == "right"
    assert r["request"] == {"clip": "example", "scale": built.band.placement.scale, "closed_end": "thumb",
                            "toward_fingers_mm": built.band.placement.toward_fingers_mm, "overrides": {},
                            "strap_openings": True}
    assert r["band_fit"]["gap_mm"] == pytest.approx(built.band.fit.gap_mm, abs=1e-6)
    assert r["mass_g"] == pytest.approx(built.mass_g, abs=1e-6) and r["attaches_to"] == list(built.attaches_to)
    assert r["screw_side"] == built.screw_side and r["reason"] == built.reason and r["mirrored"] is False
    assert r["mass_note"] == f"The movement was solved without the holder's weight ({built.mass_g:.0f} g)."
    assert r["notices"][:3] == [NOTICE, "Nothing here is checked for strength.",
                                "Tightening the screw may need a helper."]
    assert r["notices"][3].startswith("Printed plastic is not food-safe by default")
    assert r["replay"] is None


def test_report_of_a_refused_holder_has_no_mass_note(refused):
    r = holder_report(refused, None)
    assert r["outcome"] == "refused" and r["mass_note"] is None and r["mass_g"] is None
    assert "No room for the pocket" in r["reason"]


def test_report_keeps_overrides_with_source_user(built):
    other = replace(built, request=HolderRequest(overrides=(("holder.wall_mm", 3.0),)),
                    settings=replace(built.settings, wall_mm=3.0))
    r = holder_report(other, None)
    assert r["settings"]["wall_mm"] == {"value": 3.0, "source": "user"}
    assert r["request"]["overrides"] == {"holder.wall_mm": 3.0}


def test_report_of_a_left_arm_is_mirrored(built):
    left = replace(built, cfg=replace(built.cfg, person=Person(arm="left")))
    assert holder_report(left, None)["mirrored"] is True


def test_replay_in_the_report_and_the_readme_hits_first(tmp_path, built):
    r = holder_report(built, HITS)
    assert r["replay"] == {"outcome": "hits", "reason": HITS.reason, "hits": [
        {"against": "rim", "dish": "plate", "from_edge_cm": 20.0, "sideways_cm": 5.0, "phase": "load",
         "time_s": 1.25, "depth_mm": 3.4}]}
    write_holder(tmp_path, built, HITS)
    lines = (tmp_path / README_FILE).read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if "rim" in line)
    assert first < next(i for i, line in enumerate(lines) if "Nothing here is checked for strength." in line)
    assert any(line.startswith("The holder was built.") for line in lines[:first])
    # what a hit's depth means is said beside the hits
    hit = next(i for i, line in enumerate(lines) if line.startswith("- It hits rim, 3.4 mm deep"))
    assert lines[hit + 1] == DEPTH_NOTE and "collision margin" in DEPTH_NOTE


def test_readme_gives_the_notices_and_the_files(tmp_path, built):
    write_holder(tmp_path, built, None)
    text = (tmp_path / README_FILE).read_text()
    for needle in (NOTICE, "Nothing here is checked for strength.", "Tightening the screw may need a helper.",
                   "holder.stl", "screw.stl", "pocket-test.stl", "The replay was not done"):
        assert needle in text


def test_files_are_the_same_every_time(tmp_path, built):
    write_holder(tmp_path / "a", built, None)
    write_holder(tmp_path / "b", built, None)
    for name in ("holder.stl", "screw.stl", "pocket-test.stl", "holder.json", "README.txt"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


# --- a pose from a saved result ----------------------------------------------------------------------

@pytest.fixture
def saved_result(tmp_path):
    cfg = RunConfig(scene=SMALL)
    path = tmp_path / "result.json"
    write_result_json(path, cfg, [("your pose", played_pose(pose=BUILDS, setup=SMALL))])
    return path


def test_pose_from_result_file(saved_result, tmp_path):
    cfg, pose, entry = pose_from_result_file(saved_result, "your pose", tmp_path / "scratch")
    assert cfg == RunConfig(scene=SMALL) and pose == BUILDS and entry["label"] == "your pose"
    assert entry["points"]


def test_unknown_label(saved_result, tmp_path):
    with pytest.raises(ConfigError, match="no pose labelled 'Z'; the file has: your pose"):
        pose_from_result_file(saved_result, "Z", tmp_path)


def test_unreadable_files(tmp_path):
    with pytest.raises(ConfigError, match="nope.json"):
        pose_from_result_file(tmp_path / "nope.json", "A", tmp_path)
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(ConfigError, match="not a result file"):
        pose_from_result_file(tmp_path / "bad.json", "A", tmp_path)
    (tmp_path / "other.json").write_text('{"a": 1}')
    with pytest.raises(ConfigError, match="not a result file"):
        pose_from_result_file(tmp_path / "other.json", "A", tmp_path)


def _uploaded_utensil_result(tmp_path, monkeypatch, stl: bytes = b"solid spoon", description: str = "kind = 'spoon'"):
    """A result naming ``my-spoon.stl`` with the given files kept, and the user's utensils folder (empty)."""
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path / "cfg"))
    path = tmp_path / "result.json"
    data = {"config": {"utensil": "my-spoon.stl"}, "poses": [{"label": "A", "pose": BUILDS.__dict__ | {}, "points": []}],
            "utensil_files": {"stl_name": "my-spoon.stl", "stl_sha256": hashlib.sha256(stl).hexdigest(),
                              "description_name": "my-spoon.toml", "description": description}}
    path.write_text(json.dumps(data))
    folder = tmp_path / "cfg" / "utensils"
    folder.mkdir(parents=True)
    return path, folder


def test_a_saved_utensil_is_looked_up_in_the_users_folder(tmp_path, monkeypatch):
    path, folder = _uploaded_utensil_result(tmp_path, monkeypatch)
    with pytest.raises(ConfigError, match="my-spoon.stl.*utensils folder"):
        pose_from_result_file(path, "A", tmp_path)
    (folder / "my-spoon.stl").write_bytes(b"solid spoon")
    (folder / "my-spoon.toml").write_text("kind = 'spoon'")
    cfg, _, _ = pose_from_result_file(path, "A", tmp_path)
    assert cfg.utensil == str(folder / "my-spoon.stl")


def test_a_utensil_that_is_not_the_one_saved_is_refused(tmp_path, monkeypatch):
    path, folder = _uploaded_utensil_result(tmp_path, monkeypatch)
    (folder / "my-spoon.stl").write_bytes(b"solid another spoon")          # same name, other content
    (folder / "my-spoon.toml").write_text("kind = 'spoon'")
    with pytest.raises(ConfigError, match="my-spoon.stl.*not the one the result was run with.*SHA-256"):
        pose_from_result_file(path, "A", tmp_path)
    (folder / "my-spoon.stl").write_bytes(b"solid spoon")
    (folder / "my-spoon.toml").write_text("kind = 'fork'")                  # the description changed
    with pytest.raises(ConfigError, match="my-spoon.stl.*not the one the result was run with.*description"):
        pose_from_result_file(path, "A", tmp_path)


def test_a_result_that_does_not_keep_its_utensils_files_is_refused(tmp_path, monkeypatch):
    path, folder = _uploaded_utensil_result(tmp_path, monkeypatch)
    data = json.loads(path.read_text())
    del data["utensil_files"]
    path.write_text(json.dumps(data))
    (folder / "my-spoon.stl").write_bytes(b"solid spoon")
    with pytest.raises(ConfigError, match="my-spoon.stl"):
        pose_from_result_file(path, "A", tmp_path)


def test_a_user_condition_is_taken_from_the_result_not_from_its_file_now(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path / "cfg"))
    stem = save_user_condition(condition_to_save(GuiState(ticked_conditions=["stiff-elbow"],
                                                          edits={"joint.elbow_bend.range_max": 100.0}), "My elbow"))
    run = RunConfig(conditions=(stem,), scene=SMALL)
    path = tmp_path / "result.json"
    write_result_json(path, run, [("A", played_pose(pose=BUILDS, setup=SMALL))])
    before = run_settings(run)
    # the user's condition is edited after the run was saved
    edited = condition_to_save(GuiState(ticked_conditions=["stiff-elbow"], edits={"joint.elbow_bend.range_max": 80.0}),
                               "My elbow")
    assert save_user_condition(edited) == stem and run_settings(run) != before
    cfg, _, _ = pose_from_result_file(path, "A", tmp_path / "scratch")
    assert run_settings(cfg) == before                        # the run as it was saved, not as the file is now
    assert saved_config(cfg) == saved_config(run)             # and it is named as the result named it


def test_a_condition_file_is_taken_from_the_result_wherever_it_was(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "elsewhere" / "my-elbow.toml"
    source.parent.mkdir()
    save_condition(source, load_condition("stiff-elbow"))
    run = RunConfig(conditions=(str(source),), scene=SMALL)
    path = tmp_path / "result.json"
    write_result_json(path, run, [("A", played_pose(pose=BUILDS, setup=SMALL))])
    before = run_settings(run)
    source.unlink()                                           # neither its folder nor the current one has it now
    cfg, _, _ = pose_from_result_file(path, "A", tmp_path / "scratch")
    assert run_settings(cfg) == before and saved_config(cfg)["conditions"] == ["my-elbow.toml"]


def test_a_condition_neither_packaged_nor_kept_is_refused(saved_result, tmp_path):
    data = json.loads(saved_result.read_text())
    data["config"]["conditions"] = ["my-elbow"]
    saved_result.write_text(json.dumps(data))
    with pytest.raises(ConfigError, match="my-elbow"):
        pose_from_result_file(saved_result, "your pose", tmp_path)


@pytest.mark.parametrize("key", ["times_s", "phases", "joint_angles_deg"])
def test_a_malformed_movement_names_the_file(saved_result, tmp_path, key):
    data = json.loads(saved_result.read_text())
    del data["poses"][0]["points"][0][key]
    saved_result.write_text(json.dumps(data))
    with pytest.raises(ConfigError, match=f"result.json.*{key}"):
        pose_from_result_file(saved_result, "your pose", tmp_path)


def test_report_records_strap_openings(built):
    assert holder_report(built, None)["strap_openings"] == built.strap_openings


def test_report_and_readme_say_how_many_openings(tmp_path):
    from test_holder_strap import strap_clip
    clip = strap_clip(tmp_path, plain=True, strap_openings=True)
    h = generate_holder(RunConfig(), BUILDS, HolderRequest(clip=str(clip)))
    assert holder_report(h, None)["strap_openings"] == 2 == h.strap_openings
    assert holder_report(h, None)["request"]["strap_openings"] is True
    write_holder(tmp_path / "out", h, None)
    assert "Strap openings: 2 (18 × 3 mm, for a strap 16 mm wide)." in (tmp_path / "out" / README_FILE).read_text()
    # the strap's width follows the opening's length (2 mm narrower)
    report = holder_report(h, None)
    report["settings"]["strap_opening_length_mm"]["value"] = 20.0
    assert "Strap openings: 2 (20 × 3 mm, for a strap 18 mm wide)." in _readme(report)


def test_readme_says_none_without_openings(tmp_path, built):
    write_holder(tmp_path, built, None)
    assert "Strap openings: none." in (tmp_path / README_FILE).read_text()


def test_readme_of_a_holder_not_built_says_nothing_of_openings(refused):
    # no README.txt is written for it (write_holder writes nothing), but its sentences must not say "none" as if decided
    assert refused.outcome == "refused" and "Strap openings" not in _readme(holder_report(refused, None))


def test_a_hit_without_a_dish_names_no_dish_and_the_estimated_table_is_said(built):
    hit = Hit("table", None, 0.0, 0.0, "load", 1.25, 3.4)
    replay = Replay("hits", (hit,), "The holder hits table in 1 of 1 replayed movements; the deepest is 3.4 mm, "
                                     "in the load phase.")
    plain = holder_report(built, replay)
    assert "table_estimated" not in plain and TABLE_ESTIMATED not in _readme(plain)
    no_dish = replace(built, cfg=replace(built.cfg, scene=SceneSetup(no_dish=True)))
    report = holder_report(no_dish, replay)
    assert report["table_estimated"] is True and report["config"]["scene"]["no_dish"] is True
    text = _readme(report)
    line = next(line for line in text.splitlines() if line.startswith("- It hits table"))
    assert line == "- It hits table, 3.4 mm deep, in the load phase at 1.25 s."
    assert "plate" not in line and "bowl" not in line
    assert TABLE_ESTIMATED == "The table's height was estimated from the clip, not measured."
    assert TABLE_ESTIMATED in text
    assert TABLE_ESTIMATED in _readme(holder_report(no_dish, None))


def test_a_level_1_holder_report_keeps_its_keys(built):
    assert sorted(holder_report(built, None)) == [
        "attaches_to", "band_fit", "band_to_seat_mm", "config", "mass_g", "mass_note", "mirrored", "notices",
        "outcome", "pose", "reason", "replay", "request", "screw_side", "settings", "strap_openings", "warnings"]
    assert "no_dish" not in holder_report(built, None)["config"]["scene"]


@pytest.fixture(scope="module")
def run(synthetic_track_file):
    """A video run on the synthetic track, as the interface makes one."""
    from easybite.gui.video import VideoSetup, open_track, video_run
    return video_run(VideoSetup(track=open_track(synthetic_track_file), track_path=synthetic_track_file), GuiState())


def _entries(archive: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(BytesIO(archive)) as z:
        return {name: z.read(name) for name in z.namelist()}


def test_a_video_holders_zip_holds_the_video_readme(run, tmp_path):
    from easybite.gui.video import video_generate
    holder, replay, _, notes = video_generate(run, KNOWN_POSE, HolderRequest())
    archive = holder_zip(holder, replay, notes)
    names = zipfile.ZipFile(BytesIO(archive)).namelist()
    paths = write_holder(tmp_path, holder, replay, notes)
    assert names == [p.name for p in paths]
    assert _entries(archive) == {p.name: p.read_bytes() for p in paths}
    readme = _entries(archive)[README_FILE].decode("utf-8")
    assert notes["replay_line"] in readme and notes["score_command"] in readme
    assert json.loads(_entries(archive)[REPORT_FILE])["video"]["replayed_on"] == "adjusted"


def test_a_level_1_holders_zip_is_unchanged(built, tmp_path):
    for replay in (None, HITS):
        archive = holder_zip(built, replay)
        assert archive == holder_zip(built, replay, None)
        paths = write_holder(tmp_path / str(replay is None), built, replay)
        assert _entries(archive) == {p.name: p.read_bytes() for p in paths}
        assert "video" not in json.loads(_entries(archive)[REPORT_FILE])


def test_a_holder_on_the_model_hand_does_not_list_the_uploaded_hands_settings(built):
    report = holder_report(built, None)
    assert not [name for name in report["settings"] if name in CUSTOM_HAND_SETTINGS]
    assert "band_width_mm" not in _readme(report)
