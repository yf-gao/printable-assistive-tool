"""The video result: the terminal table, the saved files read back, and a holder replayed on the adjusted bite."""

from __future__ import annotations

import dataclasses
import html
import json
import shutil
from importlib import resources

import pytest

from easybite.holder.assemble import HolderRequest
from easybite.pose import Pose, shifted
from easybite.report import YOUR_POSE
from easybite.values import ConfigError, load_defaults
from easybite.video.io import read_track, track_sha256, write_track
from easybite.video.optimize import prepare, score_pose
from easybite.video.report import (CLAIMS, COLUMNS, HEADINGS, REJECTED_NO_REPLAY, SEARCH_NOTE, TRACK_COPY, _cells,
                                   holder_notes, is_video_result, pose_from_video_result, result_dict, row_cells,
                                   terminal_table, tracked_rows, write_result)
from easybite.video.run import tracked_config, tracked_holder
from easybite.video.search import search
from easybite.video.track import make_track
from video_standins import KNOWN_POSE, standard_raw

THROUGH_THE_HAND = Pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def track_file(tmp_path_factory):
    """The standard synthetic clip's track at 170 cm, right arm, written to a file once for this module."""
    path = tmp_path_factory.mktemp("track") / "synthetic-track.json"
    write_track(path, make_track(standard_raw(), 170.0, "right", load_defaults()))
    return path


@pytest.fixture(scope="module")
def prepared(track_file):
    """The track read back from its file, prepared on its ordinary run: the spoon, the clip's hand, no settings."""
    track = read_track(track_file)
    return prepare(track, tracked_config(track))


@pytest.fixture(scope="module")
def searched(prepared):
    return search(prepared, baseline=THROUGH_THE_HAND)


@pytest.fixture(scope="module")
def saved(tmp_path_factory, prepared, searched, track_file):
    """The search written to a folder: the folder and what ``result.json`` holds."""
    folder = tmp_path_factory.mktemp("result")
    paths = write_result(folder, prepared, tracked_rows(searched), track_path=track_file, hand_posture="clip",
                         mouth_time_s=None, load_time_s=None)
    assert paths == [folder / "result.json", folder / "report.html", folder / TRACK_COPY]
    return folder, json.loads((folder / "result.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def built(prepared):
    """The known pose's holder on the synthetic track, and its replay on the adjusted bite, built once."""
    return tracked_holder(prepared, KNOWN_POSE, HolderRequest())


# --- the table ------------------------------------------------------------------------------------------------

def test_the_table_shows_both_sets_of_numbers(prepared):
    r = score_pose(prepared, shifted(KNOWN_POSE, "toward_thumb_mm", 25.0))
    text = terminal_table([("your pose", r)])
    assert f"{r.recorded.mouth_gap_mm:.0f} / {r.adjusted.mouth_gap_mm:.0f}" in text
    assert all(c in text for c in CLAIMS)
    assert r.reason in text and all(w in text for w in r.warnings)
    assert "--pose=" in text and "recorded:" in text and "adjusted:" in text


def test_the_rows_are_the_baseline_then_the_short_list(searched):
    rows = tracked_rows(searched)
    assert [label for label, _ in rows] == [YOUR_POSE] + [chr(ord("A") + i) for i in range(len(searched.shortlist))]
    assert rows[0][1] is searched.baseline and [r for _, r in rows[1:]] == list(searched.shortlist)


def test_a_rejected_pose_shows_its_reason_and_no_numbers(searched):
    text = terminal_table([(YOUR_POSE, searched.baseline)])
    assert searched.baseline.status == "rejected" and searched.baseline.reason in text
    assert "recorded:" not in text


def test_row_cells_are_the_terminal_tables_cells(searched):
    for label, r in tracked_rows(searched):
        assert list(row_cells(label, r).values()) == _cells(label, r)
        assert list(row_cells(label, r)) == [key for key, _ in COLUMNS]
    assert [h for _, h in COLUMNS] == list(HEADINGS)
    assert [key for key, _ in COLUMNS] == ["pose", "mouth_gap", "carry_tilt", "change", "hand_clearance", "status"]


# --- the saved files ------------------------------------------------------------------------------------------

def test_a_saved_result_is_read_back(saved, prepared, searched):
    folder, data = saved
    assert data["mode"] == "video" and data["track"]["file"] == "track.json" and (folder / "track.json").exists()
    assert data["claims"] == list(CLAIMS) and data["hand_posture"] == "clip"
    assert data["instants"] == {"mouth_time_s": None, "load_time_s": None}
    assert str(folder) not in (folder / "result.json").read_text(encoding="utf-8")
    labels = [p["label"] for p in data["poses"]]
    assert labels == [label for label, _ in tracked_rows(searched)]
    again, pose = pose_from_video_result(folder / "result.json", "A")
    assert pose == searched.shortlist[0].pose and again.cfg == prepared.cfg
    with pytest.raises(ConfigError, match=labels[1]):
        pose_from_video_result(folder / "result.json", "no such label")


def test_the_result_keeps_both_sets_of_numbers_and_the_track_copy_is_the_same_bytes(saved, track_file, searched):
    folder, data = saved
    assert (folder / TRACK_COPY).read_bytes() == track_file.read_bytes()
    assert data["track"]["sha256"] == track_sha256(track_file) and data["track"]["name"] == track_file.name
    best, entry = searched.shortlist[0], data["poses"][1]
    assert entry["recorded"]["mouth_gap_mm"] == pytest.approx(best.recorded.mouth_gap_mm, abs=1e-6)
    assert entry["adjusted"]["mouth_gap_mm"] == pytest.approx(best.adjusted.mouth_gap_mm, abs=1e-6)
    assert entry["change"]["rms_deg"] == pytest.approx(best.change.rms_deg, abs=1e-6)
    assert entry["warnings"] == list(best.warnings) and entry["status"] == best.status
    rejected = data["poses"][0]
    assert rejected["status"] == "rejected" and rejected["recorded"] is None and rejected["adjusted"] is None


def test_the_report_carries_the_claims_and_both_sets_of_numbers(saved, searched):
    folder, _ = saved
    page = (folder / "report.html").read_text(encoding="utf-8")
    best = searched.shortlist[0]
    assert all(html.escape(c) in page for c in CLAIMS)
    assert f"{best.recorded.mouth_gap_mm:.0f} / {best.adjusted.mouth_gap_mm:.0f}" in page
    assert "recorded" in page and "adjusted" in page and str(folder) not in page


def test_the_same_run_writes_the_same_bytes(tmp_path, saved, prepared, searched, track_file):
    folder, _ = saved
    write_result(tmp_path, prepared, tracked_rows(searched), track_path=track_file, hand_posture="clip",
                 mouth_time_s=None, load_time_s=None)
    for name in ("result.json", "report.html", TRACK_COPY):
        assert (tmp_path / name).read_bytes() == (folder / name).read_bytes()


def test_a_changed_track_copy_is_refused(tmp_path, saved):
    folder, _ = saved
    for name in ("result.json", TRACK_COPY):
        shutil.copy(folder / name, tmp_path / name)
    (tmp_path / TRACK_COPY).write_bytes((tmp_path / TRACK_COPY).read_bytes() + b"\n")
    with pytest.raises(ConfigError, match="track"):
        pose_from_video_result(tmp_path / "result.json", "A")


def test_a_missing_track_copy_is_refused(tmp_path, saved):
    folder, _ = saved
    shutil.copy(folder / "result.json", tmp_path / "result.json")
    with pytest.raises(ConfigError, match=TRACK_COPY):
        pose_from_video_result(tmp_path / "result.json", "A")


def test_the_run_is_rebuilt_from_what_the_result_keeps(tmp_path, track_file):
    """The default hand, no hand check, a setting of the user's and typed instants all come back.

    The bite is found again at the typed instant, so the table follows it and only the scene may differ.
    """
    track = read_track(track_file)
    settings = (("search.hand_overlap_mm", 2.0), ("bite.collision_margin_mm", 4.0))      # not in sorted order
    cfg = tracked_config(track, hand_posture="default", overrides=settings, check_hand=False)
    prepared = prepare(track, cfg)
    mouth = float(track.bite.mouth_time_s)
    write_result(tmp_path, prepared, [(YOUR_POSE, score_pose(prepared, KNOWN_POSE))], track_path=track_file,
                 hand_posture="default", mouth_time_s=mouth, load_time_s=None)
    data = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert data["instants"] == {"mouth_time_s": mouth, "load_time_s": None}
    again, pose = pose_from_video_result(tmp_path / "result.json", YOUR_POSE)
    assert dataclasses.replace(again.cfg, scene=cfg.scene) == cfg and pose == KNOWN_POSE
    assert again.cfg.scene.table_height_cm == pytest.approx(100.0 * again.track.bite.table_height_m)
    assert again.track.bite.mouth_time_s == pytest.approx(mouth, abs=0.05)


def test_a_utensil_given_by_file_is_found_in_the_utensils_folder(tmp_path, monkeypatch, track_file):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path / "cfg"))
    folder = tmp_path / "cfg" / "utensils"
    folder.mkdir(parents=True)
    packaged = resources.files("easybite").joinpath("data/utensils")
    for suffix in (".stl", ".toml"):
        (folder / f"my-spoon{suffix}").write_bytes(packaged.joinpath(f"spoon{suffix}").read_bytes())
    track = read_track(track_file)
    cfg = tracked_config(track, utensil=str(folder / "my-spoon.stl"))
    prepared = prepare(track, cfg)
    out = tmp_path / "out"
    write_result(out, prepared, [(YOUR_POSE, score_pose(prepared, KNOWN_POSE))], track_path=track_file,
                 hand_posture="clip", mouth_time_s=None, load_time_s=None)
    text = (out / "result.json").read_text(encoding="utf-8")
    assert str(folder) not in text and json.loads(text)["utensil_files"]["stl_name"] == "my-spoon.stl"
    again, _ = pose_from_video_result(out / "result.json", YOUR_POSE)
    assert again.cfg == cfg
    (folder / "my-spoon.stl").write_bytes(b"solid another spoon")
    with pytest.raises(ConfigError, match="my-spoon.stl"):
        pose_from_video_result(out / "result.json", YOUR_POSE)


def test_level_1_results_are_not_video_results(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"config": {}}))
    assert not is_video_result(tmp_path / "result.json")
    (tmp_path / "broken.json").write_text("{")
    assert not is_video_result(tmp_path / "broken.json") and not is_video_result(tmp_path / "missing.json")


def test_a_video_result_is_a_video_result(saved):
    folder, _ = saved
    assert is_video_result(folder / "result.json")


def test_the_result_dict_says_which_hand(prepared, searched):
    with pytest.raises(ValueError, match="hand"):
        result_dict(prepared, tracked_rows(searched), track_sha256="0" * 64, hand_posture="default",
                    mouth_time_s=None, load_time_s=None)


# --- the holder -----------------------------------------------------------------------------------------------

def test_a_holder_is_built_and_replayed_on_the_bite(built):
    holder, run, result = built
    assert holder.outcome == "built" and holder.holder.is_watertight
    assert result.pose == KNOWN_POSE and result.status == "feasible"
    assert run is not None and run.outcome in ("clear", "hits")
    assert all(h.dish is None and h.against not in ("rim", "dish_floor") for h in run.hits)


def test_a_rejected_pose_gets_no_replay(prepared):
    holder, run, result = tracked_holder(prepared, THROUGH_THE_HAND, HolderRequest())
    assert result.status == "rejected" and run is None


# --- regressions ------------------------------------------------------------------------------------------------

def test_the_pose_is_given_to_a_tenth_in_words_and_exactly_in_its_option(prepared):
    """A pose's numbers are given to a tenth in sentences and exactly in the ``--pose`` option."""
    pose = Pose(-26.09639866339373, 19.260329121978664, 48.592434245352116, 0.0, -19.024496582783684, 26.77711458471054)
    text = terminal_table([("A", score_pose(prepared, pose))])
    assert ("A: toward fingers -26.1 mm, out of palm 19.3 mm, toward thumb 48.6 mm, swing toward fingers 0.0°, "
            "tilt up -19.0°, roll 26.8°\n") in text
    assert "  --pose=-26.09639866339373,19.260329121978664,48.592434245352116,0.0,-19.024496582783684," \
           "26.77711458471054\n" in text


def test_clearances_are_shown_to_two_decimals_rounded_down(prepared, track_file, tmp_path):
    """A clearance just under the 2 mm margin never reads as 2.0 in the table, the pose lines, the page or the file."""
    r = score_pose(prepared, KNOWN_POSE)
    near = {**r.recorded.clearance_mm, "trunk": 1.9999, "hand": 4.567}
    r = dataclasses.replace(r, recorded=dataclasses.replace(r.recorded, clearance_mm=near))
    text = terminal_table([(YOUR_POSE, r)])
    assert "trunk clearance 1.99 mm" in text.split("recorded: ")[1].splitlines()[0]
    assert "  4.56  " in text.splitlines()[2]
    write_result(tmp_path, prepared, [(YOUR_POSE, r)], track_path=track_file, hand_posture="clip", mouth_time_s=None,
                 load_time_s=None)
    data = json.loads((tmp_path / "result.json").read_text())
    assert data["poses"][0]["recorded"]["clearance_mm"]["trunk"] == 1.99
    assert data["poses"][0]["recorded"]["clearance_mm"]["hand"] == 4.56
    assert "<td>1.99</td>" in (tmp_path / "report.html").read_text()


def test_only_a_search_says_holders_are_not_checked(prepared, searched):
    rows = tracked_rows(searched)
    assert SEARCH_NOTE in terminal_table(rows, searched=True) and SEARCH_NOTE not in terminal_table(rows)


def test_a_rejected_poses_holder_notes_say_why_there_was_no_replay(prepared):
    result = score_pose(prepared, THROUGH_THE_HAND)
    notes = holder_notes(prepared, result, False, track_name="t.json", hand_posture="clip", mouth_time_s=None,
                         load_time_s=None)
    assert notes["replay_line"] == REJECTED_NO_REPLAY and notes["replayed_on"] is None and notes["change"] is None
    assert notes["score_command"] == ("easybite score --track t.json "
                                      "--pose=0.0,0.0,0.0,0.0,0.0,0.0")
