"""The holder's output files: the pocket test (test piece, screw, utensil) and a built holder's STL parts,
``holder.json``, ``README.txt`` and zip.

A holder that was refused or ended in an error writes nothing: its reason is printed, or shown, instead.
``holder.json`` has sorted keys and no time stamp; every file, and the zip (a fixed date, as the reference file's),
is the same for the same input.

A holder of a video run is given ``video``, what its run says beyond a level 1 holder (``video.report.holder_notes``):
``holder.json`` keeps it under ``"video"``, and ``README.txt`` says which movement the replay used and how far it is
from the recorded one, gives the command that scores the pose again on the track, names what was weak in the tracking
and ends with the video run's claims. Without ``video`` (every level 1 holder) the files are exactly as they were.

A holder on an uploaded hand (``Holder.hand_info``) says which: ``holder.json`` has the hand's file name, never its
folder, in ``"request"`` and what was measured on it under ``"custom_hand"``, and lists the settings only such a holder
uses. A holder on the model hand has none of that.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Mapping
from dataclasses import asdict, fields, replace
from pathlib import Path

import manifold3d as m3
import trimesh

from easybite.condition import packaged_presets
from easybite.evaluate import RunConfig, _utensil, config_from_dict, run_defaults, saved_config, saved_name
from easybite.holder.assemble import CONTOURED_CLIP, Holder
from easybite.holder.pocket import build_pocket
from easybite.holder.replay import Replay, movements_from_file
from easybite.holder.screw import pocket_test_piece, screw_parts
from easybite.holder.settings import CUSTOM_HAND_SETTINGS, HolderSettings, holder_settings
from easybite.holder.solid import canonical, closed_solid, part_contacts, reads_back_closed, to_trimesh
from easybite.holder.strap import STRAP_PLAY_MM
from easybite.pose import POSE_FIELDS, Pose
from easybite.report import _clean, pose_option, pose_words
from easybite.utensil import KINDS
from easybite.values import NOTICE, ConfigError, load_defaults, utensils_folder

TEST_FILE, SCREW_FILE, UTENSIL_FILE = "pocket-test.stl", "screw.stl", "utensil.stl"
HOLDER_FILE, REPORT_FILE, README_FILE, HOLDER_ZIP = "holder.stl", "holder.json", "README.txt", "easybite-holder.zip"
STRENGTH = "Nothing here is checked for strength."
HELPER = "Tightening the screw may need a helper."
FOOD_SAFE = ("Printed plastic is not food-safe by default: the printed spoon is for testing, not everyday use.")
NO_MOVEMENT_GIVEN = "The replay was not done: no solved movement was given."
DEPTH_NOTE = ("A hit's depth is how far inside the collision margin (bite.collision_margin_mm) the holder's convex "
              "stand-in came, not how far the holder goes into the thing hit.")
TABLE_ESTIMATED = "The table's height was estimated from the clip, not measured."
_SIDE = 1                      # the screw presses from the utensil's up side


def _closed_mesh(solid: m3.Manifold, what: str) -> trimesh.Trimesh:
    """``solid`` as a mesh in canonical order, or ``ConfigError`` unless it is one closed solid."""
    if solid.status() != m3.Error.NoError or len(solid.decompose()) != 1:
        raise ConfigError(f"the {what} is not one closed solid, so nothing is written")
    mesh = canonical(to_trimesh(part_contacts(solid)))
    if not reads_back_closed(mesh):
        raise ConfigError(f"the {what} is not one closed solid, so nothing is written")
    return mesh


def write_pocket_test(folder: Path, utensil: str, overrides: Mapping[str, float] = {}) -> list[Path]:
    """Write the pocket test piece, the screw and the utensil (in mm, utensil frame) into ``folder``.

    ``utensil`` is ``"spoon"``, ``"fork"`` or the path of an STL. ``overrides`` are holder settings
    (``"holder.<name>"``). Returns the three paths, in that order.
    """
    settings = holder_settings(load_defaults(), overrides)
    chosen = _utensil(utensil)
    pocket = build_pocket(chosen, _SIDE, settings)
    parts = screw_parts(pocket, settings)
    millimetres = trimesh.Trimesh(chosen.mesh.vertices * 1000.0, chosen.mesh.faces, process=False)
    folder = Path(folder)
    pieces = [(TEST_FILE, pocket_test_piece(pocket, parts), "pocket test piece"),
              (SCREW_FILE, parts.screw, "screw"),
              (UTENSIL_FILE, closed_solid(millimetres), "utensil")]
    meshes = [(folder / name, _closed_mesh(solid, what)) for name, solid, what in pieces]   # all checked first
    folder.mkdir(parents=True, exist_ok=True)
    for path, mesh in meshes:
        mesh.export(path, file_type="stl")
    return [path for path, _ in meshes]


# --- a built holder's files --------------------------------------------------------------------------

def _replay_dict(replay: Replay | None) -> dict | None:
    if replay is None:
        return None
    return {"outcome": replay.outcome, "reason": replay.reason,
            "hits": [{"against": h.against, "dish": h.dish, "from_edge_cm": h.from_edge_cm,
                      "sideways_cm": h.sideways_cm, "phase": h.phase, "time_s": h.time_s, "depth_mm": h.depth_mm}
                     for h in replay.hits]}


def _clip_name(clip: str) -> str:
    """``"example"``, ``"contoured"``, or a clip file by its file name alone: no folder of the user's reaches a report."""
    return clip if clip in ("example", CONTOURED_CLIP) else saved_name(clip, "utensil")


def holder_report(holder: Holder, replay: Replay | None, video: Mapping | None = None) -> dict:
    """Everything ``holder.json`` holds, as plain data (numbers rounded to 6 decimals).

    ``replay`` is ``None`` when no replay was run (a pose typed by hand). A holder whose run has no dish (its
    table placed from a clip, ``SceneSetup.no_dish``) adds ``"table_estimated": True``; any other report has no such
    key. ``video`` (a video run's holder, see the module) is kept under ``"video"``, and then there is no
    ``mass_note``: the movement was recorded, not solved.
    """
    defaults = run_defaults(holder.cfg)
    overridden = dict(holder.request.overrides)
    settings = {f.name: {"value": getattr(holder.settings, f.name),
                         "source": "user" if f"holder.{f.name}" in overridden else defaults["holder"][f.name].source}
                for f in fields(HolderSettings) if holder.hand_info is not None or f.name not in CUSTOM_HAND_SETTINGS}
    notices = [NOTICE, STRENGTH, HELPER] + ([FOOD_SAFE] if holder.cfg.utensil in KINDS else [])
    placement = holder.band.placement if holder.band is not None else None
    mass_note = (None if holder.mass_g is None or video is not None
                 else f"The movement was solved without the holder's weight ({holder.mass_g:.0f} g).")
    estimated = {"table_estimated": True} if holder.cfg.scene.no_dish else {}
    if video is not None:
        estimated["video"] = dict(video)
    hand = {}
    if holder.hand_info is not None:
        hand["hand"] = saved_name(holder.request.hand, "utensil")          # by its file name alone, as a utensil's
        estimated["custom_hand"] = dict(holder.hand_info)
    contoured = holder.request.clip == CONTOURED_CLIP                       # its placement's 1.0 is no scale factor
    return _clean({
        "outcome": holder.outcome, "reason": holder.reason, "warnings": list(holder.warnings),
        "pose": holder.pose, "config": saved_config(holder.cfg),
        "request": {"clip": _clip_name(holder.request.clip),
                    "scale": (placement.scale if placement is not None and not contoured
                              else holder.request.scale),
                    "closed_end": placement.closed_end if placement is not None else holder.request.closed_end,
                    "toward_fingers_mm": (placement.toward_fingers_mm if placement is not None
                                          else holder.request.toward_fingers_mm),
                    "overrides": overridden, "strap_openings": holder.request.strap_openings, **hand},
        "settings": settings, "band_fit": asdict(holder.band.fit) if holder.band is not None else None,
        "mass_g": holder.mass_g, "mass_note": mass_note, "band_to_seat_mm": holder.band_to_seat_mm,
        "attaches_to": list(holder.attaches_to), "screw_side": holder.screw_side,
        "strap_openings": holder.strap_openings,
        "replay": _replay_dict(replay), "notices": notices, "mirrored": holder.cfg.person.arm == "left",
        **estimated})


def _hand_line(file: str, hand: Mapping) -> str:
    """The uploaded hand a holder was fitted to: its file and the palm sizes it was given or measured to have."""
    line = (f"The holder was fitted to an uploaded hand mesh, {file} (a {hand['side']} hand): its palm is "
            f"{hand['palm_breadth_mm']:.1f} mm across and {hand['palm_thickness_mm']:.1f} mm thick at the band's "
            f"default position.")
    ratio = hand["thickness_scale_ratio"]
    if ratio != 1.0:
        line += f" To reach that thickness the mesh was made {ratio:.2f} times as thick along the palm's normal."
    return line


def _readme(report: dict) -> str:
    """``report`` in plain sentences; the replay's hits, when there are any, come first.

    A hit of a movement without a dish names no dish; a report with ``table_estimated`` says so after the replay.
    """
    replay, fit, video = report["replay"], report["band_fit"], report.get("video")
    lines = ["EASYBITE HOLDER", "", report["reason"], ""]
    if video is not None and video["tracking_warnings"]:
        lines += ["About the tracking:"] + [f"- {w}" for w in video["tracking_warnings"]] + [""]
    if replay is not None and replay["hits"]:
        lines += ["Look at these first: " + replay["reason"], ""]
        for h in replay["hits"]:
            where = ("" if h["dish"] is None else f", with the {h['dish']} {h['from_edge_cm']:.1f} cm from the edge "
                                                  f"and {h['sideways_cm']:.1f} cm sideways")
            lines.append(f"- It hits {h['against']}, {h['depth_mm']:.1f} mm deep, in the {h['phase']} phase at "
                         f"{h['time_s']:.2f} s{where}.")
        lines += [DEPTH_NOTE, ""]
    if report["warnings"]:
        lines += ["Warnings:"] + [f"- {w}" for w in report["warnings"]] + [""]
    if video is None:
        lines.append(NO_MOVEMENT_GIVEN if replay is None else replay["reason"] if not replay["hits"] else
                     "The replay used the movements saved with the result; its hits are listed above.")
    else:
        if replay is not None and not replay["hits"]:
            lines.append(replay["reason"])
        if video["replay_line"] is not None:
            lines.append(video["replay_line"] + (" Its hits are listed above." if replay and replay["hits"] else ""))
        elif replay is None:
            lines.append(NO_MOVEMENT_GIVEN)
    if report.get("table_estimated"):
        lines.append(TABLE_ESTIMATED)
    pose = Pose(**report["pose"])
    request = report["request"]
    again = (f"To score it again: easybite score {pose_option(pose)}" if video is None
             else f"To score it again on the track: {video['score_command']}")
    scale = "default" if request["scale"] is None else f"{request['scale']:g}"
    position = ("default position" if request["toward_fingers_mm"] is None
                else f"{request['toward_fingers_mm']:g} mm")
    hand = report.get("custom_hand")
    band = ("shaped to the uploaded hand" if request["clip"] == CONTOURED_CLIP
            else f"{request['clip']} clip at scale {scale}")
    lines += ["", f"The pose: {pose_words(pose)}.", again,
              f"The utensil: {report['config']['utensil']}. The band: {band}, "
              f"closed end on the {request['closed_end'].replace('_', ' ')} side, "
              f"{position} toward the fingers from the palm's centre."]
    if hand is not None:
        lines.append(_hand_line(request["hand"], hand))
    if fit is not None:
        gap = f"{fit['gap_mm']:.1f} mm" if fit["gap_mm"] is not None else "open"
        lines.append(
            f"The band's fit: {gap} between the plate and the arm, palm thickness "
            f"{fit['palm_thickness_mm']:.1f} mm, {fit['inner_length_mm']:.1f} mm inside the closed end, palm "
            f"breadth {fit['palm_breadth_mm']:.1f} mm, overlap with the "
            f"{'model' if hand is None else 'uploaded'} hand {fit['overlap_mm']:.1f} mm, "
            f"thinnest part {fit['thinnest_mm']:.1f} mm.")
    if report["mass_g"] is not None:
        lines += [f"The holder weighs about {report['mass_g']:.0f} g." if report["mass_note"] is None
                  else f"The holder weighs about {report['mass_g']:.0f} g. {report['mass_note']}"]
    if report["attaches_to"]:
        lines.append(f"The bridge joins the band at its {', '.join(report['attaches_to'])}.")
    if report["band_to_seat_mm"] is not None:
        lines.append(f"The utensil's seat is {report['band_to_seat_mm']:.1f} mm from the band.")
    if report["screw_side"]:
        lines.append(f"The screw points {report['screw_side']}.")
    if report["outcome"] == "built":            # a holder that was not built has no openings to report
        if report["strap_openings"]:
            length, width = (report["settings"][f"strap_opening_{k}_mm"]["value"] for k in ("length", "width"))
            lines.append(f"Strap openings: {report['strap_openings']} ({length:g} × {width:g} mm, for a strap "
                         f"{length - STRAP_PLAY_MM:g} mm wide).")
        else:
            lines.append("Strap openings: none.")
    if report["mirrored"]:
        lines.append("The holder is for the left arm: the right arm's holder mirrored, with a right-handed thread.")
    lines += ["", "Settings (millimetres unless named otherwise; the source of each is in holder.json):"]
    lines += [f"- {name}: {v['value']:g} ({v['source']})" for name, v in report["settings"].items()]
    lines += ["", "Files: holder.stl is the holder, screw.stl the screw, pocket-test.stl the pocket and its boss "
                  "alone: print that first to check that the utensil and the screw fit. holder.json has all the "
                  "numbers above.", ""]
    lines += report["notices"]
    if video is not None:
        lines += video["claims"]
    return "\n".join(lines) + "\n"


def _stl(mesh: trimesh.Trimesh) -> bytes:
    return bytes(mesh.export(file_type="stl"))


def _files(holder: Holder, replay: Replay | None, video: Mapping | None = None) -> list[tuple[str, bytes]]:
    """The files of a built holder, by name and content; none for a holder that was not built."""
    if holder.outcome != "built" or holder.holder is None or holder.screw is None or holder.test_piece is None:
        return []
    report = holder_report(holder, replay, video)
    text = json.dumps(report, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    return [(HOLDER_FILE, _stl(holder.holder)), (SCREW_FILE, _stl(holder.screw)),
            (TEST_FILE, _stl(holder.test_piece)), (REPORT_FILE, text.encode("utf-8")),
            (README_FILE, _readme(report).encode("utf-8"))]


def write_holder(folder: Path, holder: Holder, replay: Replay | None, video: Mapping | None = None) -> list[Path]:
    """Write a built holder's files into ``folder`` (made if need be) and return their paths, in order.

    A holder that was refused or ended in an error writes nothing, not even the folder, and gives ``[]``.
    ``video`` is a video run's (see the module); a level 1 holder has none.
    """
    files = _files(holder, replay, video)
    if not files:
        return []
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, content in files:
        (folder / name).write_bytes(content)
        paths.append(folder / name)
    return paths


def holder_zip(holder: Holder, replay: Replay | None, video: Mapping | None = None) -> bytes:
    """The files of ``write_holder`` as one zip archive (``HOLDER_ZIP``), or ``b""`` for a holder that was not built.

    Every entry has the fixed date 1980-01-01, so the same holder gives the same bytes. ``video`` is a video run's
    (see the module); a level 1 holder has none, and its zip is exactly as it was.
    """
    files = _files(holder, replay, video)
    if not files:
        return b""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    return buffer.getvalue()


def _stored_conditions(data: Mapping, conditions: tuple[str, ...], folder: Path, path: Path) -> tuple[str, ...]:
    """The result's conditions as the run can read them: a packaged preset by its name, any other from the text the
    result keeps (``user_conditions``), written into ``folder`` under the name the result gives it.

    The file is named exactly as the result names the condition (``my-elbow``, or ``my-elbow.toml`` for a condition
    file), so ``saved_config`` names it as the result did, and neither the user's conditions folder nor the current
    folder is read.
    """
    stored = data.get("user_conditions", {})
    if not isinstance(stored, Mapping):
        raise ConfigError(f"{path}: user_conditions must be a table of condition texts")
    packaged = packaged_presets()
    out = []
    for name in conditions:
        if name in stored:
            text = stored[name]
            if not isinstance(text, str) or not name or name in (".", "..") or "/" in name or "\\" in name:
                raise ConfigError(f"{path}: the kept condition {name!r} cannot be read")
            folder.mkdir(parents=True, exist_ok=True)
            file = folder / name
            file.write_text(text, encoding="utf-8")
            out.append(str(file))
        elif name in packaged:
            out.append(name)
        else:
            raise ConfigError(f"{path}: the condition {name} is not a packaged preset and the result does not keep "
                              f"its text (user_conditions)")
    return tuple(out)


def _stored_utensil(data: Mapping, name: str, path: Path) -> str:
    """The path of the result's own utensil ``name`` in the user's uploaded utensils folder, once its STL (by SHA-256)
    and description are found to be the ones the result keeps (``utensil_files``)."""
    if not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ConfigError(f"{path}: the result's utensil {name!r} is not a file name")
    base = utensils_folder().resolve()
    found = (base / name).resolve()
    if found.parent != base or not found.is_file():
        raise ConfigError(f"the result's utensil {name} is not in your utensils folder ({utensils_folder()}); "
                          f"upload it in the interface first")
    kept = data.get("utensil_files")
    if (not isinstance(kept, Mapping) or not isinstance(kept.get("stl_sha256"), str)
            or not isinstance(kept.get("description"), str)):
        raise ConfigError(f"{path}: the result does not keep the SHA-256 and description of its utensil {name} "
                          f"(utensil_files), so the utensil in your folder cannot be checked")
    try:
        sha = hashlib.sha256(found.read_bytes()).hexdigest()
        description = found.with_suffix(".toml").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"utensil {found}: cannot read its files: {getattr(e, 'strerror', None) or e}") from None
    differs = ("its STL's SHA-256 differs" if sha != kept["stl_sha256"] else
               "its description differs" if description != kept["description"] else None)
    if differs:
        raise ConfigError(f"the utensil {name} in your utensils folder is not the one the result was run with "
                          f"({differs}); upload the result's own utensil")
    return str(found)


def pose_from_result_file(path: Path, label: str, folder: Path) -> tuple[RunConfig, Pose, Mapping]:
    """The run, the pose and the pose's entry of the saved result ``path``, for the pose labelled ``label``.

    The run is the one the result saved, from the files it keeps. A condition that is not a packaged preset is
    taken from its text in the result, written into ``folder`` (a scratch folder the caller keeps while the run is
    used and removes after), never from the user's file of that name now. A utensil that is not an example is
    looked up by its file name in the user's uploaded utensils folder, and must be the one the result was run
    with: the same STL (by its SHA-256) and description. Raises ``ConfigError`` when the file cannot be read, is
    not a result file, has no such label, names a condition it does not keep, names a utensil that is not in the
    folder or not the same, or has a found movement that cannot be read or that names a dish when the run has
    none.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e.strerror or e}") from None
    except ValueError:
        raise ConfigError(f"{path} is not a result file: it is not JSON") from None
    if not isinstance(data, dict) or not isinstance(data.get("config"), dict) or not isinstance(data.get("poses"), list):
        raise ConfigError(f"{path} is not a result file: it has no config and poses")
    entries = [e for e in data["poses"] if isinstance(e, dict)]
    labels = [str(e.get("label")) for e in entries]
    if label not in labels:
        raise ConfigError(f"no pose labelled {label!r}; the file has: {', '.join(labels)}")
    entry = entries[labels.index(label)]
    cfg = config_from_dict(data["config"])
    if cfg.utensil not in KINDS:
        cfg = replace(cfg, utensil=_stored_utensil(data, saved_name(cfg.utensil, "utensil"), path))
    cfg = replace(cfg, conditions=_stored_conditions(data, cfg.conditions, Path(folder), path))
    try:
        pose = Pose(**{field: float(entry["pose"][field]) for field in POSE_FIELDS})
    except (KeyError, TypeError, ValueError):
        raise ConfigError(f"{path}: the pose labelled {label!r} has no readable six pose numbers") from None
    try:
        movements = movements_from_file(entry)
    except ValueError as e:
        raise ConfigError(f"{path}: the pose labelled {label!r} has a movement that cannot be read: {e}") from None
    if cfg.scene.no_dish and any(m.dish is not None for m in movements):
        raise ConfigError(f"{path}: the saved run has no dish, but its poses were solved with one; it cannot be "
                          f"replayed")
    return cfg, pose, entry
