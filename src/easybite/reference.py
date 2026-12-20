"""A chosen pose written out for a designer to model a holder around.

``export_reference`` writes five files into a folder:

- ``hand.stl``: the hand the run simulates (the person's hand size, the
  run's hand posture), one closed body;
- ``utensil.stl``: the run's utensil placed at the pose, one closed body;
- ``reference.stl``: both in one file, as two separate bodies (not joined),
  so a designer can import the scene at once and still tell them apart;
- ``pose.json``: the six pose numbers, the person, the conditions, the hand
  posture, the utensil and the notice, and ``"mirrored"`` (true for a left
  arm, whose meshes are mirrored in z), with sorted keys and no time stamps,
  so the same export gives the same bytes; a user's condition and an
  uploaded utensil are kept in it too (``evaluate.run_files``), named by
  their file names, never by a path;
- ``README.txt``: what the files are, their frame and their units.

Every mesh is in the **palm frame** (see ``pose.py`` and
``docs/palm-frame.md``) and in millimetres. The model is built for a right
arm; for a left arm every mesh is mirrored in z (toward the thumb), so the
thumb of the left hand is on the −z side, and mirroring reverses the faces'
winding so every body keeps its outward normals.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import numpy as np
import trimesh

from easybite.evaluate import RunConfig, _utensil, run_defaults, run_files, run_settings, saved_name
from easybite.hand import FINGERS, hand_mesh, hand_shape, is_per_finger
from easybite.person import body_dims
from easybite.pose import Pose, pose_matrix
from easybite.values import NOTICE, TABLE_REST_NOTE, Sourced

HAND_FILE = "hand.stl"
UTENSIL_FILE = "utensil.stl"
REFERENCE_FILE = "reference.stl"
POSE_FILE = "pose.json"
README_FILE = "README.txt"

_MM_PER_M = 1000.0
_MIRROR_Z = np.diag([1.0, 1.0, -1.0, 1.0])


def _plain_angles(x: object) -> list[float]:
    return list(x.value if isinstance(x, Sourced) else x)


def _posture_dict(posture: str | Mapping, defaults: dict) -> dict:
    """The hand posture as its name (``None`` for a table) and its angles in degrees.

    The fingers are ``fingers_deg`` for the shared form, or ``index_deg``,
    ``middle_deg``, ``ring_deg`` and ``little_deg`` for the per-finger form.
    """
    table = defaults["hand"]["postures"][posture] if isinstance(posture, str) else posture
    if is_per_finger(table):
        fingers = {f"{finger}_deg": _plain_angles(table[finger]) for finger in FINGERS}
    else:
        fingers = {"fingers_deg": _plain_angles(table["fingers"])}
    return {"name": posture if isinstance(posture, str) else None, **fingers,
            "thumb_deg": _plain_angles(table["thumb"])}


def _in_file_frame(mesh: trimesh.Trimesh, left: bool) -> trimesh.Trimesh:
    """``mesh`` (palm frame, metres) in millimetres, mirrored in z for a left arm."""
    out = mesh.copy()
    out.apply_scale(_MM_PER_M)
    if left:
        out.apply_transform(_MIRROR_Z)     # trimesh reverses the winding of a reflection
    return out


def _readme(label: str, cfg: RunConfig, pose: Pose, posture: dict, utensil_name: str,
            notes: list[str]) -> str:
    left = cfg.person.arm == "left"
    thumb = (-pose.toward_thumb_mm if left else pose.toward_thumb_mm) + 0.0     # + 0.0: no -0
    posture_name = posture["name"] or "custom"
    lines = [
        f"easybite reference export: {label}",
        "",
        f"{HAND_FILE}       the hand of a {cfg.person.height_cm:g} cm person ({cfg.person.arm} arm, "
        f"{posture_name} posture).",
        f"{UTENSIL_FILE}    the utensil ({utensil_name}) placed at the pose.",
        f"{REFERENCE_FILE}  the hand and the utensil together, as two separate bodies.",
        f"{POSE_FILE}      the six pose numbers, the person, the conditions and the hand posture.",
        "",
        "All meshes are in millimetres, in the palm frame: the origin is the centre of the palm "
        "on the skin; x points toward the fingers, y out of the palm, "
        + ("z away from the thumb. This is a left arm: the meshes are the simulated right hand "
           "and utensil mirrored in z." if left else "z toward the thumb."),
    ]
    lines += [
        f"The handle seat (where a holder grips the utensil) is at x = {pose.toward_fingers_mm:g}, "
        f"y = {pose.out_of_palm_mm:g}, z = {thumb:g} mm.",
        f"Pose: toward fingers {pose.toward_fingers_mm:g} mm, out of palm {pose.out_of_palm_mm:g} mm, "
        f"toward thumb {pose.toward_thumb_mm:g} mm, swing toward fingers {pose.swing_toward_fingers_deg:g} deg, "
        f"tilt up {pose.tilt_up_deg:g} deg, roll {pose.roll_deg:g} deg.",
        "",
        NOTICE,
        *notes,
    ]
    return "\n".join(lines) + "\n"


def export_reference(folder: Path, cfg: RunConfig, pose: Pose, label: str = "pose") -> list[Path]:
    """Write the hand, the utensil at ``pose``, both together, the pose and a README into ``folder``.

    The hand is the one ``evaluate.build(cfg)`` simulates. Meshes are in the
    palm frame, in millimetres, mirrored in z for a left arm. ``folder`` is
    created if needed. Returns the paths written: ``hand.stl``,
    ``utensil.stl``, ``reference.stl``, ``pose.json``, ``README.txt``.
    Raises ``ConfigError`` for a malformed ``cfg``.
    """
    defaults = run_defaults(cfg)
    settings = run_settings(cfg, defaults)
    utensil = _utensil(cfg.utensil)
    shape = hand_shape(body_dims(cfg.person, defaults).hand_length, settings.hand_posture, defaults)
    left = cfg.person.arm == "left"

    placed = utensil.mesh.copy()
    placed.apply_transform(pose_matrix(pose))
    hand = _in_file_frame(hand_mesh(shape), left)
    tool = _in_file_frame(placed, left)
    both = trimesh.util.concatenate([hand, tool])      # two bodies side by side, never joined

    posture = _posture_dict(settings.hand_posture, defaults)
    notes = [TABLE_REST_NOTE] if settings.strength_reduced else []
    data = {"label": label, "units": "mm", "frame": "palm", "mirrored": left, "arm": cfg.person.arm,
            "pose": asdict(pose), "person": asdict(cfg.person),
            "conditions": [saved_name(c, "condition") for c in cfg.conditions],
            "hand_posture": posture, "utensil": {"name": utensil.name, "kind": utensil.kind},
            "notice": NOTICE, "notes": notes, **run_files(cfg)}

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / name for name in (HAND_FILE, UTENSIL_FILE, REFERENCE_FILE, POSE_FILE, README_FILE)]
    for path, mesh in zip(paths, (hand, tool, both)):
        path.write_bytes(trimesh.exchange.stl.export_stl(mesh))
    paths[3].write_text(json.dumps(data, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + "\n",
                        encoding="utf-8")
    paths[4].write_text(_readme(label, cfg, pose, posture, utensil.name, notes), encoding="utf-8")
    return paths
