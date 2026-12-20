"""The track file: one JSON file that holds everything tracking a clip gave.

The layout is spec section 5.10. Lengths are written in the unit the key
names (``_mm``, ``_cm``) and angles in degrees; in memory they are metres
and radians as in ``types.py``. Arrays are nested lists with ``null`` for
NaN, and every number is rounded to 6 decimals, so writing a track read from
a file gives the same bytes. The clip is named by its file name only, never
by a path. Some keys only help a reader of the file (``tracker.frames``,
``retarget.fps``, ``retarget.errors``): they are worked out from the rest
on writing and not read back.

A landmarks file holds what a ``RawTrack`` is: the track file's ``format``,
``source``, ``tracker``, ``camera.drift_deg`` and ``landmarks``.

A file of another ``format`` is refused, never converted: the clip is
tracked again.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from importlib import metadata as package_metadata
from pathlib import Path
from typing import NoReturn

import numpy as np

from easybite.condition import JOINTS
from easybite.hand import FINGERS
from easybite.values import ConfigError
from easybite.video.types import LANDMARKS, SIDES, Bite, RawTrack, Retarget, Track

FORMAT = 1
DECIMALS = 6

ERROR_SERIES: tuple[str, ...] = ("palm_orientation_deg", "wrist_to_mouth_mm", "trunk_deg", "upper_arm_deg",
                                 "forearm_deg")
PHASES: tuple[str, ...] = ("load", "carry", "mouth", "return")
PITCH_FROM: tuple[str, ...] = ("person", "typed")
DRIFT_AXES: tuple[str, ...] = ("roll", "tilt", "pan")
# The finger angles on the raw frames: three per finger, four for the thumb.
_FINGER_COLUMNS = {**{f: 3 for f in FINGERS}, "thumb": 4}
# RawTrack.metadata's keys, in their order in memory.
METADATA_KEYS: tuple[str, ...] = ("backend", "backbone", "revision", "source_fps", "duration_s", "sample_fps",
                                  "coverage", "device", "filename")
# Where each metadata key is written: (its key, the file's key, text or a number), in the file's order;
# tracker.frames is written between sample_fps and detection_coverage.
_SOURCE = (("filename", "filename", str), ("duration_s", "duration_s", float), ("source_fps", "fps", float))
_TRACKER = (("backend", "backend", str), ("backbone", "backbone", str), ("revision", "revision", str),
            ("sample_fps", "sample_fps", float), (None, "frames", int), ("coverage", "detection_coverage", float),
            ("device", "device", str))


# Writing.

def _round(x: float) -> float:
    return round(float(x), DECIMALS) + 0.0           # + 0.0 writes -0.0 as 0.0


def _scalar(x, where: str) -> float:
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"{where} must be a finite number, got {x}")
    return _round(x)


def _rounded(a) -> np.ndarray:
    """``a`` as floats rounded as they are written, NaN kept."""
    a = np.asarray(a, dtype=float)
    if np.isinf(a).any():
        raise ValueError("an array to write holds an infinite value")
    return np.array([x if math.isnan(x) else _round(x) for x in a.ravel().tolist()], dtype=float).reshape(a.shape)


def _listed(a: np.ndarray):
    """A rounded array as nested lists with None for NaN."""
    if a.ndim == 0:
        return None if math.isnan(a) else float(a)
    return [_listed(x) for x in a]


def _array(a) -> list:
    return _listed(_rounded(a))


def _filename(name) -> str:
    return re.split(r"[\\/]", str(name))[-1]


def _version() -> str:
    try:
        return package_metadata.version("easybite")
    except package_metadata.PackageNotFoundError:
        return "unknown"


def _metadata(meta: dict, frames: int) -> tuple[dict, dict]:
    unknown = [k for k in meta if k not in METADATA_KEYS]
    if unknown:
        raise ValueError(f"metadata keys a track file has no place for: {unknown}")

    def value(key, kind):
        if key == "filename":
            return _filename(meta[key])
        return str(meta[key]) if kind is str else _scalar(meta[key], key)

    source = {name: value(key, kind) for key, name, kind in _SOURCE if key in meta}
    tracker = {name: frames if key is None else value(key, kind) for key, name, kind in _TRACKER
               if key is None or key in meta}
    return source, tracker


def _drift(drift: dict | None):
    if drift is None:
        return None
    if set(drift) != set(DRIFT_AXES):
        raise ValueError(f"camera drift must have {DRIFT_AXES}, got {sorted(drift)}")
    return {k: _scalar(drift[k], f"camera drift {k}") for k in DRIFT_AXES}


def _landmarks(raw: RawTrack) -> dict:
    missing = [n for n in LANDMARKS if n not in raw.joints]
    if missing:
        raise ValueError(f"landmarks missing: {missing}")
    return {"stature_m": _scalar(raw.stature_m, "stature_m"), "times_s": _array(raw.times_s),
            "detected": [bool(x) for x in raw.detected],
            "joints": {name: _array(raw.joints[name]) for name in LANDMARKS}}


def _count(x, where: str) -> int:
    """``x`` as a whole number of at least 0; anything else is a ``ValueError`` naming ``where``."""
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 0:
        raise ValueError(f"{where} must be a whole number of at least 0, got {x!r}")
    return int(x)


def _maybe(x: float) -> float | None:
    return None if math.isnan(x) else _round(x)


def _errors(series: dict[str, np.ndarray], times: np.ndarray, mouth_time_s: float) -> dict:
    """Each error's median and 95th percentile, and the wrist-to-mouth error at the mouth instant (spec 5.6).

    Worked out from the rounded values written, so a track read back gives the same numbers.
    """
    out = {}
    for k, a in series.items():
        finite = a[np.isfinite(a)]
        out[k] = {"median": _round(np.median(finite)) if finite.size else None,
                  "p95": _round(np.percentile(finite, 95)) if finite.size else None}
    if times.size:
        i = int(np.argmin(np.abs(times - _round(mouth_time_s))))
        out["wrist_to_mouth_mm"]["at_mouth"] = _maybe(float(series["wrist_to_mouth_mm"][i]))
    return out


def _flat(values) -> list:
    return _array(np.asarray(values, dtype=float).reshape(-1))


def _check_keys(table: dict, expected, what: str) -> None:
    if set(table) != set(expected):
        raise ValueError(f"{what} must have {tuple(expected)}, got {sorted(table)}")


def _track_dict(track: Track) -> dict:
    raw, ret, bite = track.raw, track.retarget, track.bite
    source, tracker = _metadata(raw.metadata, len(raw.times_s))
    for k in ("fell_back", "typed"):
        if k in track.body:
            raise ValueError(f"{k} is not a [body] fraction")
    for name, table in (("hand_posture", bite.hand_posture), ("posture_spread_deg", bite.posture_spread_deg)):
        _check_keys(table, _FINGER_COLUMNS, name)
        for k, n in _FINGER_COLUMNS.items():
            if np.asarray(table[k]).shape != (n,):
                raise ValueError(f"{name}[{k!r}] must hold {n} angles, got {table[k]!r}")
    _check_keys(ret.error_series, ERROR_SERIES, "error_series")
    _check_keys(ret.finger_deg, _FINGER_COLUMNS, "finger_deg")
    _check_keys(ret.observed_range_deg, JOINTS, "observed_range_deg")
    times = _rounded(ret.times_s)
    series = {k: _rounded(ret.error_series[k]) for k in ERROR_SERIES}
    fps = _round((len(times) - 1) / (times[-1] - times[0])) if len(times) > 1 and times[-1] > times[0] else None
    return {
        "format": FORMAT,
        "easybite_version": _version(),
        "person": {"height_cm": _scalar(track.height_cm, "height_cm"), "arm": str(track.arm)},
        "source": source,
        "tracker": tracker,
        "camera": {"pitch_deg": _scalar(track.camera_pitch_deg, "camera_pitch_deg"),
                   "pitch_from": str(track.camera_pitch_from), "drift_deg": _drift(raw.camera_drift_deg)},
        "landmarks": _landmarks(raw),
        "body": {**{k: _scalar(v, k) for k, v in track.body.items()},
                 "fell_back": [str(k) for k in track.body_fell_back],
                 "typed": [str(k) for k in track.body_typed]},
        "hand_posture": {**{k: _flat(bite.hand_posture[k]) for k in _FINGER_COLUMNS},
                         "spread_deg": {k: _flat(bite.posture_spread_deg[k]) for k in _FINGER_COLUMNS}},
        "retarget": {
            "fps": fps,
            "joints": list(JOINTS),
            "times_s": _listed(times),
            "q_deg": _array(np.degrees(ret.Q)),
            "errors": _errors(series, times, bite.mouth_time_s),
            "error_series": {k: _listed(series[k]) for k in ERROR_SERIES},
            "observed_range_deg": {j: [_scalar(x, j) for x in ret.observed_range_deg[j]] for j in JOINTS},
            "trimmed_s": [_scalar(x, "trimmed_s") for x in ret.trimmed_s],
            "jump_frames": _count(ret.jump_frames, "jump_frames"),
            "finger_deg": {k: _array(ret.finger_deg[k]) for k in _FINGER_COLUMNS},
        },
        "bite": {
            "mouth_time_s": _scalar(bite.mouth_time_s, "mouth_time_s"),
            "load_time_s": _scalar(bite.load_time_s, "load_time_s"),
            "mouth_window_s": [_scalar(x, "mouth_window_s") for x in bite.mouth_window_s],
            "load_window_s": [_scalar(x, "load_window_s") for x in bite.load_window_s],
            "phases": [str(p) for p in bite.phases],
            "food_point_in_palm_mm": _array(1000.0 * np.asarray(bite.food_point_palm_m, dtype=float)),
            "scoop_point_cm": _array(100.0 * np.asarray(bite.scoop_point_m, dtype=float)),
            "table_height_cm": _scalar(100.0 * bite.table_height_m, "table_height_m"),
            "edge_distance_cm": _scalar(100.0 * bite.edge_distance_m, "edge_distance_m"),
            "warnings": [str(w) for w in bite.warnings],
        },
    }


def _dumps(node, depth: int = 0) -> str:
    """JSON indented by two spaces, with each list of plain values on one line."""
    pad, end = "  " * (depth + 1), "  " * depth
    if isinstance(node, dict) and node:
        items = [f"{pad}{json.dumps(k)}: {_dumps(v, depth + 1)}" for k, v in node.items()]
        return "{\n" + ",\n".join(items) + "\n" + end + "}"
    if isinstance(node, list) and any(isinstance(v, (list, dict)) for v in node):
        return "[\n" + ",\n".join(pad + _dumps(v, depth + 1) for v in node) + "\n" + end + "]"
    return json.dumps(node, allow_nan=False, ensure_ascii=False)


def _write(path: Path, d: dict) -> None:
    Path(path).write_text(_dumps(d) + "\n", encoding="utf-8")


# What a track keeps: the values a track file gives back, without writing one.

def kept_times(times) -> np.ndarray:
    """Times (or any array) as a track file keeps them: rounded as written, NaN kept."""
    return _rounded(times)


def kept_number(x: float, where: str) -> float:
    """A number as a track file keeps it."""
    return _scalar(x, where)


def kept_body(body: dict[str, float]) -> dict[str, float]:
    """``[body]`` fractions as a track file keeps them."""
    return {k: _scalar(v, k) for k, v in body.items()}


def kept_retarget(ret: Retarget) -> Retarget:
    """``ret`` exactly as ``read_track`` gives it back after ``write_track``: every number rounded as written."""
    return Retarget(times_s=_rounded(ret.times_s), Q=np.radians(_rounded(np.degrees(ret.Q))),
                    finger_deg={k: _rounded(v) for k, v in ret.finger_deg.items()},
                    error_series={k: _rounded(v) for k, v in ret.error_series.items()},
                    observed_range_deg={j: tuple(_scalar(x, j) for x in v) for j, v in ret.observed_range_deg.items()},
                    trimmed_s=tuple(_scalar(x, "trimmed_s") for x in ret.trimmed_s),
                    jump_frames=_count(ret.jump_frames, "jump_frames"))


def kept_bite(bite: Bite) -> Bite:
    """``bite`` exactly as ``read_track`` gives it back after ``write_track``."""
    return Bite(mouth_time_s=_scalar(bite.mouth_time_s, "mouth_time_s"),
                load_time_s=_scalar(bite.load_time_s, "load_time_s"),
                mouth_window_s=tuple(_scalar(x, "mouth_window_s") for x in bite.mouth_window_s),
                load_window_s=tuple(_scalar(x, "load_window_s") for x in bite.load_window_s),
                phases=tuple(str(p) for p in bite.phases),
                food_point_palm_m=_rounded(1000.0 * np.asarray(bite.food_point_palm_m, dtype=float)) / 1000.0,
                scoop_point_m=_rounded(100.0 * np.asarray(bite.scoop_point_m, dtype=float)) / 100.0,
                table_height_m=_scalar(100.0 * bite.table_height_m, "table_height_m") / 100.0,
                edge_distance_m=_scalar(100.0 * bite.edge_distance_m, "edge_distance_m") / 100.0,
                hand_posture={k: _rounded(np.reshape(v, -1)).tolist() for k, v in bite.hand_posture.items()},
                posture_spread_deg={k: _rounded(np.reshape(v, -1)).tolist() for k, v in bite.posture_spread_deg.items()},
                warnings=tuple(str(w) for w in bite.warnings))


def write_track(path: Path, track: Track) -> None:
    """Write ``track`` to ``path`` as a track file (spec 5.10)."""
    _write(path, _track_dict(track))


def write_landmarks(path: Path, raw: RawTrack) -> None:
    """Write ``raw`` alone to ``path``: a track file's format, source, tracker, camera drift and landmarks."""
    source, tracker = _metadata(raw.metadata, len(raw.times_s))
    _write(path, {"format": FORMAT, "easybite_version": _version(), "source": source, "tracker": tracker,
                  "camera": {"drift_deg": _drift(raw.camera_drift_deg)}, "landmarks": _landmarks(raw)})


def track_sha256(path: Path) -> str:
    """The SHA-256 of the file at ``path``, in hexadecimal."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Reading.

class _Bad(Exception):
    pass


class _File:
    """A parsed track or landmarks file, read with a plain sentence for whatever is wrong in it."""

    def __init__(self, path: Path):
        self.path = Path(path)
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise ConfigError(f"There is no track file {self.path}.") from None
        except OSError as e:
            raise ConfigError(f"The track file {self.path} cannot be read ({e.strerror or e}).") from None
        except UnicodeDecodeError:
            self.fail("it is not text")
        try:
            self.d = json.loads(text, parse_constant=self._constant)
        except (json.JSONDecodeError, _Bad):
            self.fail("it is not JSON")
        if not isinstance(self.d, dict):
            self.fail("it is not a table of named entries")
        fmt = self.at("format")
        if isinstance(fmt, bool) or fmt != FORMAT:
            raise ConfigError(f"{self.path} is a track file of format {json.dumps(fmt)[:20]}, which this version "
                              f"of easybite cannot read; track the clip again.")

    @staticmethod
    def _constant(name: str):
        raise _Bad(name)

    def fail(self, what: str) -> NoReturn:
        raise ConfigError(f"{self.path} is not a track file easybite can read: {what}.")

    def at(self, *keys: str):
        node, where = self.d, []
        for k in keys:
            if not isinstance(node, dict):
                self.fail(f"{'.'.join(where)} should be a table of named entries")
            if k not in node:
                self.fail(f"it has no {'.'.join([*where, k])}")
            node = node[k]
            where.append(k)
        return node

    def table(self, *keys: str) -> dict:
        node = self.at(*keys)
        if not isinstance(node, dict):
            self.fail(f"{'.'.join(keys)} should be a table of named entries")
        return node

    def number(self, *keys: str) -> float:
        x = self.at(*keys)
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            self.fail(f"{'.'.join(keys)} should be a number")
        return float(x)

    def count(self, *keys: str) -> int:
        x = self.at(*keys)
        if isinstance(x, bool) or not isinstance(x, int) or x < 0:
            self.fail(f"{'.'.join(keys)} should be a whole number of at least 0")
        return x

    def text(self, *keys: str, allowed: tuple[str, ...] | None = None) -> str:
        x = self.at(*keys)
        if not isinstance(x, str) or (allowed is not None and x not in allowed):
            self.fail(f"{'.'.join(keys)} should be " + (" or ".join(allowed) if allowed else "text"))
        return x

    def texts(self, *keys: str, allowed: tuple[str, ...] | None = None, count: int | None = None) -> tuple[str, ...]:
        x = self.at(*keys)
        if not isinstance(x, list) or (count is not None and len(x) != count) or not all(
                isinstance(v, str) and (allowed is None or v in allowed) for v in x):
            what = f"a list of {count}" if count is not None else "a list of"
            self.fail(f"{'.'.join(keys)} should be {what} " + (" or ".join(allowed) if allowed else "texts"))
        return tuple(x)

    def floats(self, *keys: str, shape: tuple[int | None, ...], nulls: bool = True) -> np.ndarray:
        """The array at ``keys`` of ``shape`` (None: any length), null read as NaN where ``nulls``."""
        def walk(x, dims):
            if not dims:
                if x is None and nulls:
                    return math.nan
                if isinstance(x, bool) or not isinstance(x, (int, float)):
                    raise _Bad
                return float(x)
            if not isinstance(x, list) or (dims[0] is not None and len(x) != dims[0]):
                raise _Bad
            return [walk(v, dims[1:]) for v in x]

        try:
            values = walk(self.at(*keys), shape)
        except _Bad:
            numbers = "numbers" if nulls else "numbers, none of them null"
            n = lambda s: "a list of" if s is None else f"{s}"                     # noqa: E731
            what = f"{n(shape[0])} {numbers}" if len(shape) == 1 else f"{n(shape[0])} rows of {shape[1]} {numbers}"
            self.fail(f"{'.'.join(keys)} should be {what}")
        a = np.array(values, dtype=float)
        return a if a.ndim == len(shape) else a.reshape([0 if s is None else s for s in shape])

    def pair(self, *keys: str) -> tuple[float, float]:
        a = self.floats(*keys, shape=(2,), nulls=False)
        return float(a[0]), float(a[1])

    def bools(self, *keys: str, count: int) -> np.ndarray:
        x = self.at(*keys)
        if not isinstance(x, list) or len(x) != count or not all(isinstance(v, bool) for v in x):
            self.fail(f"{'.'.join(keys)} should be a list of {count} true or false values")
        return np.array(x, dtype=bool)


def _read_metadata(f: _File) -> dict:
    source, tracker = f.table("source"), f.table("tracker")
    found = {}
    for section, table, entries in (("source", source, _SOURCE), ("tracker", tracker, _TRACKER)):
        for key, file_key, kind in entries:
            if key is not None and file_key in table:
                found[key] = f.text(section, file_key) if kind is str else f.number(section, file_key)
    return {k: found[k] for k in METADATA_KEYS if k in found}


def _read_raw(f: _File) -> RawTrack:
    times = f.floats("landmarks", "times_s", shape=(None,), nulls=False)
    T = len(times)
    joints = {name: f.floats("landmarks", "joints", name, shape=(T, 3)) for name in LANDMARKS}
    drift = f.at("camera", "drift_deg")
    if drift is not None:
        drift = {k: f.number("camera", "drift_deg", k) for k in DRIFT_AXES}
    return RawTrack(times_s=times, detected=f.bools("landmarks", "detected", count=T), joints=joints,
                    stature_m=f.number("landmarks", "stature_m"), camera_drift_deg=drift,
                    metadata=_read_metadata(f))


def _read_retarget(f: _File, T: int) -> Retarget:
    if f.at("retarget", "joints") != list(JOINTS):
        f.fail("retarget.joints should name easybite's 11 joints in their order")
    times = f.floats("retarget", "times_s", shape=(None,), nulls=False)
    N = len(times)
    return Retarget(
        times_s=times,
        Q=np.radians(f.floats("retarget", "q_deg", shape=(N, len(JOINTS)))),
        finger_deg={k: f.floats("retarget", "finger_deg", k, shape=(T, n)) for k, n in _FINGER_COLUMNS.items()},
        error_series={k: f.floats("retarget", "error_series", k, shape=(N,)) for k in ERROR_SERIES},
        observed_range_deg={j: f.pair("retarget", "observed_range_deg", j) for j in JOINTS},
        trimmed_s=f.pair("retarget", "trimmed_s"),
        jump_frames=f.count("retarget", "jump_frames"),
    )


def _posture(f: _File, *keys: str, skip: str | None = None) -> dict[str, list[float]]:
    """Each finger's angles and the thumb's at ``keys``: 3 for a finger, 4 for the thumb, nothing else."""
    for k in f.table(*keys):
        if k != skip and k not in _FINGER_COLUMNS:
            f.fail(f"{'.'.join([*keys, k])} is not one of {', '.join(_FINGER_COLUMNS)}")
    return {k: f.floats(*keys, k, shape=(n,)).tolist() for k, n in _FINGER_COLUMNS.items()}


def _read_bite(f: _File, N: int) -> Bite:
    return Bite(
        mouth_time_s=f.number("bite", "mouth_time_s"),
        load_time_s=f.number("bite", "load_time_s"),
        mouth_window_s=f.pair("bite", "mouth_window_s"),
        load_window_s=f.pair("bite", "load_window_s"),
        phases=f.texts("bite", "phases", allowed=PHASES, count=N),
        food_point_palm_m=f.floats("bite", "food_point_in_palm_mm", shape=(3,), nulls=False) / 1000.0,
        scoop_point_m=f.floats("bite", "scoop_point_cm", shape=(3,), nulls=False) / 100.0,
        table_height_m=f.number("bite", "table_height_cm") / 100.0,
        edge_distance_m=f.number("bite", "edge_distance_cm") / 100.0,
        hand_posture=_posture(f, "hand_posture", skip="spread_deg"),
        posture_spread_deg=_posture(f, "hand_posture", "spread_deg"),
        warnings=f.texts("bite", "warnings"),
    )


def read_track(path: Path) -> Track:
    """The track in the track file at ``path``; ``ConfigError`` with a sentence if it cannot be used."""
    f = _File(path)
    raw = _read_raw(f)
    retarget = _read_retarget(f, len(raw.times_s))
    body = f.table("body")
    fractions = {k: f.number("body", k) for k in body if k not in ("fell_back", "typed")}
    return Track(
        height_cm=f.number("person", "height_cm"),
        arm=f.text("person", "arm", allowed=SIDES),
        camera_pitch_deg=f.number("camera", "pitch_deg"),
        camera_pitch_from=f.text("camera", "pitch_from", allowed=PITCH_FROM),
        raw=raw,
        body=fractions,
        body_fell_back=f.texts("body", "fell_back"),
        body_typed=f.texts("body", "typed"),
        retarget=retarget,
        bite=_read_bite(f, len(retarget.times_s)),
    )


def read_landmarks(path: Path) -> RawTrack:
    """The landmarks in a landmarks file or a whole track file at ``path``; ``ConfigError`` as ``read_track``."""
    return _read_raw(_File(path))
