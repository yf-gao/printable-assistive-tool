"""Compare a clip tracked at 30 frames a second with the same clip tracked at fewer (spec 7.2.3).

The design's rule: the default ``[video] sample_fps`` may drop from 30 to 12
only if, at every instant of the time both tracks cover, the palm's
orientation differs by under 2 degrees and the wrist-to-mouth vector by under
5 mm. Both tracks' movements are on a 30 Hz grid, but the two grids can start
at different times, so the second track's joint angles are interpolated
linearly onto the first track's instants. Each track is played on its own
model (``video.run.kinematic_config`` with its own proportions), as
``video.bite`` does, and the ``palm``, ``wrist`` and ``mouth`` sites are read
at each instant. The palm angle is the angle of the rotation between the two
palm frames; the wrist-to-mouth difference is the length of the difference of
the two vectors from the wrist to the mouth, each in its own track's world
frame.

It also prints what a user would see differ: the lines ``easybite track``
prints that are not the same, the scoop point, and the short list of the
video search on each track (spoon, the clip's hand posture, packaged
settings), with the distance between the two first poses' working ends.

    EASYBITE_MODELS_DIR=... uv run --no-sync easybite track CLIP --height CM --sample-fps 30 --out T30.json
    EASYBITE_MODELS_DIR=... uv run --no-sync easybite track CLIP --height CM --sample-fps 12 --out T12.json
    uv run --no-sync python tools/video_fewer_frames.py T30.json T12.json [--skip-start S]

The differences are printed over every instant both tracks cover, then at
the first track's mouth instant and over its mouth window (from its bite),
and, with ``--skip-start S``, again over the instants later than ``S`` seconds
from the clip's start (to see the rule without a fault at the clip's start). Nothing is written.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from easybite.evaluate import build
from easybite.pose import pose_matrix
from easybite.report import pose_option, short_list_label
from easybite.video.io import read_track
from easybite.video.report import STATUS_WORDS, tracked_prepared
from easybite.video.run import kinematic_config
from easybite.video.search import search
from easybite.values import load_defaults, number
from easybite.video.track import track_lines

PALM_LIMIT_DEG = 2.0
WRIST_MOUTH_LIMIT_MM = 5.0
_MM_PER_M = 1000.0
_JUMP_LIMIT_M_S = number(load_defaults(), "video", "max_hand_speed_m_s", least="positive")


def _sites(track, times: np.ndarray) -> dict[str, np.ndarray]:
    """The palm frame and the wrist-to-mouth vector of ``track`` at ``times``, its angles interpolated linearly."""
    grid = np.asarray(track.retarget.times_s, dtype=float)
    Q = np.asarray(track.retarget.Q, dtype=float)
    sim = build(kinematic_config(track.height_cm, track.body))
    palm, wrist_mouth = [], []
    for t in times:
        sim.set_q(np.array([np.interp(t, grid, Q[:, j]) for j in range(Q.shape[1])]))
        palm.append(sim.site_mat("palm"))
        wrist_mouth.append(sim.site_pos("mouth") - sim.site_pos("wrist"))
    return {"palm": np.array(palm), "wrist_mouth": np.array(wrist_mouth)}


def _fastest_hand(track) -> tuple[float, float]:
    """The wrist's fastest speed relative to the mouth between consecutive tracked frames (m/s, at the person's
    scale, as ``video.retarget`` measures a jump), and the time of the later frame."""
    raw = track.raw
    hand = np.asarray(raw.joints[f"wrist_{track.arm}"], dtype=float) - np.asarray(raw.joints["mouth"], dtype=float)
    t = np.asarray(raw.times_s, dtype=float)
    speed = (np.linalg.norm(np.diff(hand, axis=0), axis=1) * (track.height_cm / 100.0 / float(raw.stature_m))
             / np.diff(t))
    i = int(np.nanargmax(speed))
    return float(speed[i]), float(t[i + 1])


def _phase(track, t: float) -> str:
    times = np.asarray(track.retarget.times_s, dtype=float)
    return track.bite.phases[int(np.argmin(np.abs(times - t)))]


def _spans(times: np.ndarray, over: np.ndarray) -> str:
    """The runs of instants where ``over`` holds, as "a to b s"."""
    if not over.any():
        return "none"
    runs, start = [], None
    for i, flag in enumerate(over):
        if flag and start is None:
            start = i
        if start is not None and (not flag or i == len(over) - 1):
            end = i if flag else i - 1
            runs.append(f"{times[start]:.2f} to {times[end]:.2f} s" if end > start else f"{times[start]:.2f} s")
            start = None
    return ", ".join(runs)


def _shortlist(path: Path):
    prepared = tracked_prepared(read_track(path), utensil="spoon", hand_posture="clip", overrides=(),
                                check_hand=True, mouth_time_s=None, load_time_s=None)
    return prepared, search(prepared)


def _summary(name: str, values: np.ndarray, unit: str, limit: float, times: np.ndarray, track) -> None:
    i = int(np.argmax(values))
    over = values >= limit
    print(f"\nDifference in {name}: median {np.median(values):.2f}, 95th percentile "
          f"{np.percentile(values, 95):.2f}, largest {values[i]:.2f} {unit} at {times[i]:.2f} s "
          f"({_phase(track, times[i])} phase); limit {limit:g} {unit}.")
    print(f"  At or over the limit at {int(over.sum())} of {len(times)} instants: {_spans(times, over)}.")
    print(f"  The 5 largest: " + ", ".join(f"{values[j]:.2f} at {times[j]:.2f} s ({_phase(track, times[j])})"
                                        for j in np.argsort(values)[::-1][:5]) + ".")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a clip tracked at 30 frames a second with fewer.")
    parser.add_argument("first", help="the track at 30 frames a second")
    parser.add_argument("second", help="the track at fewer frames a second")
    parser.add_argument("--skip-start", type=float, default=0.0, metavar="S",
                        help="also print the differences leaving out the clip's first S seconds (default 0: not printed)")
    args = parser.parse_args()
    paths = [Path(args.first), Path(args.second)]
    a, b = (read_track(p) for p in paths)
    ta = np.asarray(a.retarget.times_s, dtype=float)
    tb = np.asarray(b.retarget.times_s, dtype=float)
    lo, hi = max(ta[0], tb[0]), min(ta[-1], tb[-1])
    times = ta[(ta >= lo - 1e-9) & (ta <= hi + 1e-9)]
    sa, sb = _sites(a, times), _sites(b, times)
    cos = (np.einsum("nij,nij->n", sa["palm"], sb["palm"]) - 1.0) / 2.0
    palm_deg = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    wm_mm = _MM_PER_M * np.linalg.norm(sa["wrist_mouth"] - sb["wrist_mouth"], axis=1)

    print(f"Compared: {paths[0].name} (tracked at {a.raw.metadata.get('sample_fps', float('nan')):.2f} frames/s) "
          f"and {paths[1].name} (at {b.raw.metadata.get('sample_fps', float('nan')):.2f} frames/s), "
          f"at the {len(times)} instants of the first from {lo:.2f} to {hi:.2f} s.")
    series = (("palm orientation", palm_deg, "degrees", PALM_LIMIT_DEG),
              ("wrist-to-mouth vector", wm_mm, "mm", WRIST_MOUTH_LIMIT_MM))
    for name, values, unit, limit in series:
        _summary(name, values, unit, limit, times, a)
    passed = palm_deg.max() < PALM_LIMIT_DEG and wm_mm.max() < WRIST_MOUTH_LIMIT_MM
    print(f"\nThe rule (palm under {PALM_LIMIT_DEG:g} degrees and wrist to mouth under {WRIST_MOUTH_LIMIT_MM:g} mm "
          f"at every instant): {'PASSES' if passed else 'FAILS'}.")

    m = int(np.argmin(np.abs(times - a.bite.mouth_time_s)))
    w0, w1 = a.bite.mouth_window_s
    window = (times >= w0 - 1e-9) & (times <= w1 + 1e-9)
    print(f"\nAt the first track's mouth instant ({times[m]:.2f} s): palm {palm_deg[m]:.2f} degrees, wrist to mouth "
          f"{wm_mm[m]:.2f} mm. Over its mouth window ({w0:.2f} to {w1:.2f} s): largest palm "
          f"{palm_deg[window].max():.2f} degrees, largest wrist to mouth {wm_mm[window].max():.2f} mm.")
    if args.skip_start > 0:
        later = times > args.skip_start + 1e-9
        print(f"\nLeaving out the clip's first {args.skip_start:g} s ({int(later.sum())} instants from "
              f"{times[later][0]:.2f} s):")
        for name, values, unit, limit in series:
            _summary(name, values[later], unit, limit, times[later], a)

    print("\nWhat easybite track prints that differs (first file | second file):")
    la, lb = track_lines(a), track_lines(b)
    for x, y in zip(la, lb):
        if x != y:
            print(f"  {x}\n    | {y}")
    for extra, other in ((la[len(lb):], "first"), (lb[len(la):], "second")):
        for line in extra:
            print(f"  only in the {other}: {line}")
    sp_a, sp_b = (np.asarray(t.bite.scoop_point_m) * 100.0 for t in (a, b))
    print(f"  Scoop point (cm, world): {np.round(sp_a, 1).tolist()} | {np.round(sp_b, 1).tolist()}, "
          f"{10.0 * np.linalg.norm(sp_a - sp_b):.1f} mm apart.")
    for track, path in ((a, paths[0]), (b, paths[1])):
        speed, when = _fastest_hand(track)
        print(f"  {path.name}: the wrist's fastest speed relative to the mouth between tracked frames is "
              f"{speed:.2f} m/s, at {when:.2f} s (frames are left out above {_JUMP_LIMIT_M_S:g} m/s).")
    print(f"  jump_frames: {a.retarget.jump_frames} | {b.retarget.jump_frames}; trimmed_s: "
          f"{[round(x, 3) for x in a.retarget.trimmed_s]} | {[round(x, 3) for x in b.retarget.trimmed_s]}")

    print("\nThe video search's short list (spoon, the clip's hand posture):")
    firsts = []
    for path in paths:
        prepared, result = _shortlist(path)
        print(f"  {path.name}: {result.n_sampled} poses sampled, {result.n_hand_rejected} screened poses through "
              f"the hand")
        for i, r in enumerate(result.shortlist):
            print(f"    {short_list_label(i)} {STATUS_WORDS.get(r.status, r.status)}: {r.reason} "
                  f"{pose_option(r.pose)}")
        if result.message:
            print(f"    {result.message}")
        if result.shortlist:
            T = pose_matrix(result.shortlist[0].pose)
            firsts.append(T[:3, :3] @ prepared.sim.utensil.working_point + T[:3, 3])
    if len(firsts) == 2:
        print(f"  The two first poses' working ends are {_MM_PER_M * math.dist(*firsts):.1f} mm apart.")


if __name__ == "__main__":
    main()
