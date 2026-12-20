"""A track as an ordinary level 1 run: the ``RunConfig`` a clip's model is fitted on, and the one it is searched on.

Spec 5.9. ``kinematic_config`` is the model the retargeting fits the clip to
and the bite is read from: the typed height, the right arm (a left-arm clip
is mirrored before fitting), the healthy condition, the clip's ``[body]``
fractions and a table without a dish. ``tracked_config`` is the run a track
is searched, scored and given a holder on: the person's height and arm from
the track, the healthy condition (the clip is the condition), the track's
``[body]`` fractions, the hand posture selected, the user's other settings,
and a table at the clip's table plane and edge, with no dish.
``tracked_prepared`` prepares a track on that run, its bite always found
again with the run's own settings (so a ``--set`` that shapes the bite
takes effect), at the instants typed if any. The settings that shaped what
``easybite track`` worked out before the bite cannot take effect then, and
are refused (``TRACK_SHAPED``). ``tracked_holder`` builds level 1's holder
for a pose on that run and replays it on the adjusted movement of the
recorded bite (spec 5.9).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from easybite.evaluate import RunConfig, run_defaults
from easybite.holder.assemble import Holder, HolderRequest, generate_holder
from easybite.holder.replay import Replay, replay
from easybite.person import Person
from easybite.pose import Pose
from easybite.scene import SceneSetup
from easybite.values import ConfigError
from easybite.video.optimize import Prepared, TrackedPoseResult, prepare, score_pose
from easybite.video.types import Track

HAND_POSTURES: tuple[str, ...] = ("clip", "default")
BODY_REFUSED = ("body proportions are part of the track: run 'easybite track' again on the track file with "
                "--set {key}=VALUE to change one")
HAND_POSTURE_REFUSED = "with --track, choose the hand with --hand-posture clip or --hand-posture default"
JOINT_REFUSED = "joint settings cannot be given with --track: the clip is the condition"
TRACK_SHAPED_REFUSED = ("{key} cannot be given with --track: it shaped the movement 'easybite track' worked out from "
                        "the clip, so it would take effect only by running 'easybite track' again")
# The settings easybite track used before the bite was found: the tracker's frame rate and its camera-drift
# measure, the jump rule, the coverage and gap rules, the proportions' limits, the movement's grid and smoothing,
# and the retargeting fit (its weights and its evaluations). A track keeps only their result, so they cannot take
# effect with --track. A key ending in "." is a whole table.
TRACK_SHAPED = ("video.sample_fps", "video.drift_focal_factor", "video.max_hand_speed_m_s", "video.min_run_s",
                "video.min_detection_coverage", "video.max_gap_s", "video.proportion_max_change",
                "video.mouth_max_shift", "video.retarget_fps", "video.savgol_window_s", "video.ik_max_evaluations",
                "video.fit.")
_CM_PER_M = 100.0


def _body_overrides(body: Mapping[str, float]) -> tuple[tuple[str, float], ...]:
    return tuple((f"body.{key}", float(value)) for key, value in body.items())


def kinematic_config(height_cm: float, body: Mapping[str, float]) -> RunConfig:
    """The model a clip is fitted on: ``height_cm``, the right arm, healthy, ``body`` fractions, a table, no dish."""
    return RunConfig(person=Person(height_cm=height_cm, arm="right"), conditions=("healthy",),
                     overrides=_body_overrides(body), scene=SceneSetup(no_dish=True))


def _check_overrides(overrides: tuple[tuple[str, float], ...]) -> None:
    for pair in overrides:
        key = pair[0] if isinstance(pair, (tuple, list)) and pair and isinstance(pair[0], str) else None
        if key is None:
            continue                     # a malformed pair is refused by level 1's own check
        if key.startswith("body."):
            raise ConfigError(BODY_REFUSED.format(key=key))
        if key == "hand_posture":
            raise ConfigError(HAND_POSTURE_REFUSED)
        if key.startswith("joint."):
            raise ConfigError(JOINT_REFUSED)
        if any(key.startswith(shaped) if shaped.endswith(".") else key == shaped for shaped in TRACK_SHAPED):
            raise ConfigError(TRACK_SHAPED_REFUSED.format(key=key))


def tracked_config(track: Track, utensil: str = "spoon", hand_posture: Literal["clip", "default"] = "clip",
                   overrides: tuple[tuple[str, float], ...] = (), check_hand: bool = True) -> RunConfig:
    """The ordinary level 1 run of ``track``: its person, its body and table, the hand selected, ``overrides``.

    ``hand_posture`` ``"clip"`` gives the carry's per-finger posture;
    ``"default"`` leaves level 1's default. A ``body.*``, ``joint.*`` or
    ``hand_posture`` key in ``overrides`` is a ``ConfigError``: the clip
    already says them; so is a ``TRACK_SHAPED`` key.
    """
    if hand_posture not in HAND_POSTURES:
        raise ConfigError(f"the hand posture is one of {', '.join(HAND_POSTURES)}, got {hand_posture!r}")
    _check_overrides(overrides)
    hand = (("hand_posture", track.bite.hand_posture),) if hand_posture == "clip" else ()
    scene = SceneSetup(table_height_cm=_CM_PER_M * float(track.bite.table_height_m),
                       edge_distance_cm=_CM_PER_M * float(track.bite.edge_distance_m), no_dish=True)
    return RunConfig(person=Person(height_cm=float(track.height_cm), arm=track.arm), conditions=("healthy",),
                     overrides=(*_body_overrides(track.body), *hand, *tuple(overrides)), utensil=utensil,
                     scene=scene, check_hand=check_hand)


def tracked_prepared(track: Track, *, utensil: str, hand_posture: str, overrides: tuple[tuple[str, object], ...],
                     check_hand: bool, mouth_time_s: float | None, load_time_s: float | None) -> Prepared:
    """``track`` prepared on its ordinary run, its bite found again with the run's settings at the typed instants.

    The bite is always found again with the run's own defaults (its settings
    applied), so a setting that shapes the bite takes effect; at the packaged
    defaults and with no instant typed it is the bite the track keeps. The run
    is then made on the track with that bite, since its table follows the bite.
    """
    from easybite.video.track import find_bite_again       # here: track imports this module
    cfg = tracked_config(track, utensil, hand_posture, overrides, check_hand)
    track = find_bite_again(track, run_defaults(cfg), mouth_time_s=mouth_time_s, load_time_s=load_time_s)
    cfg = tracked_config(track, utensil, hand_posture, overrides, check_hand)
    return prepare(track, cfg)


def tracked_holder(prepared: Prepared, pose: Pose, request: HolderRequest
                   ) -> tuple[Holder, Replay | None, TrackedPoseResult]:
    """The holder for ``pose`` on ``prepared``'s run, its replay on the adjusted bite, and the pose's score.

    The holder is built whatever the pose's status: its status and reason
    travel with the score. When it is built and the pose is not rejected, it
    is replayed on the adjusted movement (``to_movement("adjusted")``): the
    one that completes the bite with this pose, which for a feasible pose
    differs from the recorded one by at most ``[video] tube_max_rms_deg``.
    Otherwise there is no replay (``None``).
    """
    result = score_pose(prepared, pose)
    holder = generate_holder(prepared.cfg, pose, request)
    if holder.outcome != "built" or result.status == "rejected":
        return holder, None, result
    return holder, replay(prepared.cfg, holder, [result.to_movement("adjusted")]), result
