"""What a page does in video mode: open a track file, draw its recorded bite, run it, watch it, leave video mode again.

``VideoPage`` belongs to one page (``app._Page``), as its setup does, and
is called from the page's branch points: ``_Page.refresh`` hands over to
``VideoPage.refresh`` while a track is loaded (``active``). Its
``VideoSetup`` is the VIDEO group's (``build_group`` builds the group where
the setup column places it); opening a track or clearing it gives a fresh
one.

``open`` loads a track only if its run can be built: a track refused for
anything but the utensil leaves the page with the setup it had, and says why
under the VIDEO group. A landmarks file is not a track: the group asks for
the person's height and arm to fit it (``fit_landmarks``), as for an
uploaded clip (``track_clip``); both hand the job to the server's
``Tracking``. The page that started a job opens its track when it finishes
(``waiting``, the job's number), whatever it has loaded (``app._Page.poll``).

``refresh`` builds the run of the track as the command line's ``--track``
does (``video.video_prepared``) and draws it on the page: the PERSON,
CONDITIONS and DISH groups locked to what the track gives, the body at the
table with no dish, a marker at the bite's scoop point, and the recorded
movement with the utensil at the typed pose, paused at the mouth instant
(``IDLE_VIDEO_CAPTION``: it is not a result). The page's model is the one
this run built (``prepared``); nothing else works on it but the band's
placement, which reads only the hand's shape. A refusal of the instants
typed on the time line is shown under the time line, and nothing is redrawn.
When the instants typed change and the run is drawn, the results shown, if
they are a finished video run of this track, are run again: the same kind of
run, with the new bite (``start``).

``start`` hands a run of the track to the server's ``Runs``
(``start_video``) on a ``Prepared`` of its own (``video.video_run``).
``play`` draws the watched row of a video run, on whichever page shows it
(a track loaded or not): the run's body at the table with no dish, the
marker at its scoop point, and the row's recorded or adjusted movement
(``variant``, which the switch under the 3D view changes), named in the
caption. Another row watched, or another run's row, starts at its
``default_variant``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from nicegui import ui

from easybite.gui.state import FieldError, can_start, run_pose
from easybite.gui.video import (VARIANTS, VideoSetup, default_variant, is_landmarks_file, locked_values,
                                movement_frames, movements, open_track, variant_title, video_frames, video_playable,
                                video_prepared, video_run)
from easybite.gui.videopanel import VideoGroup
from easybite.report import pose_words
from easybite.values import ConfigError
from easybite.video.optimize import Prepared, TrackedPoseResult

IDLE_VIDEO_CAPTION = "Recorded movement, utensil at the typed pose (not a result)"
SEARCH_HINT_VIDEO = "A video search takes seconds to a few minutes. Cancel keeps nothing."


class VideoPage:
    """Video mode of one page (``page``, an ``app._Page``)."""

    def __init__(self, page) -> None:
        self.page = page
        self.setup = VideoSetup()
        self.prepared: Prepared | None = None      # the run drawn, while a track is loaded
        self.group: VideoGroup | None = None
        self.variant = "adjusted"                   # the movement played of the watched row: a key of VARIANTS
        self._variant_of: TrackedPoseResult | None = None   # the row ``variant`` was chosen for
        self._instants: tuple | None = None         # the instants typed when the run was last drawn (load, mouth)
        self.waiting: int | None = None             # the number of the tracking job this page started, to open

    @property
    def active(self) -> bool:
        """Whether a track is loaded: the page is in video mode."""
        return self.setup.track is not None

    def build_group(self) -> None:
        """Build the VIDEO group here (``SetupPanel`` calls it where the group goes)."""
        tracking = self.page.tracking
        self.group = VideoGroup(self.setup, on_change=self.page.refresh, on_track_file=self.open,
                                on_clear=self.clear, new_folder=tracking.new_folder, on_clip=self.track_clip,
                                on_landmarks=self.fit_landmarks, on_cancel_tracking=tracking.cancel,
                                on_download_track=self.download_track,
                                on_download_landmarks=self.download_landmarks)

    def _use(self, setup: VideoSetup) -> None:
        self.setup, self.prepared, self._instants = setup, None, None
        self.group.setup = setup

    def open(self, path: Path) -> None:
        """Open the track file at ``path`` in place of any loaded track; if it cannot run, say why and change nothing.

        A landmarks file is not opened: the group asks what is needed to fit
        it (``fit_landmarks``). A file that is not a track, or a track whose
        run cannot be built (``video_prepared``) for anything but the
        utensil, leaves the setup as it was. A mistake with the utensil does
        not: the track is loaded and the mistake shown beside the UTENSIL
        group, as for a track already loaded. The group's message names the
        file by its name, not by the folder it was kept in.
        """
        path = Path(path)
        if is_landmarks_file(path):
            self.group.ask_landmarks(path)
            return
        try:
            setup = VideoSetup(track=open_track(path), track_path=path)
            video_prepared(setup, self.page.state)
        except ConfigError as e:
            if getattr(e, "field", None) != "utensil":
                self.group.show_error(str(e).replace(str(path), path.name))
                return
        self.group.clear_error()
        self._use(setup)
        self.page.refresh()

    def clear(self) -> None:
        """Leave video mode: no track, and the page draws its own setup again."""
        self._use(VideoSetup())
        self.group.clear_error()
        self.group.render(None)
        self.page.refresh()

    def refresh(self) -> bool:
        """Build the track's run with the setup's utensil and draw it; on a mistake, show it and stop.

        A mistake with the utensil is shown beside the UTENSIL group, as the
        page shows it without a track; any other under the VIDEO group.
        Returns whether the run was drawn.
        """
        page = self.page
        try:
            prepared = video_prepared(self.setup, page.state)
        except FieldError as e:
            self._show_error(e)
            self.group.render(self.prepared)
            return False
        page.panel.clear_errors()
        self.group.clear_error()
        track, sim = prepared.track, prepared.sim
        sim.set_pose(page.state.pose)
        self.prepared = prepared
        page.cfg, page.sim = prepared.cfg, sim
        page.setup_drawn()
        page.panel.lock(locked_values(prepared))
        page.view.rebuild(sim, prepared.cfg.person.arm)
        page.view.show_dish({})
        page.view.show_points([])
        page.view.show_marker(track.bite.scoop_point_m)
        frames, times, phases = movement_frames(sim, track.retarget.times_s, track.retarget.Q, track.bite.phases)
        mouth = int(np.argmin(np.abs(np.asarray(times) - track.bite.mouth_time_s)))
        page.playback.choices({}, 0)
        page.playback.variants(None)
        page.playback.load(IDLE_VIDEO_CAPTION, frames, times, phases, "", start_at=mouth, autoplay=False)
        self.group.render(prepared)
        page.update_band()
        instants = (self.setup.load_time_s, self.setup.mouth_time_s)
        moved, self._instants = self._instants is not None and instants != self._instants, instants
        if moved:
            self._run_again()
        return True

    def _show_error(self, e: ConfigError) -> None:
        """Show a mistake beside the UTENSIL group, under the time line (the instants') or under the VIDEO group."""
        self.group.clear_error()
        field = getattr(e, "field", None)
        if field == "utensil":
            self.page.panel.show_error(e)
            return
        self.page.panel.clear_errors()
        if field == "timeline":
            self.group.show_timeline_error(str(e))
        else:
            self.group.show_error(str(e))

    # --- tracking ------------------------------------------------------------------------------------

    def track_clip(self, clip: Path, height_cm: float, arm: str, start_s: float | None,
                   end_s: float | None) -> tuple[bool, str]:
        """Hand ``clip`` to the server's tracking; this page opens its track when it finishes."""
        return self._started(self.page.tracking.start_clip(clip, height_cm, arm, start_s, end_s))

    def fit_landmarks(self, path: Path, height_cm: float, arm: str, start_s: float | None,
                      end_s: float | None) -> tuple[bool, str]:
        """Hand the landmarks file at ``path`` to the server's tracking to fit; this page opens its track."""
        return self._started(self.page.tracking.start_landmarks(path, height_cm, arm, start_s, end_s))

    def _started(self, outcome: tuple[bool, str]) -> tuple[bool, str]:
        if outcome[0]:
            self.waiting = self.page.tracking.job    # the job just started: read before anything else can start one
            self.page.poll()
        return outcome

    def download_track(self) -> None:
        """Give the loaded track's file, under its own name."""
        self._download(self.setup.track_path if self.active else None)

    def download_landmarks(self) -> None:
        """Give the landmarks the tracker wrote in the server's last job, under their own name."""
        self._download(self.page.tracking.state.landmarks_path)

    def _download(self, path: Path | None) -> None:
        if path is None or not path.is_file():
            ui.notify("There is no such file to download now.", type="warning")
            return
        ui.download.content(path.read_bytes(), path.name)

    # --- runs ----------------------------------------------------------------------------------------

    def start(self, kind: str) -> None:
        """Start a ``"score"`` or ``"search"`` of the track with the typed pose; say why not when it cannot start."""
        page = self.page
        allowed, message = can_start(page.runs.state)
        if allowed:
            try:
                run = video_run(self.setup, page.state)
            except ConfigError as e:
                self._show_error(e)
                allowed, message = False, f"Fix the setup first: {e}"
            else:
                allowed, message = page.runs.start_video(kind, run, run_pose(page.state.pose))
        if not allowed:
            page.refuse(message)
            return
        page.poll()

    def _run_again(self) -> None:
        """Start the run shown again, of the same kind, if it is a finished video run of this track with rows."""
        run_state = self.page.runs.state
        run = run_state.video
        if run_state.running or run is None or not run_state.rows or run.track_path != self.setup.track_path:
            return
        self.start(run_state.kind)

    # --- watching ------------------------------------------------------------------------------------

    def play(self) -> None:
        """Draw the watched row of the video run shown, playing its movement ``variant``; or say why it cannot play.

        The model drawn is one built for the page from the run's own setup
        (``_Page._model``), never the run's ``Prepared``, which a thread may
        be using.
        """
        page = self.page
        run_state = page.runs.state
        run, label = run_state.video, run_state.watching
        r = dict(run_state.rows).get(label)
        if run is None or r is None or run_state.cfg is None:
            return
        if r is not self._variant_of:
            self.variant, self._variant_of = default_variant(r), r
        cfg = run_state.cfg
        sim = page._model(cfg)
        sim.set_pose(r.pose)
        page.view.rebuild(sim, cfg.person.arm)
        page._in_run_view = True
        page._set_shape(page._band_mesh())
        page.view.show_dish({})
        page.view.show_points([])
        page.view.show_marker(run.prepared.track.bite.scoop_point_m)
        page.playback.choices({}, 0)
        if not video_playable(r):
            track = run.prepared.track
            mouth = int(np.argmin(np.abs(track.retarget.times_s - track.bite.mouth_time_s)))
            page.view.show(sim.frame(track.retarget.Q[mouth]))
            page.playback.variants(None)
            page.playback.nothing(label, r.reason, pose_words(r.pose))
            return
        page.playback.variants({v: v for v in movements(r)}, self.variant)
        frames, times, phases = video_frames(sim, r, self.variant)
        page.playback.load(variant_title(label, r, self.variant), frames, times, phases, "", pose=pose_words(r.pose))

    def variant_chosen(self, variant: str) -> None:
        """The switch under the 3D view chose ``variant``: play the watched row's movement of that name."""
        if self.page.runs.state.video is None or variant not in VARIANTS:
            return
        self.variant = variant
        self.play()
