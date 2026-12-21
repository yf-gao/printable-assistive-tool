"""What a page does in video mode: open a track file, draw its recorded bite, leave video mode again.

``VideoPage`` belongs to one page (``app._Page``), as its setup does, and
is called from the page's branch points: ``_Page.refresh`` hands over to
``VideoPage.refresh`` while a track is loaded (``active``). Its
``VideoSetup`` is the VIDEO group's (``build_group`` builds the group where
the setup column places it); opening a track or clearing it gives a fresh
one.

``refresh`` builds the run of the track as the command line's ``--track``
does (``video.video_prepared``) and draws it on the page: the PERSON,
CONDITIONS and DISH groups locked to what the track gives, the body at the
table with no dish, a marker at the bite's scoop point, and the recorded
movement with the utensil at the typed pose, paused at the mouth instant
(``IDLE_VIDEO_CAPTION``: it is not a result). The page's model is the one
this run built (``prepared``); nothing else works on it but the band's
placement, which reads only the hand's shape.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from easybite.gui.state import FieldError
from easybite.gui.video import VideoSetup, is_landmarks_file, locked_values, movement_frames, open_track, video_prepared
from easybite.gui.videopanel import VideoGroup
from easybite.video.optimize import Prepared

IDLE_VIDEO_CAPTION = "The recorded movement with the utensil at the typed pose: not a result."
LANDMARKS_NOT_YET = "This is a landmarks file, not a whole track: track it with 'easybite track' first."


class VideoPage:
    """Video mode of one page (``page``, an ``app._Page``)."""

    def __init__(self, page) -> None:
        self.page = page
        self.setup = VideoSetup()
        self.prepared: Prepared | None = None      # the run drawn, while a track is loaded
        self.group: VideoGroup | None = None

    @property
    def active(self) -> bool:
        """Whether a track is loaded: the page is in video mode."""
        return self.setup.track is not None

    def build_group(self) -> None:
        """Build the VIDEO group here (``SetupPanel`` calls it where the group goes)."""
        self.group = VideoGroup(self.setup, on_change=self.page.refresh, on_track_file=self.open,
                                on_clear=self.clear)

    def _use(self, setup: VideoSetup) -> None:
        self.setup, self.prepared = setup, None
        self.group.setup = setup

    def open(self, path: Path) -> None:
        """Open the track file at ``path`` in place of any loaded track; if it is not one, say why and change nothing.

        The group's message names the file by its name, not by the folder it
        was kept in.
        """
        path = Path(path)
        if is_landmarks_file(path):
            self.group.show_error(LANDMARKS_NOT_YET)
            return
        try:
            track = open_track(path)
        except FieldError as e:
            self.group.show_error(str(e).replace(str(path), path.name))
            return
        self.group.clear_error()
        self._use(VideoSetup(track=track, track_path=path))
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
            self.group.clear_error()
            if e.field == "utensil":
                page.panel.show_error(e)
            else:
                page.panel.clear_errors()
                self.group.show_error(str(e))
            self.group.render(self.prepared)
            return False
        page.panel.clear_errors()
        self.group.clear_error()
        track, sim = prepared.track, prepared.sim
        sim.set_pose(page.state.pose)
        self.prepared = prepared
        page.cfg, page.sim = prepared.cfg, sim
        page._in_run_view = False               # the track is drawn: a run's holder is not for this hand
        page._set_shape(page._band_mesh())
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
        return True
