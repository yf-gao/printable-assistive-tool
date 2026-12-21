"""Fixtures for the video tests: the stand-in model, its known movement, clip and retargeting (``video_standins``).

A test module imports the fixtures it uses, as ``from video_fixtures import clip, sim``. The model, the
movement and its retargeting are made once per test run; ``times``, ``Q``, ``facts``, ``clip``,
``track_parts`` and ``defaults`` are fresh copies for each test, so a test may change them.
``synthetic_track_file``, ``left_track_file`` and ``weak_track_file`` are track files made once per test run
(making a track takes seconds): a test must not change them.
"""

from __future__ import annotations

import dataclasses

import pytest

from easybite.values import load_defaults
from easybite.video.io import read_track, write_track
from easybite.video.retarget import mirrored
from easybite.video.track import make_track
from video_standins import standard_movement, standard_parts, standard_raw, standard_sim


@pytest.fixture(scope="session")
def sim():
    """The model of ``synthetic_config()``, shared by every test: set the pose and posture you need."""
    return standard_sim()


@pytest.fixture
def times():
    """The known movement's instants (N,), seconds."""
    return standard_movement()[0]


@pytest.fixture
def Q():
    """The known movement's postures (N, 11), radians, ``JOINTS`` order."""
    return standard_movement()[1]


@pytest.fixture
def facts():
    """The known movement's ``load_time_s``, ``mouth_time_s`` and ``scoop_point_m``."""
    return standard_movement()[2]


@pytest.fixture
def clip():
    """The known movement's landmarks as a tracker reports them: 15 degrees pitch, scale 1.25."""
    return standard_raw()


@pytest.fixture
def defaults():
    """The packaged defaults."""
    return load_defaults()


@pytest.fixture
def track_parts():
    """``(retarget, raw)`` of the known movement's clip, as ``find_bite(sim, *track_parts, defaults)`` takes them."""
    return standard_parts()


@pytest.fixture(scope="session")
def synthetic_track_file(tmp_path_factory):
    """The standard synthetic clip's track at 170 cm, right arm, written once to ``synthetic-track.json``."""
    path = tmp_path_factory.mktemp("synthetic-track") / "synthetic-track.json"
    write_track(path, make_track(standard_raw(), 170.0, "right", load_defaults()))
    return path


@pytest.fixture(scope="session")
def left_track_file(tmp_path_factory):
    """The standard synthetic clip mirrored and tracked as a left arm at 170 cm, written once to a file."""
    path = tmp_path_factory.mktemp("left-track") / "left-track.json"
    write_track(path, make_track(mirrored(standard_raw()), 170.0, "left", load_defaults()))
    return path


@pytest.fixture(scope="session")
def weak_track_file(tmp_path_factory, synthetic_track_file):
    """The synthetic track with 3 frames left out as jumps, written once to a file: its tracking has a warning."""
    track = read_track(synthetic_track_file)
    weak = dataclasses.replace(track, retarget=dataclasses.replace(track.retarget, jump_frames=3))
    path = tmp_path_factory.mktemp("weak-track") / "weak-track.json"
    write_track(path, weak)
    return path
