"""Fixtures for the video tests: the stand-in model, its known movement and its clip (``video_standins``).

A test module imports the fixtures it uses, as ``from video_fixtures import clip, sim``. The model and
the movement are made once per test run; ``times``, ``Q``, ``facts``, ``clip`` and ``defaults`` are fresh
copies for each test, so a test may change them.
"""

from __future__ import annotations

import pytest

from easybite.values import load_defaults
from video_standins import standard_movement, standard_raw, standard_sim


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
