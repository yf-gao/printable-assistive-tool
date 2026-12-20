"""The replay check: a solved bite replayed with the holder's convex stand-ins attached."""

from __future__ import annotations

import json
import time

import manifold3d as m3
import numpy as np
import pytest

from easybite.evaluate import RunConfig, build, evaluate_pose
from easybite.holder.assemble import generate_holder
from easybite.holder.replay import (CLEAR, CLEAR_NO_DISH, REPLAY_STEP_S, Movement, convex_pieces,
                                    movements_from_file, movements_from_result, replay)
from easybite.report import write_result_json
from easybite.scene import SceneSetup

from holder_poses import BUILDS, POSE_A


@pytest.fixture(scope="module")
def built():
    return generate_holder(RunConfig(), BUILDS)


def holder_with_extra_block(holder, reach_mm=(130.0, 150.0, 100.0)):
    """``holder`` with a 20 mm bar unioned into its right solid, from the palm out to ``reach_mm`` (palm frame).

    The default reaches where the dish lies while loading at pose A (measured: the dish centre is about
    (125, 150, 100) mm from the palm in the palm frame).
    """
    corners = np.array([[x, y, z] for x in (-10, 10) for y in (-10, 10) for z in (-10, 10)], dtype=float)
    bar = m3.Manifold.hull_points((np.vstack([corners, corners + np.asarray(reach_mm)])).tolist())
    return type(holder)(**{**holder.__dict__, "right_solid": holder.right_solid + bar})


def test_pieces_contain_the_holder(built):
    pieces = convex_pieces(built.right_solid)
    assert len(pieces) > 1
    union = m3.Manifold.batch_boolean([m3.Manifold.hull_points((p * 1000).tolist()) for p in pieces], m3.OpType.Add)
    assert (built.right_solid - union).volume() == pytest.approx(0, abs=1e-2)
    assert union.volume() < 2.5 * built.right_solid.volume()


def test_model_with_holder_measures_it(built):
    sim = build(RunConfig(), holder_pieces=convex_pieces(built.right_solid))
    assert sim.distances(sim.neutral_q(), [("holder", "trunk")])[0] > 0


def test_not_done_without_movement(built):
    r = replay(RunConfig(), built, [])
    assert r.outcome == "not_done" and r.hits == ()
    assert r.reason == "The replay was not done: no movement was found for this pose."


def test_not_done_without_a_holder(built):
    refused = type(built)(**{**built.__dict__, "outcome": "refused", "right_solid": None})
    some = Movement("plate", 0.2, 0.0, np.zeros(2), np.zeros((2, 11)), ("load", "load"))
    r = replay(RunConfig(), refused, [some])
    assert r.outcome == "not_done" and r.reason == "The replay was not done: the holder was not built."


def test_movements_from_result_use_the_fine_grid():
    from standins import played_pose
    r = played_pose()
    ms = movements_from_result(r)
    assert len(ms) == len(r.points)
    m = ms[0]
    assert m.dish == r.points[0].dish and m.from_edge_m == r.points[0].from_edge_m
    assert np.allclose(np.diff(m.times), REPLAY_STEP_S) and m.Q.shape == (len(m.times), 11)
    assert len(m.phases) == len(m.times) and m.phases[0] == "load" and m.phases[-1] == "return"


def test_movements_from_file_interpolate_and_take_the_earlier_phase():
    pose_entry = {"points": [
        {"dish": "plate", "from_edge_cm": 20.0, "sideways_cm": 5.0, "outcome": "found",
         "times_s": [0.0, 0.1, 0.2], "phases": ["load", "load", "carry"],
         "joint_angles_deg": {name: [0.0, 10.0, 10.0] for name in
                              ("shoulder_plane", "shoulder_lift", "shoulder_rotation", "elbow_bend",
                               "forearm_rotation", "wrist_flexion", "wrist_deviation", "trunk_flexion",
                               "trunk_bend", "trunk_rotation", "neck_flexion")}},
        {"dish": "plate", "from_edge_cm": 20.0, "sideways_cm": 0.0, "outcome": "not_found",
         "times_s": None, "phases": None, "joint_angles_deg": None}]}
    from easybite.condition import JOINTS
    pose_entry["points"][0]["joint_angles_deg"] = {j: [0.0, 10.0, 10.0] for j in JOINTS}
    (m,) = movements_from_file(pose_entry)
    assert m.from_edge_m == pytest.approx(0.20) and m.sideways_m == pytest.approx(0.05)
    assert m.Q[5, 0] == pytest.approx(np.radians(5.0))                     # halfway between the first two instants
    assert m.phases[0] == "load" and m.phases[9] == "load" and m.phases[10] == "load" and m.phases[11] == "load"
    assert m.phases[20] == "carry" and m.phases[19] == "load"


@pytest.fixture(scope="module")
def found_bite():
    """One solved bite (radius 0: one dish position) and its holder, at level 1's pose A (the owner's checkpoint).

    Pose A was chosen when the earlier BUILDS, (40, 14, 0, 70, 0, 0), was found to be rejected by level 1 (the spoon
    passes 4.5 mm through the hand); since Task 8b BUILDS is accepted and level 1 finds a movement there too, but the
    measurements below (the dish's place while loading) are pose A's.
    """
    cfg = RunConfig(scene=SceneSetup(radius_cm=0))
    result = evaluate_pose(cfg, POSE_A)
    assert result.status == "feasible", result.reason
    holder = generate_holder(cfg, POSE_A)
    assert holder.outcome == "built"
    return type("Found", (), {"cfg": cfg, "result": result, "holder": holder})


@pytest.mark.slow
def test_the_example_holder_replay_is_reported(found_bite):
    start = time.perf_counter()
    r = replay(found_bite.cfg, found_bite.holder, movements_from_result(found_bite.result))
    print(f"replay took {time.perf_counter() - start:.1f} s: {r.outcome}; {r.reason}")
    assert r.outcome in ("clear", "hits") and r.reason


@pytest.mark.slow
def test_a_holder_in_the_dish_is_a_hit(found_bite):        # acceptance check 6, first half
    big = holder_with_extra_block(found_bite.holder)    # reaches the dish while loading
    r = replay(found_bite.cfg, big, movements_from_result(found_bite.result))
    assert r.outcome == "hits" and r.reason.startswith("The holder hits ")
    # The bar reaches the working end, so it also hits the head at the mouth, deeper than anything in the dish:
    # the hits to look at are those of the loading phase.
    assert [h for h in r.hits if h.against in ("rim", "dish_floor", "table") and h.phase == "load"]
    assert [h.depth_mm for h in r.hits] == sorted((h.depth_mm for h in r.hits), reverse=True)


@pytest.mark.slow
def test_file_and_memory_agree(found_bite, tmp_path):
    write_result_json(tmp_path / "r.json", found_bite.cfg, [("A", found_bite.result)])
    entry = json.loads((tmp_path / "r.json").read_text())["poses"][0]
    a, b = movements_from_result(found_bite.result)[0], movements_from_file(entry)[0]
    assert np.max(np.abs(a.Q - b.Q)) < np.radians(1.0)


@pytest.fixture(scope="module")
def built_without_a_dish():
    """The ``built`` holder's pose, built on a scene with a table and no dish."""
    cfg = RunConfig(scene=SceneSetup(no_dish=True))
    holder = generate_holder(cfg, BUILDS)
    assert holder.outcome == "built", holder.reason
    return cfg, holder


def _undished(m: Movement) -> Movement:
    return Movement(None, 0.0, 0.0, m.times, m.Q, m.phases)


def test_a_movement_without_a_dish_is_replayed_without_the_dish(built_without_a_dish):
    from standins import played_pose
    cfg, holder = built_without_a_dish
    movement = _undished(movements_from_result(played_pose())[0])
    r = replay(cfg, holder, [movement])
    assert r.outcome in ("clear", "hits") and r.reason
    assert not any(h.against in ("rim", "dish_floor") for h in r.hits)
    assert all(h.dish is None for h in r.hits)


def test_hits_without_a_dish_are_counted_per_replayed_movement(built_without_a_dish):
    from standins import played_pose
    cfg, holder = built_without_a_dish
    movement = _undished(movements_from_result(played_pose())[0])
    big = holder_with_extra_block(holder)       # reaches where the dish would lie while loading
    r = replay(cfg, big, [movement, movement])
    assert r.outcome == "hits" and not any(h.against in ("rim", "dish_floor") for h in r.hits)
    assert f"The holder hits {r.hits[0].against} in 2 of 2 replayed movements; " in r.reason
    assert "food positions" not in r.reason


def test_a_clear_replay_without_a_dish_does_not_mention_a_dish(built, built_without_a_dish):
    from easybite.condition import JOINTS
    cfg, holder = built_without_a_dish
    q = build(cfg).neutral_q()
    for joint, deg in (("shoulder_plane", 50.0), ("shoulder_lift", 70.0), ("elbow_bend", 60.0)):   # above the table
        q[JOINTS.index(joint)] = np.radians(deg)
    raised = (np.zeros(1), q[None, :], ("load",))
    r = replay(cfg, holder, [Movement(None, 0.0, 0.0, *raised)])
    assert r.outcome == "clear" and r.reason == CLEAR_NO_DISH
    assert CLEAR_NO_DISH == "The holder clears the table and body through every replayed movement."
    r = replay(RunConfig(), built, [Movement("plate", 0.20, 0.05, *raised)])        # level 1's clear case
    assert r.outcome == "clear" and r.reason == CLEAR
    assert CLEAR == "The holder clears the dish, table and body through every replayed bite."
