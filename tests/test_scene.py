import math

import pytest

from easybite.scene import Dish, SceneSetup, dish, dish_points, validate_scene
from easybite.values import ConfigError, load_defaults, with_overrides

D = load_defaults()


def test_radius_zero_gives_one_point():
    assert dish_points(SceneSetup(radius_cm=0), D) == [(0.20, 0.05)]


def test_ring_is_centre_plus_six_starting_far():
    pts = dish_points(SceneSetup(), D)
    assert len(pts) == 7 and pts[0] == (0.20, 0.05)
    assert pts[1] == pytest.approx((0.25, 0.05))                 # first ring point is straight away
    assert pts[2] == pytest.approx((0.20 + 0.05 * math.cos(math.pi / 3),
                                    0.05 + 0.05 * math.sin(math.pi / 3)))  # then toward the eating arm
    for p in pts[1:]:
        assert math.dist(p, pts[0]) == pytest.approx(0.05)


def test_points_are_repeatable():
    assert dish_points(SceneSetup(), D) == dish_points(SceneSetup(), D)


def test_no_dish_ticked():
    with pytest.raises(ConfigError, match="at least one dish"): validate_scene(SceneSetup(dishes=()), D)


def test_dish_off_the_table():
    with pytest.raises(ConfigError, match="off the table"): validate_scene(SceneSetup(from_edge_cm=90), D)
    with pytest.raises(ConfigError, match="off the table"): validate_scene(SceneSetup(from_edge_cm=5), D)  # rim overhangs the near edge


def test_ring_point_off_the_table():
    with pytest.raises(ConfigError, match="radius"): validate_scene(SceneSetup(from_edge_cm=16, radius_cm=10), D)


def test_negative_radius():
    with pytest.raises(ConfigError, match="radius_cm"): validate_scene(SceneSetup(radius_cm=-1), D)


# --- beyond the brief ---

def test_ring_point_count_comes_from_defaults():
    d = with_overrides(D, {"scene.ring_points": 4})
    pts = dish_points(SceneSetup(), d)
    assert len(pts) == 5
    assert pts[2] == pytest.approx((0.20, 0.10))  # a quarter turn toward the eating arm


@pytest.mark.parametrize("n", [0, 2.5, -3])
def test_ring_points_must_be_a_positive_whole_number(n):
    with pytest.raises(ConfigError, match="ring_points"):
        dish_points(SceneSetup(), with_overrides(D, {"scene.ring_points": n}))


def test_dish_in_metres():
    assert dish("plate", D) == Dish("plate", 0.13, 0.10, 0.02, 0.005, 0.03)
    b = dish("bowl", D)
    assert b.kind == "bowl" and b.radius_m == pytest.approx(0.08) and b.rim_height_m == pytest.approx(0.06)


def test_unknown_dish():
    with pytest.raises(ConfigError, match="cup"): dish("cup", D)
    with pytest.raises(ConfigError, match="cup"): validate_scene(SceneSetup(dishes=("plate", "cup")), D)


def test_dish_listed_twice():
    with pytest.raises(ConfigError, match="twice"): validate_scene(SceneSetup(dishes=("plate", "plate")), D)


def test_inner_radius_must_be_inside_the_rim():
    with pytest.raises(ConfigError, match="inner_radius_cm"):
        dish("bowl", with_overrides(D, {"scene.bowl.inner_radius_cm": 9}))


def test_defaults_fit_the_table():
    validate_scene(SceneSetup(), D)
    validate_scene(SceneSetup(dishes=("plate", "bowl")), D)


def test_each_ticked_dish_must_fit():
    # the bowl (radius 8 cm) fits 10 cm from the edge with a 2 cm ring; the plate (13 cm) does not
    validate_scene(SceneSetup(dishes=("bowl",), from_edge_cm=10, radius_cm=2), D)
    with pytest.raises(ConfigError, match="plate"):
        validate_scene(SceneSetup(dishes=("bowl", "plate"), from_edge_cm=10, radius_cm=2), D)


def test_dish_off_the_side_of_the_table():
    with pytest.raises(ConfigError, match="off the table"): validate_scene(SceneSetup(sideways_cm=50), D)
    with pytest.raises(ConfigError, match="off the table"): validate_scene(SceneSetup(sideways_cm=-50), D)


def test_rim_touching_the_edge_is_on_the_table():
    validate_scene(SceneSetup(from_edge_cm=13, radius_cm=0), D)          # plate rim exactly on the near edge
    validate_scene(SceneSetup(sideways_cm=47, radius_cm=0), D)           # and on the side edge


@pytest.mark.parametrize("field", ["from_edge_cm", "sideways_cm", "radius_cm", "seat_height_cm",
                                   "table_height_cm", "edge_distance_cm"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, "20"])
def test_non_finite_or_non_number_rejected(field, bad):
    with pytest.raises(ConfigError, match=field):
        validate_scene(SceneSetup(**{field: bad}), D)


@pytest.mark.parametrize("field", ["seat_height_cm", "table_height_cm"])
def test_heights_must_be_positive(field):
    with pytest.raises(ConfigError, match=field):
        validate_scene(SceneSetup(**{field: 0}), D)


def test_negative_edge_distance():
    with pytest.raises(ConfigError, match="edge_distance_cm"): validate_scene(SceneSetup(edge_distance_cm=-1), D)


def test_non_finite_default_rejected():
    with pytest.raises(ConfigError, match="table_depth_cm"):
        validate_scene(SceneSetup(), with_overrides(D, {"scene.table_depth_cm": math.inf}))


def test_no_dish_skips_the_dish_on_table_check():
    validate_scene(SceneSetup(from_edge_cm=500.0, no_dish=True), D)     # would be off the table with a dish
    with pytest.raises(ConfigError, match="off the table"):
        validate_scene(SceneSetup(from_edge_cm=500.0), D)


def test_no_dish_must_be_true_or_false():
    with pytest.raises(ConfigError, match="no_dish"):
        validate_scene(SceneSetup(no_dish="yes"), D)
