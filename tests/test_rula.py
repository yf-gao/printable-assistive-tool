import pytest

from easybite.rula import rula_score

calm = dict(shoulder_abducted=False, trunk_twisted=False, trunk_side_bent=False)


def test_rula_lowest():
    assert rula_score(10, 80, 0, 0, 0, 5, 0, shoulder_abducted=False, trunk_twisted=False, trunk_side_bent=False) == 1


def test_rula_rises_with_arm_elevation():
    f = lambda a: rula_score(a, 80, 0, 0, 0, 5, 0, shoulder_abducted=False, trunk_twisted=False, trunk_side_bent=False)
    assert f(10) <= f(40) <= f(80) <= f(100)


def test_rula_range():
    assert rula_score(100, 20, 40, 20, 75, 30, 70, shoulder_abducted=True, trunk_twisted=True, trunk_side_bent=True) == 7


@pytest.mark.parametrize("args, expected", [
    # Table A row upper 3 / lower 1 / wrist 1 / twist 1 = 3; Table B 1; Table C [3][1] = 3
    ((60, 80, 0, 0, 0, 5, 0), 3),
    # wrist 10 (score 2) and twisted (75 deg): Table A [1][1] wrist 2 twist 2 = 2; Table C [2][1] = 2
    ((10, 80, 10, 0, 75, 5, 0), 2),
    # neck in extension (4), trunk 30 (3): Table B [4][3] legs 1 = 6; Table C [1][6] = 5
    ((10, 80, 0, 0, 0, -5, 30), 5),
    # neck 15 (2), trunk 10 (2): Table B [2][2] legs 1 = 2; Table C [1][2] = 2
    ((10, 80, 0, 0, 0, 15, 10), 2),
])
def test_rula_bands_and_tables(args, expected):
    assert rula_score(*args, **calm) == expected


def test_rula_adjustments_add_one():
    # Upper arm 30 (2) + abducted = 3; Table A [3][1] wrist 1 twist 1 = 3; Table C [3][1] = 3.
    assert rula_score(30, 80, 0, 0, 0, 5, 0, **{**calm, "shoulder_abducted": True}) == 3
    # Trunk 10 (2) + twisted + side bent = 4; Table B [1][4] legs 1 = 5; Table C [1][5] = 4.
    assert rula_score(10, 80, 0, 0, 0, 5, 10, shoulder_abducted=False, trunk_twisted=True, trunk_side_bent=True) == 4
    # Wrist deviated away from the midline adds 1 to the wrist: wrist 0 (1) + 1 = 2; Table A [1][1] w2 t1 = 2.
    assert rula_score(10, 80, 0, 10, 0, 5, 0, **calm) == 2
