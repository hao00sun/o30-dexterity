import pytest

from o30_dexterity.tasks import load_task_config


def test_three_task_configs_are_present_and_consistent():
    for name in ("cube","pen","plate"):
        task=load_task_config(name)
        assert task.name==name
        assert task.object and task.fixture and task.task
        assert task.fixture["max_xy_drift_m"]>0


def test_fixture_dimensions_match_objects():
    cube=load_task_config("cube")
    pen=load_task_config("pen")
    plate=load_task_config("plate")
    assert cube.object["half_extents_m"] == [cube.fixture["support_half_height_m"]] * 3
    assert pen.object["total_length_m"] == pytest.approx(
        2 * (pen.object["shaft_half_length_m"] + pen.object["shaft_radius_m"])
    )
    assert plate.object["board_size_m"] == [2 * extent for extent in plate.object["half_extents_m"][:2]]
    assert plate.object["thickness_m"] == 2 * plate.object["half_extents_m"][2]
