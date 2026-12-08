import pytest

from src.config import load_config, set_overrides


def teardown_function():
    set_overrides([])


def test_override_nested_list():
    set_overrides(["model.backbone.layer_nums=[3,3,3]", "dataset.nuscenes.pillar.size=[0.256,0.256,8.0]"])
    assert load_config("model")["backbone"]["layer_nums"] == [3, 3, 3]
    assert load_config("dataset")["nuscenes"]["pillar"]["size"] == [0.256, 0.256, 8.0]


def test_override_typo_raises():
    set_overrides(["model.backbone.layer_num=[3]"])
    with pytest.raises(KeyError):
        load_config("model")


def test_no_override_is_yaml():
    set_overrides([])
    assert load_config("model")["backbone"]["layer_nums"] == [3, 5, 5]
