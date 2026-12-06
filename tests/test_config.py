from src.config import PROJECT_ROOT, load_config, project_path


def test_configs_load():
    ds = load_config("dataset")
    pp = load_config("preprocessing")
    assert "nuscenes_root" in ds["paths"]
    assert len(pp["point_cloud_range"]) == 6


def test_bev_grid_is_256():
    pp = load_config("preprocessing")
    x_min, y_min, _, x_max, y_max, _ = pp["point_cloud_range"]
    sx, sy, _ = pp["pillar"]["size"]
    nx = round((x_max - x_min) / sx)
    ny = round((y_max - y_min) / sy)
    assert (nx, ny) == (256, 256)
    assert nx % 8 == 0


def test_nuscenes_present():
    root = project_path(load_config("dataset")["paths"]["nuscenes_root"])
    assert (root / "v1.0-mini" / "scene.json").is_file(), root
