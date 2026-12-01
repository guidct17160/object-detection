from pathlib import Path

import numpy as np

import common


def test_bare_model_name_goes_to_weights_dir():
    assert Path(common.weights_path("yolov8n.pt")) == common.WEIGHTS_DIR / "yolov8n.pt"


def test_paths_with_folders_are_left_alone():
    assert common.weights_path("models/custom.pt") == "models/custom.pt"


def test_existing_file_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "local.pt").touch()
    assert common.weights_path("local.pt") == "local.pt"


def test_class_colors_are_distinct():
    assert len({common.class_color(i) for i in range(80)}) > 60


def test_outlined_text_draws_something():
    img = np.zeros((40, 200, 3), np.uint8)
    common.put_text_outlined(img, "hello", (5, 25))
    assert img.any()
