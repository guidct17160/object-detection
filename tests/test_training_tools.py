from pathlib import Path

import pytest

import collect
import label
import train


def test_yolo_format_roundtrip():
    boxes = [(0, 10, 20, 110, 220), (2, 300, 50, 400, 90)]
    text = label.to_yolo(boxes, 640, 480)
    assert text.splitlines()[0] == "0 0.093750 0.250000 0.156250 0.416667"
    assert label.from_yolo(text, 640, 480) == boxes


def test_empty_label_is_background():
    assert label.to_yolo([], 640, 480) == ""
    assert label.from_yolo("", 640, 480) == []


def test_classes_can_only_be_appended(tmp_path):
    f = tmp_path / "classes.txt"
    assert label.load_classes(f, ["pen", "eraser"]) == ["pen", "eraser"]
    assert label.load_classes(f, None) == ["pen", "eraser"]
    assert label.load_classes(f, ["pen", "eraser", "ruler"]) == ["pen", "eraser", "ruler"]
    with pytest.raises(SystemExit):
        label.load_classes(f, ["eraser", "pen"])  # reordering would corrupt existing labels


def test_next_index_continues_numbering(tmp_path):
    for n in (1, 2, 7):
        (tmp_path / f"pen_{n:04d}.jpg").touch()
    (tmp_path / "cup_0009.jpg").touch()
    assert collect.next_index(tmp_path, "pen") == 8
    assert collect.next_index(tmp_path, "ruler") == 1


def test_history_appends_and_prints(tmp_path, capsys):
    path = tmp_path / "history.csv"
    for i in (1, 2):
        train.append_history({"date": f"day{i}", "model_file": f"custom_{i}.pt", "classes": "pen",
                              "images": 100 * i, "epochs": 50, "mAP50": 0.5 + i / 10}, path)
    lines = path.read_text().splitlines()
    assert len(lines) == 3 and lines[0].startswith("date,model_file")  # header written once
    train.show_history(path)
    out = capsys.readouterr().out
    assert "custom_1.pt" in out and "custom_2.pt" in out


def make_dataset(root: Path, n: int) -> None:
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for i in range(n):
        (root / "images" / f"x_{i}.jpg").write_bytes(b"jpg")
        text = "" if i == 0 else "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n"
        (root / "labels" / f"x_{i}.txt").write_text(text)
    (root / "images" / "unlabeled.jpg").write_bytes(b"jpg")


def test_split_and_yaml(tmp_path):
    make_dataset(tmp_path, 10)
    pairs = train.collect_pairs(tmp_path)
    assert len(pairs) == 10  # unlabeled image skipped
    assert train.class_counts(pairs) == {0: 9, 1: 9}

    n_train, n_val = train.split_dataset(pairs, tmp_path / "split", 0.2)
    assert (n_train, n_val) == (8, 2)
    assert len(list((tmp_path / "split/train/images").iterdir())) == 8
    assert len(list((tmp_path / "split/val/labels").iterdir())) == 2

    yaml = tmp_path / "data.yaml"
    train.write_data_yaml(yaml, tmp_path / "split", ["pen", "eraser"])
    assert "  1: eraser" in yaml.read_text()
