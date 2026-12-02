from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

import detect

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "assets" / "sample.jpg"


@pytest.fixture(scope="module")
def sample():
    img = cv2.imread(str(SAMPLE))
    assert img is not None, f"missing {SAMPLE}"
    return img


def test_detects_people_and_bus(sample):
    detections = detect.Detector("yolov8n.pt", conf=0.5)(sample.copy())
    counts = Counter(d.name for d in detections)
    assert counts["person"] == 3
    assert counts["bus"] == 1
    for d in detections:
        x1, y1, x2, y2 = d.box
        assert 0 <= x1 < x2 and 0 <= y1 < y2
        assert 0.5 <= d.conf <= 1


def test_class_filter(sample):
    detections = detect.Detector("yolov8n.pt", conf=0.5, classes=["bus"])(sample.copy())
    assert {d.name for d in detections} == {"bus"}


def test_unknown_class_raises():
    with pytest.raises(ValueError, match="phone"):
        detect.Detector("yolov8n.pt", classes=["phone"])


def test_tracking_assigns_ids(sample):
    detector = detect.Detector("yolov8n.pt", conf=0.5, track=True)
    for _ in range(3):
        detections = detector(sample.copy())
    assert all(d.track_id is not None for d in detections)
    assert detector.unique_counts()["person"] == 3  # same people every frame -> not double counted


def test_drawing_does_not_crash_on_edge_boxes():
    frame = np.zeros((100, 100, 3), np.uint8)
    dets = [detect.Detection("person", 0.9, (0, 0, 99, 99), 0, track_id=7)]
    detect.draw_detections(frame, dets)
    detect.draw_hud(frame, Counter(person=1), Counter(person=1), fps=30.0)
    assert frame.any()


def test_parse_args_defaults():
    args = detect.parse_args([])
    assert args.source == "0" and args.model is None and not args.track  # resolved in main()


def test_multiple_models_are_merged(sample):
    detector = detect.Detector(["yolov8n.pt", "yolov8n-oiv7.pt"], conf=0.5)
    names = {d.name for d in detector(sample.copy())}
    assert "person" in names  # from the COCO model
    assert "Man" in names     # from the Open Images model
    # same class index in two models must not share a color
    assert detector.color_offsets == [0, 80]


def test_class_filter_skips_models_without_that_class(sample):
    detector = detect.Detector(["yolov8n.pt", "yolov8n-oiv7.pt"], conf=0.3, classes=["Man"])
    assert detector.class_ids[0] == []  # COCO model has no "Man" -> not run at all
    assert {d.name for d in detector(sample.copy())} == {"Man"}


def test_source_after_model_list_is_recovered():
    args = detect.parse_args(["--model", "yolo26n.pt", "models/custom.pt", "photo.jpg"])
    assert args.model == ["yolo26n.pt", "models/custom.pt"]
    assert args.source == "photo.jpg"
    args = detect.parse_args(["--model", "models/custom.pt", "1"])
    assert args.source == "1"


def test_prompt_rejected_on_closed_vocab_model():
    with pytest.raises(ValueError, match="text prompts"):
        detect.Detector("yolov8n.pt", prompts=["pen"])
