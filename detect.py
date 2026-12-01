"""
Real-time object detection and tracking with YOLO + OpenCV.

Examples:
    python detect.py                          # webcam
    python detect.py assets/sample.jpg        # image
    python detect.py video.mp4 --track --save # video, count unique objects, save output
    python detect.py --classes person "cell phone" bottle book
    python detect.py --list-classes
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common import IMAGE_EXTS, class_color, weights_path, window_is_open

WINDOW = "Object Detection"
OUTPUT_DIR = Path("outputs")


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
@dataclass
class Detection:
    name: str
    conf: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels
    class_id: int
    track_id: int | None = None


class Detector:
    """Wraps a YOLO model: runs inference on a frame and returns plain Detection objects."""

    def __init__(self, model_path: str, conf: float = 0.5,
                 classes: list[str] | None = None, track: bool = False,
                 prompts: list[str] | None = None):
        self.model = YOLO(weights_path(model_path))
        if prompts:
            # Open-vocabulary models (YOLOE / YOLO-World) can look for any words you type.
            if not hasattr(self.model, "set_classes") or "-pf" in Path(model_path).stem:
                raise ValueError(f"{model_path} can't take text prompts. "
                                 "Use an open-vocabulary model such as yoloe-11s-seg.pt.")
            self.model.set_classes(prompts)
        self.conf = conf
        self.track = track
        self.class_ids = self._resolve_classes(classes)
        # class name -> set of track IDs seen so far (used to count unique objects)
        self.seen: dict[str, set[int]] = defaultdict(set)

    def _resolve_classes(self, classes: list[str] | None) -> list[int] | None:
        """Turn class names like 'cell phone' into model class IDs, failing loudly on typos."""
        if not classes:
            return None
        lookup = {name.lower(): cid for cid, name in self.model.names.items()}
        unknown = [c for c in classes if c.lower() not in lookup]
        if unknown:
            raise ValueError(f"Unknown class(es): {unknown}. Run with --list-classes to see valid names.")
        return [lookup[c.lower()] for c in classes]

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        kwargs = dict(conf=self.conf, classes=self.class_ids, verbose=False)
        if self.track:
            # persist=True keeps tracker state between calls so IDs stay stable across frames
            result = self.model.track(frame, persist=True, **kwargs)[0]
        else:
            result = self.model(frame, **kwargs)[0]

        detections = []
        for box in result.boxes:
            cid = int(box.cls[0])
            det = Detection(
                name=result.names[cid],
                conf=float(box.conf[0]),
                box=tuple(map(int, box.xyxy[0])),
                class_id=cid,
                track_id=int(box.id[0]) if box.id is not None else None,
            )
            if det.track_id is not None:
                self.seen[det.name].add(det.track_id)
            detections.append(det)
        return detections

    def unique_counts(self) -> Counter:
        return Counter({name: len(ids) for name, ids in self.seen.items()})


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def draw_label(img, text, x, y, bg, scale=0.55, thickness=1):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    y = max(y, th + base + 4)  # keep label on screen when box touches the top edge
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 6, y), bg, -1)
    cv2.putText(img, text, (x + 3, y - base - 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    for d in detections:
        x1, y1, x2, y2 = d.box
        color = class_color(d.class_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        tag = f"#{d.track_id} " if d.track_id is not None else ""
        draw_label(frame, f"{tag}{d.name} {d.conf:.0%}", x1, y1, color)


def draw_hud(frame: np.ndarray, current: Counter, unique: Counter | None, fps: float | None) -> None:
    """Semi-transparent panel in the top-left with FPS and per-class counts."""
    lines = []
    if fps is not None:
        lines.append(f"FPS: {fps:.1f}")
    lines.append(f"In view: {sum(current.values())}")
    lines += [f"  {name}: {n}" for name, n in current.most_common(6)]
    if unique:
        lines.append(f"Unique seen: {sum(unique.values())}")
        lines += [f"  {name}: {n}" for name, n in unique.most_common(6)]

    line_h, pad = 22, 10
    w = 12 + max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for l in lines)
    h = pad * 2 + line_h * len(lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + w + pad, 8 + h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, dst=frame)
    for i, text in enumerate(lines):
        y = 8 + pad + line_h * (i + 1) - 6
        cv2.putText(frame, text, (8 + pad, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Runners
# --------------------------------------------------------------------------- #
def summarize(counts: Counter, label: str) -> str:
    body = ", ".join(f"{name} x{n}" for name, n in counts.most_common())
    return f"{label}: {body or 'nothing'}"


def run_image(detector: Detector, path: Path, save: bool, show: bool) -> Counter:
    frame = cv2.imread(str(path))
    if frame is None:
        sys.exit(f"Could not read image: {path}")

    detections = detector(frame)
    counts = Counter(d.name for d in detections)
    draw_detections(frame, detections)
    draw_hud(frame, counts, None, None)
    print(summarize(counts, "Detected"))

    if save:
        OUTPUT_DIR.mkdir(exist_ok=True)
        out = OUTPUT_DIR / f"{path.stem}_result.jpg"
        cv2.imwrite(str(out), frame)
        print(f"Saved {out}")
    if show:
        cv2.imshow(WINDOW, frame)
        print("Press any key or close the window to exit.")
        while cv2.waitKey(100) == -1 and window_is_open(WINDOW):
            pass
    return counts


def run_stream(detector: Detector, source: int | str, save: bool, show: bool) -> Counter:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open video source: {source}")

    writer = log_file = log = None
    if save:
        OUTPUT_DIR.mkdir(exist_ok=True)
        stem = "webcam" if isinstance(source, int) else Path(source).stem
        stamp = time.strftime("%Y%m%d-%H%M%S")
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        video_path = OUTPUT_DIR / f"{stem}_{stamp}.mp4"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, size)
        log_path = OUTPUT_DIR / f"{stem}_{stamp}.csv"
        log_file = open(log_path, "w", newline="", encoding="utf-8")
        log = csv.writer(log_file)
        log.writerow(["frame", "time_s", "class", "confidence", "track_id", "x1", "y1", "x2", "y2"])
        print(f"Saving to {video_path} and {log_path}")

    if show:
        print("Press q (or close the window) to stop.")
    is_file = not isinstance(source, int)
    frame_idx, fps, last = 0, 0.0, time.perf_counter()
    start = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            detections = detector(frame)

            now = time.perf_counter()
            if start is None:
                start = now
            else:  # exponential moving average keeps the FPS readout steady
                inst = 1 / max(now - last, 1e-6)
                fps = inst if frame_idx == 1 else 0.9 * fps + 0.1 * inst
            last = now

            draw_detections(frame, detections)
            draw_hud(frame, Counter(d.name for d in detections),
                     detector.unique_counts() if detector.track else None, fps or None)

            if writer:
                writer.write(frame)
            if log:
                # video files: position in the video; webcam: wall-clock seconds since start
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if is_file else now - start
                t = round(t, 3)
                for d in detections:
                    log.writerow([frame_idx, t, d.name, round(d.conf, 3), d.track_id, *d.box])
            if show:
                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF == ord("q") or not window_is_open(WINDOW):
                    break
            frame_idx += 1
    finally:
        cap.release()
        if writer:
            writer.release()
        if log_file:
            log_file.close()

    if detector.track:
        print(summarize(detector.unique_counts(), "Unique objects seen"))
    return detector.unique_counts()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time object detection and tracking with YOLO + OpenCV.")
    p.add_argument("source", nargs="?", default="0",
                   help="webcam index (default 0), image path, or video path")
    p.add_argument("--model", default=None,
                   help="YOLO weights (default yolov8n.pt). More vocabulary: yolov8n-oiv7.pt (601 classes), "
                        "yoloe-11s-seg-pf.pt (4585 classes)")
    p.add_argument("--prompt", nargs="+", metavar="WORD",
                   help='find anything you can name, e.g. --prompt pen "coffee mug" '
                        "(uses yoloe-11s-seg.pt unless --model is given)")
    p.add_argument("--conf", type=float, default=0.5, help="minimum confidence 0-1 (default 0.5)")
    p.add_argument("--classes", nargs="+", metavar="NAME",
                   help='only detect these classes, e.g. person "cell phone" bottle')
    p.add_argument("--track", action="store_true",
                   help="track objects across frames and count unique ones (video/webcam)")
    p.add_argument("--save", action="store_true", help="save annotated output (and a CSV log for video)")
    p.add_argument("--no-show", action="store_true", help="don't open a window (headless)")
    p.add_argument("--list-classes", action="store_true", help="print the classes the model knows and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.model is None:
        args.model = "yoloe-11s-seg.pt" if args.prompt else "yolov8n.pt"

    if args.list_classes:
        names = YOLO(weights_path(args.model)).names
        print(f"{args.model} knows {len(names)} classes:")
        for cid, name in names.items():
            print(f"  {cid:>2}  {name}")
        return

    try:
        detector = Detector(args.model, args.conf, args.classes, args.track, args.prompt)
    except ValueError as e:
        sys.exit(str(e))

    show = not args.no_show
    try:
        if args.source.isdigit():
            run_stream(detector, int(args.source), args.save, show)
        elif Path(args.source).suffix.lower() in IMAGE_EXTS:
            run_image(detector, Path(args.source), args.save, show)
        else:
            run_stream(detector, args.source, args.save, show)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
