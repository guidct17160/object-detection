"""
Step 2 of custom training: draw boxes around objects (saves YOLO-format labels).

    python label.py --classes pen eraser     # first time: define class names
    python label.py                          # later: continue where you left off

Mouse:  left-drag = draw box        right-click a box = delete it
Keys:   1-9 = choose class          z = undo last box     c = clear all boxes
        SPACE / d = save + next      a = save + previous   q = save + quit

An image saved with no boxes becomes a "background" example (nothing to find here),
which helps the model stop false alarms.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from common import IMAGE_EXTS, class_color, put_text_outlined, window_is_open

WINDOW = "Label"
MAX_W, MAX_H = 1100, 750

Box = tuple[int, int, int, int, int]  # class_id, x1, y1, x2, y2 in original-image pixels


# ---- YOLO label format: "<class> <cx> <cy> <w> <h>" all normalized to 0-1 ---- #
def to_yolo(boxes: list[Box], w: int, h: int) -> str:
    lines = []
    for c, x1, y1, x2, y2 in boxes:
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = abs(x2 - x1) / w, abs(y2 - y1) / h
        lines.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def from_yolo(text: str, w: int, h: int) -> list[Box]:
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        boxes.append((c, round((cx - bw / 2) * w), round((cy - bh / 2) * h),
                      round((cx + bw / 2) * w), round((cy + bh / 2) * h)))
    return boxes


def load_classes(path: Path, given: list[str] | None) -> list[str]:
    if given:
        if path.exists():
            old = path.read_text(encoding="utf-8").split()
            if old != given[:len(old)]:
                sys.exit(f"{path} already has classes {old}. New classes can only be appended "
                         f"to the end, otherwise existing labels would point at the wrong names.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(given) + "\n", encoding="utf-8")
        return given
    if path.exists():
        return path.read_text(encoding="utf-8").split()
    sys.exit("No classes yet. Run once with --classes, e.g.  python label.py --classes pen eraser")


# ---- Interactive labeler ---- #
class Labeler:
    def __init__(self, images: list[Path], labels_dir: Path, classes: list[str]):
        self.images, self.labels_dir, self.classes = images, labels_dir, classes
        self.cls, self.boxes, self.drag = 0, [], None
        self.i = next((i for i, p in enumerate(images) if not self.label_path(p).exists()), 0)

    def label_path(self, img: Path) -> Path:
        return self.labels_dir / f"{img.stem}.txt"

    def load(self):
        self.img = cv2.imread(str(self.images[self.i]))
        h, w = self.img.shape[:2]
        self.scale = min(MAX_W / w, MAX_H / h, 1.0)
        lp = self.label_path(self.images[self.i])
        self.boxes = from_yolo(lp.read_text(), w, h) if lp.exists() else []

    def save(self):
        h, w = self.img.shape[:2]
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self.label_path(self.images[self.i]).write_text(to_yolo(self.boxes, w, h))

    def on_mouse(self, event, x, y, flags, _):
        ox, oy = int(x / self.scale), int(y / self.scale)  # screen -> original pixels
        h, w = self.img.shape[:2]
        ox, oy = min(max(ox, 0), w - 1), min(max(oy, 0), h - 1)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = (ox, oy, ox, oy)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.drag = (*self.drag[:2], ox, oy)
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            x1, y1 = self.drag[:2]
            self.drag = None
            if abs(ox - x1) > 4 and abs(oy - y1) > 4:  # ignore accidental clicks
                self.boxes.append((self.cls, min(x1, ox), min(y1, oy), max(x1, ox), max(y1, oy)))
        elif event == cv2.EVENT_RBUTTONDOWN:
            # delete the smallest box under the cursor (the most specific one)
            hits = [b for b in self.boxes if b[1] <= ox <= b[3] and b[2] <= oy <= b[4]]
            if hits:
                self.boxes.remove(min(hits, key=lambda b: (b[3] - b[1]) * (b[4] - b[2])))

    def render(self):
        view = cv2.resize(self.img, None, fx=self.scale, fy=self.scale) if self.scale < 1 else self.img.copy()
        s = self.scale
        for c, x1, y1, x2, y2 in self.boxes:
            color = class_color(c)
            cv2.rectangle(view, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), color, 2)
            name = self.classes[c] if c < len(self.classes) else f"class {c}"
            cv2.putText(view, name, (int(x1 * s) + 3, max(int(y1 * s) - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        if self.drag:
            x1, y1, x2, y2 = self.drag
            cv2.rectangle(view, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)),
                          class_color(self.cls), 1)

        done = sum(self.label_path(p).exists() for p in self.images)
        top = (f"[{self.i + 1}/{len(self.images)}] {self.images[self.i].name}   labeled: {done}   "
               f"class: {self.cls + 1}={self.classes[self.cls]}")
        keys = "  ".join(f"{k + 1}={n}" for k, n in enumerate(self.classes[:9]))
        put_text_outlined(view, top, (8, 22))
        put_text_outlined(view, keys + "   SPACE next  a prev  z undo  q quit", (8, view.shape[0] - 10))
        cv2.imshow(WINDOW, view)

    def run(self):
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        self.load()
        while True:
            self.render()
            key = cv2.waitKey(20) & 0xFF
            if not window_is_open(WINDOW):
                self.save()
                break
            if ord("1") <= key <= ord("9") and key - ord("1") < len(self.classes):
                self.cls = key - ord("1")
            elif key == ord("z") and self.boxes:
                self.boxes.pop()
            elif key == ord("c"):
                self.boxes.clear()
            elif key in (ord(" "), ord("d"), 13):
                self.save()
                if self.i == len(self.images) - 1:
                    print("Reached the last image.")
                    break
                self.i += 1
                self.load()
            elif key == ord("a") and self.i > 0:
                self.save()
                self.i -= 1
                self.load()
            elif key == ord("q"):
                self.save()
                break
        cv2.destroyAllWindows()


def main(argv=None):
    p = argparse.ArgumentParser(description="Draw bounding boxes and save YOLO labels.")
    p.add_argument("--classes", nargs="+", help="class names in order (first run only, or to append)")
    p.add_argument("--dataset", default="dataset", help="folder with images/ (labels/ is created)")
    args = p.parse_args(argv)

    root = Path(args.dataset)
    classes = load_classes(root / "classes.txt", args.classes)
    images = sorted(q for q in (root / "images").glob("*") if q.suffix.lower() in IMAGE_EXTS)
    if not images:
        sys.exit(f"No images in {root / 'images'}. Capture some first:  python collect.py <name>")

    labeler = Labeler(images, root / "labels", classes)
    print(f"{len(images)} images, classes: {classes}")
    labeler.run()
    done = sum(labeler.label_path(q).exists() for q in images)
    print(f"Labeled {done}/{len(images)} images -> {root / 'labels'}")


if __name__ == "__main__":
    main()
