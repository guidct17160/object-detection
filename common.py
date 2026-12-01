"""Shared helpers used by detect.py, collect.py, label.py and train.py."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def weights_path(name: str) -> str:
    """
    Resolve a model name to a file inside weights/.

    'yolov8n.pt'             -> <project>/weights/yolov8n.pt (downloaded there on first use)
    'models/custom.pt'       -> unchanged (any path with a folder, or a file that exists, is left alone)
    """
    p = Path(name)
    if p.exists() or p.parent != Path("."):
        return name
    WEIGHTS_DIR.mkdir(exist_ok=True)
    return str(WEIGHTS_DIR / p.name)


def class_color(class_id: int) -> tuple[int, int, int]:
    """A stable, distinct BGR color per class (golden-ratio hue spacing)."""
    hue = int((class_id * 0.618033988749895 % 1) * 180)
    hsv = np.uint8([[[hue, 200, 230]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def window_is_open(name: str) -> bool:
    """False once the user closes the OpenCV window with its X button."""
    return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1


def put_text_outlined(img, text: str, org: tuple[int, int], scale: float = 0.55,
                      color=(255, 255, 255)) -> None:
    """White-ish text with a dark outline, readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1 if scale < 0.7 else 2, cv2.LINE_AA)
