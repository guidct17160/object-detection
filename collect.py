"""
Step 1 of custom training: capture images from the webcam.

    python collect.py pen            # saves to dataset/images/pen_0001.jpg, ...

Keys:  SPACE = save one photo   a = toggle auto-capture (every 0.5 s)   q = quit

Tips for a good dataset (aim for 100-300 images per object):
  - different angles, distances, backgrounds and lighting
  - partially hidden objects and several objects in one shot
  - a few photos WITHOUT the object (teach the model what is *not* a pen)
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

from common import put_text_outlined, window_is_open

WINDOW = "Collect - SPACE save | a auto | q quit"


def next_index(folder: Path, prefix: str) -> int:
    nums = [int(p.stem.rsplit("_", 1)[1]) for p in folder.glob(f"{prefix}_*.jpg")
            if p.stem.rsplit("_", 1)[1].isdigit()]
    return max(nums, default=0) + 1


def main(argv=None):
    p = argparse.ArgumentParser(description="Capture training images from a webcam.")
    p.add_argument("name", help="prefix for the saved files, usually the object name, e.g. pen")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--out", default="dataset/images")
    p.add_argument("--interval", type=float, default=0.5, help="seconds between auto-captures")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = next_index(out, args.name)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit("Could not open camera")

    auto, last_shot, saved, shown = False, 0.0, 0, False
    print("SPACE = save photo | a = toggle auto-capture | q = quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        key = cv2.waitKey(1) & 0xFF
        if shown and not window_is_open(WINDOW):
            break  # window closed with the X button
        now = time.time()
        if key == ord(" ") or (auto and now - last_shot >= args.interval):
            path = out / f"{args.name}_{idx:04d}.jpg"
            cv2.imwrite(str(path), frame)
            idx, saved, last_shot = idx + 1, saved + 1, now
        elif key == ord("a"):
            auto = not auto
        elif key == ord("q"):
            break

        preview = frame.copy()
        status = f"saved: {saved}   auto: {'ON' if auto else 'off'}"
        put_text_outlined(preview, status, (10, 30), 0.8, (0, 0, 255) if auto else (255, 255, 255))
        if now - last_shot < 0.15:  # flash border to confirm a capture
            cv2.rectangle(preview, (0, 0), (preview.shape[1] - 1, preview.shape[0] - 1), (255, 255, 255), 8)
        cv2.imshow(WINDOW, preview)
        shown = True

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} images to {out}/")


if __name__ == "__main__":
    main()
