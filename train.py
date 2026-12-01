"""
Step 3 of custom training: split the labeled dataset and fine-tune YOLO on it.

    python train.py                       # 50 epochs from yolov8n.pt
    python train.py --epochs 100 --model yolov8s.pt
    python train.py --continue            # build on the last trained model (after adding images/classes)
    python train.py --history             # show every past training run

Every run is kept:
    models/custom.pt                      latest model  ->  python detect.py --model models/custom.pt
    models/custom_<date-time>.pt          each version, never overwritten
    models/history.csv                    date, classes, data size, accuracy of every run
    runs/train/custom_<date-time>/        charts (results.png, confusion_matrix.png)
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

from common import IMAGE_EXTS, weights_path

MODELS = Path("models")
HISTORY = MODELS / "history.csv"
HISTORY_FIELDS = ["date", "model_file", "started_from", "classes", "images", "boxes", "epochs",
                  "precision", "recall", "mAP50", "mAP50-95", "minutes"]


def collect_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Images that have a label file (an empty label file = background image)."""
    pairs = []
    for img in sorted((root / "images").glob("*")):
        lbl = root / "labels" / f"{img.stem}.txt"
        if img.suffix.lower() in IMAGE_EXTS and lbl.exists():
            pairs.append((img, lbl))
    return pairs


def class_counts(pairs) -> Counter:
    counts = Counter()
    for _, lbl in pairs:
        for line in lbl.read_text().splitlines():
            if line.strip():
                counts[int(line.split()[0])] += 1
    return counts


def split_dataset(pairs, out: Path, val_ratio: float, seed: int = 0) -> tuple[int, int]:
    """Copy pairs into out/{train,val}/{images,labels}. Rebuilt from scratch every run."""
    if out.exists():
        shutil.rmtree(out)
    pairs = pairs[:]
    random.Random(seed).shuffle(pairs)
    n_val = max(1, round(len(pairs) * val_ratio))
    for subset, items in (("val", pairs[:n_val]), ("train", pairs[n_val:])):
        for kind in ("images", "labels"):
            (out / subset / kind).mkdir(parents=True)
        for img, lbl in items:
            shutil.copy2(img, out / subset / "images" / img.name)
            shutil.copy2(lbl, out / subset / "labels" / lbl.name)
    return len(pairs) - n_val, n_val


def write_data_yaml(path: Path, split_dir: Path, classes: list[str]) -> None:
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(classes))
    path.write_text(f"path: {split_dir.resolve().as_posix()}\ntrain: train/images\n"
                    f"val: val/images\nnames:\n{names}\n", encoding="utf-8")


def append_history(row: dict, path: Path = HISTORY) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def show_history(path: Path = HISTORY) -> None:
    if not path.exists():
        print("No training runs yet.")
        return
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols = ["date", "model_file", "classes", "images", "epochs", "mAP50", "mAP50-95"]
    widths = {c: max(len(c), *(len(r.get(c, "")) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(r.get(c, "").ljust(widths[c]) for c in cols))


def main(argv=None):
    p = argparse.ArgumentParser(description="Fine-tune YOLO on dataset/ made with collect.py + label.py.")
    p.add_argument("--dataset", default="dataset")
    p.add_argument("--model", default="yolov8n.pt", help="starting weights (transfer learning)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--val", type=float, default=0.2, help="fraction of images held out for validation")
    p.add_argument("--name", default="custom", help="output name -> models/<name>.pt")
    p.add_argument("--continue", dest="cont", action="store_true",
                   help="start from the latest models/<name>.pt instead of --model")
    p.add_argument("--history", action="store_true", help="print past training runs and exit")
    args = p.parse_args(argv)

    if args.history:
        show_history()
        return
    latest = MODELS / f"{args.name}.pt"
    if args.cont:
        if not latest.exists():
            sys.exit(f"--continue: {latest} doesn't exist yet. Train once without --continue first.")
        args.model = str(latest)

    root = Path(args.dataset)
    classes_file = root / "classes.txt"
    if not classes_file.exists():
        sys.exit("No dataset/classes.txt - label some images first:  python label.py --classes ...")
    classes = classes_file.read_text(encoding="utf-8").split()
    pairs = collect_pairs(root)
    if len(pairs) < 10:
        sys.exit(f"Only {len(pairs)} labeled images. Label at least 10 (100+ per class recommended).")

    counts = class_counts(pairs)
    print(f"{len(pairs)} labeled images ({sum(1 for _, l in pairs if not l.read_text().strip())} background)")
    for i, name in enumerate(classes):
        warn = "   <- too few, aim for 100+" if counts[i] < 50 else ""
        print(f"  {name}: {counts[i]} boxes{warn}")

    split_dir = root / "split"
    n_train, n_val = split_dataset(pairs, split_dir, args.val)
    data_yaml = root / "data.yaml"
    write_data_yaml(data_yaml, split_dir, classes)
    print(f"train: {n_train}  val: {n_val}  -> {data_yaml}")

    from ultralytics import YOLO  # imported late so --help and errors above are instant

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_name = f"{args.name}_{stamp}"
    started = time.time()
    model = YOLO(weights_path(args.model))
    model.train(data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                project=str(Path("runs/train").resolve()), name=run_name, workers=2, plots=True)

    # Keep every version, and point <name>.pt at the newest one.
    best = Path(model.trainer.best)
    MODELS.mkdir(exist_ok=True)
    versioned = MODELS / f"{run_name}.pt"
    shutil.copy2(best, versioned)
    shutil.copy2(best, latest)

    m = model.trainer.metrics or {}
    pick = lambda key: round(float(m.get(key, 0)), 4)
    append_history({
        "date": time.strftime("%Y-%m-%d %H:%M"), "model_file": versioned.name,
        "started_from": Path(args.model).name, "classes": " ".join(classes),
        "images": len(pairs), "boxes": sum(counts.values()), "epochs": args.epochs,
        "precision": pick("metrics/precision(B)"), "recall": pick("metrics/recall(B)"),
        "mAP50": pick("metrics/mAP50(B)"), "mAP50-95": pick("metrics/mAP50-95(B)"),
        "minutes": round((time.time() - started) / 60, 1),
    })

    print(f"\nDone. Saved {versioned} (latest copy: {latest})")
    print(f"Training charts: {best.parent.parent}  (results.png, confusion_matrix.png)")
    print(f"History: {HISTORY}  ->  python train.py --history")
    print(f"Try it:  python detect.py --model {latest}")


if __name__ == "__main__":
    main()
