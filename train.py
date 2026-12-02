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
# =============================================================================
# train.py = ขั้นที่ 3 ของการเทรน: สอน AI ด้วยรูป + กรอบที่เตรียมไว้
#
# ขั้นตอนในไฟล์นี้:
#   1. หารูปที่ตีกรอบแล้ว (มีทั้ง .jpg และ .txt)
#   2. แบ่งรูปเป็น 2 กอง: train (ให้ AI เรียน 80%) / val (เก็บไว้สอบ 20%)
#   3. เขียนไฟล์ data.yaml บอก YOLO ว่ารูปอยู่ไหน มีชนิดอะไรบ้าง
#   4. สั่ง YOLO เทรน
#   5. เก็บโมเดลทุกเวอร์ชันใน models/ และจดประวัติลง history.csv
#
# อยากแก้...
#   - เทรนนานขึ้น/สั้นลง          -> --epochs 100   (หรือแก้ default ใน main)
#   - เริ่มจากโมเดลใหญ่ขึ้น        -> --model yolov8s.pt
#   - เครื่องค้าง/แรมไม่พอ         -> --batch 4
#   - เปลี่ยนสัดส่วนข้อมูลสอบ       -> --val 0.1
#   - ปรับการเทรนเพิ่มเติม (การบิดสี/หมุนภาพ ฯลฯ) -> เพิ่มค่าใน model.train(...) ด้านล่าง
# =============================================================================
from __future__ import annotations

# argparse = อ่านคำสั่ง เช่น --epochs 100
import argparse
# csv = อ่าน/เขียนไฟล์ตาราง .csv (ประวัติการเทรน)
import csv
# random = สุ่มลำดับรูปก่อนแบ่ง train/val
import random
# shutil = คัดลอก/ลบไฟล์และโฟลเดอร์
import shutil
# sys = ปิดโปรแกรมพร้อมข้อความ error
import sys
# time = เวลา (ตั้งชื่อเวอร์ชันตามวันเวลา, จับเวลาเทรน)
import time
# Counter = ตัวนับ เช่น นับว่าแต่ละชนิดมีกี่กรอบ
from collections import Counter
# Path = จัดการ path ไฟล์/โฟลเดอร์
from pathlib import Path

# จาก common.py: นามสกุลรูป, หาตำแหน่งไฟล์โมเดล
from common import IMAGE_EXTS, weights_path

# โฟลเดอร์เก็บโมเดลที่เทรนเสร็จ
MODELS = Path("models")
# ไฟล์ประวัติการเทรน
HISTORY = MODELS / "history.csv"
# หัวตารางของไฟล์ประวัติ (คอลัมน์ทั้งหมด)
HISTORY_FIELDS = ["date", "model_file", "started_from", "classes", "images", "boxes", "epochs",
                  "precision", "recall", "mAP50", "mAP50-95", "minutes"]


def collect_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Images that have a label file (an empty label file = background image)."""
    # จับคู่ (รูป, ไฟล์กรอบ) เอาเฉพาะรูปที่ตีกรอบแล้ว
    # รูปที่ยังไม่ได้ตีกรอบ (ไม่มี .txt) จะถูกข้ามไป
    pairs = []
    for img in sorted((root / "images").glob("*")):
        # รูป pen_0001.jpg -> หาไฟล์ labels/pen_0001.txt
        lbl = root / "labels" / f"{img.stem}.txt"
        if img.suffix.lower() in IMAGE_EXTS and lbl.exists():
            pairs.append((img, lbl))
    return pairs


def class_counts(pairs) -> Counter:
    # นับจำนวนกรอบของแต่ละชนิด เช่น {0: 71} = ชนิด 0 (pen) มี 71 กรอบ
    counts = Counter()
    for _, lbl in pairs:
        for line in lbl.read_text().splitlines():
            if line.strip():
                # ตัวเลขแรกของแต่ละบรรทัด = เลขชนิด
                counts[int(line.split()[0])] += 1
    return counts


def split_dataset(pairs, out: Path, val_ratio: float, seed: int = 0) -> tuple[int, int]:
    """Copy pairs into out/{train,val}/{images,labels}. Rebuilt from scratch every run."""
    # แบ่งข้อมูลเป็น 2 กอง แล้วคัดลอกไปไว้ที่ dataset/split/
    #   train/ = AI ใช้เรียน
    #   val/   = เก็บไว้ทดสอบ AI ไม่เคยเห็นตอนเรียน (ใช้คิดคะแนน mAP)
    # ลบของเก่าทิ้งก่อน แล้วสร้างใหม่ทุกครั้ง (รูปต้นฉบับใน images/ ไม่ถูกแตะ)
    if out.exists():
        shutil.rmtree(out)
    # pairs[:] = ทำสำเนารายการ จะได้ไม่ไปสลับลำดับของต้นฉบับ
    pairs = pairs[:]
    # สุ่มสลับลำดับ (seed คงที่ = สุ่มแบบเดิมทุกครั้ง ผลจะเทียบกันได้)
    random.Random(seed).shuffle(pairs)
    # จำนวนรูปที่เก็บไว้สอบ เช่น 73 รูป x 0.2 = 15 รูป (อย่างน้อย 1)
    n_val = max(1, round(len(pairs) * val_ratio))
    # n_val รูปแรก -> val, ที่เหลือ -> train
    for subset, items in (("val", pairs[:n_val]), ("train", pairs[n_val:])):
        for kind in ("images", "labels"):
            (out / subset / kind).mkdir(parents=True)
        for img, lbl in items:
            shutil.copy2(img, out / subset / "images" / img.name)
            shutil.copy2(lbl, out / subset / "labels" / lbl.name)
    # คืนค่า (จำนวน train, จำนวน val)
    return len(pairs) - n_val, n_val


def write_data_yaml(path: Path, split_dir: Path, classes: list[str]) -> None:
    # เขียนไฟล์ data.yaml = "แผนที่" ที่ YOLO อ่านเพื่อรู้ว่า
    #   รูปเทรนอยู่ไหน, รูปสอบอยู่ไหน, เลขแต่ละตัวคือชนิดอะไร
    # ผลลัพธ์หน้าตาประมาณ:
    #   path: C:/.../dataset/split
    #   train: train/images
    #   val: val/images
    #   names:
    #     0: pen
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(classes))
    path.write_text(f"path: {split_dir.resolve().as_posix()}\ntrain: train/images\n"
                    f"val: val/images\nnames:\n{names}\n", encoding="utf-8")


def append_history(row: dict, path: Path = HISTORY) -> None:
    # เพิ่มประวัติการเทรน 1 แถว ต่อท้ายไฟล์ history.csv
    path.parent.mkdir(parents=True, exist_ok=True)
    # ถ้ายังไม่มีไฟล์ = ครั้งแรก ต้องเขียนหัวตารางก่อน
    new = not path.exists()
    # "a" = เปิดแบบเขียนต่อท้าย (ไม่ลบของเดิม)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def show_history(path: Path = HISTORY) -> None:
    # แสดงประวัติการเทรนเป็นตาราง (คำสั่ง: python train.py --history)
    if not path.exists():
        print("No training runs yet.")
        return
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # คอลัมน์ที่จะแสดง
    cols = ["date", "model_file", "classes", "images", "epochs", "mAP50", "mAP50-95"]
    # ความกว้างแต่ละคอลัมน์ = ข้อความที่ยาวที่สุดในคอลัมน์นั้น (ตารางจะได้ตรงกัน)
    widths = {c: max(len(c), *(len(r.get(c, "")) for r in rows)) for c in cols}
    # พิมพ์หัวตาราง แล้วพิมพ์ทีละแถว (.ljust = เติมช่องว่างให้ครบความกว้าง)
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(r.get(c, "").ljust(widths[c]) for c in cols))


def main(argv=None):
    # ----- 1) อ่านคำสั่ง -----
    p = argparse.ArgumentParser(description="Fine-tune YOLO on dataset/ made with collect.py + label.py.")
    # โฟลเดอร์ข้อมูล
    p.add_argument("--dataset", default="dataset")
    # โมเดลตั้งต้น: เทรนต่อยอดจากโมเดลที่รู้จักการมองภาพแล้ว (transfer learning)
    p.add_argument("--model", default="yolov8n.pt", help="starting weights (transfer learning)")
    # epochs = จำนวนรอบที่ให้ AI ดูรูปทั้งหมด (มาก = เรียนนานขึ้น แต่ใช้เวลามากขึ้น)
    p.add_argument("--epochs", type=int, default=50)
    # ขนาดภาพตอนเทรน (ควรเท่ากับตอนใช้งาน)
    p.add_argument("--imgsz", type=int, default=640)
    # batch = จำนวนรูปที่ประมวลผลพร้อมกันต่อครั้ง (ลดลงถ้าแรมไม่พอ)
    p.add_argument("--batch", type=int, default=8)
    # สัดส่วนรูปที่เก็บไว้สอบ (0.2 = 20%)
    p.add_argument("--val", type=float, default=0.2, help="fraction of images held out for validation")
    # ชื่อโมเดลผลลัพธ์ -> models/<name>.pt
    p.add_argument("--name", default="custom", help="output name -> models/<name>.pt")
    # --continue = เทรนต่อจากโมเดลล่าสุดของเรา แทนที่จะเริ่มจากโมเดลตั้งต้น
    p.add_argument("--continue", dest="cont", action="store_true",
                   help="start from the latest models/<name>.pt instead of --model")
    # --history = แสดงประวัติแล้วออก (ไม่เทรน)
    p.add_argument("--history", action="store_true", help="print past training runs and exit")
    args = p.parse_args(argv)

    if args.history:
        show_history()
        return
    # ไฟล์โมเดลล่าสุด เช่น models/custom.pt
    latest = MODELS / f"{args.name}.pt"
    if args.cont:
        if not latest.exists():
            sys.exit(f"--continue: {latest} doesn't exist yet. Train once without --continue first.")
        # ใช้โมเดลล่าสุดเป็นจุดเริ่มต้น
        args.model = str(latest)

    # ----- 2) ตรวจข้อมูล -----
    root = Path(args.dataset)
    classes_file = root / "classes.txt"
    if not classes_file.exists():
        sys.exit("No dataset/classes.txt - label some images first:  python label.py --classes ...")
    # รายชื่อชนิด เช่น ["pen"]
    classes = classes_file.read_text(encoding="utf-8").split()
    pairs = collect_pairs(root)
    # น้อยกว่า 10 รูป = เทรนไม่ได้ผล หยุดก่อน
    if len(pairs) < 10:
        sys.exit(f"Only {len(pairs)} labeled images. Label at least 10 (100+ per class recommended).")

    # สรุปข้อมูล: กี่รูป, กี่รูปเป็น background (ไฟล์กรอบว่าง), แต่ละชนิดมีกี่กรอบ
    counts = class_counts(pairs)
    print(f"{len(pairs)} labeled images ({sum(1 for _, l in pairs if not l.read_text().strip())} background)")
    for i, name in enumerate(classes):
        # เตือนถ้าชนิดไหนมีกรอบน้อยกว่า 50
        warn = "   <- too few, aim for 100+" if counts[i] < 50 else ""
        print(f"  {name}: {counts[i]} boxes{warn}")

    # ----- 3) แบ่งข้อมูล + เขียน data.yaml -----
    split_dir = root / "split"
    n_train, n_val = split_dataset(pairs, split_dir, args.val)
    data_yaml = root / "data.yaml"
    write_data_yaml(data_yaml, split_dir, classes)
    print(f"train: {n_train}  val: {n_val}  -> {data_yaml}")

    # import YOLO ตรงนี้ (ไม่ใช่ด้านบน) เพราะโหลดช้า -> ถ้าข้อมูลผิด จะแจ้ง error ได้ทันที
    from ultralytics import YOLO

    # ----- 4) เทรน -----
    # ชื่อเวอร์ชันตามวันเวลา เช่น custom_20261202-012020
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_name = f"{args.name}_{stamp}"
    started = time.time()
    model = YOLO(weights_path(args.model))
    # คำสั่งเทรนจริง (ส่วนที่ใช้เวลานานที่สุด)
    #   data     = ไฟล์แผนที่ข้อมูล
    #   epochs   = จำนวนรอบ
    #   project/name = โฟลเดอร์เก็บกราฟผลการเทรน (runs/train/<run_name>/)
    #   workers  = จำนวนตัวช่วยโหลดรูป
    #   plots    = สร้างกราฟ results.png ฯลฯ
    model.train(data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                project=str(Path("runs/train").resolve()), name=run_name, workers=2, plots=True)

    # ----- 5) เก็บโมเดล -----
    # best.pt = โมเดลรอบที่ได้คะแนนดีที่สุด (ไม่ใช่รอบสุดท้ายเสมอไป)
    best = Path(model.trainer.best)
    MODELS.mkdir(exist_ok=True)
    # เก็บเวอร์ชันนี้ถาวร เช่น models/custom_20261202-012020.pt
    versioned = MODELS / f"{run_name}.pt"
    shutil.copy2(best, versioned)
    # และคัดลอกทับ models/custom.pt ให้เป็นตัวล่าสุด
    shutil.copy2(best, latest)

    # ----- 6) จดประวัติ -----
    # ดึงคะแนนจากการเทรน
    #   precision = ที่ทายว่าเป็นปากกา ถูกกี่ %   recall = ปากกาทั้งหมด หาเจอกี่ %
    #   mAP50     = คะแนนรวมความแม่น (0-1)        mAP50-95 = แบบเข้มงวด (กรอบต้องพอดีมาก)
    m = model.trainer.metrics or {}
    # ฟังก์ชันย่อ: ดึงค่าจาก m แล้วปัดทศนิยม 4 ตำแหน่ง
    pick = lambda key: round(float(m.get(key, 0)), 4)
    append_history({
        "date": time.strftime("%Y-%m-%d %H:%M"), "model_file": versioned.name,
        "started_from": Path(args.model).name, "classes": " ".join(classes),
        "images": len(pairs), "boxes": sum(counts.values()), "epochs": args.epochs,
        "precision": pick("metrics/precision(B)"), "recall": pick("metrics/recall(B)"),
        "mAP50": pick("metrics/mAP50(B)"), "mAP50-95": pick("metrics/mAP50-95(B)"),
        "minutes": round((time.time() - started) / 60, 1),
    })

    # ----- 7) สรุปให้ผู้ใช้ -----
    print(f"\nDone. Saved {versioned} (latest copy: {latest})")
    print(f"Training charts: {best.parent.parent}  (results.png, confusion_matrix.png)")
    print(f"History: {HISTORY}  ->  python train.py --history")
    print(f"Try it:  python detect.py --model {latest}")


# ทำงานเฉพาะตอนรัน "python train.py" โดยตรง
if __name__ == "__main__":
    main()
