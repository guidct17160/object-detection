"""
Real-time object detection and tracking with YOLO + OpenCV.

Examples:
    python detect.py                          # webcam
    python detect.py assets/sample.jpg        # image
    python detect.py video.mp4 --track --save # video, count unique objects, save output
    python detect.py --classes person "cell phone" bottle book
    python detect.py --list-classes
"""
# =============================================================================
# detect.py = โปรแกรมหลัก: ตรวจจับวัตถุจาก กล้อง / รูป / วิดีโอ
#
# โครงสร้างไฟล์ (อ่านจากบนลงล่าง):
#   1. Detection, Detector  -> ส่วน AI: ส่งภาพเข้าโมเดล ได้กรอบ+ชื่อ+ความมั่นใจ
#   2. draw_...             -> ส่วนวาด: วาดกรอบ ป้ายชื่อ แผงสรุปบนภาพ
#   3. run_image/run_stream -> ส่วนทำงาน: เปิดรูป/กล้อง/วิดีโอ แล้ววนตรวจจับ
#   4. parse_args, main     -> ส่วนรับคำสั่ง: อ่าน --model --conf ฯลฯ แล้วเริ่มทำงาน
#
# อยากแก้...
#   - โมเดลเริ่มต้น                -> main()  บรรทัด args.model = [... "yolo26n.pt"]
#   - ค่าเริ่มต้นของตัวเลือกต่างๆ     -> parse_args()  ตรง default=...
#   - สี/ขนาดกรอบ/ตัวอักษร         -> draw_label(), draw_detections()
#   - ข้อความในแผงมุมซ้ายบน        -> draw_hud()
#   - ปุ่มออกจากโปรแกรม            -> run_stream()  ตรง ord("q")
#   - ไฟล์ผลลัพธ์ที่บันทึก           -> run_image(), run_stream()  ส่วน if save
# =============================================================================

# ทำให้เขียนชนิดข้อมูลแบบใหม่ได้ เช่น  int | None
from __future__ import annotations

# argparse = อ่านคำสั่งที่พิมพ์ต่อท้าย เช่น --model --conf
import argparse
# csv = เขียนไฟล์ตาราง .csv (บันทึกผลการตรวจจับ)
import csv
# sys = ปิดโปรแกรมพร้อมข้อความ error, เช็กว่าเป็น Windows ไหม
import sys
# time = จับเวลา (คำนวณ FPS, ตั้งชื่อไฟล์ตามวันเวลา)
import time
# Counter = ตัวนับ (นับว่าแต่ละชนิดเจอกี่ชิ้น), defaultdict = dict ที่สร้างค่าเริ่มต้นให้เอง
from collections import Counter, defaultdict
# dataclass = ตัวช่วยสร้าง "กล่องเก็บข้อมูล" แบบสั้นๆ
from dataclasses import dataclass
# Path = จัดการ path ไฟล์/โฟลเดอร์
from pathlib import Path

# cv2 = OpenCV: เปิดกล้อง อ่านภาพ วาดกรอบ แสดงหน้าต่าง
import cv2
# numpy = ภาพ 1 รูปคือตารางตัวเลขแบบ numpy
import numpy as np
# YOLO = ตัว AI ตรวจจับวัตถุจากไลบรารี ultralytics
from ultralytics import YOLO

# จาก common.py: นามสกุลรูป, สีประจำชนิด, หาไฟล์โมเดล, เช็กว่าหน้าต่างเปิดอยู่
from common import IMAGE_EXTS, class_color, weights_path, window_is_open

# ชื่อหน้าต่างที่แสดงผล
WINDOW = "Object Detection"
# โฟลเดอร์เก็บไฟล์ผลลัพธ์ (เมื่อใช้ --save)
OUTPUT_DIR = Path("outputs")
# นามสกุลที่ถือว่าเป็น "ไฟล์โมเดล" (ใช้แยกโมเดลออกจากรูป/วิดีโอตอนอ่านคำสั่ง)
MODEL_EXTS = {".pt", ".onnx", ".engine", ".torchscript", ".mlpackage", ".tflite"}


# --------------------------------------------------------------------------- #
# ส่วนที่ 1: AI ตรวจจับ (Detection)
# --------------------------------------------------------------------------- #
# Detection = ข้อมูลของ "วัตถุ 1 ชิ้นที่เจอ"
@dataclass
class Detection:
    # ชื่อชนิด เช่น "person", "pen"
    name: str
    # ความมั่นใจ 0.0 - 1.0 (0.87 = มั่นใจ 87%)
    conf: float
    # ตำแหน่งกรอบเป็นพิกเซล: (x1, y1) = มุมซ้ายบน, (x2, y2) = มุมขวาล่าง
    box: tuple[int, int, int, int]
    # เลขชนิด (ใช้เลือกสีกรอบ)
    class_id: int
    # เลขประจำตัวจากการติดตาม เช่น #3 (มีเฉพาะตอนใช้ --track, ไม่งั้นเป็น None)
    track_id: int | None = None


class Detector:
    """
    Runs one or more YOLO models on a frame and merges their results.

    Several models let you combine a general model (yolo26n.pt: 80 everyday classes)
    with your own trained one (models/custom.pt: e.g. pen) without retraining.
    Each extra model costs roughly one more inference per frame.
    """
    # Detector = ตัวจัดการโมเดล AI: รับภาพเข้าไป -> คืนรายการ Detection ออกมา
    # ใส่ได้หลายโมเดล (เช่น yolo26n + custom) แล้วรวมผลให้

    def __init__(self, model_paths: str | list[str], conf: float = 0.5,
                 classes: list[str] | None = None, track: bool = False,
                 prompts: list[str] | None = None, imgsz: int = 640):
        # ค่าที่รับเข้ามา:
        #   model_paths = ชื่อโมเดล 1 ตัว หรือรายการหลายตัว
        #   conf    = ความมั่นใจขั้นต่ำ (ต่ำกว่านี้ไม่แสดง)
        #   classes = เลือกเฉพาะบางชนิด เช่น ["person", "pen"] (None = ทุกชนิด)
        #   track   = เปิดการติดตามวัตถุข้ามเฟรมไหม
        #   prompts = คำที่ให้หา (ใช้กับโมเดล YOLOE เท่านั้น)
        #   imgsz   = ขนาดภาพที่ส่งเข้าโมเดล

        # ทำให้เป็นรายการเสมอ: "a.pt" -> ["a.pt"]
        paths = [model_paths] if isinstance(model_paths, str) else list(model_paths)
        # โหลดโมเดลทุกตัว (ถ้าไม่มีไฟล์ จะดาวน์โหลดลง weights/ ให้อัตโนมัติ)
        self.models = [YOLO(weights_path(p)) for p in paths]
        # ภาพเล็ก = เร็ว แต่พลาดของชิ้นเล็ก/ไกล
        self.imgsz = imgsz
        if prompts:
            # โหมดพิมพ์คำค้น: โมเดลแบบ YOLOE หาของจากคำที่พิมพ์ได้
            if len(paths) > 1:
                raise ValueError("--prompt works with a single model only.")
            # โมเดลธรรมดา หรือ YOLOE แบบ -pf รับคำค้นไม่ได้ -> แจ้ง error
            if not hasattr(self.models[0], "set_classes") or "-pf" in Path(paths[0]).stem:
                raise ValueError(f"{paths[0]} can't take text prompts. "
                                 "Use an open-vocabulary model such as yoloe-11s-seg.pt.")
            # บอกโมเดลว่าให้หาคำเหล่านี้
            self.models[0].set_classes(prompts)
        self.conf = conf
        self.track = track
        # แปลงชื่อชนิดที่ต้องการ -> เลขชนิดของแต่ละโมเดล
        self.class_ids = self._resolve_classes(classes)
        # เลื่อนเลขชนิดของโมเดลตัวที่ 2, 3, ... ไม่ให้ซ้ำกับตัวแรก
        # (ไม่งั้น "ชนิด 0" ของทั้งสองโมเดลจะได้สีเดียวกัน)
        # เช่น yolo26n มี 80 ชนิด -> โมเดลตัวที่สองเริ่มที่เลข 80
        self.color_offsets = [sum(len(m.names) for m in self.models[:i]) for i in range(len(self.models))]
        # เก็บว่าเคยเห็น ID ไหนไปแล้วบ้าง (ใช้นับจำนวนแบบไม่ซ้ำตอน --track)
        # เช่น {"person": {(0, 1), (0, 2)}} = เห็นคนมาแล้ว 2 คน
        self.seen: dict[str, set[tuple[int, int]]] = defaultdict(set)

    def _resolve_classes(self, classes: list[str] | None) -> list[list[int] | None]:
        """
        Per model, turn class names like 'cell phone' into that model's class IDs.
        A name only has to exist in one of the models; typos fail loudly.
        Returns None for "all classes" and [] for "skip this model".
        """
        # แปลงชื่อชนิด -> เลขชนิด แยกตามแต่ละโมเดล
        # ผลลัพธ์ต่อโมเดล:  None = เอาทุกชนิด,  [] = ไม่มีชนิดที่ต้องการ (ข้ามโมเดลนี้ไปเลย)
        if not classes:
            return [None] * len(self.models)
        # ชื่อที่ต้องการ (ตัวเล็กทั้งหมด จะได้ไม่สนตัวพิมพ์ใหญ่/เล็ก)
        wanted = {c.lower() for c in classes}
        # ตารางค้นหาของแต่ละโมเดล: {"person": 0, "bicycle": 1, ...}
        lookups = [{name.lower(): cid for cid, name in m.names.items()} for m in self.models]
        # ชื่อที่ไม่มีในโมเดลไหนเลย = น่าจะพิมพ์ผิด
        unknown = [c for c in classes if not any(c.lower() in lk for lk in lookups)]
        if unknown:
            raise ValueError(f"Unknown class(es): {unknown}. Run with --list-classes to see valid names.")
        # แต่ละโมเดล: เอาเลขของชนิดที่ต้องการ (ถ้าไม่มีเลย จะได้ [])
        return [[cid for name, cid in lk.items() if name in wanted] for lk in lookups]

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        # __call__ = ทำให้เรียกใช้แบบ detector(ภาพ) ได้
        # ส่งภาพเข้าทุกโมเดล แล้วรวมผลเป็นรายการเดียว
        detections = []
        # i = ลำดับโมเดล (0, 1, ...), model = ตัวโมเดล, class_ids = ชนิดที่ต้องการจากโมเดลนี้
        for i, (model, class_ids) in enumerate(zip(self.models, self.class_ids)):
            if class_ids == []:
                continue  # โมเดลนี้ไม่มีชนิดที่ต้องการ -> ข้าม ประหยัดเวลา
            # ตั้งค่าที่จะส่งให้โมเดล
            kwargs = dict(conf=self.conf, classes=class_ids, imgsz=self.imgsz, verbose=False)
            if self.track:
                # โหมดติดตาม: persist=True ให้จำวัตถุจากเฟรมก่อน -> ID คงที่ข้ามเฟรม
                result = model.track(frame, persist=True, **kwargs)[0]
            else:
                # โหมดปกติ: ตรวจจับอย่างเดียว
                # [0] = ส่งภาพไป 1 ภาพ ได้ผลลัพธ์ 1 ชุด
                result = model(frame, **kwargs)[0]

            # วนทีละกรอบที่โมเดลเจอ แล้วแปลงเป็น Detection
            for box in result.boxes:
                # เลขชนิด เช่น 0 = person
                cid = int(box.cls[0])
                det = Detection(
                    # แปลงเลขชนิด -> ชื่อ
                    name=result.names[cid],
                    # ความมั่นใจ
                    conf=float(box.conf[0]),
                    # xyxy = พิกัด x1, y1, x2, y2 -> แปลงเป็นจำนวนเต็ม
                    box=tuple(map(int, box.xyxy[0])),
                    # เลื่อนเลขตามโมเดล (เพื่อสีไม่ซ้ำ)
                    class_id=cid + self.color_offsets[i],
                    # ID จากการติดตาม (ถ้ามี)
                    track_id=int(box.id[0]) if box.id is not None else None,
                )
                if det.track_id is not None:
                    # จดว่าเคยเห็น ID นี้แล้ว (ใส่ลำดับโมเดลด้วย กัน ID ของสองโมเดลชนกัน)
                    self.seen[det.name].add((i, det.track_id))
                detections.append(det)
        return detections

    def unique_counts(self) -> Counter:
        # นับว่าแต่ละชนิดเคยเห็นกี่ชิ้น (ไม่นับซ้ำ) เช่น Counter({"person": 3})
        return Counter({name: len(ids) for name, ids in self.seen.items()})


# --------------------------------------------------------------------------- #
# ส่วนที่ 2: วาดผลลงบนภาพ (Drawing)
# --------------------------------------------------------------------------- #
def draw_label(img, text, x, y, bg, scale=0.55, thickness=1):
    # วาดป้ายชื่อ (พื้นสี + ตัวหนังสือขาว) ที่มุมซ้ายบนของกรอบ
    #   x, y = ตำแหน่งมุมกรอบ, bg = สีพื้นป้าย, scale = ขนาดตัวอักษร
    # วัดขนาดข้อความ: tw = กว้าง, th = สูง, base = ส่วนที่ห้อยใต้บรรทัด
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    # ถ้ากรอบชิดขอบบนเกินไป เลื่อนป้ายลงมา ไม่ให้หลุดจอ
    y = max(y, th + base + 4)
    # วาดสี่เหลี่ยมทึบเป็นพื้นป้าย (-1 = ระบายเต็ม)
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 6, y), bg, -1)
    # เขียนข้อความสีขาว (255, 255, 255) ทับพื้นป้าย
    cv2.putText(img, text, (x + 3, y - base - 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    # วาดกรอบ + ป้ายชื่อ ของวัตถุทุกชิ้นลงบนภาพ
    for d in detections:
        x1, y1, x2, y2 = d.box
        # สีประจำชนิด
        color = class_color(d.class_id)
        # วาดกรอบสี่เหลี่ยม เส้นหนา 2 พิกเซล
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        # ถ้ามี ID จากการติดตาม ใส่ "#3 " ข้างหน้าชื่อ
        tag = f"#{d.track_id} " if d.track_id is not None else ""
        # ข้อความป้าย เช่น "#3 person 87%"   ({d.conf:.0%} = แปลง 0.87 เป็น 87%)
        draw_label(frame, f"{tag}{d.name} {d.conf:.0%}", x1, y1, color)


def draw_hud(frame: np.ndarray, current: Counter, unique: Counter | None, fps: float | None) -> None:
    """Semi-transparent panel in the top-left with FPS and per-class counts."""
    # วาดแผงสรุปโปร่งแสง มุมซ้ายบน: FPS, จำนวนที่เห็นตอนนี้, จำนวนไม่ซ้ำ
    #   current = จำนวนแต่ละชนิดในเฟรมนี้, unique = จำนวนไม่ซ้ำ (ตอน --track), fps = ความเร็ว
    # ----- เตรียมข้อความทีละบรรทัด -----
    lines = []
    if fps is not None:
        lines.append(f"FPS: {fps:.1f}")
    lines.append(f"In view: {sum(current.values())}")
    # แสดงไม่เกิน 6 ชนิดที่เจอมากที่สุด
    lines += [f"  {name}: {n}" for name, n in current.most_common(6)]
    if unique:
        lines.append(f"Unique seen: {sum(unique.values())}")
        lines += [f"  {name}: {n}" for name, n in unique.most_common(6)]

    # ----- คำนวณขนาดแผง -----
    # line_h = ความสูงต่อบรรทัด, pad = ระยะขอบ
    line_h, pad = 22, 10
    # ความกว้าง = ข้อความที่ยาวที่สุด + 12
    w = 12 + max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for l in lines)
    h = pad * 2 + line_h * len(lines)
    # ----- วาดพื้นโปร่งแสง -----
    # วาดกล่องสีเทาเข้มบนภาพสำเนา แล้วผสมกับภาพจริง 60:40 -> ได้พื้นโปร่งแสง
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + w + pad, 8 + h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, dst=frame)
    # ----- เขียนข้อความทีละบรรทัด -----
    for i, text in enumerate(lines):
        y = 8 + pad + line_h * (i + 1) - 6
        cv2.putText(frame, text, (8 + pad, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# ส่วนที่ 3: ทำงานกับ รูป / กล้อง / วิดีโอ (Runners)
# --------------------------------------------------------------------------- #
def summarize(counts: Counter, label: str) -> str:
    # สร้างข้อความสรุป เช่น "Detected: person x3, bus x1"
    body = ", ".join(f"{name} x{n}" for name, n in counts.most_common())
    return f"{label}: {body or 'nothing'}"


def run_image(detector: Detector, path: Path, save: bool, show: bool) -> Counter:
    # ตรวจจับจาก "รูปภาพ 1 รูป"
    #   save = บันทึกผลลง outputs/ ไหม, show = เปิดหน้าต่างแสดงไหม
    # เปิดรูป (ได้ None ถ้าเปิดไม่ได้)
    frame = cv2.imread(str(path))
    if frame is None:
        sys.exit(f"Could not read image: {path}")

    # ส่งรูปให้ AI ตรวจจับ
    detections = detector(frame)
    # นับแต่ละชนิด
    counts = Counter(d.name for d in detections)
    # วาดกรอบและแผงสรุปลงบนรูป
    draw_detections(frame, detections)
    draw_hud(frame, counts, None, None)
    print(summarize(counts, "Detected"))

    if save:
        # บันทึกเป็น outputs/<ชื่อรูป>_result.jpg
        OUTPUT_DIR.mkdir(exist_ok=True)
        out = OUTPUT_DIR / f"{path.stem}_result.jpg"
        cv2.imwrite(str(out), frame)
        print(f"Saved {out}")
    if show:
        cv2.imshow(WINDOW, frame)
        print("Press any key or close the window to exit.")
        # รอทีละ 0.1 วินาที จนกว่าจะกดปุ่มใดๆ (waitKey != -1) หรือกด X ปิดหน้าต่าง
        while cv2.waitKey(100) == -1 and window_is_open(WINDOW):
            pass
    return counts


def run_stream(detector: Detector, source: int | str, save: bool, show: bool) -> Counter:
    # ตรวจจับจาก "กล้อง" (source เป็นเลข เช่น 0) หรือ "ไฟล์วิดีโอ" (source เป็นชื่อไฟล์)

    # ----- 1) เปิดกล้อง/วิดีโอ -----
    cap = None
    if isinstance(source, int) and sys.platform == "win32":
        # บน Windows: เปิดกล้องด้วย DirectShow เร็วกว่ามาก (~0.5 วินาที แทน ~6 วินาที)
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    if cap is None or not cap.isOpened():
        # วิธีปกติ (ใช้กับวิดีโอ หรือถ้า DirectShow เปิดไม่ได้)
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open video source: {source}")

    # ----- 2) เตรียมบันทึกไฟล์ (เฉพาะตอนใช้ --save) -----
    # writer = ตัวเขียนวิดีโอ, log_file/log = ไฟล์ CSV
    writer = log_file = log = None
    if save:
        OUTPUT_DIR.mkdir(exist_ok=True)
        # ชื่อไฟล์: "webcam" หรือชื่อวิดีโอ + วันเวลา เช่น webcam_20261202-103000
        stem = "webcam" if isinstance(source, int) else Path(source).stem
        stamp = time.strftime("%Y%m%d-%H%M%S")
        # FPS ของต้นทาง (ถ้าอ่านไม่ได้ใช้ 30)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        # ขนาดภาพ (กว้าง, สูง)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        # ไฟล์วิดีโอผลลัพธ์ .mp4
        video_path = OUTPUT_DIR / f"{stem}_{stamp}.mp4"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, size)
        # ไฟล์ CSV บันทึกทุกกรอบที่เจอ
        log_path = OUTPUT_DIR / f"{stem}_{stamp}.csv"
        log_file = open(log_path, "w", newline="", encoding="utf-8")
        log = csv.writer(log_file)
        # หัวตาราง CSV
        log.writerow(["frame", "time_s", "class", "confidence", "track_id", "x1", "y1", "x2", "y2"])
        print(f"Saving to {video_path} and {log_path}")

    if show:
        print("Press q (or close the window) to stop.")
    # ----- 3) ตัวแปรสำหรับลูป -----
    # is_file = เป็นไฟล์วิดีโอ (ไม่ใช่กล้อง)
    is_file = not isinstance(source, int)
    # frame_idx = เฟรมที่เท่าไร, fps = ความเร็วปัจจุบัน, last = เวลาของเฟรมก่อน
    frame_idx, fps, last = 0, 0.0, time.perf_counter()
    # start = เวลาเฟรมแรก (ใช้คำนวณเวลาใน CSV)
    start = None
    try:
        # ----- 4) วนอ่านภาพทีละเฟรม -----
        while True:
            # อ่าน 1 เฟรม (ok = False เมื่อวิดีโอจบ หรือกล้องหลุด)
            ok, frame = cap.read()
            if not ok:
                break
            # ส่งให้ AI ตรวจจับ (ขั้นตอนที่ใช้เวลามากที่สุด)
            detections = detector(frame)

            # ----- คำนวณ FPS -----
            now = time.perf_counter()
            if start is None:
                start = now
            else:
                # FPS ของเฟรมนี้ = 1 / เวลาที่ใช้ตั้งแต่เฟรมก่อน
                inst = 1 / max(now - last, 1e-6)
                # เฉลี่ยแบบถ่วงน้ำหนัก (ค่าเก่า 90% + ค่าใหม่ 10%) -> ตัวเลขบนจอไม่กระโดดไปมา
                fps = inst if frame_idx == 1 else 0.9 * fps + 0.1 * inst
            last = now

            # ----- วาดผล -----
            draw_detections(frame, detections)
            # แผงสรุป: จำนวนในเฟรมนี้, จำนวนไม่ซ้ำ (ถ้า --track), FPS
            draw_hud(frame, Counter(d.name for d in detections),
                     detector.unique_counts() if detector.track else None, fps or None)

            # ----- บันทึก (ถ้า --save) -----
            if writer:
                writer.write(frame)
            if log:
                # เวลา: วิดีโอใช้ตำแหน่งในวิดีโอ, กล้องใช้เวลาจริงนับจากเริ่ม
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if is_file else now - start
                t = round(t, 3)
                # 1 กรอบ = 1 แถวใน CSV   (*d.box = กระจาย x1, y1, x2, y2 เป็น 4 คอลัมน์)
                for d in detections:
                    log.writerow([frame_idx, t, d.name, round(d.conf, 3), d.track_id, *d.box])
            # ----- แสดงบนจอ -----
            if show:
                cv2.imshow(WINDOW, frame)
                # กด q หรือกด X ปิดหน้าต่าง = ออกจากลูป
                if cv2.waitKey(1) & 0xFF == ord("q") or not window_is_open(WINDOW):
                    break
            frame_idx += 1
    finally:
        # ----- 5) ปิดทุกอย่าง (ทำเสมอ แม้จะเกิด error หรือกด Ctrl+C) -----
        cap.release()
        if writer:
            writer.release()
        if log_file:
            log_file.close()

    if detector.track:
        print(summarize(detector.unique_counts(), "Unique objects seen"))
    return detector.unique_counts()


# --------------------------------------------------------------------------- #
# ส่วนที่ 4: รับคำสั่งจาก Terminal (CLI)
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # กำหนดว่าโปรแกรมรับตัวเลือกอะไรได้บ้าง (ข้อความ help= คือสิ่งที่เห็นตอนพิมพ์ --help)
    # อยากเปลี่ยนค่าเริ่มต้น -> แก้ default=...
    p = argparse.ArgumentParser(description="Real-time object detection and tracking with YOLO + OpenCV.")
    # source = สิ่งที่จะตรวจ: เลขกล้อง (0, 1) / ชื่อรูป / ชื่อวิดีโอ  (ไม่ใส่ = กล้อง 0)
    p.add_argument("source", nargs="?", default="0",
                   help="webcam index (default 0), image path, or video path")
    # --model = โมเดลที่ใช้ (ใส่ได้หลายตัว เช่น --model yolo26n.pt models/custom.pt)
    p.add_argument("--model", nargs="+", default=None, metavar="WEIGHTS",
                   help="YOLO weights (default yolo26n.pt). Give several to combine them, e.g. "
                        "--model yolo26n.pt models/custom.pt. More vocabulary: yolov8n-oiv7.pt (601 classes), "
                        "yoloe-11s-seg-pf.pt (4585 classes, slow)")
    # --imgsz = ขนาดภาพที่ส่งเข้าโมเดล (320 เร็ว, 640 ปกติ, 960 แม่นกับของเล็ก)
    p.add_argument("--imgsz", type=int, default=640,
                   help="inference size: 320 = fastest, 640 = default, 960+ = small/far objects (slower)")
    # --prompt = พิมพ์ชื่อสิ่งที่อยากหา (ภาษาอังกฤษ)
    p.add_argument("--prompt", nargs="+", metavar="WORD",
                   help='find anything you can name, e.g. --prompt pen "coffee mug" '
                        "(uses yoloe-11s-seg.pt unless --model is given)")
    # --conf = ความมั่นใจขั้นต่ำ 0-1
    p.add_argument("--conf", type=float, default=0.5, help="minimum confidence 0-1 (default 0.5)")
    # --classes = แสดงเฉพาะชนิดที่ระบุ
    p.add_argument("--classes", nargs="+", metavar="NAME",
                   help='only detect these classes, e.g. person "cell phone" bottle')
    # --track = ติดตามวัตถุข้ามเฟรม + นับแบบไม่ซ้ำ (ใส่แค่ชื่อ ไม่ต้องมีค่า = เปิด)
    p.add_argument("--track", action="store_true",
                   help="track objects across frames and count unique ones (video/webcam)")
    # --save = บันทึกผลลง outputs/
    p.add_argument("--save", action="store_true", help="save annotated output (and a CSV log for video)")
    # --no-show = ไม่เปิดหน้าต่าง
    p.add_argument("--no-show", action="store_true", help="don't open a window (headless)")
    # --list-classes = แสดงรายชื่อชนิดที่โมเดลรู้จัก แล้วออก
    p.add_argument("--list-classes", action="store_true", help="print the classes the model knows and exit")
    args = p.parse_args(argv)

    # แก้ปัญหา: "--model a.pt photo.jpg" -> --model จะกิน photo.jpg ไปเป็นโมเดลด้วย
    # จึงแยกไฟล์ที่ไม่ใช่นามสกุลโมเดล (.pt ฯลฯ) ออกมาเป็น source แทน
    if args.model:
        not_models = [m for m in args.model if Path(m).suffix.lower() not in MODEL_EXTS]
        if not_models:
            # ใส่ source มาแล้ว หรือมีไฟล์แปลกหลายไฟล์ = ไม่รู้จะใช้อันไหน -> แจ้ง error
            if args.source != "0" or len(not_models) > 1:
                p.error(f"not model files: {not_models}")
            args.model = [m for m in args.model if m not in not_models]
            args.source = not_models[0]
    return args


def main(argv: list[str] | None = None) -> None:
    # จุดเริ่มต้นของโปรแกรม
    args = parse_args(argv)
    # ไม่ได้ใส่ --model -> ใช้โมเดลเริ่มต้น (yoloe ถ้าใช้ --prompt, ไม่งั้น yolo26n)
    if not args.model:
        args.model = ["yoloe-11s-seg.pt" if args.prompt else "yolo26n.pt"]

    if args.list_classes:
        # พิมพ์รายชื่อชนิดของทุกโมเดล แล้วจบ
        for path in args.model:
            names = YOLO(weights_path(path)).names
            print(f"{path} knows {len(names)} classes:")
            for cid, name in names.items():
                print(f"  {cid:>2}  {name}")
        return

    # สร้างตัวตรวจจับ (ถ้าตั้งค่าผิด เช่น ชื่อชนิดสะกดผิด จะแสดง error แล้วออก)
    try:
        detector = Detector(args.model, args.conf, args.classes, args.track, args.prompt, args.imgsz)
    except ValueError as e:
        sys.exit(str(e))

    show = not args.no_show
    try:
        # เลือกวิธีทำงานตาม source:
        if args.source.isdigit():
            # เป็นตัวเลข -> กล้อง
            run_stream(detector, int(args.source), args.save, show)
        elif Path(args.source).suffix.lower() in IMAGE_EXTS:
            # นามสกุลรูป -> รูปภาพ
            run_image(detector, Path(args.source), args.save, show)
        else:
            # อย่างอื่น -> ไฟล์วิดีโอ (หรือลิงก์สตรีม)
            run_stream(detector, args.source, args.save, show)
    except KeyboardInterrupt:
        # กด Ctrl+C ใน Terminal -> ออกแบบเรียบร้อย ไม่ขึ้น error
        print("\nStopped.")
    finally:
        # ปิดหน้าต่างทั้งหมดเสมอ
        cv2.destroyAllWindows()


# ทำงานเฉพาะตอนรัน "python detect.py" โดยตรง (ไม่ทำงานตอนไฟล์อื่น import เช่นตอนรันเทสต์)
if __name__ == "__main__":
    main()
