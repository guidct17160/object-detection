"""Shared helpers used by detect.py, collect.py, label.py and train.py."""
# =============================================================================
# common.py = "กล่องเครื่องมือกลาง"
# รวมฟังก์ชันที่หลายไฟล์ใช้ร่วมกัน จะได้ไม่ต้องเขียนซ้ำ
# แก้ที่นี่ที่เดียว -> มีผลกับ detect.py, collect.py, label.py, train.py พร้อมกัน
# =============================================================================

# ทำให้เขียนชนิดข้อมูลแบบใหม่ได้ เช่น  str | None  (ไม่ต้องสนใจมาก)
from __future__ import annotations

# Path = ตัวช่วยจัดการ path ไฟล์/โฟลเดอร์ เช่น Path("weights") / "yolov8n.pt"
from pathlib import Path

# cv2 = OpenCV ไลบรารีจัดการภาพ (อ่านภาพ วาดกรอบ เปิดหน้าต่าง)
import cv2
# numpy = ไลบรารีคำนวณตัวเลขเป็นตาราง (ภาพ 1 รูปก็คือ numpy array)
import numpy as np

# ROOT = โฟลเดอร์ของโปรเจกต์ (โฟลเดอร์ที่ไฟล์นี้อยู่)
#   __file__ = path ของไฟล์นี้ -> .resolve() ทำเป็น path เต็ม -> .parent เอาโฟลเดอร์แม่
ROOT = Path(__file__).resolve().parent
# WEIGHTS_DIR = โฟลเดอร์เก็บไฟล์โมเดล (.pt) ทั้งหมด
WEIGHTS_DIR = ROOT / "weights"
# นามสกุลไฟล์ที่ถือว่าเป็น "รูปภาพ" (ใช้แยกว่าไฟล์ไหนเป็นรูป ไฟล์ไหนเป็นวิดีโอ)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def weights_path(name: str) -> str:
    """
    Resolve a model name to a file inside weights/.

    'yolov8n.pt'             -> <project>/weights/yolov8n.pt (downloaded there on first use)
    'models/custom.pt'       -> unchanged (any path with a folder, or a file that exists, is left alone)
    """
    # แปลง "ชื่อโมเดล" -> "ตำแหน่งไฟล์จริง"
    # เช่น "yolo26n.pt" -> "C:/.../object-detection/weights/yolo26n.pt"
    p = Path(name)
    # ถ้าไฟล์มีอยู่จริงตรงนั้น หรือระบุโฟลเดอร์มาเอง (เช่น models/custom.pt) -> ใช้ตามที่ให้มาเลย
    if p.exists() or p.parent != Path("."):
        return name
    # ไม่งั้น -> ให้ไปอยู่ใน weights/ (สร้างโฟลเดอร์ถ้ายังไม่มี)
    # ถ้ายังไม่มีไฟล์ YOLO จะดาวน์โหลดมาวางที่นี่ให้อัตโนมัติ
    WEIGHTS_DIR.mkdir(exist_ok=True)
    return str(WEIGHTS_DIR / p.name)


def class_color(class_id: int) -> tuple[int, int, int]:
    """A stable, distinct BGR color per class (golden-ratio hue spacing)."""
    # ให้สีกรอบประจำแต่ละชนิดวัตถุ (ชนิดเดิม = สีเดิมเสมอ, ต่างชนิด = สีต่างกัน)
    # คูณด้วย 0.618... (อัตราส่วนทองคำ) ทำให้สีกระจายห่างกัน ไม่ซ้ำกันง่าย
    # hue = เฉดสี 0-180 (ในระบบ HSV ของ OpenCV)
    hue = int((class_id * 0.618033988749895 % 1) * 180)
    # สร้างสี 1 จุดในระบบ HSV: [เฉดสี, ความสด 200, ความสว่าง 230]
    hsv = np.uint8([[[hue, 200, 230]]])
    # แปลง HSV -> BGR (OpenCV ใช้ลำดับ น้ำเงิน-เขียว-แดง) แล้วคืนเป็นตัวเลข 3 ตัว
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def window_is_open(name: str) -> bool:
    """False once the user closes the OpenCV window with its X button."""
    # เช็กว่าหน้าต่างยังเปิดอยู่ไหม -> ใช้ตรวจว่าผู้ใช้กดปุ่ม X ปิดหน้าต่างหรือยัง
    # ค่า >= 1 แปลว่ายังมองเห็นอยู่
    return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1


def put_text_outlined(img, text: str, org: tuple[int, int], scale: float = 0.55,
                      color=(255, 255, 255)) -> None:
    """White-ish text with a dark outline, readable on any background."""
    # เขียนตัวหนังสือที่มีขอบดำ อ่านออกทั้งบนพื้นสว่างและพื้นมืด
    # img = ภาพที่จะเขียนลง, org = ตำแหน่ง (x, y), scale = ขนาดตัวอักษร
    # รอบแรก: เขียนตัวหนา (4) สีดำ = เป็นขอบ
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    # รอบสอง: เขียนทับด้วยสีจริง ตัวบางกว่า -> เห็นเป็นตัวอักษรมีขอบดำ
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1 if scale < 0.7 else 2, cv2.LINE_AA)
