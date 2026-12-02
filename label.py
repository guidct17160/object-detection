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
# =============================================================================
# label.py = ขั้นที่ 2 ของการเทรน: "ตีกรอบ" บอก AI ว่าของอยู่ตรงไหนในรูป
#
# วิธีใช้:  python label.py --classes pen     (ครั้งแรก)
#           python label.py                   (ครั้งต่อไป ทำต่อจากที่ค้าง)
#   ลากเมาส์ซ้าย = ตีกรอบ  |  คลิกขวา = ลบกรอบ  |  1-9 = เลือกชนิดของ
#   z = ย้อน  |  c = ลบทุกกรอบ  |  SPACE = บันทึก+รูปถัดไป  |  a = รูปก่อนหน้า  |  q = ออก
#
# ผลลัพธ์: ไฟล์ .txt ใน dataset/labels/ ชื่อเดียวกับรูป (pen_0001.jpg -> pen_0001.txt)
#
# อยากแก้...
#   - หน้าต่างใหญ่/เล็กเกินจอ     -> แก้ MAX_W, MAX_H
#   - เปลี่ยนปุ่มลัด                -> ดูในฟังก์ชัน run()
# =============================================================================

from __future__ import annotations

# argparse = อ่านคำสั่ง เช่น --classes pen eraser
import argparse
# sys = ปิดโปรแกรมพร้อมข้อความ error
import sys
# Path = จัดการ path ไฟล์/โฟลเดอร์
from pathlib import Path

# cv2 = OpenCV: เปิดรูป วาดกรอบ รับเมาส์/คีย์บอร์ด
import cv2

# จาก common.py: นามสกุลรูป, สีประจำชนิด, เขียนตัวหนังสือมีขอบ, เช็กว่าหน้าต่างเปิดอยู่
from common import IMAGE_EXTS, class_color, put_text_outlined, window_is_open

# ชื่อหน้าต่าง
WINDOW = "Label"
# ขนาดหน้าต่างสูงสุด (พิกเซล) รูปที่ใหญ่กว่านี้จะถูกย่อตอนแสดงผล (ไฟล์จริงไม่ถูกย่อ)
MAX_W, MAX_H = 1100, 750

# กรอบ 1 กรอบ = (เลขชนิด, x1, y1, x2, y2) เป็นพิกเซลของรูปจริง
#   (x1, y1) = มุมซ้ายบน, (x2, y2) = มุมขวาล่าง
Box = tuple[int, int, int, int, int]


# ---- รูปแบบไฟล์ label ของ YOLO ----
# 1 บรรทัด = 1 กรอบ:  "<เลขชนิด> <กลางx> <กลางy> <กว้าง> <สูง>"
# ตัวเลขเป็นสัดส่วน 0-1 ของขนาดรูป (ไม่ใช่พิกเซล) เช่น 0.5 = กึ่งกลางรูป
# ตัวอย่าง:  0 0.512 0.300 0.400 0.080   -> ปากกา(0) อยู่กลางภาพ ค่อนไปด้านบน
def to_yolo(boxes: list[Box], w: int, h: int) -> str:
    # แปลง กรอบแบบพิกเซล -> ข้อความรูปแบบ YOLO (ไว้บันทึกลงไฟล์ .txt)
    # w, h = ความกว้าง/สูงของรูป
    lines = []
    for c, x1, y1, x2, y2 in boxes:
        # จุดกึ่งกลางกรอบ หารด้วยขนาดรูป -> ได้สัดส่วน 0-1
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        # ความกว้าง/สูงของกรอบ เป็นสัดส่วนของรูป
        bw, bh = abs(x2 - x1) / w, abs(y2 - y1) / h
        # :.6f = ทศนิยม 6 ตำแหน่ง
        lines.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    # ต่อทุกบรรทัดด้วยการขึ้นบรรทัดใหม่ (ถ้าไม่มีกรอบเลย = ข้อความว่าง = รูป background)
    return "\n".join(lines) + ("\n" if lines else "")


def from_yolo(text: str, w: int, h: int) -> list[Box]:
    # กลับด้านกับ to_yolo: อ่านข้อความ YOLO -> กรอบแบบพิกเซล (ไว้แสดงกรอบเดิมตอนเปิดรูปซ้ำ)
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        # บรรทัดที่ไม่ครบ 5 ค่า = ผิดรูปแบบ ข้ามไป
        if len(parts) != 5:
            continue
        # ค่าแรกเป็นเลขชนิด (int) ที่เหลือเป็นทศนิยม (float)
        c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        # จุดกลาง ± ครึ่งความกว้าง/สูง = มุมกรอบ แล้วคูณขนาดรูปกลับเป็นพิกเซล
        boxes.append((c, round((cx - bw / 2) * w), round((cy - bh / 2) * h),
                      round((cx + bw / 2) * w), round((cy + bh / 2) * h)))
    return boxes


def load_classes(path: Path, given: list[str] | None) -> list[str]:
    # โหลด/บันทึกรายชื่อชนิดของ (dataset/classes.txt)
    # ลำดับสำคัญมาก: บรรทัดแรก = ชนิดเลข 0, บรรทัดสอง = เลข 1, ...
    if given:
        # ผู้ใช้ใส่ --classes มา
        if path.exists():
            old = path.read_text(encoding="utf-8").split()
            # อนุญาตแค่ "เพิ่มต่อท้าย" เท่านั้น เช่น [pen] -> [pen, eraser] ได้
            # แต่ [pen] -> [eraser, pen] ไม่ได้ เพราะกรอบเก่าที่เป็นเลข 0 จะกลายเป็น eraser ผิดหมด
            if old != given[:len(old)]:
                sys.exit(f"{path} already has classes {old}. New classes can only be appended "
                         f"to the end, otherwise existing labels would point at the wrong names.")
        path.parent.mkdir(parents=True, exist_ok=True)
        # บันทึกรายชื่อ 1 ชื่อต่อบรรทัด
        path.write_text("\n".join(given) + "\n", encoding="utf-8")
        return given
    if path.exists():
        # ไม่ได้ใส่ --classes -> ใช้รายชื่อที่บันทึกไว้
        return path.read_text(encoding="utf-8").split()
    sys.exit("No classes yet. Run once with --classes, e.g.  python label.py --classes pen eraser")


# ---- ตัวโปรแกรมตีกรอบ ----
class Labeler:
    def __init__(self, images: list[Path], labels_dir: Path, classes: list[str]):
        # images = รายการรูปทั้งหมด, labels_dir = โฟลเดอร์เก็บ .txt, classes = รายชื่อชนิด
        self.images, self.labels_dir, self.classes = images, labels_dir, classes
        # cls = ชนิดที่เลือกอยู่ (0 = ชนิดแรก), boxes = กรอบในรูปปัจจุบัน, drag = กรอบที่กำลังลากอยู่
        self.cls, self.boxes, self.drag = 0, [], None
        # i = รูปที่กำลังดู -> เริ่มที่รูปแรกที่ "ยังไม่มีไฟล์ label" (ทำต่อจากที่ค้าง)
        self.i = next((i for i, p in enumerate(images) if not self.label_path(p).exists()), 0)

    def label_path(self, img: Path) -> Path:
        # รูป pen_0001.jpg -> ไฟล์ label คือ labels/pen_0001.txt
        return self.labels_dir / f"{img.stem}.txt"

    def load(self):
        # เปิดรูปที่ self.i และโหลดกรอบเดิม (ถ้าเคยตีไว้)
        self.img = cv2.imread(str(self.images[self.i]))
        # shape[:2] = (สูง, กว้าง)
        h, w = self.img.shape[:2]
        # อัตราย่อ: ให้รูปพอดีหน้าต่าง แต่ไม่ขยายรูปเล็ก (สูงสุด 1.0)
        self.scale = min(MAX_W / w, MAX_H / h, 1.0)
        lp = self.label_path(self.images[self.i])
        self.boxes = from_yolo(lp.read_text(), w, h) if lp.exists() else []

    def save(self):
        # บันทึกกรอบของรูปปัจจุบันลงไฟล์ .txt (ไม่มีกรอบ = ไฟล์ว่าง = รูป background)
        h, w = self.img.shape[:2]
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self.label_path(self.images[self.i]).write_text(to_yolo(self.boxes, w, h))

    def on_mouse(self, event, x, y, flags, _):
        # OpenCV เรียกฟังก์ชันนี้ทุกครั้งที่มีการใช้เมาส์ในหน้าต่าง
        # x, y = ตำแหน่งบนจอ -> หารด้วย scale เพื่อแปลงเป็นพิกเซลของรูปจริง
        ox, oy = int(x / self.scale), int(y / self.scale)
        h, w = self.img.shape[:2]
        # กันไม่ให้ตำแหน่งหลุดออกนอกรูป
        ox, oy = min(max(ox, 0), w - 1), min(max(oy, 0), h - 1)
        if event == cv2.EVENT_LBUTTONDOWN:
            # กดเมาส์ซ้ายลง = เริ่มลากกรอบ
            self.drag = (ox, oy, ox, oy)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            # ขยับเมาส์ระหว่างลาก = อัปเดตมุมที่สองของกรอบ
            self.drag = (*self.drag[:2], ox, oy)
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            # ปล่อยเมาส์ = จบการลาก
            x1, y1 = self.drag[:2]
            self.drag = None
            # กรอบเล็กกว่า 4 พิกเซล = น่าจะคลิกพลาด ไม่นับ
            if abs(ox - x1) > 4 and abs(oy - y1) > 4:
                # min/max = ให้ได้มุมซ้ายบนและขวาล่างเสมอ ไม่ว่าจะลากไปทางไหน
                self.boxes.append((self.cls, min(x1, ox), min(y1, oy), max(x1, ox), max(y1, oy)))
        elif event == cv2.EVENT_RBUTTONDOWN:
            # คลิกขวา = ลบกรอบที่อยู่ใต้เมาส์
            # หากรอบทั้งหมดที่ครอบจุดที่คลิก
            hits = [b for b in self.boxes if b[1] <= ox <= b[3] and b[2] <= oy <= b[4]]
            if hits:
                # ถ้ามีหลายกรอบซ้อนกัน ลบกรอบที่เล็กที่สุด (เจาะจงที่สุด)
                self.boxes.remove(min(hits, key=lambda b: (b[3] - b[1]) * (b[4] - b[2])))

    def render(self):
        # วาดหน้าจอ: รูป + กรอบทั้งหมด + ข้อความบน/ล่าง
        # ย่อรูปตาม scale (ถ้าไม่ต้องย่อก็ copy มาเฉยๆ จะได้ไม่วาดทับรูปจริง)
        view = cv2.resize(self.img, None, fx=self.scale, fy=self.scale) if self.scale < 1 else self.img.copy()
        s = self.scale
        for c, x1, y1, x2, y2 in self.boxes:
            color = class_color(c)
            # วาดกรอบ (คูณ s เพื่อแปลงพิกเซลรูปจริง -> พิกเซลบนจอ)
            cv2.rectangle(view, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), color, 2)
            name = self.classes[c] if c < len(self.classes) else f"class {c}"
            # เขียนชื่อชนิดเหนือกรอบ (max(..., 14) = กันชื่อหลุดขอบบน)
            cv2.putText(view, name, (int(x1 * s) + 3, max(int(y1 * s) - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        if self.drag:
            # กรอบที่กำลังลากอยู่ วาดเส้นบาง (1)
            x1, y1, x2, y2 = self.drag
            cv2.rectangle(view, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)),
                          class_color(self.cls), 1)

        # นับว่าตีกรอบไปแล้วกี่รูป (รูปที่มีไฟล์ .txt แล้ว)
        done = sum(self.label_path(p).exists() for p in self.images)
        # ข้อความบรรทัดบน: [รูปที่/ทั้งหมด] ชื่อไฟล์  จำนวนที่ทำแล้ว  ชนิดที่เลือกอยู่
        top = (f"[{self.i + 1}/{len(self.images)}] {self.images[self.i].name}   labeled: {done}   "
               f"class: {self.cls + 1}={self.classes[self.cls]}")
        # ข้อความบรรทัดล่าง: ปุ่มเลือกชนิด เช่น "1=pen  2=eraser"
        keys = "  ".join(f"{k + 1}={n}" for k, n in enumerate(self.classes[:9]))
        put_text_outlined(view, top, (8, 22))
        put_text_outlined(view, keys + "   SPACE next  a prev  z undo  q quit", (8, view.shape[0] - 10))
        cv2.imshow(WINDOW, view)

    def run(self):
        # ลูปหลัก: วาดจอ -> รอปุ่ม -> ทำตามปุ่ม -> วนซ้ำ
        cv2.namedWindow(WINDOW)
        # บอก OpenCV ว่าเมื่อมีการใช้เมาส์ ให้เรียก self.on_mouse
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        self.load()
        while True:
            self.render()
            # รอปุ่ม 20 มิลลิวินาที (ถ้าไม่กดอะไร key = 255)
            key = cv2.waitKey(20) & 0xFF
            if not window_is_open(WINDOW):
                # กด X ปิดหน้าต่าง -> บันทึกก่อนออก
                self.save()
                break
            if ord("1") <= key <= ord("9") and key - ord("1") < len(self.classes):
                # ปุ่ม 1-9 = เลือกชนิดของ (1 -> เลข 0, 2 -> เลข 1, ...)
                self.cls = key - ord("1")
            elif key == ord("z") and self.boxes:
                # z = ลบกรอบล่าสุด
                self.boxes.pop()
            elif key == ord("c"):
                # c = ลบทุกกรอบในรูปนี้
                self.boxes.clear()
            elif key in (ord(" "), ord("d"), 13):
                # SPACE / d / Enter(13) = บันทึก แล้วไปรูปถัดไป
                self.save()
                if self.i == len(self.images) - 1:
                    print("Reached the last image.")
                    break
                self.i += 1
                self.load()
            elif key == ord("a") and self.i > 0:
                # a = บันทึก แล้วย้อนไปรูปก่อนหน้า
                self.save()
                self.i -= 1
                self.load()
            elif key == ord("q"):
                # q = บันทึก แล้วออก
                self.save()
                break
        cv2.destroyAllWindows()


def main(argv=None):
    # ----- อ่านคำสั่ง -----
    p = argparse.ArgumentParser(description="Draw bounding boxes and save YOLO labels.")
    # --classes pen eraser = รายชื่อชนิดของ (ใส่ครั้งแรก หรือเมื่อจะเพิ่มชนิดใหม่ต่อท้าย)
    p.add_argument("--classes", nargs="+", help="class names in order (first run only, or to append)")
    # --dataset = โฟลเดอร์ข้อมูล (ข้างในต้องมี images/)
    p.add_argument("--dataset", default="dataset", help="folder with images/ (labels/ is created)")
    args = p.parse_args(argv)

    root = Path(args.dataset)
    classes = load_classes(root / "classes.txt", args.classes)
    # หารูปทั้งหมดใน images/ เรียงตามชื่อ (เอาเฉพาะนามสกุลรูป)
    images = sorted(q for q in (root / "images").glob("*") if q.suffix.lower() in IMAGE_EXTS)
    if not images:
        sys.exit(f"No images in {root / 'images'}. Capture some first:  python collect.py <name>")

    # สร้างโปรแกรมตีกรอบ แล้วเริ่มทำงาน
    labeler = Labeler(images, root / "labels", classes)
    print(f"{len(images)} images, classes: {classes}")
    labeler.run()
    # สรุปตอนจบ: ตีกรอบไปแล้วกี่รูปจากทั้งหมด
    done = sum(labeler.label_path(q).exists() for q in images)
    print(f"Labeled {done}/{len(images)} images -> {root / 'labels'}")


# ทำงานเฉพาะตอนรัน "python label.py" โดยตรง
if __name__ == "__main__":
    main()
