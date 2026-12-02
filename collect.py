"""
Step 1 of custom training: capture images from the webcam.

    python collect.py pen            # saves to dataset/images/pen_0001.jpg, ...

Keys:  SPACE = save one photo   a = toggle auto-capture (every 0.5 s)   q = quit

Tips for a good dataset (aim for 100-300 images per object):
  - different angles, distances, backgrounds and lighting
  - partially hidden objects and several objects in one shot
  - a few photos WITHOUT the object (teach the model what is *not* a pen)
"""
# =============================================================================
# collect.py = ขั้นที่ 1 ของการเทรน: "ถ่ายรูป" จากกล้อง เก็บไว้ใน dataset/images/
#
# วิธีใช้:  python collect.py pen
#   SPACE = ถ่าย 1 รูป   |   a = เปิด/ปิดถ่ายอัตโนมัติ   |   q = ออก
#
# อยากแก้...
#   - ถ่ายอัตโนมัติถี่ขึ้น/ช้าลง  -> ใส่ --interval 0.3  (หรือแก้ default ใน main)
#   - ใช้กล้องตัวอื่น (มือถือ)    -> ใส่ --camera 1
#   - เก็บรูปไว้ที่อื่น           -> ใส่ --out โฟลเดอร์/images
# =============================================================================

# argparse = อ่านคำสั่งที่พิมพ์ต่อท้าย เช่น "pen", "--camera 1"
import argparse
# sys = ใช้สั่งปิดโปรแกรมพร้อมข้อความ error (sys.exit)
import sys
# time = ใช้จับเวลา (ถ่ายอัตโนมัติทุกกี่วินาที)
import time
# Path = จัดการ path ไฟล์/โฟลเดอร์
from pathlib import Path

# cv2 = OpenCV: เปิดกล้อง อ่านภาพ บันทึกรูป แสดงหน้าต่าง
import cv2

# ดึงฟังก์ชันจาก common.py: เขียนตัวหนังสือมีขอบ, เช็กว่าหน้าต่างยังเปิดอยู่
from common import put_text_outlined, window_is_open

# ชื่อหน้าต่าง (ข้อความบนแถบด้านบนของหน้าต่าง)
WINDOW = "Collect - SPACE save | a auto | q quit"


def next_index(folder: Path, prefix: str) -> int:
    # หาเลขรูปถัดไป จะได้ไม่เขียนทับรูปเก่า
    # เช่น มี pen_0001.jpg ถึง pen_0050.jpg อยู่แล้ว -> คืนค่า 51
    # p.stem = ชื่อไฟล์ไม่มีนามสกุล เช่น "pen_0050"
    # rsplit("_", 1)[1] = เอาส่วนหลัง _ ตัวสุดท้าย เช่น "0050"
    nums = [int(p.stem.rsplit("_", 1)[1]) for p in folder.glob(f"{prefix}_*.jpg")
            if p.stem.rsplit("_", 1)[1].isdigit()]
    # เอาเลขมากที่สุด + 1 (ถ้ายังไม่มีรูปเลย เริ่มที่ 0 + 1 = 1)
    return max(nums, default=0) + 1


def main(argv=None):
    # ----- 1) อ่านคำสั่งที่ผู้ใช้พิมพ์ -----
    p = argparse.ArgumentParser(description="Capture training images from a webcam.")
    # ชื่อสิ่งของ ใช้เป็นชื่อไฟล์รูป (บังคับต้องใส่) เช่น pen -> pen_0001.jpg
    p.add_argument("name", help="prefix for the saved files, usually the object name, e.g. pen")
    # เลขกล้อง: 0 = กล้องในคอม, 1 = กล้องตัวที่สอง (เช่น มือถือ)
    p.add_argument("--camera", type=int, default=0)
    # โฟลเดอร์ที่เก็บรูป
    p.add_argument("--out", default="dataset/images")
    # ถ่ายอัตโนมัติทุกกี่วินาที (0.5 = วินาทีละ 2 รูป)
    p.add_argument("--interval", type=float, default=0.5, help="seconds between auto-captures")
    args = p.parse_args(argv)

    # ----- 2) เตรียมโฟลเดอร์และเลขรูป -----
    out = Path(args.out)
    # สร้างโฟลเดอร์ (ถ้ามีอยู่แล้วก็ไม่เป็นไร)
    out.mkdir(parents=True, exist_ok=True)
    # เลขรูปถัดไป ต่อจากรูปที่เคยถ่าย
    idx = next_index(out, args.name)

    # ----- 3) เปิดกล้อง -----
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit("Could not open camera")

    # ตัวแปรสถานะ:
    #   auto      = กำลังถ่ายอัตโนมัติอยู่ไหม
    #   last_shot = เวลาที่ถ่ายรูปล่าสุด
    #   saved     = ถ่ายไปกี่รูปแล้วในรอบนี้
    #   shown     = เคยแสดงหน้าต่างแล้วหรือยัง (ใช้ตอนเช็กว่าผู้ใช้กด X)
    auto, last_shot, saved, shown = False, 0.0, 0, False
    print("SPACE = save photo | a = toggle auto-capture | q = quit")

    # ----- 4) วนรอบ: อ่านภาพจากกล้องทีละเฟรมไปเรื่อยๆ -----
    while True:
        # ok = อ่านสำเร็จไหม, frame = ภาพ 1 เฟรม
        ok, frame = cap.read()
        if not ok:
            break
        # รอดูว่ากดปุ่มอะไรไหม (รอ 1 มิลลิวินาที) -> ได้รหัสปุ่ม
        key = cv2.waitKey(1) & 0xFF
        if shown and not window_is_open(WINDOW):
            break  # ผู้ใช้กดปุ่ม X ปิดหน้าต่าง -> ออก
        now = time.time()
        # ถ่ายรูปเมื่อ: กด SPACE  หรือ  (เปิดโหมดอัตโนมัติ และ ผ่านไปนานพอแล้ว)
        if key == ord(" ") or (auto and now - last_shot >= args.interval):
            # ตั้งชื่อไฟล์ เช่น pen_0007.jpg  ({idx:04d} = เติม 0 ข้างหน้าให้ครบ 4 หลัก)
            path = out / f"{args.name}_{idx:04d}.jpg"
            # บันทึกภาพลงไฟล์ (บันทึกภาพจริงจากกล้อง ไม่มีตัวหนังสือที่วาดทับ)
            cv2.imwrite(str(path), frame)
            idx, saved, last_shot = idx + 1, saved + 1, now
        elif key == ord("a"):
            # กด a = สลับเปิด/ปิดโหมดถ่ายอัตโนมัติ
            auto = not auto
        elif key == ord("q"):
            # กด q = ออก
            break

        # ----- 5) แสดงภาพตัวอย่างบนจอ -----
        # copy ภาพก่อน จะได้วาดข้อความทับเฉพาะภาพที่แสดง ไม่ไปโดนรูปที่บันทึก
        preview = frame.copy()
        status = f"saved: {saved}   auto: {'ON' if auto else 'off'}"
        # เขียนสถานะมุมซ้ายบน: สีแดงตอนถ่ายอัตโนมัติ, สีขาวตอนปกติ (สีเป็น BGR)
        put_text_outlined(preview, status, (10, 30), 0.8, (0, 0, 255) if auto else (255, 255, 255))
        if now - last_shot < 0.15:
            # เพิ่งถ่ายไป (ไม่เกิน 0.15 วินาที) -> วาดขอบขาวรอบภาพ ให้รู้ว่าถ่ายแล้ว
            cv2.rectangle(preview, (0, 0), (preview.shape[1] - 1, preview.shape[0] - 1), (255, 255, 255), 8)
        cv2.imshow(WINDOW, preview)
        shown = True

    # ----- 6) ปิดกล้องและหน้าต่าง -----
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} images to {out}/")


# ส่วนนี้ทำงานเฉพาะตอนรัน "python collect.py" โดยตรง (ไม่ทำงานตอนไฟล์อื่น import)
if __name__ == "__main__":
    main()
