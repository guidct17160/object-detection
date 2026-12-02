# Object Detection & Tracking — YOLO + OpenCV

Real-time object detection from a webcam, video file or image, with multi-object tracking that counts **unique** objects (each person is counted once, not once per frame). Built on [Ultralytics YOLOv8](https://docs.ultralytics.com/) and OpenCV.

> 🇹🇭 ระบบตรวจจับวัตถุแบบเรียลไทม์จากกล้อง วิดีโอ หรือรูปภาพ พร้อมติดตามวัตถุข้ามเฟรมเพื่อนับจำนวนแบบไม่ซ้ำ — [อ่านภาษาไทยด้านล่าง](#ภาษาไทย)

| Detection (image) | Tracking (video) |
|---|---|
| ![Detection result](assets/demo_detection.jpg) | ![Tracking demo](assets/demo_tracking.gif) |

## Features

- **Detect 80 object classes** (COCO) — people, phones, bottles, books, cars, animals…
- **Track objects across frames** with persistent IDs (`#2 person`) and count unique objects
- **Live HUD** — FPS, objects currently in view, and unique totals
- **Filter by class** — `--classes person "cell phone"` (typos are caught with a helpful error)
- **Any source** — webcam, video file, or image
- **Export** — annotated video/image plus a per-detection **CSV log** for analysis
- **Swap or combine models** — `--model yolo26n.pt models/custom.pt` merges the 80 everyday classes with objects you trained yourself
- **Train your own objects** offline: capture → label → fine-tune, with every model version and its accuracy recorded
- 21 `pytest` tests

## Quick start

```bash
git clone https://github.com/guidct17160/object-detection.git
cd object-detection
pip install -r requirements.txt

python detect.py                 # webcam (press q to quit)
```

Model weights download automatically on first run.

## Usage

```bash
python detect.py assets/sample.jpg --save               # image -> outputs/sample_result.jpg
python detect.py video.mp4 --track --save               # video -> annotated .mp4 + .csv log
python detect.py --track --classes person               # count unique people on the webcam
python detect.py --classes person "cell phone" bottle book
python detect.py --model yolov8m.pt --conf 0.4          # bigger model, lower threshold
python detect.py --imgsz 320                            # fastest (~23 FPS on CPU)
python detect.py --model yolo26n.pt models/custom.pt    # general model + your own trained one
python detect.py --list-classes                         # everything the model can detect
```

| Option | Description | Default |
|---|---|---|
| `source` | Webcam index, image path or video path | `0` |
| `--model` | YOLO weights file(s); several are run and merged | `yolo26n.pt` |
| `--imgsz` | Inference size: 320 fastest, 960+ for small/far objects | `640` |
| `--conf` | Minimum confidence (0–1) | `0.5` |
| `--classes` | Only detect these class names | all |
| `--track` | Track across frames and count unique objects | off |
| `--save` | Save annotated output (+ CSV for video) to `outputs/` | off |
| `--no-show` | Run without opening a window | off |
| `--list-classes` | Print class names and exit | |

### CSV log

With `--save` on a video or webcam, every detection is logged:

```
frame,time_s,class,confidence,track_id,x1,y1,x2,y2
0,0.0,bus,0.863,1,0,26,640,577
0,0.0,person,0.851,2,221,201,344,660
```

Load it into pandas or Excel to chart traffic over time, peak hours, etc.

## How it works

```
frame ──► YOLO ────► boxes + class + confidence ──► ByteTrack ──► stable IDs ──► draw + count + log
          (one forward pass                         (matches boxes
           over the whole image)                     between frames)
```

1. **Detection** — YOLO ("You Only Look Once") predicts every bounding box, class and confidence in a single pass, which is what makes it fast enough for live video.
2. **Filtering** — low-confidence boxes and unwanted classes are dropped inside the model call (`conf=`, `classes=`), so no time is wasted on them.
3. **Tracking** — ByteTrack links each box to the same object in the previous frame and gives it an ID. Counting unique IDs per class gives "how many people walked past", not "how many person-boxes appeared".
4. **Rendering** — OpenCV draws boxes with a stable per-class color, a translucent HUD and writes the output video.

### Model trade-offs

Speed measured on an AMD Ryzen 5 5500U laptop CPU (no GPU), 640×480 frames, model inference only:

| Model | `--imgsz 640` | `--imgsz 320` | Notes |
|---|---|---|---|
| `yolo26n.pt` (default) | 12.9 FPS | 23.0 FPS | fastest here, and found a half-visible person the others missed |
| `yolov8n.pt` | 11.2 FPS | 24.3 FPS | |
| `yolov8m.pt` | 2.6 FPS | — | more accurate, too slow for live video on CPU |

Smaller `--imgsz` is faster but misses small or distant objects.

## Detect (almost) anything

The default model knows 80 COCO classes; anything else gets mislabeled as the closest thing it knows. Before training your own model, try a bigger vocabulary:

```bash
python detect.py --model yolov8n-oiv7.pt                 # 601 classes (Open Images V7)
python detect.py photo.jpg --model yoloe-11s-seg-pf.pt   # 4,585 classes, no prompt needed
python detect.py --prompt pen "coffee mug" keys          # type any words (YOLOE open-vocabulary)
```

| Model | Vocabulary | CPU speed* | Best for |
|---|---|---|---|
| `yolo26n.pt` | 80 classes | 12.9 FPS | live webcam, common objects |
| `yolov8n-oiv7.pt` | 601 classes | 11.5 FPS | live webcam, more variety |
| `yoloe-11s-seg-pf.pt` | 4,585 classes | 1.8 FPS | images / recorded video |
| `yoloe-11s-seg.pt` + `--prompt` | any words | ~2 FPS | finding specific things by name |

\*Measured on an AMD Ryzen 5 5500U laptop CPU, 640×480 frames.

## Train on your own objects

For objects none of the above recognize reliably (a specific product, your own tools), three scripts take you from webcam to a custom model, fully offline:

```bash
python collect.py pen                       # 1. capture photos (SPACE = shot, a = auto)
python label.py --classes pen eraser        # 2. draw boxes with the mouse (YOLO format)
python train.py --epochs 50                 # 3. fine-tune yolov8n -> models/custom.pt
python detect.py --model models/custom.pt   # 4. use it
python detect.py --model yolo26n.pt models/custom.pt   # or combine with the 80 everyday classes
```

- **Transfer learning:** training starts from COCO weights, so a few hundred images are enough instead of tens of thousands.
- **Background images:** saving an image with no boxes in `label.py` teaches the model what *not* to detect, which cuts false alarms.
- **Checks built in:** `train.py` reports boxes per class, warns when a class is under-represented, and holds out 20% of images for validation. Charts (`results.png`, `confusion_matrix.png`) land in `runs/train/custom_<date-time>/`.
- **Every run is recorded:** each model is kept as `models/custom_<date-time>.pt` (never overwritten), `models/custom.pt` always points at the newest, and `models/history.csv` logs date, classes, data size and accuracy. View it with `python train.py --history`.
- **Keep learning:** add photos or new classes (`label.py --classes pen eraser ruler`), then `python train.py --continue` to build on the last model instead of starting over.
- A custom model only knows its own classes. Train with `--model yolov8s.pt` for better accuracy; on a CPU, Google Colab's free GPU is much faster.

## Project structure

```
├── detect.py            # CLI, Detector class, drawing, image/video runners
├── collect.py           # capture training images from a webcam
├── label.py             # minimal OpenCV box-labeling tool (YOLO format)
├── train.py             # split dataset, write data.yaml, fine-tune YOLO
├── common.py            # shared helpers: weight paths, colors, window/text utils
├── tests/               # 21 tests: detection, multi-model, tracking, labels, dataset split, helpers
├── assets/              # sample image and demo media
├── requirements.txt
│
│   git-ignored, created as you go:
├── weights/             # pretrained models, downloaded here on first use
├── dataset/             # your images + labels
├── models/              # your trained models + history.csv
└── outputs/ runs/       # results and training charts
```

## Tests

```bash
pytest
```

## Roadmap

- [ ] Line-crossing counter (in/out) for doorways
- [ ] Alerts (LINE / Telegram) when a chosen object appears
- [x] Fine-tune on a custom dataset
- [ ] Web UI with Streamlit

## License

[AGPL-3.0](LICENSE), matching the license of [Ultralytics YOLO](https://github.com/ultralytics/ultralytics). Commercial closed-source use of Ultralytics models requires an [Ultralytics Enterprise License](https://www.ultralytics.com/license).

Sample image `assets/sample.jpg` is from the Ultralytics repository.

---

## ภาษาไทย

**ระบบตรวจจับและติดตามวัตถุ** ด้วย YOLOv8 + OpenCV ใช้ได้กับกล้องเว็บแคม ไฟล์วิดีโอ และรูปภาพ

**ความสามารถ**
- ตรวจจับวัตถุได้ 80 ชนิด เช่น คน โทรศัพท์ ขวดน้ำ หนังสือ รถ สัตว์
- ติดตามวัตถุข้ามเฟรม ให้ ID ประจำตัว และนับจำนวน **แบบไม่ซ้ำ** (คนเดิมไม่ถูกนับซ้ำทุกเฟรม)
- แสดง FPS และจำนวนวัตถุบนหน้าจอแบบเรียลไทม์
- เลือกตรวจเฉพาะวัตถุที่ต้องการได้
- บันทึกวิดีโอผลลัพธ์ และไฟล์ CSV สำหรับนำไปวิเคราะห์ต่อ

**วิธีใช้**
```bash
pip install -r requirements.txt
python detect.py                              # เปิดกล้อง (กด q เพื่อออก)
python detect.py assets/sample.jpg --save     # ตรวจจับจากรูป
python detect.py --track --classes person     # นับจำนวนคนที่ผ่านหน้ากล้อง
```

**ตรวจจับได้เกือบทุกอย่าง (ไม่ต้องเทรน)**
```bash
python detect.py --model yolov8n-oiv7.pt                 # 601 ชนิด เร็ว ใช้กับกล้องได้
python detect.py photo.jpg --model yoloe-11s-seg-pf.pt   # 4,585 ชนิด (ช้า เหมาะกับรูป)
python detect.py --prompt pen "coffee mug"               # พิมพ์ชื่อสิ่งที่อยากหา (ภาษาอังกฤษ)
```

**เทรนโมเดลให้รู้จักสิ่งของของคุณเอง** (ทุกครั้งที่เทรนจะเก็บโมเดลทุกเวอร์ชันและบันทึกประวัติไว้ที่ `models/history.csv`)
```bash
python collect.py pen                       # 1. ถ่ายรูป (SPACE = ถ่าย, a = ถ่ายอัตโนมัติ)
python label.py --classes pen eraser        # 2. ลากเมาส์ตีกรอบ
python train.py --epochs 50                 # 3. เทรน -> models/custom.pt
python detect.py --model models/custom.pt   # 4. ใช้งาน
python train.py --history                   # ดูประวัติการเทรนทั้งหมด
python train.py --continue                  # เพิ่มรูป/สิ่งของใหม่ แล้วเทรนต่อจากเดิม
```

**หลักการทำงาน:** YOLO มองภาพครั้งเดียวแล้วทายกรอบ ชนิด และความมั่นใจของทุกวัตถุพร้อมกัน → ByteTrack จับคู่กรอบระหว่างเฟรมเพื่อให้วัตถุชิ้นเดิมมี ID เดิม → OpenCV วาดผลและบันทึกไฟล์
