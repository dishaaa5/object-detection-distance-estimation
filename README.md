# Object Detection + Distance Estimation for Robotics Navigation
### By Disha

---

## Overview
This project detects navigation-relevant objects (cones, barriers, stop signs) from a camera feed and estimates their distance from the robot using monocular vision geometry.

---

## Project Structure
object-detection-robot/
├── config.py        → All settings (camera, model, thresholds)
├── dataset.py       → Converts BDD100K to YOLO format
├── train.py         → Fine-tunes YOLOv8 using transfer learning
├── distance.py      → Distance estimation (pinhole camera model)
├── detect.py        → Main detection + annotation pipeline
├── optimize.py      → Quantization, ONNX export, FPS benchmark
├── data/            → BDD100K dataset
├── output/          → Detection results
└── runs/            → Training logs and weights
---

## Approach

### 1. Object Detection
- Model: YOLOv8n (nano) — pretrained on COCO, fine-tuned on BDD100K
- Transfer learning: pretrained weights → fine-tuned on BDD100K dataset
- Dataset: BDD100K (1154 train images, 10000 val images converted to YOLO format)
- Target classes: cone, barrier, stop sign

### 2. Distance Estimation
- Method: Monocular camera — pinhole camera model
- Formula: `Distance = (Real Height × Focal Length) / Pixel Height`
- Known real-world heights used per class:
  - Cone: 0.50m
  - Barrier: 1.00m
  - Stop Sign: 2.20m
- Focal length: 718.856 px (KITTI camera baseline)
- Example: Cone appearing 100px tall → `(0.5 × 718.856) / 100 = 3.59m`
- Output annotation format: `Cone, 3.59m` | `Stop Sign, 5.2m`

### 3. Optimization for Edge Devices

| Stage | Device | FPS | Notes |
|---|---|---|---|
| Original PyTorch (yolov8n.pt) | CPU | 2.47 | Baseline |
| ONNX Export | CPU | 2.84 | +15% speedup ✅ |
| OpenVINO INT8 | CPU | 1.32 | Slower — only 4 calibration images available |

**Key finding:** ONNX gave the best speedup (+15%) on CPU.
OpenVINO INT8 was slower due to insufficient calibration images (4 vs recommended 300+).
With the full BDD100K dataset it would be significantly faster.

---

## Training Results (Epoch 1/5 on CPU)

| Metric | Value |
|---|---|
| box_loss | 1.787 |
| cls_loss | 2.494 |
| dfl_loss | 1.213 |

Loss decreased steadily across the epoch, confirming the model is learning successfully.

---

## How to Run

### Install dependencies
```bash
pip install -r requirements.txt
```

### Prepare dataset
```bash
python dataset.py --bdd_root data/bdd100k_labels_release/bdd100k --out_dir data/bdd100k_yolo
```

### Train model
```bash
python train.py --epochs 5 --batch 4 --device cpu
```

### Run detection on image
```bash
python detect.py --source your_image.jpg --weights yolov8n.pt
```

### Benchmark FPS
```bash
python optimize.py --benchmark --weights yolov8n.pt
```

### Export to ONNX
```bash
python optimize.py --export --weights yolov8n.pt
```

---

## Sample Output
Detection on street photo:
- Person, 8.5m
- Person, 8.17m
- Truck, 23.96m
- Person, 20.62m

---

## Dependencies
- Python 3.10
- ultralytics (YOLOv8)
- PyTorch 2.7.1
- OpenCV 4.12
- ONNX + ONNXRuntime
- OpenVINO

---

## Contact Information
**Name:** Disha  
**Phone:** +91 9034413407  
**Email:** onlydishaa@gmail.com