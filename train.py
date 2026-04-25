import argparse
import time
from ultralytics import YOLO
from config import (
    PRETRAINED_MODEL,
    TRAIN_DATA_YAML,
    TRAIN_EPOCHS,
    TRAIN_BATCH_SIZE,
    TRAIN_IMG_SIZE,
)

def train(model_path=PRETRAINED_MODEL,
          data_yaml=TRAIN_DATA_YAML,
          epochs=TRAIN_EPOCHS,
          batch=TRAIN_BATCH_SIZE,
          imgsz=TRAIN_IMG_SIZE,
          device="cpu"):
    """
    Fine-tune a pretrained YOLOv8 model on BDD100K dataset.

    Transfer learning steps:
    1. Load pretrained weights (already knows basic shapes/edges)
    2. Replace final layer with our number of classes
    3. Train on our dataset — only needs to learn new classes
    """

    print("=" * 50)
    print(f"  Model   : {model_path}")
    print(f"  Data    : {data_yaml}")
    print(f"  Epochs  : {epochs}")
    print(f"  Batch   : {batch}")
    print(f"  Device  : {device}")
    print("=" * 50)

    model = YOLO(model_path)

    start = time.time()

    results = model.train(
        data    = data_yaml,
        epochs  = epochs,
        batch   = batch,
        imgsz   = imgsz,
        device  = device,
        
        hsv_h   = 0.015,   
        hsv_s   = 0.7,     
        hsv_v   = 0.4,     
        fliplr  = 0.5,     
        mosaic  = 1.0,     
    )

    elapsed = (time.time() - start) / 60
    print(f"\nTraining done in {elapsed:.1f} minutes")
    print(f"Best weights saved → runs/detect/train/weights/best.pt")

    return results

def validate(weights, data_yaml=TRAIN_DATA_YAML):
    """Check model accuracy after training."""
    model   = YOLO(weights)
    metrics = model.val(data=data_yaml)
    print(f"\nmAP50   : {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    default=PRETRAINED_MODEL)
    parser.add_argument("--data",     default=TRAIN_DATA_YAML)
    parser.add_argument("--epochs",   type=int, default=TRAIN_EPOCHS)
    parser.add_argument("--batch",    type=int, default=TRAIN_BATCH_SIZE)
    parser.add_argument("--device",   default="cpu")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()

    results = train(
        model_path = args.model,
        data_yaml  = args.data,
        epochs     = args.epochs,
        batch      = args.batch,
        device     = args.device,
    )

    if args.validate:
        validate("runs/detect/train/weights/best.pt", args.data)