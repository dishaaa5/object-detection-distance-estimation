FOCAL_LENGTH_PX = 718.856
IMAGE_WIDTH  = 1280
IMAGE_HEIGHT = 720

REAL_HEIGHTS_M = {
    "cone":          0.50,   
    "barrier":       1.00,   
    "stop sign":     2.20,   
    "traffic light": 1.00,
    "car":           1.50,
    "person":        1.75,
    "truck":         2.50,
    "bus":           3.00,
}
TARGET_CLASSES = ["cone", "barrier", "stop sign"]

PRETRAINED_MODEL = "yolov8n.pt"   
FINE_TUNED_MODEL = "runs/detect/train/weights/best.pt"


CONF_THRESHOLD = 0.35
IOU_THRESHOLD  = 0.45


TRAIN_EPOCHS     = 30
TRAIN_BATCH_SIZE = 8       
TRAIN_IMG_SIZE   = 640
TRAIN_DATA_YAML  = "data/bdd100k_yolo/bdd100k.yaml"