import cv2
from ultralytics import YOLO
from config import PRETRAINED_MODEL, CONF_THRESHOLD, IOU_THRESHOLD, FOCAL_LENGTH_PX
from distance import estimate_distance, format_label

COLOURS = {
    "cone":      (0, 140, 255),   
    "barrier":   (0, 0, 220),     
    "stop sign": (0, 200, 50),    
}
DEFAULT_COLOUR = (180, 180, 180) 


def detect_image(image_path, weights=PRETRAINED_MODEL, output_path="output/result.jpg"):
    """
    Run detection + distance estimation on a single image.

    Args:
        image_path  : path to input image
        weights     : model weights to use
        output_path : where to save the annotated image
    """
    model = YOLO(weights)
    print(f"Model loaded: {weights}")

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"ERROR: Cannot read image at {image_path}")
        return

    results = model.predict(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)[0]
    names   = model.names

    print(f"\nDetections found: {len(results.boxes)}")

    for box in results.boxes:
        cls_id = int(box.cls[0])
        label  = names[cls_id].lower()
        conf   = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        bbox_height = y2 - y1

        distance = estimate_distance(label, bbox_height, FOCAL_LENGTH_PX)
        text     = format_label(label, distance)

        colour = COLOURS.get(label, DEFAULT_COLOUR)

        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - text_h - 8), (x1 + text_w + 4, y1), colour, -1)

        cv2.putText(frame, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        dist_str = f"{distance}m" if distance else "N/A"
        print(f"  {label:<15} conf={conf:.2f}  distance={dist_str}")

    cv2.imwrite(output_path, frame)
    print(f"\nSaved → {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",  required=True, help="Path to input image")
    parser.add_argument("--weights", default=PRETRAINED_MODEL)
    parser.add_argument("--output",  default="output/result.jpg")
    args = parser.parse_args()

    detect_image(args.source, args.weights, args.output)