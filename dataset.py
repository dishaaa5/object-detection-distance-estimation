# dataset.py — Converts BDD100K annotations to YOLO format

import json
import shutil
import argparse
from pathlib import Path
import yaml


# Map BDD100K class names → index numbers
BDD_TO_IDX = {
    "traffic cone": 0,   # → cone
    "barrier":      1,
    "stop sign":    2,
    "traffic light":3,
    "car":          4,
    "person":       5,
    "truck":        6,
    "bus":          7,
    "motor":        8,
    "bike":         9,
    "rider":        10,
    "train":        11,
}

# Class names in order
NAMES = [
    "cone", "barrier", "stop sign",
    "traffic light", "car", "person",
    "truck", "bus", "motor", "bike", "rider", "train"
]


def convert_bbox(x1, y1, x2, y2, img_w=1280, img_h=720):
    """
    Convert absolute box (x1,y1,x2,y2) to YOLO format (cx,cy,w,h) normalised.
    YOLO needs values between 0 and 1.
    """
    cx = (x1 + x2) / 2 / img_w
    cy = (y1 + y2) / 2 / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h
    return cx, cy, w, h


def convert_split(json_path, img_src, out_img, out_lbl):
    """Convert one split (train or val) from BDD100K to YOLO format."""
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    with open(json_path) as f:
        frames = json.load(f)

    count = 0
    for frame in frames:
        fname   = frame["name"]
        src_img = img_src / fname
        if not src_img.exists():
            continue

        lines = []
        for ann in frame.get("labels", []):
            cat = ann.get("category", "").lower()
            idx = BDD_TO_IDX.get(cat)
            if idx is None:
                continue
            box = ann.get("box2d")
            if box is None:
                continue
            cx, cy, w, h = convert_bbox(
                box["x1"], box["y1"], box["x2"], box["y2"]
            )
            lines.append(f"{idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        # Copy image
        shutil.copy2(src_img, out_img / fname)

        # Write label file
        stem = Path(fname).stem
        (out_lbl / f"{stem}.txt").write_text("\n".join(lines))
        count += 1

    return count


def write_yaml(out_dir):
    """Write the dataset YAML file that YOLO needs for training."""
    yaml_path = out_dir / "bdd100k.yaml"
    cfg = {
        "path":  str(out_dir.resolve()),
        "train": "images/train",
        "val":   "images/val",
        "nc":    len(NAMES),
        "names": NAMES,
    }
    with open(yaml_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    print(f"YAML written → {yaml_path}")
    return yaml_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bdd_root", required=True,
                        help="Path to your BDD100K folder")
    parser.add_argument("--out_dir",  default="data/bdd100k_yolo")
    args = parser.parse_args()

    bdd = Path(args.bdd_root)
    out = Path(args.out_dir)

    for split, json_name in [
        ("train", "bdd100k_labels_images_train.json"),
        ("val",   "bdd100k_labels_images_val.json")
    ]:
        n = convert_split(
            json_path = bdd / "labels" / json_name,
            img_src   = Path("data/bdd100k/bdd100k/images/100k") / split,
            out_img   = out / "images" / split,
            out_lbl   = out / "labels" / split,
        )
        print(f"[{split}] {n} images converted")

    write_yaml(out)
    print("\nDone! Now you can run train.py")


if __name__ == "__main__":
    main()