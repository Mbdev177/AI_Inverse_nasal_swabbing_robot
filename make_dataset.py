"""Build a YOLO dataset from photos\\images (originals) and photos\\labels.

    python make_dataset.py

Creates yolo_data\\ (images/labels split 80/20 + data.yaml) and check_boxes\\ (3 photos with
the boxes drawn, so you can check the class names). yolo_data\\ is rebuilt on every run.
"""
import random
import shutil
from pathlib import Path

import cv2

IMAGES = Path("photos/images")  # the ORIGINAL photos, not photos\previews (boxes drawn in)
LABELS = Path("photos/labels")
CLASSES_FILE = Path("photos/classes.txt")
OUT = Path("yolo_data")
NAMES = ["tool", "nose"]  # only used if photos\classes.txt does not exist
VAL_SHARE = 0.2

if CLASSES_FILE.exists():
    NAMES = [line.strip() for line in CLASSES_FILE.read_text().splitlines() if line.strip()]
print("class names (class 0, 1, ...):", NAMES)

images = sorted(p for p in IMAGES.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
pairs = [(p, LABELS / (p.stem + ".txt")) for p in images]
missing = [p.name for p, label in pairs if not label.exists()]
pairs = [(p, label) for p, label in pairs if label.exists()]
print(f"{len(images)} images, {len(pairs)} with a label file, {len(missing)} without (skipped)")
if not pairs:
    print("first image names:", [p.name for p in images[:3]])
    print("first label names:", [p.name for p in sorted(LABELS.glob('*.txt'))[:3]])
    raise SystemExit("No image/label pairs found. Label file names must match the photo names.")

# Count boxes per class and flag lines that are not "class x y w h".
counts = {}
for _, label in pairs:
    for line in label.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            print(f"  unexpected line in {label.name}: {line[:60]}")
            continue
        counts[int(parts[0])] = counts.get(int(parts[0]), 0) + 1
print("boxes per class:", {(NAMES[k] if k < len(NAMES) else k): v for k, v in sorted(counts.items())})
if counts and max(counts) >= len(NAMES):
    raise SystemExit(f"Labels use class {max(counts)} but only {len(NAMES)} names are known.")

# Split into train / val.
random.seed(0)
random.shuffle(pairs)
n_val = max(1, round(len(pairs) * VAL_SHARE))
splits = {"val": pairs[:n_val], "train": pairs[n_val:]}
if OUT.exists():
    shutil.rmtree(OUT)
for split, items in splits.items():
    (OUT / "images" / split).mkdir(parents=True)
    (OUT / "labels" / split).mkdir(parents=True)
    for image, label in items:
        shutil.copy(image, OUT / "images" / split / image.name)
        shutil.copy(label, OUT / "labels" / split / label.name)
    print(f"{split}: {len(items)} images")

yaml = f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
yaml += "".join(f"  {i}: {name}\n" for i, name in enumerate(NAMES))
(OUT / "data.yaml").write_text(yaml)

# Check: draw the labelled boxes on 3 random photos.
Path("check_boxes").mkdir(exist_ok=True)
for image, label in random.sample(pairs, min(3, len(pairs))):
    frame = cv2.imread(str(image))
    h, w = frame.shape[:2]
    for line in label.read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        c, (x, y, bw, bh) = int(p[0]), map(float, p[1:])
        x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
        x2, y2 = int((x + bw / 2) * w), int((y + bh / 2) * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, NAMES[c] if c < len(NAMES) else str(c), (x1, max(y1 - 6, 14)),
                    0, 0.7, (0, 255, 0), 2)
    cv2.imwrite(f"check_boxes/{image.stem}.jpg", frame)
print("Wrote", OUT / "data.yaml", "and 3 images in check_boxes\\")