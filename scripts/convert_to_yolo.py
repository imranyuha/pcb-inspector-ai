
from pathlib import Path
import cv2
import random
import shutil

# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR / "dataset" / "original" / "DeepPCB" / "PCBData"
)

OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed"

RANDOM_SEED = 42

CLASS_NAMES = [
    "open",
    "short",
    "mousebite",
    "spur",
    "copper",
    "pin-hole"
]

# ==========================================
# 2. READ OFFICIAL FILE LISTS
# ==========================================

def read_split(filename):

    filepath = DATASET_DIR / filename

    if not filepath.exists():
        raise FileNotFoundError(filepath)

    pairs = []

    for line in filepath.read_text().splitlines():

        if not line.strip():
            continue

        image_rel, label_rel = line.split()

        group = Path(image_rel).parts[0]

        image_stem = Path(image_rel).stem

        image_path = (
            DATASET_DIR / group /
            Path(image_rel).parts[1] /
            f"{image_stem}_test.jpg"
        )

        annotation_path = DATASET_DIR / Path(label_rel)

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if not annotation_path.exists():
            raise FileNotFoundError(annotation_path)

        pairs.append((image_path, annotation_path))

    return pairs


print("Reading official DeepPCB splits...")

trainval_pairs = read_split("trainval.txt")
test_pairs = read_split("test.txt")

print("Trainval:", len(trainval_pairs))
print("Test:", len(test_pairs))

if len(trainval_pairs) != 1000 or len(test_pairs) != 500:
    raise ValueError("Unexpected official dataset split size.")

# ==========================================
# 3. CREATE TRAIN / VALIDATION SPLIT
# ==========================================

random.seed(RANDOM_SEED)

random.shuffle(trainval_pairs)

train_pairs = trainval_pairs[:800]
val_pairs = trainval_pairs[800:]

splits = {
    "train": train_pairs,
    "val": val_pairs,
    "test": test_pairs
}

print("\nFinal dataset split:")

for name, pairs in splits.items():
    print(f"{name}: {len(pairs)} images")

# ==========================================
# 4. CREATE OUTPUT DIRECTORIES
# ==========================================

if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

for split in splits:

    (OUTPUT_DIR / "images" / split).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT_DIR / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )

# ==========================================
# 5. CONVERT ANNOTATIONS
# ==========================================

total_boxes = 0
class_counts = [0] * len(CLASS_NAMES)

print("\nConverting annotations...")

for split_name, pairs in splits.items():

    for image_path, annotation_path in pairs:

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(f"Cannot read {image_path}")

        image_height, image_width = image.shape[:2]

        yolo_labels = []

        with open(annotation_path, "r") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                values = [int(v) for v in line.split()]

                if len(values) != 5:
                    raise ValueError(
                        f"Invalid annotation: {annotation_path}, "
                        f"line {line_number}"
                    )

                x1, y1, x2, y2, class_id = values

                if class_id not in range(1, 7):
                    raise ValueError(
                        f"Invalid class ID: {class_id}"
                    )

                if not (
                    0 <= x1 < x2 <= image_width
                    and 0 <= y1 < y2 <= image_height
                ):
                    raise ValueError(
                        f"Invalid bounding box: {annotation_path}"
                    )

                # Convert class IDs from 1-6 to 0-5
                yolo_class = class_id - 1

                # Convert bounding box coordinates
                x_center = ((x1 + x2) / 2) / image_width
                y_center = ((y1 + y2) / 2) / image_height

                width = (x2 - x1) / image_width
                height = (y2 - y1) / image_height

                yolo_labels.append(
                    f"{yolo_class} "
                    f"{x_center:.6f} "
                    f"{y_center:.6f} "
                    f"{width:.6f} "
                    f"{height:.6f}"
                )

                total_boxes += 1
                class_counts[yolo_class] += 1

        # Save image
        output_image = (
            OUTPUT_DIR / "images" / split_name / image_path.name
        )

        shutil.copy2(image_path, output_image)

        # Save label
        output_label = (
            OUTPUT_DIR / "labels" / split_name /
            f"{image_path.stem}.txt"
        )

        output_label.write_text(
            "\n".join(yolo_labels) +
            ("\n" if yolo_labels else ""),
            encoding="utf-8"
        )

# ==========================================
# 6. CREATE YOLO YAML CONFIGURATION
# ==========================================

yaml_content = f"""path: {OUTPUT_DIR.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

names:
"""

for class_id, name in enumerate(CLASS_NAMES):
    yaml_content += f"  {class_id}: {name}\n"

(OUTPUT_DIR / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)

# ==========================================
# 7. PRINT SUMMARY
# ==========================================

print("\n========== CONVERSION COMPLETE ==========")

print("Training images:", len(train_pairs))
print("Validation images:", len(val_pairs))
print("Testing images:", len(test_pairs))

print("Total images:", sum(len(p) for p in splits.values()))
print("Total bounding boxes:", total_boxes)

print("\nDefect class distribution:")

for class_id, name in enumerate(CLASS_NAMES):
    print(f"{name}: {class_counts[class_id]}")

print("\nOutput:", OUTPUT_DIR)
print("YOLO configuration:", OUTPUT_DIR / "data.yaml")
