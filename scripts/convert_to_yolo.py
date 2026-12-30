
from pathlib import Path
import cv2
import random
import shutil

# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset" / "original" / "DeepPCB" / "PCBData"

OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed"

# Reproducible random split
random.seed(42)

# Class names in YOLO order (IDs 0-5)
CLASS_NAMES = [
    "open",
    "short",
    "mousebite",
    "spur",
    "copper",
    "pin-hole"
]

# ==========================================
# 2. FIND IMAGE-ANNOTATION PAIRS
# ==========================================

print("Searching for image-annotation pairs...")

pairs = []

for annotation_path in DATASET_DIR.rglob("*.txt"):

    if not annotation_path.parent.name.endswith("_not"):
        continue

    group_folder = annotation_path.parent.parent

    image_folder_name = group_folder.name.replace("group", "")

    image_folder = group_folder / image_folder_name

    image_path = image_folder / f"{annotation_path.stem}_test.jpg"

    if image_path.exists():
        pairs.append((image_path, annotation_path))

print(f"Found {len(pairs)} valid image-annotation pairs.")

if not pairs:
    raise RuntimeError(
        "No image-annotation pairs found. Check DATASET_DIR."
    )

# ==========================================
# 3. SPLIT DATASET
# ==========================================

# Shuffle the pairs reproducibly
random.shuffle(pairs)

# Assumes the official dataset contains
# 1,000 training pairs and 500 test pairs.
if len(pairs) != 1500:
    raise ValueError(
        f"Expected 1500 pairs, but found {len(pairs)}. "
        "Check the dataset before splitting."
    )

official_train = pairs[:1000]
official_test = pairs[1000:]

# Split official training data into train and validation
random.shuffle(official_train)

train_pairs = official_train[:800]
val_pairs = official_train[800:]
test_pairs = official_test

splits = {
    "train": train_pairs,
    "val": val_pairs,
    "test": test_pairs
}

print("\nDataset split:")
for split_name, split_pairs in splits.items():
    print(f"{split_name}: {len(split_pairs)} images")

# ==========================================
# 4. CREATE OUTPUT FOLDERS
# ==========================================

if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

for split_name in splits:

    (OUTPUT_DIR / "images" / split_name).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT_DIR / "labels" / split_name).mkdir(
        parents=True, exist_ok=True
    )

# ==========================================
# 5. CONVERT ANNOTATIONS TO YOLO FORMAT
# ==========================================

print("\nConverting annotations...")

total_boxes = 0

for split_name, split_pairs in splits.items():

    for image_path, annotation_path in split_pairs:

        # Read PCB image
        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(f"Cannot read image: {image_path}")

        image_height, image_width = image.shape[:2]

        yolo_labels = []

        # Read original DeepPCB annotation
        with open(annotation_path, "r") as file:

            for line_number, line in enumerate(file, start=1):

                line = line.strip()

                if not line:
                    continue

                values = [int(v) for v in line.split()]

                if len(values) != 5:
                    raise ValueError(
                        f"Invalid annotation in {annotation_path}, "
                        f"line {line_number}: {line}"
                    )

                x1, y1, x2, y2, class_id = values

                # Convert DeepPCB IDs 1-6 to YOLO IDs 0-5
                if class_id not in range(1, 7):
                    raise ValueError(
                        f"Invalid class ID {class_id} in {annotation_path}"
                    )

                yolo_class = class_id - 1

                # Check bounding box coordinates
                if not (
                    0 <= x1 < x2 <= image_width
                    and 0 <= y1 < y2 <= image_height
                ):
                    raise ValueError(
                        f"Invalid bounding box in {annotation_path}: "
                        f"{x1} {y1} {x2} {y2}"
                    )

                # Convert to YOLO normalized coordinates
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

        # Save image
        output_image = (
            OUTPUT_DIR / "images" / split_name / image_path.name
        )

        shutil.copy2(image_path, output_image)

        # Save YOLO annotation
        output_label = (
            OUTPUT_DIR / "labels" / split_name /
            f"{image_path.stem}.txt"
        )

        output_label.write_text(
            "\n".join(yolo_labels) + ("\n" if yolo_labels else ""),
            encoding="utf-8"
        )

# ==========================================
# 6. GENERATE DATASET YAML
# ==========================================

yaml_content = f"""path: {OUTPUT_DIR.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

names:
"""

for class_id, class_name in enumerate(CLASS_NAMES):
    yaml_content += f"  {class_id}: {class_name}\n"

yaml_path = OUTPUT_DIR / "data.yaml"

yaml_path.write_text(yaml_content, encoding="utf-8")

# ==========================================
# 7. SUMMARY
# ==========================================

print("\n================================")
print("YOLO CONVERSION COMPLETED")
print("================================")

print(f"Total image pairs: {len(pairs)}")
print(f"Training images: {len(train_pairs)}")
print(f"Validation images: {len(val_pairs)}")
print(f"Testing images: {len(test_pairs)}")
print(f"Total bounding boxes: {total_boxes}")

print(f"\nOutput directory: {OUTPUT_DIR}")
print(f"Dataset configuration: {yaml_path}")
