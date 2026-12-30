
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "processed"

SPLITS = ["train", "val", "test"]

CLASS_NAMES = [
    "open",
    "short",
    "mousebite",
    "spur",
    "copper",
    "pin-hole"
]

class_counts = Counter()
total_images = 0
total_boxes = 0
errors = []

for split in SPLITS:

    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    images = list(image_dir.glob("*.jpg"))
    labels = list(label_dir.glob("*.txt"))

    print(f"\nChecking {split} dataset...")
    print(f"Images: {len(images)}")
    print(f"Labels: {len(labels)}")

    total_images += len(images)

    image_stems = {image.stem for image in images}
    label_stems = {label.stem for label in labels}

    for missing in image_stems - label_stems:
        errors.append(f"Missing label: {split}/{missing}")

    for extra in label_stems - image_stems:
        errors.append(f"Label without image: {split}/{extra}")

    for label_path in labels:

        with open(label_path, "r") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                values = line.split()

                if len(values) != 5:
                    errors.append(
                        f"Invalid format: {label_path}, line {line_number}"
                    )
                    continue

                try:
                    class_id = int(values[0])
                    x, y, w, h = map(float, values[1:])
                except ValueError:
                    errors.append(
                        f"Non-numeric value: {label_path}, line {line_number}"
                    )
                    continue

                if class_id not in range(6):
                    errors.append(
                        f"Invalid class ID: {label_path}, line {line_number}"
                    )
                    continue

                if not (
                    0 <= x <= 1 and
                    0 <= y <= 1 and
                    0 < w <= 1 and
                    0 < h <= 1
                ):
                    errors.append(
                        f"Invalid coordinates: {label_path}, line {line_number}"
                    )
                    continue

                class_counts[class_id] += 1
                total_boxes += 1

print("\n========== VALIDATION SUMMARY ==========")

print(f"Total images: {total_images}")
print(f"Total bounding boxes: {total_boxes}")

print("\nDefect class distribution:")

for class_id, name in enumerate(CLASS_NAMES):
    print(f"{name}: {class_counts[class_id]}")

print(f"\nTotal errors: {len(errors)}")

for error in errors[:20]:
    print(error)

if errors:
    print("\nDataset validation FAILED.")
else:
    print("\nDataset validation PASSED!")
