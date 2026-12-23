
from pathlib import Path
from collections import Counter
import cv2

# Change this if your extracted dataset uses a different folder
DATASET_DIR = Path("dataset/original/DeepPCB")

# Find all images and annotation files
image_files = list(DATASET_DIR.rglob("*.jpg"))
annotation_files = list(DATASET_DIR.rglob("*.txt"))

print("===== DEEPPCB DATASET INSPECTION =====")

print(f"\nTotal JPG images: {len(image_files)}")
print(f"Total annotation files: {len(annotation_files)}")

# Count image types
image_types = Counter()

for image in image_files:
    if "_test" in image.stem:
        image_types["Test images"] += 1
    elif "_temp" in image.stem:
        image_types["Template images"] += 1
    else:
        image_types["Other images"] += 1

print("\nImage breakdown:")
for name, count in image_types.items():
    print(f"{name}: {count}")

# Count defect classes
class_counts = Counter()
valid_annotations = 0
invalid_annotations = 0

for annotation in annotation_files:
    with open(annotation, "r") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            try:
                values = [
                    int(value.strip())
                    for value in line.split(",")
                ]

                if len(values) != 5:
                    invalid_annotations += 1
                    continue

                x1, y1, x2, y2, class_id = values

                class_counts[class_id] += 1
                valid_annotations += 1

            except ValueError:
                invalid_annotations += 1

class_names = {
    1: "Open",
    2: "Short",
    3: "Mousebite",
    4: "Spur",
    5: "Copper",
    6: "Pin-hole"
}

print("\nDefect distribution:")

for class_id, count in sorted(class_counts.items()):
    name = class_names.get(class_id, "Unknown")
    print(f"{class_id} - {name}: {count}")

print(f"\nValid annotation rows: {valid_annotations}")
print(f"Invalid annotation rows: {invalid_annotations}")

# Inspect one image
if image_files:
    sample = image_files[0]
    image = cv2.imread(str(sample))

    print("\nSample image:")
    print(f"Filename: {sample.name}")

    if image is not None:
        height, width = image.shape[:2]
        print(f"Dimensions: {width} x {height}")
    else:
        print("Unable to read sample image.")

# Show a few annotation files
print("\nSample annotation files:")

for annotation in annotation_files[:3]:
    print(f"\n{annotation.name}")

    with open(annotation, "r") as file:
        for line in file.readlines()[:5]:
            print(line.strip())

print("\n===== INSPECTION COMPLETE =====")
