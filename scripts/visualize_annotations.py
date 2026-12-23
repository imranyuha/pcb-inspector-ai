
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

DATASET_DIR = Path("dataset/original/DeepPCB/PCBData")

CLASS_NAMES = {
    1: "Open",
    2: "Short",
    3: "Mousebite",
    4: "Spur",
    5: "Copper",
    6: "Pin-hole"
}

# Find annotation files and their matching images
annotation_pairs = []

for annotation_path in DATASET_DIR.rglob("*.txt"):

    # Skip unrelated text files
    if annotation_path.parent.name.endswith("_not"):

        group_folder = annotation_path.parent.parent

        # Find the image directory (e.g. 92000)
        image_folder = group_folder / group_folder.name.replace("group", "")

        image_path = image_folder / f"{annotation_path.stem}_test.jpg"

        if image_path.exists():
            annotation_pairs.append(
                (annotation_path, image_path)
            )

if not annotation_pairs:
    raise FileNotFoundError("No matching annotation-image pairs found.")

print(f"Valid annotation-image pairs: {len(annotation_pairs)}")

# Select the first valid pair
annotation_path, image_path = annotation_pairs[0]

print(f"Selected annotation: {annotation_path}")
print(f"Selected image: {image_path}")

# Load PCB image
image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Unable to load PCB image.")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

height, width = image.shape[:2]


# Read annotations
with open(annotation_path, "r") as file:

    for line in file:

        line = line.strip()

        if not line:
            continue

        # DeepPCB annotations are space-separated
        values = [int(v) for v in line.split()]

        if len(values) != 5:
            continue

        x1, y1, x2, y2, class_id = values

        class_name = CLASS_NAMES.get(class_id, "Unknown")

        # Draw bounding box
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        # Draw defect category
        cv2.putText(
            image,
            class_name,
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 0, 0),
            1
        )


# Display result
plt.figure(figsize=(12, 8))
plt.imshow(image)
plt.title(f"PCB Defect Annotations: {image_path.name}")
plt.axis("off")
plt.tight_layout()
plt.show()
