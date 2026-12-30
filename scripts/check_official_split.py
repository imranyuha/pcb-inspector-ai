
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "original" / "DeepPCB" / "PCBData"

def inspect_split(filename):
    filepath = DATASET_DIR / filename

    entries = [
        line.strip().split()
        for line in filepath.read_text().splitlines()
        if line.strip()
    ]

    groups = set()
    missing_images = []
    missing_labels = []

    for image_rel, label_rel in entries:

        image_parts = Path(image_rel).parts
        group = image_parts[0]

        groups.add(group)

        image_stem = Path(image_rel).stem
        image_folder = DATASET_DIR / group / image_parts[1]

        # Check both possible image naming conventions
        candidates = [
            image_folder / f"{image_stem}_test.jpg",
            image_folder / f"{image_stem}.jpg"
        ]

        if not any(path.exists() for path in candidates):
            missing_images.append(image_rel)

        if not (DATASET_DIR / Path(label_rel)).exists():
            missing_labels.append(label_rel)

    print(f"\n{filename}")
    print("Entries:", len(entries))
    print("Unique groups:", sorted(groups))
    print("Missing images:", len(missing_images))
    print("Missing labels:", len(missing_labels))

    if missing_images[:5]:
        print("Example missing images:", missing_images[:5])

    return groups


train_groups = inspect_split("trainval.txt")
test_groups = inspect_split("test.txt")

print("\n========== GROUP OVERLAP ==========")
print("Shared groups:", sorted(train_groups & test_groups))
print("Number of shared groups:", len(train_groups & test_groups))
