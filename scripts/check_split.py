
from pathlib import Path

DATASET_DIR = (
    Path(__file__).resolve().parent.parent
    / "dataset" / "original" / "DeepPCB" / "PCBData"
)

for filename in ["trainval.txt", "test.txt"]:

    filepath = DATASET_DIR / filename

    print(f"\nChecking {filename}")

    if not filepath.exists():
        print("File not found!")
        continue

    lines = [
        line.strip()
        for line in filepath.read_text().splitlines()
        if line.strip()
    ]

    print("Number of entries:", len(lines))
    print("First 5 entries:")

    for line in lines[:5]:
        print(line)
