
from pathlib import Path

root = Path("dataset/original/DeepPCB/PCBData")

for folder in sorted(root.rglob("*")):
    if folder.is_dir():
        files = list(folder.iterdir())

        if files:
            print(f"\nFOLDER: {folder}")
            for item in files[:10]:
                print("  ", item.name)

            if len(files) > 10:
                print(f"   ... and {len(files) - 10} more files")
