from pathlib import Path

root = Path("dataset/original/DeepPCB")

for txt in root.rglob("*.txt"):
    print("TXT:", txt)
    print("Matching image:", txt.parent / f"{txt.stem}_test.jpg")
    print("Exists:", (txt.parent / f"{txt.stem}_test.jpg").exists())
    print("-" * 40)