"""Check independent YOLO splits and one-class bounding-box labels."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SPLITS = {"train": ("train",), "val": ("val", "valid"), "test": ("test",)}


def validate_dataset(root):
    root = Path(root).resolve()
    splits, seen = {}, {}
    for split, names in SPLITS.items():
        candidates = [root / name for name in names if (root / name / "images").is_dir()]
        if len(candidates) != 1:
            raise ValueError(f"Expected one independent {split} directory under {root}.")
        path = candidates[0].resolve()
        if not path.is_relative_to(root) or path in {entry["path"] for entry in splits.values()}:
            raise ValueError(f"{split} does not identify an independent directory inside the dataset.")
        images = sorted(image for image in (path / "images").iterdir() if image.is_file()
                        and image.suffix.lower() in IMAGE_SUFFIXES)
        stems = {image.stem for image in images}
        if not images or len(stems) != len(images):
            raise ValueError(f"{split} needs images with unique label basenames.")
        boxes = 0
        for image in images:
            label = path / "labels" / f"{image.stem}.txt"
            if not image.resolve().is_relative_to(path) or not label.resolve().is_relative_to(path):
                raise ValueError("Image and label files must stay inside their split.")
            if not label.is_file():
                raise ValueError(f"Missing {split} label: {label.name}. Use an empty file for a verified negative.")
            digest = sha256(image.read_bytes()).hexdigest()
            previous = seen.setdefault(digest, split)
            if previous != split:
                raise ValueError(f"Duplicate image bytes found across {previous} and {split}: {image.name}.")
            for line in label.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                fields = line.split()
                try:
                    x, y, w, h = map(float, fields[1:])
                except ValueError as exc:
                    raise ValueError(f"Malformed box in {label.name}.") from exc
                if (fields[0] != "0" or not (0 < w <= 1 and 0 < h <= 1)
                        or not (0 <= x - w / 2 <= x + w / 2 <= 1)
                        or not (0 <= y - h / 2 <= y + h / 2 <= 1)):
                    raise ValueError(f"Invalid normalized pothole box in {label.name}.")
                boxes += 1
        if {label.stem for label in (path / "labels").glob("*.txt")} - stems:
            raise ValueError(f"{split} contains labels without matching images.")
        splits[split] = {"path": path, "images": len(images), "boxes": boxes}
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        result = validate_dataset(args.root)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, default=str, indent=2))


if __name__ == "__main__":
    main()
