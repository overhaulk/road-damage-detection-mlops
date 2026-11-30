"""Train YOLOv8 after validating three independent dataset splits."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from road_damage.dataset import IMAGE_SUFFIXES, validate_dataset
from road_damage.overlap import candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--weights", type=Path, required=True, help="Trusted local YOLOv8 initialization weights.")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    splits = validate_dataset(args.dataset)
    if not args.weights.is_file():
        parser.error("Provide an existing trusted local checkpoint.")
    images = {split: sorted(p for p in (record["path"] / "images").iterdir()
                            if p.suffix.lower() in IMAGE_SUFFIXES)
              for split, record in splits.items()}
    pair = next(candidates(images), None)
    if pair:
        parser.error(f"Review cross-split visual similarity before training: {pair}")
    from ultralytics import YOLO
    config = {split: (record["path"] / "images").as_posix() for split, record in splits.items()}
    config["names"] = ["pothole"]
    with TemporaryDirectory(prefix="road-damage-") as folder:
        data = Path(folder) / "data.yaml"
        data.write_text(json.dumps(config), encoding="utf-8")
        model = YOLO(str(args.weights))
        model.train(data=str(data), epochs=args.epochs,
                                             imgsz=640, batch=16, patience=8, seed=42,
                                             device=args.device, project=str(args.output.resolve()),
                                             name="road_damage")
        run_dir = Path(model.trainer.save_dir)
        best = Path(model.trainer.best)
        test = YOLO(str(best)).val(data=str(data), split="test", device=args.device)
        report = {"split": "test", "images": splits["test"]["images"], "boxes": splits["test"]["boxes"],
                  "metrics": {name: float(value) for name, value in test.results_dict.items()}}
        (run_dir / "test_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(best)


if __name__ == "__main__":
    main()
