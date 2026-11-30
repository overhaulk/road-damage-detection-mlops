"""Small CPU YOLO experiment with an independently sourced stereo-road test sequence."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from road_damage.overlap import candidates


def prepare(export, external, root):
    groups = defaultdict(list)
    for image in sorted((export / "images").glob("*.jpg"), key=lambda p: p.name):
        groups[image.name.split(".rf.")[0]].append(image)
    keys = sorted(groups)
    random.Random(42).shuffle(keys)
    if len(keys) < 120:
        raise ValueError("Expected at least 120 source names in the original export.")
    for split in ("train", "val", "test"):
        for folder in ("images", "labels"):
            (root / split / folder).mkdir(parents=True)
    for i, key in enumerate(keys[:120]):
        source = groups[key][0]
        split = "train" if i < 96 else "val"
        shutil.copyfile(source, root/split/"images"/source.name)
        label = source.with_suffix(".txt").name
        shutil.copyfile(export/"labels"/label, root/split/"labels"/label)
    frames = sorted((external/"rgb").glob("*.png"))
    if len(frames) != 22:
        raise ValueError("Expected the 22 RGB frames of Fan dataset1.")
    boxes = 0
    for frame in frames:
        with Image.open(external/"label"/frame.name) as mask:
            foreground = np.asarray(mask.convert("RGB")).any(axis=2).astype("uint8")
        with Image.open(frame) as image:
            w, h = image.size
        if foreground.shape != (h, w):
            raise ValueError(f"Mask/image size mismatch: {frame.name}")
        _, _, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
        lines = []
        for x, y, bw, bh, area in stats[1:]:
            if area >= 16:
                lines.append(f"0 {(x+bw/2)/w:.8f} {(y+bh/2)/h:.8f} {bw/w:.8f} {bh/h:.8f}")
        boxes += len(lines)
        (root/"test/labels"/frame.with_suffix(".txt").name).write_text("\n".join(lines))
        shutil.copyfile(frame, root/"test/images"/frame.name)
    paths = {s: sorted((root/s/"images").iterdir()) for s in ("train","val","test")}
    pairs = list(candidates(paths))
    if pairs:
        raise ValueError(f"Cross-split visual overlap: {pairs}")
    config = root/"data.yaml"
    config.write_text(json.dumps(dict(path=root.resolve().as_posix(), train="train/images",
                                      val="val/images", test="test/images", names=["pothole"])))
    return config, boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("export", "dataset1", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(exist_ok=False, parents=True)
    config, boxes = prepare(args.export, args.dataset1, root/"data")
    model = YOLO("yolov8n.yaml")
    model.train(data=str(config), epochs=5, imgsz=192, batch=8, workers=0, seed=42, device="cpu",
                pretrained=False, plots=False, amp=False, project=str(root), name="fit")
    selected = YOLO(str(model.trainer.best))
    result = selected.val(data=str(config), split="test", imgsz=192, batch=4, workers=0, device="cpu",
                          plots=False, project=str(root), name="external")
    report = dict(architecture="YOLOv8n, random initialization", epochs=5, imgsz=192, seed=42,
                  train_images=96, val_images=24, external_images=22, external_boxes=boxes,
                  source="Rui Fan stereo_pothole_datasets, dataset1, a6cc8e7354da4503b0ee03d15058df131a645195",
                  metrics={k: float(v) for k,v in result.results_dict.items()})
    (root/"external-results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
