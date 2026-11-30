"""Reconstruct the archived notebook split of the train-only export (seed 42)."""
import argparse
from collections import Counter
import json
import random
from pathlib import Path

from road_damage.dataset import IMAGE_SUFFIXES
from road_damage.overlap import candidates


def audit(folder):
    files = sorted((p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
                   key=lambda p: p.name)
    random.Random(42).shuffle(files)
    n = max(1, int(len(files) * 0.1))
    splits = {"train": files[2*n:], "val": files[n:2*n], "test": files[:n]}
    pairs = list(candidates(splits))
    return {"method": "64-bit dHash, Hamming distance <= 4", "split_seed": 42,
            "images": {s: len(paths) for s, paths in splits.items()},
            "candidate_pairs": len(pairs),
            "pairs_by_split": dict(Counter(f"{s}-{t}" for s, _, t, _, _ in pairs)),
            "affected_test_images": len({name for s, name, _, _, _ in pairs if s == "test"}),
            "pairs": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    print(json.dumps(audit(parser.parse_args().images), indent=2))
