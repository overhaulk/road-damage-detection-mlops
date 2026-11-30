from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from road_damage.dataset import validate_dataset


class DatasetTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for split in ("train", "valid", "test"):
            path = self.root / split
            (path / "images").mkdir(parents=True)
            (path / "labels").mkdir()
            (path / "images" / "sample.jpg").write_bytes(split.encode())
            (path / "labels" / "sample.txt").write_text("0 0.5 0.5 0.4 0.4\n")

    def test_validates_independent_splits(self):
        counts = validate_dataset(self.root)
        self.assertEqual(counts["val"]["boxes"], 1)
        self.assertEqual(counts["test"]["images"], 1)

    def test_detects_cross_split_duplicate_bytes(self):
        (self.root / "test" / "images" / "sample.jpg").write_bytes(b"train")
        with self.assertRaisesRegex(ValueError, "Duplicate image"):
            validate_dataset(self.root)

    def test_rejects_missing_labels_and_invalid_boxes(self):
        target = self.root / "test" / "labels" / "sample.txt"
        target.unlink()
        with self.assertRaisesRegex(ValueError, "Missing test label"):
            validate_dataset(self.root)
        target.write_text("0 0.0 0.5 0.4 0.4\n")
        with self.assertRaisesRegex(ValueError, "Invalid normalized"):
            validate_dataset(self.root)
