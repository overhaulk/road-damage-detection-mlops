import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image
from road_damage.overlap import candidates
from scripts import train


class TrainingTests(unittest.TestCase):
    def test_resized_copy_is_flagged(self):
        with TemporaryDirectory() as tmp:
            first, copy = Path(tmp)/"first.png", Path(tmp)/"copy.jpg"
            image = Image.linear_gradient("L").rotate(90)
            image.save(first)
            image.resize((128, 128)).save(copy)
            pairs = list(candidates({"train": [first], "test": [copy]}))
            self.assertEqual(len(pairs), 1)
            self.assertLessEqual(pairs[0][-1], 4)

    def test_evaluates_best_checkpoint_on_test_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            best = root / "best.pt"
            initial = root / "initial.pt"
            initial.touch()
            models = MagicMock()
            trained, selected = MagicMock(), MagicMock()
            trained.trainer = SimpleNamespace(best=best, save_dir=root)
            selected.val.return_value.results_dict = {"metric": 0.25}
            models.side_effect = [trained, selected]
            splits = {s: {"images": 3, "boxes": 5, "path": root} for s in ("train","val","test")}
            with patch("sys.argv", ["train",tmp,"--weights",str(initial)]), \
                    patch.object(train, "validate_dataset", return_value=splits), \
                    patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=models)}):
                train.main()
            self.assertEqual(models.call_args.args, (str(best),))
            self.assertEqual(selected.val.call_args.kwargs["split"], "test")
            report = json.loads((root/"test_metrics.json").read_text())
            self.assertEqual((report["boxes"], report["metrics"]["metric"]), (5,0.25))
