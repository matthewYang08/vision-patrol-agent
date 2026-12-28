import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from demo_yolo import run_image


class TestYoloReplay(unittest.TestCase):
    def test_boxes_and_empty_results_reach_patrol_report(self):
        boxes = []
        for confidence in (0.32, 0.41):
            box = Mock(xyxy=[Mock()])
            box.xyxy[0].tolist.return_value = [1, 2, 8, 8]
            box.cls.item.return_value = 0
            box.conf.item.return_value = confidence
            boxes.append(box)
        model = Mock()
        model.predict.side_effect = [[Mock(boxes=boxes, names={0: "fire"})], [Mock(boxes=[])]]

        with tempfile.TemporaryDirectory() as path:
            directory = Path(path)
            source = directory / "source.png"
            annotated = directory / "annotated.png"
            Image.new("RGB", (12, 12)).save(source)

            hit = run_image(model, source, "A", "normal", annotated)
            self.assertEqual(len(hit["detections"]), 2)
            self.assertEqual(hit["detections"][0]["xyxy"], [1, 2, 8, 8])
            self.assertEqual(hit["report"]["urgent"], 1)
            self.assertEqual(hit["report"]["needs_review"], 1)
            self.assertEqual(hit["report"]["items"][0]["confidence"], 0.41)
            self.assertEqual(len(hit["source_sha256"]), 64)
            self.assertTrue(annotated.is_file())
            self.assertEqual(model.predict.call_args.kwargs["device"], "cpu")

            empty = run_image(model, source, "A", "normal", annotated)
            self.assertEqual(empty["detections"], [])
            self.assertEqual(empty["report"]["tickets"], 0)
