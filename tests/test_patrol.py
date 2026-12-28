import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from agent.patrol import DETECTORS, judge
from replay_patrol import prepare_inputs, write_report


def frame(id_, detectors, *boxes, visit="v1", location="gate", scene="normal"):
    return {"id": id_, "visit": visit, "location": location, "scene": scene, "size": [100, 100],
            "detectors": detectors, "detections": [
                {"id": f"{id_}-{i}", "detector": detector, "module": DETECTORS[detector][0],
                 "label": label, "confidence": conf, "xyxy": xyxy}
                for i, (detector, label, conf, xyxy) in enumerate(boxes)]}


BOX = [10, 10, 20, 20]


class TestPatrolAgent(unittest.TestCase):
    def test_module_rules_and_low_confidence_observation(self):
        frames = [frame("a", ["sign", "figurine", "fire", "scooter", "traffic_light"],
                        ("sign", "stop", 0.69, BOX), ("figurine", "nei", 0.9, BOX),
                        ("figurine", "wai", 0.9, BOX), ("fire", "fire", 0.32, BOX),
                        ("scooter", "up", 0.9, BOX), ("scooter", "down", 0.9, BOX),
                        ("traffic_light", "red", 0.9, BOX))]
        report = judge(frames)
        items = {event["label"]: event for event in report["events"]}
        self.assertEqual({label: row["level"] for label, row in items.items()},
                         {"stop": 0, "nei": 0, "wai": 1, "fire": 3, "up": 0, "down": 2, "red": 0})
        self.assertEqual(items["fire"]["action"], "urgent")
        self.assertEqual(items["fire"]["review"][0]["reasons"], ["low_confidence"])
        self.assertEqual(items["stop"]["review"][0]["reasons"], ["low_confidence"])
        self.assertEqual(report["counts"]["tickets"], 3)
        self.assertEqual(len(report["associations"][0]["events"]), 7)

    def test_repeat_merges_within_visit_and_keeps_low_confidence_evidence(self):
        detection = ("fire", "fire", 0.9, BOX)
        report = judge([frame("a", ["fire"], detection),
                        frame("b", ["fire"], ("fire", "fire", 0.4, BOX)),
                        frame("c", ["fire"], detection, visit="v2"),
                        frame("d", ["fire"], detection, location="yard")])
        first = report["events"][0]
        self.assertEqual(report["counts"]["urgent"], 3)
        self.assertEqual(report["counts"]["merged_evidence"], 1)
        self.assertEqual(first["primary_detection"], "a-0")
        self.assertEqual(first["evidence"], ["a-0", "b-0"])
        self.assertEqual(first["review"][0]["detection_id"], "b-0")

    def test_fire_building_link_uses_smallest_containing_box_in_same_frame(self):
        report = judge([frame("a", ["fire", "building"], ("fire", "fire", 0.9, BOX),
                              ("building", "lou", 0.9, [0, 0, 90, 90]),
                              ("building", "lou", 0.9, [5, 5, 30, 30])),
                        frame("b", ["fire"], ("fire", "fire", 0.9, BOX))])
        self.assertEqual(report["associations"], [
            {"rule": "fire_center_inside_building", "evidence": ["a-0", "a-2"]}])

    def test_opposing_light_labels_only_conflict_when_boxes_overlap_in_same_frame(self):
        report = judge([frame("a", ["traffic_light"], ("traffic_light", "red", 0.9, BOX),
                              ("traffic_light", "green", 0.9, BOX),
                              ("traffic_light", "yellow", 0.9, [30, 30, 40, 40])),
                        frame("b", ["traffic_light"], ("traffic_light", "yellow", 0.9, BOX))])
        self.assertEqual(report["counts"]["review"], 2)
        self.assertEqual(report["associations"], [{"rule": "overlapping_light_labels", "evidence": ["a-0", "a-1"]}])

    def test_threshold_boundary_and_unknown_label(self):
        report = judge([frame("a", ["scooter"], ("scooter", "up", 0.75, BOX),
                              ("scooter", "down", 0.74, BOX),
                              ("scooter", "other", 0.9, BOX), scene="night")])
        items = {event["label"]: event for event in report["events"]}
        self.assertEqual(items["up"]["review"], [])
        self.assertEqual(items["down"]["review"][0]["threshold"], 0.75)
        self.assertEqual(items["other"]["review"][0]["reasons"], ["unknown_label"])
        self.assertEqual(items["other"]["level"], 0)

    def test_empty_frame_keeps_module_coverage_and_serializes(self):
        frames = [frame("empty", ["sign", "fire", "building"])]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            write_report({"schema_version": 1, "frames": frames}, path)
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["counts"]["events"], 0)
        self.assertEqual(report["coverage"]["fire"]["images"], 1)
        self.assertEqual(report["coverage"]["sign"]["detections"], 0)

    def test_rejects_duplicate_evidence_and_invalid_boxes(self):
        first = frame("a", ["fire"], ("fire", "fire", 0.9, BOX))
        second = frame("b", ["fire"], ("fire", "fire", 0.9, BOX))
        second["detections"][0]["id"] = first["detections"][0]["id"]
        with self.assertRaisesRegex(ValueError, "duplicate detection"):
            judge([first, second])
        second["detections"][0]["xyxy"] = [10, 15, 105, 50]
        with self.assertRaisesRegex(ValueError, "invalid box"):
            judge([second])

    def test_missing_manifest_asset_fails_before_loading_models(self):
        row = frame("a", ["fire"])
        row["image"] = "missing.png"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "missing asset"):
                prepare_inputs({"frames": [row], "weights": {}}, Path(tmp).resolve())
