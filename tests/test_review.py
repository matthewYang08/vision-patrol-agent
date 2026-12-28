import unittest
from unittest.mock import Mock

from test_patrol import BOX, frame
from agent.patrol import judge
from agent.review import apply_human_decisions, run_review


def light(id_, confidence, label="red", review_group=None, digest=None, **kwargs):
    row = frame(id_, ["traffic_light"], ("traffic_light", label, confidence, BOX), **kwargs)
    row.update(review_group=review_group, source_sha256=digest or id_)
    return row


class TestEvidenceReview(unittest.TestCase):
    def test_matching_distinct_target_frame_skips_crop(self):
        frames = [light("a", 0.6, review_group="head-1"), light("b", 0.9, review_group="head-1")]
        crop = Mock()
        case, = run_review(frames, judge(frames), crop)["cases"]
        self.assertEqual(case["status"], "corroborated")
        self.assertEqual(case["steps"][0]["evidence"][0]["id"], "b-0")
        crop.assert_not_called()

    def test_duplicate_image_and_other_visit_cannot_support(self):
        frames = [light("a", 0.6, review_group="head-1"), light("b", 0.9, review_group="head-1", digest="a"),
                  light("c", 0.9, review_group="head-1", visit="v2")]
        crop = Mock(return_value={"matched": [{"label": "red", "confidence": 0.82}]})
        case, = run_review(frames, judge(frames), crop)["cases"]
        self.assertEqual(case["reason"], "same_model_crop")
        self.assertEqual(case["steps"][0]["evidence"], [])
        crop.assert_called_once()

    def test_contradictory_evidence_hands_off_without_cropping(self):
        frames = [light("a", 0.6, review_group="head-1"), light("b", 0.9, review_group="head-1"),
                  light("c", 0.9, label="green", review_group="head-1")]
        crop = Mock()
        case, = run_review(frames, judge(frames), crop)["cases"]
        self.assertEqual(case["status"], "human_pending")
        self.assertEqual(case["reason"], "conflicting_same_target_frames")
        crop.assert_not_called()

    def test_low_confidence_fire_retains_urgent_action_when_crop_fails(self):
        frames = [frame("a", ["fire"], ("fire", "fire", 0.35, BOX))]
        crop = Mock(return_value={"outcome": "error", "detail": "RuntimeError"})
        case, = run_review(frames, judge(frames), crop)["cases"]
        self.assertEqual((case["action"], case["status"], case["reason"]), ("urgent", "human_pending", "crop_error"))
        self.assertEqual([step["tool"] for step in case["steps"]],
                         ["lookup_same_target_frames", "crop_recheck", "queue_human_review"])

    def test_resume_records_human_decision_without_overwriting_evidence(self):
        frames = [light("a", 0.6)]
        review = run_review(frames, judge(frames), Mock(return_value={"matched": []}))
        decision = {"detection_id": "a-0", "decision": "confirmed", "reviewer": "test-user", "note": "Fixture"}
        resumed = apply_human_decisions(review, [decision])
        self.assertEqual(review["cases"][0]["status"], "human_pending")
        self.assertEqual(resumed["cases"][0]["human_decision"], decision)
        self.assertEqual(resumed["counts"]["human_pending"], 0)
        with self.assertRaisesRegex(ValueError, "resolved"):
            apply_human_decisions(resumed, [decision])

    def test_overlapping_light_conflict_waits_for_human(self):
        frames = [frame("a", ["traffic_light"], ("traffic_light", "red", 0.7, BOX),
                        ("traffic_light", "green", 0.8, BOX))]
        crop = Mock()
        report = run_review(frames, judge(frames), crop)
        self.assertEqual(report["counts"]["human_pending"], 2)
        crop.assert_not_called()
