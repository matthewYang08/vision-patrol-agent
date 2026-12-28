import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from pipeline import run_patrol, to_kind
from agent.agent import Event, dedup, patrol_summary, review_threshold
from data_engineering import SPECS, AugmentSpec, validate, manifest
from edge_budget import budget, deployment_config
from edge_detector import run_image

class TestPatrol(unittest.TestCase):
    def test_fire_urgent(self):
        self.assertEqual(run_patrol([(7, "3号楼", "明火", 0.92)])["urgent"], 1)
    def test_dedup_keeps_highest_conf(self):
        r = run_patrol([(7, "3号楼", "明火", 0.92), (7, "3号楼", "明火", 0.80)])
        self.assertEqual(r["tickets"], 1)
        self.assertEqual(r["items"][0]["confidence"], 0.92)
    def test_low_conf_needs_review_not_downgraded(self):
        r = run_patrol([(7, "3号楼", "疑似明火", 0.40)])
        self.assertEqual(r["urgent"], 1)          # 火情不降级
        self.assertEqual(r["needs_review"], 1)    # 但标记复核
    def test_sign_no_ticket(self):
        self.assertEqual(run_patrol([(99, "路口", "标识", 0.9)])["tickets"], 0)
    def test_summary_text(self):
        self.assertIn("待复核", patrol_summary([Event("crowd", "校门", "聚集", 0.45)]))
    def test_dynamic_threshold_by_kind_and_scene(self):
        self.assertLess(review_threshold("fire"), review_threshold("crowd"))
        self.assertGreater(review_threshold("garbage", "night"), review_threshold("garbage", "normal"))
        # 夜间抬高阈值 -> 原本通过的 0.68 转为待复核
        self.assertEqual(run_patrol([(15, "广场", "垃圾", 0.68)], scene="night")["needs_review"], 1)
        self.assertEqual(run_patrol([(15, "广场", "垃圾", 0.68)])["needs_review"], 0)
        self.assertEqual(run_patrol([(15, "广场", "垃圾", 0.68)], scene=["night"])["needs_review"], 1)
    def test_kind_alias_and_str_input(self):
        self.assertEqual(to_kind("火灾"), "fire")
        self.assertEqual(to_kind("电动车"), "scooter")
        self.assertEqual(run_patrol([("fire", "3号楼", "明火", 0.92)])["urgent"], 1)
    def test_data_engineering(self):
        self.assertEqual(validate(SPECS["baseline"]), [])
        self.assertTrue(validate(AugmentSpec("bad", brightness=0)))
        self.assertTrue(validate(AugmentSpec("bad", rotate=True, angle_range=(15, -15))))
        m = manifest(["火灾", "红绿灯"], ["rotate", "low_light"])
        self.assertEqual(m["total"], 4)
        self.assertTrue(all(i["valid"] for i in m["items"]))
        with self.assertRaises(ValueError):
            manifest(["火灾"], ["no_such_spec"])
    def test_edge_budget(self):
        b = budget()
        self.assertIn("fps", b)
        self.assertFalse(b["fps_ok"])       # 7模块串行默认估算不达2fps
        cfg = deployment_config()
        self.assertIn("thresholds", cfg)
        self.assertIn("无本地大模型", cfg["note"])

    def test_image_end_to_end(self):
        ev = os.path.join(os.path.dirname(__file__), "..", "eval")
        fire = run_image(os.path.join(ev, "sample_fire.png"), "3号楼")
        self.assertEqual(fire["report"]["urgent"], 1)
        self.assertTrue(fire["detections"])
        normal = run_image(os.path.join(ev, "sample_normal.png"), "广场")
        self.assertEqual(normal["report"]["tickets"], 0)
        self.assertEqual(normal["detections"], [])

if __name__ == "__main__":
    unittest.main(verbosity=2)
