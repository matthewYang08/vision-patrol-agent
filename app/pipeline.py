"""原检测任务ID/事件类型 -> 事件 -> 工单报告.

诚实边界: 已知task_id来自2024 ROS调度23任务点, 未核实的ID一律落sign(0级不出工单),
不虚构任务点编号; 也支持直接传事件类型字符串, 便于评测/扩展.
"""
from agent.agent import Event, report

# 已确认的 task_id -> 事件类型(对应7个检测模块)
TASK_KIND = {0: "traffic_light", 7: "fire", 13: "plate", 15: "garbage",
             1: "crowd", 22: "scooter"}
# 模块名/别名 -> 事件类型
KIND_ALIAS = {"红绿灯": "traffic_light", "火灾": "fire", "火": "fire", "明火": "fire",
              "车牌": "plate", "垃圾": "garbage", "人偶": "crowd", "人群": "crowd",
              "标识": "sign", "交通标识": "sign", "电动车": "scooter",
              "traffic_light": "traffic_light", "fire": "fire", "plate": "plate",
              "garbage": "garbage", "crowd": "crowd", "sign": "sign", "scooter": "scooter"}

def to_kind(t):
    """task_id(int)或事件类型/模块名(str) -> 标准kind; 未知ID落sign(不出工单)."""
    if isinstance(t, str):
        return KIND_ALIAS.get(t, t)
    return TASK_KIND.get(t, "sign")

def run_patrol(detections, scene="normal"):
    """detections: [(task_id|kind, location, detail, conf)] 来自原检测模块.
    scene: 统一场景(可传 list 按条指定), 用于动态复核阈值."""
    events = []
    for i, (t, loc, det, conf) in enumerate(detections):
        sc = scene[i] if isinstance(scene, list) else scene
        events.append(Event(to_kind(t), loc, det, conf, sc))
    return report(events)
