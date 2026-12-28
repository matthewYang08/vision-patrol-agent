"""真实图片端到端最小推理基线: 读图 -> 颜色/亮度特征 -> 检测事件 -> 接Agent判断层.

诚实边界(重要):
- 这是传统颜色/亮度特征基线, 不是YOLOv8n, 不加载任何权重, 不冒充2024竞赛模型;
- 目的仅是让"真实图片 -> 事件 -> 分级/复核/工单"端到端链路可在任意机器现场复现,
  不依赖 D:\\比赛 素材;
- 恋色判据对真实场景准确率有限, 只作链路验证与基线对照, 不做真实巡检依据.
"""
from PIL import Image
import numpy as np

# 火情候选色域: 高红、红显著高于绿、绿高于蓝、亮度足够
def fire_mask(arr):
    r, g, b = arr[..., 0].astype(int), arr[..., 1].astype(int), arr[..., 2].astype(int)
    return (r > 150) & (r > g * 1.25) & (g > b * 1.10) & ((r - b) > 60) & (r > 120)

def detect_fire(image_path, location="未知点位", task_id=7):
    """返回 (task_id, location, detail, conf); 无火情候选返回 None."""
    arr = np.asarray(Image.open(image_path).convert("RGB"))
    ratio = float(fire_mask(arr).mean())
    if ratio <= 0.001:
        return None
    conf = min(0.95, round(0.30 + ratio * 3.0, 3))
    return (task_id, location, f"火情色域占比{ratio:.1%}", conf)

def run_image(image_path, location="未知点位", scene="normal"):
    """真实图片 -> 检测事件 -> Agent判断层工单报告(端到端)."""
    from pipeline import run_patrol
    det = detect_fire(image_path, location)
    return {"detections": [det] if det else [], "report": run_patrol([det] if det else [], scene=scene)}
