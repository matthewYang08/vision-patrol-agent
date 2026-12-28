"""端侧部署约束核算(复盘2024 树莓派4B + YOLOv8n 端侧部署).

诚实边界: 只做端侧资源/帧率预算核算与配置导出, 不含真实模型推理或实机跑测;
数值为工程估算, 不冒充实测结果.
"""
# 树莓派4B 常见可用内存(系统占用后)与 YOLOv8n 工程估算
RPI4B_MEM_MB = 4096
YOLOV8N_WEIGHTS_MB = 6.0          # fp32 权重约 12MB, int8 约 6MB
YOLOV8N_INFER_MS = 120            # 640x640 单帧估算(待实机标定)

def budget(modules=7, mem_mb=RPI4B_MEM_MB, infer_ms=YOLOV8N_INFER_MS,
           weights_mb=YOLOV8N_WEIGHTS_MB, target_fps=2.0):
    """核算多模块串行推理是否满足目标帧率与内存约束."""
    frame_ms = infer_ms * modules
    fps = 1000.0 / frame_ms if frame_ms > 0 else 0.0
    mem_need = weights_mb * modules + 256  # 含运行时/OpenCV 缓冲估算
    return {"modules": modules, "frame_ms": frame_ms, "fps": round(fps, 2),
            "target_fps": target_fps, "fps_ok": fps >= target_fps,
            "mem_need_mb": round(mem_need, 1), "mem_ok": mem_need <= mem_mb}

def deployment_config(scene="normal", **budget_kwargs):
    """导出端侧规则层配置(动态阈值来源 + 预算结论), 供上位/云端判断层使用."""
    from agent.agent import review_threshold, SEVERITY
    b = budget(**budget_kwargs)
    return {"scene": scene, "thresholds": {k: review_threshold(k, scene) for k in SEVERITY},
            "budget": b, "note": "端侧仅YOLOv8n检测, 规则判断在上位/云端; 无本地大模型"}
