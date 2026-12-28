"""Render the local replay's audit report as readable Markdown."""

from collections import Counter

MODULE_NAMES = {"sign": "交通标识", "figurine": "人偶", "fire": "火情与楼宇",
                "scooter": "电动车", "traffic_light": "红绿灯"}
ACTIONS = {"urgent": "紧急工单", "inspect": "巡查工单", "log": "备案工单", "observation": "观察记录"}
REASONS = {"low_confidence": "低置信", "unknown_label": "未识别类别", "overlapping_light_labels": "灯色冲突"}
LINK_NAMES = {"fire_center_inside_building": "火焰中心位于同帧楼宇框内",
              "same_visit_point_context": "同趟同点位的模块记录",
              "overlapping_light_labels": "同帧灯色框冲突"}


def md_cell(value):
    return str(value).replace("|", "&#124;").replace(chr(10), " ").replace(chr(13), " ")


def write_summary(path, frames, report):
    counts = report["counts"]
    lines = ["# 五模块视觉巡检复跑报告", "",
             f"{counts['images']} 张图，{counts['detections']} 个检测框，汇总为 {counts['events']} 条事件。"
             f"生成 {counts['tickets']} 张工单，其中 {counts['urgent']} 张紧急；{counts['review']} 条事件待复核。",
             "", "[原始检测与权重记录](observations.json) · [完整 Agent 决策](report.json)", "",
             "## 模块覆盖", "", "| 模块 | 图片 | 检测框 | 事件 |", "| --- | ---: | ---: | ---: |"]
    for module, data in report["coverage"].items():
        lines.append(f"| {MODULE_NAMES[module]} | {data['images']} | {data['detections']} | {data['events']} |")

    image_by_detection = {box["id"]: frame["annotated"] for frame in frames for box in frame["detections"]}

    def evidence_links(ids):
        return ", ".join(f"[{box_id}]({image_by_detection[box_id]})" for box_id in ids)

    lines.extend(["", "## 事件与复核", "", "| 事件 | 巡检 / 点位 | 模块 / 标签 | 级别与动作 | 原始检测 | 复核 |",
                  "| --- | --- | --- | --- | --- | --- |"])
    for event in report["events"]:
        reviews = [f"{item['detection_id']}（{'、'.join(REASONS[reason] for reason in item['reasons'])}，"
                   f"阈值 {item['threshold']:.2f}）" for item in event["review"]]
        row = [event["id"], f"{event['visit']} / {event['location']}",
               f"{MODULE_NAMES[event['module']]} / {event['label']}",
               f"L{event['level']} {ACTIONS[event['action']]}", evidence_links(event["evidence"]),
               "、".join(reviews) or "无"]
        lines.append("| " + " | ".join(map(md_cell, row)) + " |")

    lines.extend(["", "## 关联证据", ""])
    for link in report["associations"]:
        refs = evidence_links(link["evidence"]) if "evidence" in link else ", ".join(link["events"])
        lines.append(f"- {LINK_NAMES[link['rule']]}：{refs}")
    if not report["associations"]:
        lines.append("本次没有关联记录。")

    lines.extend(["", "## 样图", "", "| 样图 | 点位 | 标签及数量 |", "| --- | --- | --- |"])
    for frame in frames:
        labels = Counter(box["label"] for box in frame["detections"])
        source = f"[{frame['id']}]({frame['annotated']})"
        details = "、".join(f"{label} × {count}" for label, count in sorted(labels.items())) or "空检测"
        lines.append(f"| {source} | {md_cell(frame['location'])} | {md_cell(details)} |")
    path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")


def write_review_summary(path, review):
    counts = review["counts"]
    names = {"lookup_same_target_frames": "查同目标补充帧", "crop_recheck": "裁剪后重新推理",
             "queue_human_review": "转人工"}
    outcomes = {"supports": "支持原标签", "insufficient": "证据不足", "conflict": "证据冲突",
                "unavailable": "图源不可用", "error": "执行失败", "queued": "已排队"}
    lines = ["# 五模块巡检 Agent 复核报告", "",
             f"共处理 {counts['cases']} 条待复核检测证据。补充证据支持原标签 {counts['corroborated']} 条，"
             f"转人工 {counts['human_pending']} 条。", "",
             "[机器复核轨迹](review.json) · [初判报告与原图标注](summary.md) · [原始检测](observations.json)",
             "", "复检使用同一竞赛权重。支持原标签表示本次补充证据达到规则阈值，仍需独立样本验证质量。"]
    for case in review["cases"]:
        status = "补证支持" if case["status"] == "corroborated" else "待人工"
        lines.extend(["", f"## {case['event_id']} / {case['detection_id']}", "",
                      f"原标签 {case['label']}，初始置信度 {case['initial_confidence']:.3f}，"
                      f"复核阈值 {case['threshold']:.2f}，状态由待复核转为{status}。", ""])
        for step in case["steps"]:
            line = f"- {names[step['tool']]}：{outcomes[step['outcome']]}"
            if "artifact" in step:
                line += f"，[查看局部标注]({step['artifact']})"
            boxes = step.get("matched", step.get("evidence", []))
            if boxes:
                line += "。" + "，".join(f"{b['label']} {b['confidence']:.3f}" for b in boxes)
            lines.append(line)
    path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
