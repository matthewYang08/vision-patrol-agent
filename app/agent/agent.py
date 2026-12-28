"""巡检Agent判断层: 检测事件->分级->复核标记->去重->工单/报告.
2026新增, 接2024-25竞赛检测模块输出. 规则层, 无本地大模型:
ROS小车算力低, 边缘检测 + 上位/云端判断; LLM仅为低置信复核的待接点."""
from dataclasses import dataclass

SEVERITY = {"fire": 3, "crowd": 2, "garbage": 1, "plate": 1,
            "traffic_light": 1, "scooter": 1, "sign": 0}

# 动态复核阈值: 基线 + 按事件类型/场景调整, 替代原固定 LOW_CONF=0.6.
# 安全敏感类(火情)阈值更低 -> 更低置信也先处置后复核; 其余按风险分级.
BASE_LOW_CONF = 0.6
REVIEW_THRESHOLD_BY_KIND = {"fire": 0.45, "crowd": 0.60, "scooter": 0.65,
                            "traffic_light": 0.65, "plate": 0.65, "garbage": 0.65, "sign": 0.70}
# 画质/环境系数: 夜间/雨雾/低照度下检测置信度不可靠, 抬高阈值=更多转人工复核.
SCENE_FACTOR = {"normal": 0.0, "night": 0.10, "rain": 0.10, "low_light": 0.12}

def review_threshold(kind, scene="normal"):
    """返回该事件在当前场景下的复核阈值(上限 0.95)."""
    base = REVIEW_THRESHOLD_BY_KIND.get(kind, BASE_LOW_CONF)
    return min(0.95, base + SCENE_FACTOR.get(scene, 0.0))

@dataclass
class Event:
    kind: str
    location: str
    detail: str = ""
    confidence: float = 0.0
    scene: str = "normal"

    @property
    def level(self):
        return SEVERITY.get(self.kind, 0)

    @property
    def threshold(self):
        return review_threshold(self.kind, self.scene)

    @property
    def needs_review(self):
        """置信低于动态阈值需人工复核; 火情(level3)即使低置信也先处置后复核."""
        return self.confidence < self.threshold

def dedup(events):
    """同地点同类型重复事件合并, 保留置信度最高一条."""
    best = {}
    for e in events:
        key = (e.kind, e.location)
        if key not in best or e.confidence > best[key].confidence:
            best[key] = e
    return list(best.values())

def make_tickets(events):
    tickets = []
    for e in sorted(dedup(events), key=lambda x: -x.level):
        if e.level == 0:
            continue
        action = "立即处置" if e.level >= 3 else "派单巡查" if e.level >= 2 else "记录备案"
        tickets.append({"level": e.level, "kind": e.kind, "location": e.location,
                        "detail": e.detail, "confidence": e.confidence,
                        "needs_review": e.needs_review, "action": action})
    return tickets

def report(events):
    t = make_tickets(events)
    return {"total": len(events), "tickets": len(t),
            "urgent": sum(1 for x in t if x["level"] >= 3),
            "needs_review": sum(1 for x in t if x["needs_review"]),
            "items": t}

def patrol_summary(events):
    r = report(events)
    lines = [f"巡检事件{r['total']}条, 工单{r['tickets']}条, 紧急{r['urgent']}条, 待复核{r['needs_review']}条"]
    for x in r["items"]:
        flag = " [待复核]" if x["needs_review"] else ""
        lines.append(f"- L{x['level']} {x['location']} {x['kind']} {x['detail']} -> {x['action']}{flag}")
    return "\n".join(lines)
