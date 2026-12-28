"""评测 + bad case 分析: 对判断层跑标注集, 输出逐项命中与失败样例.

诚实边界: 评测对象为2026新增的规则判断层(分级/去重/复核/工单), 非YOLO模型本身;
cases.json 为工程化复盘构造的标注样本, 不是真实图片端到端推理结果.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from pipeline import run_patrol

def evaluate(cases):
    results, bad = [], []
    for c in cases:
        r = run_patrol(c["detections"], scene=c.get("scene", "normal"))
        exp = c["expect"]
        checks = {k: r.get(k) == v for k, v in exp.items() if k not in ("action", "top_conf")}
        if "action" in exp:
            checks["action"] = bool(r["items"]) and r["items"][0]["action"] == exp["action"]
        if "top_conf" in exp:
            checks["top_conf"] = bool(r["items"]) and r["items"][0]["confidence"] == exp["top_conf"]
        ok = all(checks.values())
        results.append({"id": c["id"], "ok": ok, "checks": checks})
        if not ok:
            bad.append({"id": c["id"], "failed": [k for k, v in checks.items() if not v],
                        "got": {k: r.get(k) for k in exp if k in r}})
    return {"total": len(cases), "passed": sum(1 for x in results if x["ok"]),
            "accuracy": round(sum(1 for x in results if x["ok"]) / len(cases), 3) if cases else 0,
            "bad_cases": bad}

if __name__ == "__main__":
    path = os.path.join(os.path.dirname(__file__), "cases.json")
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    r = evaluate(cases)
    print(f"判断层评测: {r['passed']}/{r['total']} 通过, 准确率 {r['accuracy']}")
    for b in r["bad_cases"]:
        print(f"  BAD CASE {b['id']}: 失败项 {b['failed']}, 实际 {b['got']}")
