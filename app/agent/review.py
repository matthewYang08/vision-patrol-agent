"""Bounded evidence collection for patrol review items."""

from agent.agent import review_threshold
from agent.patrol import THRESHOLD_KINDS, index_observations


def neighboring_evidence(anchor, frames_by_id, observations):
    frame = frames_by_id[anchor["frame_id"]]
    group = frame.get("review_group")
    digest = frame.get("source_sha256")
    if not group or not digest:
        return []
    matches = []
    for candidate in observations.values():
        other = frames_by_id[candidate["frame_id"]]
        if (other.get("review_group"), candidate["visit"], candidate["location"], candidate["detector"]) != (
            group, anchor["visit"], anchor["location"], anchor["detector"]
        ):
            continue
        if not other.get("source_sha256") or other["source_sha256"] == digest:
            continue
        kind = THRESHOLD_KINDS.get(candidate["detector"], candidate["module"])
        threshold = round(review_threshold(kind, candidate["scene"]), 6)
        if candidate["confidence"] >= threshold:
            matches.append({"id": candidate["id"], "label": candidate["label"],
                            "confidence": candidate["confidence"], "threshold": threshold})
    return matches


def evaluate_evidence(candidates, expected, threshold):
    usable = [box for box in candidates if box["confidence"] >= box.get("threshold", threshold)]
    if any(box["label"] != expected for box in usable):
        return "conflict"
    return "supports" if usable else "insufficient"


def resolve_item(item, anchor, frames_by_id, observations, crop_tool):
    result = {"detection_id": anchor["id"], "label": anchor["label"], "before": "needs_review",
              "initial_confidence": anchor["confidence"], "threshold": item["threshold"],
              "initial_reasons": item["reasons"], "steps": []}
    steps = result["steps"]
    reason = "initial_conflict_or_unknown_label"
    if item["reasons"] == ["low_confidence"]:
        nearby = neighboring_evidence(anchor, frames_by_id, observations)
        outcome = evaluate_evidence(nearby, anchor["label"], item["threshold"])
        steps.append({"tool": "lookup_same_target_frames", "outcome": outcome, "evidence": nearby})
        if outcome == "supports":
            return {**result, "status": "corroborated", "reason": "same_target_frame"}
        reason = "conflicting_same_target_frames"
        if outcome == "insufficient":
            check = crop_tool(anchor, frames_by_id[anchor["frame_id"]])
            outcome = check.get("outcome") or evaluate_evidence(check["matched"], anchor["label"], item["threshold"])
            steps.append({**check, "tool": "crop_recheck", "outcome": outcome})
            if outcome == "supports":
                return {**result, "status": "corroborated", "reason": "same_model_crop"}
            reason = {"conflict": "crop_label_conflict", "insufficient": "insufficient_crop_evidence",
                      "unavailable": "crop_unavailable", "error": "crop_error"}[outcome]
    steps.append({"tool": "queue_human_review", "outcome": "queued", "reason": reason})
    return {**result, "status": "human_pending", "reason": reason}


def run_review(frames, baseline, crop_tool):
    observations = index_observations(frames)
    frames_by_id = {frame["id"]: frame for frame in frames}
    cases = []
    for event in baseline["events"]:
        for item in event["review"]:
            result = resolve_item(item, observations[item["detection_id"]], frames_by_id, observations, crop_tool)
            cases.append({"event_id": event["id"], "level": event["level"], "action": event["action"], **result})
    return {"counts": {"cases": len(cases), "corroborated": sum(c["status"] == "corroborated" for c in cases),
                       "human_pending": sum(c["status"] == "human_pending" for c in cases)},
            "cases": cases}


def apply_human_decisions(review, decisions):
    pending = {case["detection_id"] for case in review["cases"] if case["status"] == "human_pending"}
    recorded = {}
    for decision in decisions:
        detection_id = decision["detection_id"]
        if detection_id not in pending or detection_id in recorded:
            raise ValueError(f"Unknown, resolved or repeated review item: {detection_id}")
        if decision["decision"] not in ("confirmed", "rejected", "inconclusive"):
            raise ValueError(f"Invalid human decision for {detection_id}")
        if any(not isinstance(decision[key], str) or not decision[key].strip() for key in ("reviewer", "note")):
            raise ValueError(f"Reviewer and note are required for {detection_id}")
        recorded[detection_id] = decision
    cases = []
    for case in review["cases"]:
        decision = recorded.get(case["detection_id"])
        if decision:
            case = {**case, "status": "human_reviewed", "human_decision": decision,
                    "steps": [*case["steps"], {"tool": "record_human_decision", "outcome": decision["decision"]}]}
        cases.append(case)
    counts = {**review["counts"], "human_pending": sum(c["status"] == "human_pending" for c in cases),
              "human_reviewed": sum(c["status"] == "human_reviewed" for c in cases)}
    return {**review, "counts": counts, "cases": cases}
