"""Turn a patrol's normalized detector observations into decisions."""

from collections import Counter, defaultdict
from itertools import combinations
from math import isfinite

from agent.agent import SCENE_FACTOR, review_threshold

MODULES = ("sign", "figurine", "fire", "scooter", "traffic_light")
DETECTORS = {
    "sign": ("sign", {"stop"}),
    "figurine": ("figurine", {"nei", "wai"}),
    "fire": ("fire", {"fire"}),
    "building": ("fire", {"lou"}),
    "scooter": ("scooter", {"up", "down"}),
    "traffic_light": ("traffic_light", {"red", "yellow", "green"}),
}
LEVELS = {("fire", "fire"): 3, ("scooter", "down"): 2, ("figurine", "wai"): 1}
THRESHOLD_KINDS = {"figurine": "crowd", "building": "building"}


def index_observations(frames):
    """Validate the edge handoff and index detections without changing the input."""
    observations = {}
    seen_frames = set()
    for frame in frames:
        frame_id = frame["id"]
        if not isinstance(frame_id, str) or not frame_id.strip() or frame_id in seen_frames:
            raise ValueError(f"Invalid or duplicate frame ID: {frame_id!r}")
        seen_frames.add(frame_id)
        for field in ("visit", "location"):
            if not isinstance(frame[field], str) or not frame[field].strip():
                raise ValueError(f"{frame_id}: {field} must be a non-empty string")
        if frame["scene"] not in SCENE_FACTOR:
            raise ValueError(f"{frame_id}: unknown scene {frame['scene']!r}")
        detectors = frame["detectors"]
        if not detectors or len(set(detectors)) != len(detectors) or any(d not in DETECTORS for d in detectors):
            raise ValueError(f"{frame_id}: invalid detector list")
        width, height = frame["size"]
        if any(type(n) is not int or n <= 0 for n in (width, height)):
            raise ValueError(f"{frame_id}: invalid frame size")
        for box in frame["detections"]:
            box_id = box["id"]
            if not isinstance(box_id, str) or not box_id.strip() or box_id in observations:
                raise ValueError(f"Invalid or duplicate detection ID: {box_id!r}")
            detector = box["detector"]
            if detector not in detectors or box["module"] != DETECTORS[detector][0]:
                raise ValueError(f"{box_id}: detector/module mismatch")
            confidence = box["confidence"]
            if type(confidence) not in (int, float) or not isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(f"{box_id}: invalid confidence")
            x1, y1, x2, y2 = box["xyxy"]
            if any(type(n) not in (int, float) for n in (x1, y1, x2, y2)) or not (
                0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
            ):
                raise ValueError(f"{box_id}: invalid box coordinates")
            if not isinstance(box["label"], str):
                raise ValueError(f"{box_id}: invalid label")
            observations[box_id] = {**box, "frame_id": frame_id, "visit": frame["visit"],
                                    "location": frame["location"], "scene": frame["scene"]}
    return observations


def box_area(box):
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)


def box_iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    return intersection / (box_area(a) + box_area(b) - intersection)


def frame_associations(frame, reasons):
    links = []
    boxes = frame["detections"]
    buildings = [b for b in boxes if b["detector"] == "building" and b["label"] == "lou"]
    for fire in (b for b in boxes if b["detector"] == "fire" and b["label"] == "fire"):
        x1, y1, x2, y2 = fire["xyxy"]
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        matches = [b for b in buildings if b["xyxy"][0] <= x <= b["xyxy"][2]
                   and b["xyxy"][1] <= y <= b["xyxy"][3]]
        if matches:
            building = min(matches, key=lambda b: (box_area(b["xyxy"]), b["id"]))
            links.append({"rule": "fire_center_inside_building", "evidence": [fire["id"], building["id"]]})

    lights = [b for b in boxes if b["detector"] == "traffic_light"
              and b["label"] in DETECTORS["traffic_light"][1]]
    for a, b in combinations(lights, 2):
        if a["label"] != b["label"] and box_iou(a["xyxy"], b["xyxy"]) >= 0.5:
            reasons[a["id"]].append("overlapping_light_labels")
            reasons[b["id"]].append("overlapping_light_labels")
            links.append({"rule": "overlapping_light_labels", "evidence": [a["id"], b["id"]]})
    return links


def judge(frames):
    observations = index_observations(frames)
    reasons = defaultdict(list)
    thresholds = {}
    groups = defaultdict(list)
    for box in observations.values():
        box_id, detector, label = box["id"], box["detector"], box["label"]
        kind = THRESHOLD_KINDS.get(detector, box["module"])
        threshold = round(review_threshold(kind, box["scene"]), 6)
        thresholds[box_id] = threshold
        if box["confidence"] < threshold:
            reasons[box_id].append("low_confidence")
        if label not in DETECTORS[detector][1]:
            reasons[box_id].append("unknown_label")
        groups[box["visit"], box["location"], detector, label].append(box_id)

    associations = [link for frame in frames for link in frame_associations(frame, reasons)]
    ordered_groups = sorted(groups.items(), key=lambda item: (-LEVELS.get(item[0][2:], 0), item[0]))
    events = []
    by_point = defaultdict(list)
    for (visit, location, detector, label), evidence in ordered_groups:
        level = LEVELS.get((detector, label), 0)
        primary = max(evidence, key=lambda box_id: observations[box_id]["confidence"])
        review = [{"detection_id": box_id, "threshold": thresholds[box_id],
                   "reasons": sorted(set(reasons[box_id]))} for box_id in evidence if reasons[box_id]]
        action = {3: "urgent", 2: "inspect", 1: "log"}.get(level, "observation")
        event = {"id": f"E{len(events) + 1:03}", "visit": visit, "location": location,
                 "module": DETECTORS[detector][0], "detector": detector, "label": label,
                 "level": level, "action": action, "confidence": observations[primary]["confidence"],
                 "primary_threshold": thresholds[primary],
                 "primary_detection": primary, "evidence": evidence, "review": review}
        events.append(event)
        by_point[visit, location].append(event)

    for point in sorted(by_point):
        entries = by_point[point]
        if len({event["module"] for event in entries}) > 1:
            associations.append({"rule": "same_visit_point_context", "visit": point[0],
                                 "location": point[1], "events": [event["id"] for event in entries]})

    coverage = {module: {"images": 0, "detections": 0, "events": 0} for module in MODULES}
    for frame in frames:
        for module in {DETECTORS[detector][0] for detector in frame["detectors"]}:
            coverage[module]["images"] += 1
    for module, count in Counter(box["module"] for box in observations.values()).items():
        coverage[module]["detections"] = count
    for event in events:
        coverage[event["module"]]["events"] += 1

    return {"counts": {"images": len(frames), "detections": len(observations), "events": len(events),
                       "merged_evidence": len(observations) - len(events),
                       "tickets": sum(event["level"] > 0 for event in events),
                       "urgent": sum(event["level"] == 3 for event in events),
                       "review": sum(bool(event["review"]) for event in events)},
            "coverage": coverage, "events": events, "associations": associations}
