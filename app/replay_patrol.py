"""CPU detector replay and offline Agent judgment for one patrol manifest."""

import argparse
import json
from math import ceil, floor
from pathlib import Path
from re import fullmatch

from agent.agent import SCENE_FACTOR
from agent.patrol import DETECTORS, box_iou, judge
from agent.review import apply_human_decisions, run_review
from demo_yolo import file_sha256
from patrol_summary import write_review_summary, write_summary

IMAGE_SIZE = 640
DETECTION_THRESHOLD = 0.25
COLORS = {"sign": "royalblue", "figurine": "purple", "fire": "red", "building": "darkgreen",
          "scooter": "darkorange", "traffic_light": "teal"}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + chr(10), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def asset_path(root, value, suffixes):
    path = (root / value).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() not in suffixes or not path.is_file():
        raise ValueError(f"Invalid or missing asset under {root}: {value!r}")
    return path


def prepare_inputs(manifest, assets):
    requested = set()
    rows = []
    frame_ids = set()
    for row in manifest["frames"]:
        frame_id = row["id"]
        if not fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", frame_id) or frame_id.lower() in frame_ids:
            raise ValueError(f"Invalid or duplicate frame ID: {frame_id!r}")
        frame_ids.add(frame_id.lower())
        if any(not isinstance(row[key], str) or not row[key].strip() for key in ("visit", "location")):
            raise ValueError(f"{frame_id}: visit and location are required")
        if row["scene"] not in SCENE_FACTOR:
            raise ValueError(f"{frame_id}: unknown scene")
        if "review_group" in row and (not isinstance(row["review_group"], str) or not row["review_group"].strip()):
            raise ValueError(f"{frame_id}: invalid review group")
        detectors = row["detectors"]
        if not isinstance(detectors, list) or not detectors or len(set(detectors)) != len(detectors):
            raise ValueError(f"{frame_id}: invalid detector list")
        if any(detector not in DETECTORS for detector in detectors):
            raise ValueError(f"{frame_id}: unknown detector")
        requested.update(detectors)
        rows.append((row, asset_path(assets, row["image"], {".jpg", ".jpeg", ".png"})))
    if not rows:
        raise ValueError("Manifest must contain at least one frame")
    weights = {detector: asset_path(assets, manifest["weights"][detector], {".pt"})
               for detector in sorted(requested)}
    return rows, weights


def read_image(path):
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def predict_boxes(model, image):
    result, = model.predict(image, conf=DETECTION_THRESHOLD, imgsz=IMAGE_SIZE, device="cpu", verbose=False)
    for box in result.boxes:
        class_id = int(box.cls.item())
        yield {"class_id": class_id, "label": result.names[class_id], "confidence": float(box.conf.item()),
               "xyxy": box.xyxy[0].tolist()}


def draw_boxes(image, boxes, color):
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    for box in boxes:
        x1, y1, _, _ = box["xyxy"]
        ink = color(box)
        draw.rectangle(box["xyxy"], outline=ink, width=3)
        label = f"{box['id']} {box['label']} {box['confidence']:.2f}"
        draw.text((x1, max(0, y1 - 14)), label, fill=ink, stroke_width=1, stroke_fill="white")


def detect_frame(row, path, models, annotated):
    image = read_image(path)
    detections = []
    for detector in row["detectors"]:
        for box in predict_boxes(models[detector], image):
            detections.append({"id": f"{row['id']}-d{len(detections) + 1:02}", "detector": detector,
                               "module": DETECTORS[detector][0], **box})

    draw_boxes(image, detections, lambda box: COLORS[box["detector"]])
    image.save(annotated)
    return {"id": row["id"], "visit": row["visit"], "location": row["location"], "scene": row["scene"],
            **({"review_group": row["review_group"]} if "review_group" in row else {}),
            "source": row["image"], "source_sha256": file_sha256(path), "size": list(image.size),
            "detectors": row["detectors"], "annotated": f"annotated/{annotated.name}",
            "detections": detections}


def crop_recheck(anchor, frame, path, model, directory):
    try:
        if file_sha256(path) != frame["source_sha256"]:
            return {"outcome": "unavailable", "detail": "source_changed"}
        image = read_image(path)
    except OSError:
        return {"outcome": "unavailable", "detail": "image_unreadable"}
    x1, y1, x2, y2 = anchor["xyxy"]
    pad = max(8, 0.5 * max(x2 - x1, y2 - y1))
    region = (max(0, floor(x1 - pad)), max(0, floor(y1 - pad)),
              min(image.width, ceil(x2 + pad)), min(image.height, ceil(y2 + pad)))
    crop = image.crop(region)
    boxes = []
    try:
        for i, box in enumerate(predict_boxes(model, crop), start=1):
            a, b, c, d = box["xyxy"]
            projected = [a + region[0], b + region[1], c + region[0], d + region[1]]
            boxes.append({"id": f"{anchor['id']}-r{i:02}", **box, "frame_xyxy": projected,
                          "anchor_iou": box_iou(anchor["xyxy"], projected)})
    except (OSError, RuntimeError, ValueError) as exc:
        return {"outcome": "error", "detail": type(exc).__name__, "region": region}
    matched = [box for box in boxes if box["anchor_iou"] >= 0.3]
    name = f"{anchor['id']}.png"
    draw_boxes(crop, boxes, lambda box: "red" if box in matched else "gray")
    crop.save(directory / name)
    return {"region": region, "artifact": f"review-crops/{name}", "detections": boxes, "matched": matched}


def replay(manifest_path, assets, out, review=False):
    import torch
    import ultralytics

    manifest = read_json(manifest_path)
    rows, weights = prepare_inputs(manifest, assets.resolve())
    models, fingerprints = {}, {}
    for detector, path in weights.items():
        model = ultralytics.YOLO(str(path))
        if model.task != "detect" or not DETECTORS[detector][1] <= set(model.names.values()):
            raise ValueError(f"{detector}: unexpected task or class list {model.names!r}")
        models[detector] = model
        fingerprints[detector] = {"file": manifest["weights"][detector], "sha256": file_sha256(path),
                                  "classes": model.names}

    out.mkdir(parents=True, exist_ok=False)
    annotations = out / "annotated"
    annotations.mkdir()
    frames = [detect_frame(row, path, models, annotations / f"{row['id']}.png") for row, path in rows]
    handoff = {"schema_version": 1, "runtime": {"torch": torch.__version__, "ultralytics": ultralytics.__version__,
               "device": "cpu", "image_size": IMAGE_SIZE, "detection_threshold": DETECTION_THRESHOLD},
               "weights": fingerprints, "frames": frames}
    write_json(out / "observations.json", handoff)
    report = write_report(handoff, out / "report.json")
    write_summary(out / "summary.md", frames, report)
    if review:
        review_crops = out / "review-crops"
        review_crops.mkdir()
        paths = {row["id"]: path for row, path in rows}

        def recheck(anchor, frame):
            return crop_recheck(anchor, frame, paths[frame["id"]], models[anchor["detector"]], review_crops)

        result = run_review(frames, report, recheck)
        result = {"schema_version": 1, "policy": "patrol-review-v1", "baseline": "report.json",
                  "observations_sha256": file_sha256(out / "observations.json"), **result}
        write_json(out / "review.json", result)
        write_review_summary(out / "review-summary.md", result)


def write_report(handoff, out):
    if handoff["schema_version"] != 1:
        raise ValueError("Unsupported observation schema version")
    report = judge(handoff["frames"])
    document = {"schema_version": 1, "policy": "patrol-v1", **report}
    write_json(out, document)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("detect", help="Run manifest images through CPU detection and the Agent")
    run.add_argument("--manifest", required=True, type=Path)
    run.add_argument("--assets", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--review", action="store_true", help="Run the bounded evidence-review Agent")
    offline = modes.add_parser("judge", help="Re-run Agent decisions from observations JSON")
    offline.add_argument("--observations", required=True, type=Path)
    offline.add_argument("--out", required=True, type=Path)
    resume = modes.add_parser("resume-review", help="Record human decisions for pending review items")
    resume.add_argument("--review", required=True, type=Path)
    resume.add_argument("--decisions", required=True, type=Path)
    resume.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    try:
        if args.mode == "detect":
            replay(args.manifest, args.assets, args.out, review=args.review)
        elif args.mode == "judge":
            write_report(read_json(args.observations), args.out)
        else:
            review = read_json(args.review)
            if review["schema_version"] != 1 or review["policy"] != "patrol-review-v1":
                raise ValueError("Unsupported review document")
            decisions = read_json(args.decisions)
            if decisions["review_sha256"] != file_sha256(args.review):
                raise ValueError("Decisions belong to a different review document")
            write_json(args.out, apply_human_decisions(review, decisions["decisions"]))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(args.out)


if __name__ == "__main__":
    main()
