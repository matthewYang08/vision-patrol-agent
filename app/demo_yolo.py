"""Replay local fire-detector photos through the patrol rules."""

import argparse
import hashlib
import json
from pathlib import Path

from agent.agent import SCENE_FACTOR, review_threshold
from pipeline import run_patrol


def local_file(value):
    path = Path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"File not found: {path}")
    return path


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_image(model, image_path, location, scene, annotated_path):
    from PIL import Image, ImageDraw

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    result, = model.predict(image, conf=0.25, imgsz=640, device="cpu", verbose=False)
    boxes = []
    events = []
    for box in result.boxes:
        label = result.names[int(box.cls.item())]
        confidence = float(box.conf.item())
        xyxy = box.xyxy[0].tolist()
        boxes.append({"label": label, "confidence": confidence, "xyxy": xyxy})
        events.append(("fire", location, f"{image_path.name}: box {len(boxes)}", confidence))

    draw = ImageDraw.Draw(image)
    for box in boxes:
        x1, y1, _, _ = box["xyxy"]
        draw.rectangle(box["xyxy"], outline="red", width=3)
        draw.text((x1, max(0, y1 - 14)), f"fire {box['confidence']:.2f}", fill="red", stroke_width=1, stroke_fill="white")
    image.save(annotated_path)
    return {
        "source": image_path.name,
        "source_sha256": file_sha256(image_path),
        "annotated": annotated_path.name,
        "detections": boxes,
        "report": run_patrol(events, scene=scene),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=local_file)
    parser.add_argument("--weights", required=True, type=local_file)
    parser.add_argument("--out", required=True, type=Path, help="New directory for run artifacts")
    parser.add_argument("--location", required=True, help="Patrol location used for each image")
    parser.add_argument("--scene", default="normal", choices=SCENE_FACTOR)
    args = parser.parse_args()
    if args.weights.suffix.lower() != ".pt":
        parser.error("--weights must be a local .pt file")
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")

    import torch
    import ultralytics

    weights_sha256 = file_sha256(args.weights)
    model = ultralytics.YOLO(str(args.weights))
    if model.task != "detect" or list(model.names.values()) != ["fire"]:
        parser.error("Expected the single-class fire detection model")

    args.out.mkdir(parents=True)
    images = [
        run_image(model, image, args.location, args.scene, args.out / f"{i:03d}.png")
        for i, image in enumerate(args.images, start=1)
    ]
    report = {
        "weights": args.weights.name,
        "weights_sha256": weights_sha256,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "device": "cpu",
        "image_size": 640,
        "detection_threshold": 0.25,
        "review_threshold": review_threshold("fire", args.scene),
        "location": args.location,
        "scene": args.scene,
        "images": images,
    }
    path = args.out / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
