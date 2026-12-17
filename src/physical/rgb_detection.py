"""YOLO object detection on ordinary RGB images using OpenCV for I/O.

This module is deliberately separate from the calibrated RGB-D pipeline:
RGB-only photos do not provide metric depth, camera intrinsics, or camera poses.
"""
from pathlib import Path
import json
import cv2
import numpy as np


def load_rgb_image(path):
    """Load an image with OpenCV and return RGB uint8 pixels."""
    path = Path(path)
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not load RGB image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def detect_objects(rgb, weights="yolo11n.pt", confidence=0.20, class_filter="bottle"):
    """Run Ultralytics YOLO detection and return boxes in source-image pixels.

    `class_filter` is matched against model class names. Use None to retain all
    detected classes. The default COCO class 'bottle' is broad; it does not
    distinguish a particular bottle instance or detect a bottle's handle.
    """
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be an HxWx3 RGB image")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "YOLO support is optional. Install it with: "
            "python -m pip install -r requirements-vision.txt"
        ) from exc

    model = YOLO(str(weights))
    result = model.predict(source=rgb, conf=confidence, verbose=False)[0]
    names = result.names
    detections = []
    if result.boxes is not None:
        for index, box in enumerate(result.boxes):
            class_id = int(box.cls.item())
            class_name = names[class_id] if isinstance(names, dict) else names[class_id]
            if class_filter and str(class_name).lower() != class_filter.lower():
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            detections.append({
                "index": int(index),
                "class_id": class_id,
                "class_name": str(class_name),
                "confidence": float(box.conf.item()),
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "bbox_area_px": round(max(0.0, x2-x1) * max(0.0, y2-y1), 2),
            })
    return detections


def annotate_detections(rgb, detections):
    """Draw detection boxes using OpenCV; returns RGB uint8 image."""
    image = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        label = f'{det["class_name"]} {det["confidence"]:.2f}'
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(image, label, (x1, max(18, y1-7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2, cv2.LINE_AA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def process_view(image_path, output_dir, weights="yolo11n.pt",
                 confidence=0.20, class_filter="bottle"):
    """Detect, annotate and save one RGB view."""
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb = load_rgb_image(image_path)
    detections = detect_objects(rgb, weights, confidence, class_filter)
    annotated = annotate_detections(rgb, detections)
    output_image = output_dir / f"{image_path.stem}_detections.jpg"
    output_json = output_dir / f"{image_path.stem}_detections.json"
    # OpenCV writes BGR.
    if not cv2.imwrite(str(output_image), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write annotated image: {output_image}")
    output_json.write_text(json.dumps({
        "source_image": str(image_path),
        "image_width": int(rgb.shape[1]),
        "image_height": int(rgb.shape[0]),
        "class_filter": class_filter,
        "detections": detections,
        "interpretation_note": (
            "2D image detections only. Bounding-box area/confidence are not "
            "metric 3D visibility or proof of same-instance association."
        ),
    }, indent=2), encoding="utf-8")
    return detections, output_image, output_json


def compare_two_rgb_views(image1, image2, output_dir, weights="yolo11n.pt",
                          confidence=0.20, class_filter="bottle"):
    """Process two manually captured views independently.

    No camera motion, depth, or same-instance association is inferred.
    """
    first = process_view(image1, output_dir, weights, confidence, class_filter)
    second = process_view(image2, output_dir, weights, confidence, class_filter)
    return {"view_1": first, "view_2": second}
