"""Cross-view comparison for two manually captured RGB observations.

The user selects the detection index corresponding to the same physical target
in each view. This is intentionally not presented as automatic re-identification:
ordinary YOLO class labels and bounding boxes do not prove instance identity.
"""
from pathlib import Path
import json
import cv2
import numpy as np

from .rgb_detection import load_rgb_image, detect_objects


def _normalise_detection(det, image_width, image_height):
    x1, y1, x2, y2 = [float(v) for v in det["bbox_xyxy"]]
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    image_area = float(image_width * image_height)
    return {
        "index": int(det["index"]),
        "class_name": str(det["class_name"]),
        "confidence": float(det["confidence"]),
        "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
        "bbox_area_px": round(width * height, 2),
        "bbox_area_fraction": round((width * height) / image_area, 6) if image_area else 0.0,
        "bbox_width_fraction": round(width / image_width, 6) if image_width else 0.0,
        "bbox_height_fraction": round(height / image_height, 6) if image_height else 0.0,
        "bbox_center_normalised": [
            round(((x1 + x2) / 2) / image_width, 6) if image_width else 0.0,
            round(((y1 + y2) / 2) / image_height, 6) if image_height else 0.0,
        ],
    }


def _draw_selected(rgb, det, label):
    bgr = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
    cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 220, 0), 4)
    cv2.putText(
        bgr, label, (max(8, x1), max(28, y1 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2, cv2.LINE_AA
    )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _letterbox(rgb, target_w, target_h):
    h, w = rgb.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), 245, dtype=np.uint8)
    x = (target_w - nw) // 2
    y = (target_h - nh) // 2
    canvas[y:y+nh, x:x+nw] = resized
    return canvas


def compare_cross_view(
    image1, image2, output_dir, weights="yolo11s.pt", confidence=0.05,
    class_filter="bottle", view1_index=0, view2_index=0,
):
    """Run YOLO on two images and compare manually selected corresponding boxes.

    The selected indices must refer to the same physical object, as checked by
    the user from the annotated detections. Index 0 is the large transparent
    bottle in the user's current YOLO11s outputs, but should be visually checked.
    """
    image1, image2 = Path(image1), Path(image2)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rgb1 = load_rgb_image(image1)
    rgb2 = load_rgb_image(image2)
    dets1 = detect_objects(rgb1, weights, confidence, class_filter)
    dets2 = detect_objects(rgb2, weights, confidence, class_filter)

    by_index1 = {int(d["index"]): d for d in dets1}
    by_index2 = {int(d["index"]): d for d in dets2}
    if view1_index not in by_index1:
        raise ValueError(
            f"View 1 detection index {view1_index} not found. "
            f"Available indices: {sorted(by_index1)}. Inspect detections first."
        )
    if view2_index not in by_index2:
        raise ValueError(
            f"View 2 detection index {view2_index} not found. "
            f"Available indices: {sorted(by_index2)}. Inspect detections first."
        )

    d1, d2 = by_index1[view1_index], by_index2[view2_index]
    if str(d1["class_name"]).lower() != str(d2["class_name"]).lower():
        raise ValueError(
            "Selected detections have different classes: "
            f"{d1['class_name']} vs {d2['class_name']}. "
            "Select corresponding detections of the same target."
        )

    m1 = _normalise_detection(d1, rgb1.shape[1], rgb1.shape[0])
    m2 = _normalise_detection(d2, rgb2.shape[1], rgb2.shape[0])
    conf_delta = m2["confidence"] - m1["confidence"]
    area_ratio = (
        m2["bbox_area_fraction"] / m1["bbox_area_fraction"]
        if m1["bbox_area_fraction"] > 0 else None
    )
    center_delta = [
        round(m2["bbox_center_normalised"][i] - m1["bbox_center_normalised"][i], 6)
        for i in range(2)
    ]

    annotated1 = _draw_selected(rgb1, d1, f"View 1 {d1['class_name']} {d1['confidence']:.2f}")
    annotated2 = _draw_selected(rgb2, d2, f"View 2 {d2['class_name']} {d2['confidence']:.2f}")
    panel_h = 900
    panel_w = 600
    panel1 = _letterbox(annotated1, panel_w, panel_h)
    panel2 = _letterbox(annotated2, panel_w, panel_h)
    comparison = np.concatenate([panel1, panel2], axis=1)
    comparison_path = output_dir / "cross_view_selected_target_comparison.jpg"
    cv2.imwrite(str(comparison_path), cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))

    report = {
        "experiment": "manual_two_view_rgb_detection_comparison",
        "model_weights": str(weights),
        "confidence_threshold": float(confidence),
        "class_filter": class_filter,
        "target_correspondence": {
            "method": "manual_detection_index_selection",
            "view_1_detection_index": int(view1_index),
            "view_2_detection_index": int(view2_index),
            "same_physical_instance_confirmed_by_algorithm": False,
            "note": (
                "The user must visually confirm that the selected boxes refer "
                "to the same physical object. YOLO class labels and 2D boxes "
                "alone do not establish instance identity."
            ),
        },
        "view_1": {
            "image": str(image1),
            "image_width": int(rgb1.shape[1]),
            "image_height": int(rgb1.shape[0]),
            "selected_detection": m1,
            "all_detections": dets1,
        },
        "view_2": {
            "image": str(image2),
            "image_width": int(rgb2.shape[1]),
            "image_height": int(rgb2.shape[0]),
            "selected_detection": m2,
            "all_detections": dets2,
        },
        "comparison": {
            "confidence_change_view2_minus_view1": round(conf_delta, 6),
            "confidence_relative_change_percent": (
                round((conf_delta / m1["confidence"]) * 100, 2)
                if m1["confidence"] > 0 else None
            ),
            "bbox_area_fraction_ratio_view2_over_view1": (
                round(area_ratio, 4) if area_ratio is not None else None
            ),
            "normalised_bbox_center_shift_xy": center_delta,
        },
        "interpretation_limits": [
            "This compares manually captured RGB images, not planner-selected viewpoints.",
            "YOLO confidence is not a calibrated probability or direct visibility measurement.",
            "Bounding-box area fraction is not visible surface area.",
            "Camera movement, depth, metric 3D position and travel distance are unknown.",
            "Do not combine these measurements with the synthetic benchmark.",
        ],
        "comparison_image": str(comparison_path),
    }
    report_path = output_dir / "cross_view_comparison.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report, comparison_path, report_path


def compare_detection_records(json1, json2, output_json):
    """Compare previously saved detection JSON files without rerunning YOLO.

    This helper is useful when detections were generated on another machine.
    It selects the largest bottle box in each view, but still labels the
    correspondence as a heuristic requiring human confirmation.
    """
    data1 = json.loads(Path(json1).read_text(encoding="utf-8"))
    data2 = json.loads(Path(json2).read_text(encoding="utf-8"))
    candidates1 = data1.get("detections", [])
    candidates2 = data2.get("detections", [])
    if not candidates1 or not candidates2:
        raise ValueError("Both detection JSON files must contain at least one detection.")
    d1 = max(candidates1, key=lambda d: d.get("bbox_area_px", 0))
    d2 = max(candidates2, key=lambda d: d.get("bbox_area_px", 0))
    report = {
        "method": "largest_bbox_per_view_heuristic",
        "view_1_selected": d1,
        "view_2_selected": d2,
        "same_instance_verified": False,
        "requires_visual_confirmation": True,
        "warning": "Largest-box matching is only a heuristic; it does not prove same-object identity.",
    }
    Path(output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
