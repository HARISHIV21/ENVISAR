import json
from src.physical.cross_view import compare_detection_records


def test_compare_detection_records_selects_largest_and_marks_unverified(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    out = tmp_path / "comparison.json"
    a.write_text(json.dumps({"detections": [
        {"class_name": "bottle", "confidence": 0.3, "bbox_area_px": 100, "bbox_xyxy": [0,0,10,10]},
        {"class_name": "bottle", "confidence": 0.4, "bbox_area_px": 900, "bbox_xyxy": [1,1,31,31]}
    ]}))
    b.write_text(json.dumps({"detections": [
        {"class_name": "bottle", "confidence": 0.8, "bbox_area_px": 1200, "bbox_xyxy": [2,2,42,32]}
    ]}))
    report = compare_detection_records(a, b, out)
    assert report["view_1_selected"]["bbox_area_px"] == 900
    assert report["view_2_selected"]["bbox_area_px"] == 1200
    assert report["same_instance_verified"] is False
    assert out.exists()
