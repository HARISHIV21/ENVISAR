"""Run YOLO and compare a manually selected target across two RGB views.

Default detection index 0 corresponds to the large transparent bottle in the
current YOLO11s annotations supplied by the user. Visually verify this first.
"""
from pathlib import Path
import argparse
import json
from src.physical.cross_view import compare_cross_view

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image1", default=str(ROOT / "images/real_rgb/view_1_initial.jpeg"))
    parser.add_argument("--image2", default=str(ROOT / "images/real_rgb/view_2_alternate.jpeg"))
    parser.add_argument("--output", default=str(ROOT / "results/real_rgb"))
    parser.add_argument("--weights", default="yolo11s.pt")
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument("--class-filter", default="bottle")
    parser.add_argument("--view1-index", type=int, default=0)
    parser.add_argument("--view2-index", type=int, default=0)
    args = parser.parse_args()

    report, comparison_image, report_path = compare_cross_view(
        args.image1, args.image2, args.output, args.weights, args.confidence,
        args.class_filter, args.view1_index, args.view2_index
    )
    print("Selected target:", report["view_1"]["selected_detection"]["class_name"])
    print("View 1 confidence:", round(report["view_1"]["selected_detection"]["confidence"], 3))
    print("View 2 confidence:", round(report["view_2"]["selected_detection"]["confidence"], 3))
    print("Confidence change:", report["comparison"]["confidence_change_view2_minus_view1"])
    print("View 2/View 1 box-area fraction ratio:",
          report["comparison"]["bbox_area_fraction_ratio_view2_over_view1"])
    print("Comparison image:", comparison_image)
    print("JSON report:", report_path)
    print("\nNOTE: This uses manually selected matching detections. It does not")
    print("prove same-instance identity or infer depth/camera motion/automatic NBV.")


if __name__ == "__main__":
    main()
