"""Run YOLO bottle detection on two manually captured RGB views.

Example:
  python rgb_image_demo.py
  python rgb_image_demo.py --class-filter bottle --confidence 0.15
"""
from pathlib import Path
import argparse
from src.physical.rgb_detection import compare_two_rgb_views

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image1", default=str(ROOT / "images/real_rgb/view_1_initial.jpeg"))
    parser.add_argument("--image2", default=str(ROOT / "images/real_rgb/view_2_alternate.jpeg"))
    parser.add_argument("--output", default=str(ROOT / "results/real_rgb"))
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--confidence", type=float, default=0.20)
    parser.add_argument("--class-filter", default="bottle",
                        help="YOLO class name; use 'all' to keep all classes.")
    args = parser.parse_args()
    class_filter = None if args.class_filter.lower() == "all" else args.class_filter
    results = compare_two_rgb_views(
        args.image1, args.image2, args.output, args.weights,
        args.confidence, class_filter
    )
    for view_name, (detections, image_path, json_path) in results.items():
        print(f"\n{view_name}: {len(detections)} matching detections")
        for det in detections:
            print(
                f"  {det['class_name']} conf={det['confidence']:.3f} "
                f"bbox={det['bbox_xyxy']} area={det['bbox_area_px']} px"
            )
        print(f"  annotated: {image_path}")
        print(f"  data:      {json_path}")
    print("\nThese are manually captured RGB views. This script does not infer")
    print("depth, metric camera movement, or autonomous NBV selection.")


if __name__ == "__main__":
    main()
