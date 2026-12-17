"""Combined demonstration: real RGB detection plus synthetic distance-aware NBV.

The two tracks are intentionally kept separate: an RGB-only detection does not
supply metric depth or camera pose, so it cannot directly drive 3D viewpoints.
"""
from pathlib import Path
import argparse
import json

from src.physical.rgb_detection import process_view
from src.simulation.scene import make_demo_scene
from src.geometry.camera import CameraModel
from src.planning.candidates import generate_candidates
from src.planning.scoring import score_candidates, rank_candidates, candidate_score

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=str(ROOT / "images/real_rgb/view_1_initial.jpeg"))
    parser.add_argument("--output", default=str(ROOT / "results/integrated_demo"))
    parser.add_argument("--weights", default="yolo11s.pt")
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument("--class-filter", default="bottle")
    parser.add_argument("--travel-weight", type=float, default=0.12)
    parser.add_argument("--max-travel", type=float, default=4.8)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # Track A: process a user-supplied real RGB image.
    detections, annotated_path, detection_json = process_view(
        args.image, output / "rgb_detection", args.weights,
        args.confidence, None if args.class_filter.lower() == "all" else args.class_filter
    )

    # Track B: run the existing 3D synthetic planner and expose each cost term.
    # This is deliberately not presented as 3D localisation from the RGB image.
    scene = make_demo_scene()
    camera = CameraModel()
    candidates = generate_candidates(scene, camera, count=24, max_travel=args.max_travel)
    score_candidates(candidates, scene, camera)

    rankings = {}
    for strategy in ("geometric", "semantic"):
        ranked = rank_candidates(candidates, strategy, args.travel_weight)
        rankings[strategy] = [
            {
                "rank": i + 1,
                "position_xz_m": [round(c.x, 3), round(c.z, 3)],
                "travel_distance_m": round(c.distance, 3),
                "visibility_benefit": round(
                    c.geometric_visibility if strategy == "geometric"
                    else c.semantic_visibility, 4
                ),
                "distance_penalty": round(args.travel_weight * c.distance, 4),
                "final_score": round(candidate_score(c, strategy, args.travel_weight), 4),
            }
            for i, c in enumerate(ranked)
        ]

    report = {
        "scope": {
            "rgb_track": "Real RGB image processed by OpenCV and YOLO; 2D detections only.",
            "planning_track": "Existing synthetic 3D scene; candidate positions, visibility and travel cost are simulated.",
            "integration_boundary": (
                "The RGB detection is not converted into metric 3D coordinates. "
                "A calibrated RGB-D/depth source and camera pose are required for that connection."
            ),
        },
        "input_image": str(Path(args.image)),
        "detection_count": len(detections),
        "annotated_image": str(annotated_path),
        "detection_json": str(detection_json),
        "planner": {
            "travel_weight": args.travel_weight,
            "max_travel_m": args.max_travel,
            "feasible_candidate_count": sum(c.feasible for c in candidates),
            "candidate_count": len(candidates),
            "rankings": rankings,
        },
    }
    report_path = output / "integrated_demo_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nREAL RGB PERCEPTION")
    print(f"Image: {args.image}")
    print(f"Detections: {len(detections)}")
    for det in detections:
        print(f"  {det['class_name']} confidence={det['confidence']:.3f} bbox={det['bbox_xyxy']}")
    print(f"Annotated image: {annotated_path}")

    print("\nSYNTHETIC DISTANCE-AWARE NBV PLANNING")
    print(f"Feasible candidates: {sum(c.feasible for c in candidates)}/{len(candidates)}")
    for strategy, rows in rankings.items():
        print(f"\n{strategy.upper()} ranking (top 5)")
        for row in rows[:5]:
            print(
                f"  #{row['rank']}: position={row['position_xz_m']} m, "
                f"visibility={row['visibility_benefit']:.3f}, "
                f"distance={row['travel_distance_m']:.2f} m, "
                f"score={row['final_score']:.3f}"
            )
    print(f"\nReport: {report_path}")
    print("\nIMPORTANT: RGB detection and synthetic planning are separate evidence tracks.")
    print("Use calibrated RGB-D and camera poses before claiming real-image-driven 3D NBV.")


if __name__ == "__main__":
    main()
