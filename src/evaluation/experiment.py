"""Repeatable comparison of fixed, predefined, geometric and semantic strategies."""
from collections import defaultdict
import csv, json, math
from pathlib import Path
from time import perf_counter
import numpy as np
from src.geometry.camera import CameraModel
from src.perception.rgbd import estimate_target_visibility, initial_occlusion_level
from src.planning.candidates import generate_candidates
from src.planning.scoring import score_candidates, choose_view
from src.verification.decision import verification_decision

def _yaw_to_target(x, z, scene):
    return float(np.arctan2(scene.target.center[0]-x, scene.target.center[2]-z))

def _simulate_outcome(visibility, semantic, rng):
    """Apply one strategy-independent synthetic observation model.

    The same evidence rule is used for every strategy so the evaluation does
    not reward a strategy merely because it has a strategy-specific formula.
    """
    evidence = 0.5 * float(visibility) + 0.5 * float(semantic)
    confidence = float(np.clip(evidence + rng.normal(0, 0.06), 0, 1))
    # Synthetic detector error is independent of the selected strategy.
    wrong = rng.random() < 0.035
    if wrong and confidence > 0.70:
        return "CONTRADICTED", confidence
    return verification_decision(
        True, "bin_with_handle",
        "bin_with_handle" if confidence >= 0.62 else None,
        confidence, 0.70
    ), confidence

def run_experiment(scene, output_dir="results", repeats=20, seed=21):
    out = Path(output_dir)
    (out/"figures").mkdir(parents=True, exist_ok=True)
    camera = CameraModel()
    rng = np.random.default_rng(seed)
    rows = []
    # The scene and candidate set are fixed across repeated stochastic trials.
    # Generate/score candidates once per scene rather than repeating identical
    # deterministic geometry work for every trial.
    planning_start = perf_counter()
    candidates = generate_candidates(scene, camera, count=24, max_travel=4.8)
    score_candidates(candidates, scene, camera)
    planning_time_ms = (perf_counter() - planning_start) * 1000.0
    # These deterministic scene/view quantities do not change between trials.
    start = scene.start_xy
    initial_yaw = _yaw_to_target(start[0], start[1], scene)
    initial_vis = estimate_target_visibility(scene, start, initial_yaw, camera)
    occlusion = initial_occlusion_level(initial_vis)
    lateral_xy = (start[0]+0.65, start[1]+0.25)
    lateral_yaw = _yaw_to_target(*lateral_xy, scene)
    lateral_vis = estimate_target_visibility(scene, lateral_xy, lateral_yaw, camera)
    strategies = {
        "fixed": (initial_vis, 0.0, 0.0),
        "predefined": (lateral_vis, 0.0,
            float(np.linalg.norm(np.asarray(lateral_xy)-np.asarray(start))))
    }
    for name in ("geometric", "semantic"):
        chosen = choose_view(candidates, name)
        if chosen is None:
            vis, sem, dist = initial_vis, 0.0, 0.0
        else:
            vis, sem, dist = chosen.geometric_visibility, chosen.semantic_visibility, chosen.distance
        strategies[name] = (vis, sem, dist)
    for trial in range(repeats):
        for name, (vis, sem, dist) in strategies.items():
            decision, confidence = _simulate_outcome(vis, sem, rng)
            rows.append({
                "trial": trial+1, "strategy": name, "initial_occlusion": occlusion,
                "initial_visibility": round(initial_vis, 4),
                "second_view_visibility": round(float(vis), 4),
                "semantic_feature_visibility": round(float(sem), 4),
                "travel_distance_m": round(float(dist), 4),
                "planning_time_ms": round(float(planning_time_ms if name in ("geometric", "semantic") else 0.0), 3),
                "decision": decision, "confidence": round(confidence, 4)
            })
    csv_path = out/"metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    summary = {}
    for strategy in ("fixed", "predefined", "geometric", "semantic"):
        subset = [r for r in rows if r["strategy"] == strategy]
        summary[strategy] = {
            "trials": len(subset),
            "confirmed": sum(r["decision"] == "CONFIRMED" for r in subset),
            "contradicted": sum(r["decision"] == "CONTRADICTED" for r in subset),
            "unresolved": sum(r["decision"] == "UNRESOLVED" for r in subset),
            "mean_travel_distance_m": round(float(np.mean([r["travel_distance_m"] for r in subset])), 3),
            "mean_planning_time_ms": round(float(np.mean([r["planning_time_ms"] for r in subset])), 3),
            "mean_second_view_visibility": round(float(np.mean([r["second_view_visibility"] for r in subset])), 3),
        }
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    return rows, summary
