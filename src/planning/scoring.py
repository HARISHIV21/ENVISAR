"""Geometric and semantic next-best-view scoring."""
import numpy as np
from src.perception.rgbd import estimate_target_visibility, estimate_feature_visibility
from src.planning.candidates import camera_fov_contains_target

def discriminative_feature_visibility(candidate, scene, camera_model=None):
    """Return ray-tested visibility of the explicit 3D discriminative feature."""
    if camera_model is None:
        raise ValueError("camera_model is required for 3D feature visibility")
    return estimate_feature_visibility(scene, (candidate.x, candidate.z),
                                       candidate.yaw, camera_model)

def score_candidates(candidates, scene, camera_model, travel_weight=0.12):
    for c in candidates:
        if not c.feasible or not camera_fov_contains_target(c, scene, camera_model):
            c.feasible = False
            if not c.rejection_reason:
                c.rejection_reason = "target_outside_fov"
            continue
        c.geometric_visibility = estimate_target_visibility(
            scene, (c.x, c.z), c.yaw, camera_model)
        c.semantic_visibility = discriminative_feature_visibility(c, scene, camera_model)
    return candidates

def candidate_score(candidate, strategy="geometric", travel_weight=0.12):
    """Return visibility benefit minus movement-distance penalty."""
    if strategy == "geometric":
        visibility = candidate.geometric_visibility
    elif strategy == "semantic":
        visibility = candidate.semantic_visibility
    else:
        raise ValueError("strategy must be 'geometric' or 'semantic'")
    return float(visibility - travel_weight * candidate.distance)


def rank_candidates(candidates, strategy="geometric", travel_weight=0.12):
    """Return feasible candidates sorted by descending NBV score."""
    valid = [c for c in candidates if c.feasible]
    return sorted(valid, key=lambda c: candidate_score(c, strategy, travel_weight),
                  reverse=True)


def choose_view(candidates, strategy="geometric", travel_weight=0.12):
    ranked = rank_candidates(candidates, strategy, travel_weight)
    return ranked[0] if ranked else None
