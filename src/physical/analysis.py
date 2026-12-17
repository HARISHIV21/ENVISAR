"""Measured-view scoring and cross-view verification for manually captured scenes.

This ranks views that were actually captured; it does not pretend to predict
unseen geometry or command a robot to move.
"""
import numpy as np
from src.physical.pointcloud import depth_to_point_cloud
from src.geometry.transforms import estimate_object_frame, invert_transform, transform_points


def analyse_view(frame, stride=3):
    valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
    target = frame.target_mask
    handle = frame.handle_mask
    target_fraction = float(np.count_nonzero(valid & target) / max(np.count_nonzero(target), 1)) if target is not None else float(np.count_nonzero(valid)/valid.size)
    handle_fraction = float(np.count_nonzero(valid & handle) / max(np.count_nonzero(handle), 1)) if handle is not None else 0.0
    points, colors = depth_to_point_cloud(frame.depth_m, frame.rgb, frame.intrinsics,
                                          frame.pose, mask=target, stride=stride)
    object_frame = None
    if target is not None and len(points) >= 10:
        T_world_object, eigenvalues = estimate_object_frame(points)
        points_object = transform_points(points, invert_transform(T_world_object))
        object_frame = {'T_world_object': T_world_object.tolist(), 'principal_spreads': eigenvalues.tolist(),
                        'object_frame_point_count': int(len(points_object))}
    return {'view': frame.name, 'valid_depth_fraction': float(valid.mean()),
            'target_depth_coverage': target_fraction, 'handle_depth_coverage': handle_fraction,
            'point_count': int(len(points)), 'points_world': points, 'colors': colors,
            'position': frame.pose[:3,3].copy(), 'label': frame.metadata.get('observed_label'),
            'ground_truth': frame.metadata.get('ground_truth_label'),
            'pose_source': frame.metadata.get('pose_source', 'unspecified'),
            'pose_note': frame.metadata.get('pose_note', ''), 'object_frame': object_frame,
            'point_cloud_scope': 'target_mask' if target is not None else 'full_rgbd_frame_no_target_mask'}


def rank_measured_views(initial, candidates, travel_weight=0.15):
    """Return geometric and semantic rankings over supplied, real captures."""
    base = analyse_view(initial)
    rows = []
    for frame in candidates:
        a = analyse_view(frame)
        distance = float(np.linalg.norm(a['position'] - base['position']))
        a['travel_distance_m'] = distance
        a['geometric_score'] = a['target_depth_coverage'] - travel_weight*distance
        a['semantic_score'] = a['handle_depth_coverage'] - travel_weight*distance
        rows.append(a)
    return {
        'initial': base,
        'geometric_best': max(rows, key=lambda x:x['geometric_score']) if rows else None,
        'semantic_best': max(rows, key=lambda x:x['semantic_score']) if rows else None,
        'candidates': rows,
    }


def verify_cross_view(initial, second, min_handle_coverage=0.15):
    """Conservative decision using human-entered labels and measured handle depth."""
    a, b = analyse_view(initial), analyse_view(second)
    if not a['label'] or not b['label']:
        decision = 'UNRESOLVED'
        reason = 'Add observed_label to both camera.json files to compare classifications.'
    elif a['label'] == b['label']:
        if b['handle_depth_coverage'] >= min_handle_coverage:
            decision, reason = 'CONFIRMED', 'Same label in both views and handle region has valid depth.'
        else:
            decision, reason = 'UNRESOLVED', 'Labels agree, but the second view does not provide enough measured handle depth.'
    else:
        decision, reason = 'CONTRADICTED', 'The observed class labels differ between views.'
    return {'decision': decision, 'reason': reason, 'initial_label': a['label'],
            'second_label': b['label'], 'second_handle_depth_coverage': b['handle_depth_coverage']}
