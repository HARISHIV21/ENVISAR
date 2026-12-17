"""Synthetic depth rendering and RGB-D-style point-cloud generation."""
import numpy as np
from src.simulation.scene import ray_box_intersection

def render_depth(scene, camera_xy, yaw_rad, camera_model, target_visible=True):
    """Render a low-resolution synthetic depth map using ray-box intersections."""
    h, w = camera_model.height, camera_model.width
    # Lower resolution keeps the demo fast; calibrated projection still uses full camera dimensions.
    sh, sw = 120, 160
    depth = np.zeros((sh, sw), dtype=np.float32)
    origin = np.array([camera_xy[0], 0.9, camera_xy[1]], dtype=float)
    hfov = np.deg2rad(camera_model.horizontal_fov_deg)
    vfov = hfov * h / w
    objects = list(scene.obstacles) + ([scene.target] if target_visible else [])
    if getattr(scene, "feature", None) is not None:
        objects.append(scene.feature)
    for iy in range(sh):
        pitch = ((sh / 2) - iy) / sh * vfov
        for ix in range(sw):
            yaw = yaw_rad + (ix / sw - 0.5) * hfov
            direction = np.array([np.sin(yaw) * np.cos(pitch),
                                  np.sin(pitch),
                                  np.cos(yaw) * np.cos(pitch)])
            hits = [ray_box_intersection(origin, direction, obj, camera_model.max_depth_m)
                    for obj in objects]
            hits = [v for v in hits if v is not None]
            if hits:
                depth[iy, ix] = min(hits)
    return depth

def estimate_target_visibility(scene, camera_xy, yaw_rad, camera_model, samples=180):
    """Estimate visible target surface fraction by ray sampling target face points."""
    target = scene.target
    center = np.asarray(target.center, float)
    sx, sy, sz = target.size
    points = []
    # Sample front/back and side faces at mid-height and several vertical levels.
    for y in np.linspace(center[1]-sy*0.42, center[1]+sy*0.42, 5):
        for x in np.linspace(center[0]-sx/2, center[0]+sx/2, 8):
            points.append([x, y, center[2]-sz/2])
            points.append([x, y, center[2]+sz/2])
        for z in np.linspace(center[2]-sz/2, center[2]+sz/2, 8):
            points.append([center[0]-sx/2, y, z])
            points.append([center[0]+sx/2, y, z])
    points = np.asarray(points, float)
    origin = np.array([camera_xy[0], 0.9, camera_xy[1]], float)
    yaw_to_target = np.arctan2(center[0]-origin[0], center[2]-origin[2])
    if abs(np.arctan2(np.sin(yaw_to_target-yaw_rad), np.cos(yaw_to_target-yaw_rad))) > np.deg2rad(camera_model.horizontal_fov_deg/2):
        return 0.0
    visible = 0
    for p in points:
        ray = p-origin
        dist = np.linalg.norm(ray)
        direction = ray / max(dist, 1e-9)
        blocked = False
        for obs in scene.obstacles:
            hit = ray_box_intersection(origin, direction, obs, dist)
            if hit is not None and hit < dist - 0.04:
                blocked = True
                break
        if not blocked:
            visible += 1
    return visible / len(points)

def feature_visibility_samples(scene, camera_xy, yaw_rad, camera_model, samples_per_axis=7):
    """Return handle surface samples and their FOV/occlusion classifications.

    The camera is modelled at 0.9 m height with zero pitch and a yaw about
    world Y. The handle is an axis-aligned box. A sample is visible only if it
    is inside the pinhole camera frustum and the segment to it is not blocked
    by the target body or any scene obstacle.

    Returns (points, in_fov, visible), where both masks align with points.
    """
    feature = getattr(scene, "feature", None)
    if feature is None:
        empty = np.empty((0, 3), dtype=float)
        mask = np.zeros(0, dtype=bool)
        return empty, mask, mask
    if samples_per_axis < 2:
        raise ValueError("samples_per_axis must be >= 2")

    bmin, bmax = feature.bounds
    axes = [np.linspace(bmin[i], bmax[i], samples_per_axis) for i in range(3)]
    points = []
    # Sample each pair of opposing faces. Duplicate edges are retained so the
    # sampling scheme is deterministic and easy to refine systematically.
    for a in axes[0]:
        for b in axes[1]:
            points.extend(([a, b, bmin[2]], [a, b, bmax[2]]))
    for a in axes[0]:
        for b in axes[2]:
            points.extend(([a, bmin[1], b], [a, bmax[1], b]))
    for a in axes[1]:
        for b in axes[2]:
            points.extend(([bmin[0], a, b], [bmax[0], a, b]))

    points = np.asarray(points, dtype=float)
    origin = np.array([camera_xy[0], 0.9, camera_xy[1]], dtype=float)
    hfov = np.deg2rad(camera_model.horizontal_fov_deg)
    vfov = 2.0 * np.arctan(np.tan(hfov / 2.0) * camera_model.height / camera_model.width)
    blockers = list(scene.obstacles) + [scene.target]
    in_fov = np.zeros(len(points), dtype=bool)
    visible = np.zeros(len(points), dtype=bool)

    for index, point in enumerate(points):
        ray = point - origin
        distance = float(np.linalg.norm(ray))
        if distance <= 1e-9 or distance > camera_model.max_depth_m:
            continue
        horizontal = float(np.arctan2(ray[0], ray[2]))
        vertical = float(np.arctan2(ray[1], np.hypot(ray[0], ray[2])))
        yaw_error = np.arctan2(np.sin(horizontal - yaw_rad), np.cos(horizontal - yaw_rad))
        if abs(yaw_error) > hfov / 2.0 or abs(vertical) > vfov / 2.0:
            continue
        in_fov[index] = True
        direction = ray / distance
        blocked = False
        for obj in blockers:
            hit = ray_box_intersection(origin, direction, obj, distance)
            if hit is not None and hit < distance - 0.015:
                blocked = True
                break
        visible[index] = not blocked
    return points, in_fov, visible


def estimate_feature_visibility(scene, camera_xy, yaw_rad, camera_model, samples_per_axis=7):
    """Estimate visible handle-surface fraction with 3D FOV and ray occlusion.

    The denominator is all sampled handle-surface points, so points outside
    the camera FOV or behind an occluder correctly count as not visible.
    """
    points, _in_fov, visible = feature_visibility_samples(
        scene, camera_xy, yaw_rad, camera_model, samples_per_axis=samples_per_axis)
    if len(points) == 0:
        return 0.0
    return float(np.count_nonzero(visible) / len(points))


def initial_occlusion_level(visibility):
    return "low" if visibility >= 0.65 else ("medium" if visibility >= 0.35 else "high")
