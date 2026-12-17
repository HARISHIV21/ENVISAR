"""Metric RGB-D projection into camera and world coordinates."""
import numpy as np
from src.geometry.transforms import transform_points, validate_transform


def depth_to_point_cloud(depth_m, rgb, intrinsics, camera_to_world=None, mask=None, stride=2, max_depth_m=5.0):
    depth = np.asarray(depth_m, dtype=float)
    color = np.asarray(rgb)
    h, w = depth.shape
    fx, fy, cx, cy = (float(intrinsics[k]) for k in ('fx','fy','cx','cy'))
    if fx <= 0 or fy <= 0:
        raise ValueError('Focal lengths fx and fy must be positive.')
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0) & (z <= max_depth_m)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)[::stride, ::stride]
    x = (u-cx)*z/fx
    y = (v-cy)*z/fy
    points = np.column_stack((x[valid], y[valid], z[valid]))
    colors = color[::stride, ::stride][valid]
    if camera_to_world is not None and len(points):
        points = transform_points(points, validate_transform(camera_to_world, 'camera_to_world'))
    return points.astype(np.float32), colors.astype(np.uint8)
