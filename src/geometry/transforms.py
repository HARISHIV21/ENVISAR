"""Validated homogeneous transforms for camera, object and world frames.

Convention: column vectors, T_A_B maps coordinates expressed in frame B into A.
"""
import numpy as np


def validate_transform(T, name='transform', atol=1e-5):
    T = np.asarray(T, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError(f'{name} must be a finite 4x4 matrix')
    if not np.allclose(T[3], [0, 0, 0, 1], atol=atol):
        raise ValueError(f'{name} has an invalid homogeneous bottom row')
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or not np.isclose(np.linalg.det(R), 1.0, atol=1e-3):
        raise ValueError(f'{name} rotation must be orthonormal with determinant +1')
    return T


def invert_transform(T):
    T = validate_transform(T)
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4); out[:3, :3] = R.T; out[:3, 3] = -R.T @ t
    return out


def transform_points(points, T_A_B):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError('points must have shape Nx3')
    T = validate_transform(T_A_B)
    return p @ T[:3, :3].T + T[:3, 3]


def estimate_object_frame(points_world):
    """Estimate object origin and PCA axes; axes are geometric, not semantic."""
    p = np.asarray(points_world, dtype=float)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 10:
        raise ValueError('At least 10 valid target points are required to estimate object frame')
    centre = p.mean(axis=0)
    _, values, vectors = np.linalg.svd(p - centre, full_matrices=False)
    R_world_object = vectors.T
    if np.linalg.det(R_world_object) < 0:
        R_world_object[2] *= -1
    T = np.eye(4); T[:3, :3] = R_world_object; T[:3, 3] = centre
    return validate_transform(T), values
