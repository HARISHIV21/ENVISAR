"""Pinhole camera model and coordinate transforms."""
from dataclasses import dataclass
import numpy as np

@dataclass
class CameraModel:
    width: int = 640
    height: int = 480
    horizontal_fov_deg: float = 70.0
    max_depth_m: float = 8.0

    @property
    def fx(self):
        return (self.width / 2) / np.tan(np.deg2rad(self.horizontal_fov_deg / 2))

    @property
    def fy(self):
        return self.fx

    @property
    def cx(self):
        return (self.width - 1) / 2

    @property
    def cy(self):
        return (self.height - 1) / 2

    def project_depth_to_points(self, depth):
        """Project valid depth pixels to camera-frame XYZ points."""
        v, u = np.indices(depth.shape)
        z = depth.astype(float)
        valid = np.isfinite(z) & (z > 0) & (z <= self.max_depth_m)
        x = (u[valid] - self.cx) * z[valid] / self.fx
        y = (v[valid] - self.cy) * z[valid] / self.fy
        return np.column_stack((x, y, z[valid]))

def camera_to_world(points, position, yaw_rad):
    """Transform Nx3 camera points to a simple world frame (camera x-right, y-up, z-forward)."""
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    # World horizontal plane is X/Z; camera vertical is Y.
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
    return points @ rot.T + np.asarray(position, dtype=float)
