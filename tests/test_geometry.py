import numpy as np
from src.geometry.camera import CameraModel

def test_depth_projection_returns_xyz():
    cam = CameraModel(width=64, height=48)
    depth = np.ones((48,64), dtype=np.float32)*2.0
    pts = cam.project_depth_to_points(depth)
    assert pts.shape == (48*64,3)
    assert np.allclose(pts[:,2],2.0)
