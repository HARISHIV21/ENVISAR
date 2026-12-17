"""Deterministic synthetic indoor scene used by the prototype."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Box:
    name: str
    center: tuple
    size: tuple
    kind: str = "obstacle"
    feature_angle_deg: float | None = None

    @property
    def bounds(self):
        c = np.asarray(self.center, float)
        h = np.asarray(self.size, float) / 2
        return c - h, c + h

@dataclass
class Scene:
    target: Box
    obstacles: list
    start_xy: tuple = (-3.0, 0.0)
    target_class: str = "bin_with_handle"
    alternative_class: str = "plain_bin"
    feature: Box | None = None

def make_demo_scene():
    # Coordinates are (x, y, z); robot/camera moves in the x-z floor plane.
    target = Box("target_bin", (0.0, 0.65, 0.0), (1.15, 1.3, 0.85),
                 "target", feature_angle_deg=35.0)
    obstacles = [
        Box("left_pallet", (-0.45, 0.65, 1.05), (0.85, 1.3, 0.65)),
        Box("right_stack", (0.95, 0.55, -0.65), (0.75, 1.1, 0.8)),
        Box("side_crate", (-1.35, 0.5, -0.15), (0.55, 1.0, 0.75)),
    ]
    # A separate, axis-aligned handle volume attached to the target's +X face.
    # Its geometry is explicit so semantic visibility can be ray-tested.
    handle = Box("target_handle", (0.635, 0.98, 0.0), (0.12, 0.34, 0.26), "feature")
    return Scene(target, obstacles, feature=handle)

def ray_box_intersection(origin, direction, box, max_distance=20.0):
    """Return nearest positive ray distance to axis-aligned box, or None."""
    bmin, bmax = box.bounds
    # np.where evaluates both branches; use np.divide(where=...) to avoid
    # divide-by-zero warnings for rays parallel to a box slab.
    inv = np.full_like(direction, 1e12, dtype=float)
    np.divide(1.0, direction, out=inv, where=np.abs(direction) >= 1e-9)
    t1 = (bmin - origin) * inv
    t2 = (bmax - origin) * inv
    tmin = np.max(np.minimum(t1, t2))
    tmax = np.min(np.maximum(t1, t2))
    if tmax >= max(tmin, 0.0) and tmin <= max_distance:
        return max(tmin, 0.0)
    return None

def line_segment_intersects_box(p0, p1, box):
    d = p1 - p0
    tmin, tmax = 0.0, 1.0
    bmin, bmax = box.bounds
    for axis in range(3):
        if abs(d[axis]) < 1e-9:
            if p0[axis] < bmin[axis] or p0[axis] > bmax[axis]:
                return False
        else:
            t1 = (bmin[axis] - p0[axis]) / d[axis]
            t2 = (bmax[axis] - p0[axis]) / d[axis]
            lo, hi = min(t1, t2), max(t1, t2)
            tmin, tmax = max(tmin, lo), min(tmax, hi)
            if tmin > tmax:
                return False
    return True
