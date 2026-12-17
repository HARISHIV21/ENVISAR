"""Candidate viewpoint generation and approximate feasibility checks."""
from dataclasses import dataclass
import numpy as np
from src.simulation.scene import line_segment_intersects_box

@dataclass
class Candidate:
    x: float
    z: float
    yaw: float
    distance: float
    geometric_visibility: float = 0.0
    semantic_visibility: float = 0.0
    feasible: bool = True
    rejection_reason: str = ""

def generate_candidates(scene, camera_model, count=16, max_travel=3.0):
    start = np.asarray(scene.start_xy, float)
    target = np.asarray([scene.target.center[0], scene.target.center[2]], float)
    candidates = []
    # Candidate ring around target, with deterministic angular sampling.
    for angle in np.linspace(-np.pi, np.pi, count, endpoint=False):
        radius = 2.45
        xy = target + radius * np.array([np.cos(angle), np.sin(angle)])
        distance = float(np.linalg.norm(xy-start))
        yaw = float(np.arctan2(target[0]-xy[0], target[1]-xy[1]))
        c = Candidate(float(xy[0]), float(xy[1]), yaw, distance)
        if distance > max_travel:
            c.feasible, c.rejection_reason = False, "travel_budget"
        elif not (-4.2 <= xy[0] <= 4.2 and -3.8 <= xy[1] <= 3.8):
            c.feasible, c.rejection_reason = False, "workspace"
        else:
            p0 = np.array([start[0], 0.9, start[1]])
            p1 = np.array([xy[0], 0.9, xy[1]])
            for obs in scene.obstacles:
                if line_segment_intersects_box(p0, p1, obs):
                    c.feasible, c.rejection_reason = False, "blocked_path"
                    break
        candidates.append(c)
    return candidates

def camera_fov_contains_target(candidate, scene, camera_model):
    tx, tz = scene.target.center[0], scene.target.center[2]
    bearing = np.arctan2(tx-candidate.x, tz-candidate.z)
    delta = np.arctan2(np.sin(bearing-candidate.yaw), np.cos(bearing-candidate.yaw))
    return abs(delta) <= np.deg2rad(camera_model.horizontal_fov_deg / 2)
