from src.simulation.scene import make_demo_scene
from src.geometry.camera import CameraModel
from src.planning.candidates import generate_candidates
from src.planning.scoring import score_candidates, choose_view

def test_candidates_and_planners():
    scene=make_demo_scene(); cam=CameraModel()
    candidates=generate_candidates(scene,cam,count=16,max_travel=5.0)
    score_candidates(candidates,scene,cam)
    assert len(candidates)==16
    assert choose_view(candidates,"geometric") is not None
    assert choose_view(candidates,"semantic") is not None



def test_semantic_visibility_uses_3d_handle_geometry_and_occlusion():
    import numpy as np
    from src.perception.rgbd import estimate_feature_visibility
    scene = make_demo_scene()
    cam = CameraModel()
    # View from the handle side: the feature should be visible.
    x, z = 2.0, 0.0
    yaw = float(np.arctan2(scene.feature.center[0] - x,
                           scene.feature.center[2] - z))
    visible = estimate_feature_visibility(scene, (x, z), yaw, cam)
    assert visible > 0.5

    # From the opposite side the target body occludes the attached handle.
    x, z = -2.0, 0.0
    yaw = float(np.arctan2(scene.feature.center[0] - x,
                           scene.feature.center[2] - z))
    occluded = estimate_feature_visibility(scene, (x, z), yaw, cam)
    assert occluded < visible
    assert 0.0 <= occluded <= 1.0


def test_feature_visibility_respects_camera_fov_and_sampling_resolution():
    import numpy as np
    from src.perception.rgbd import estimate_feature_visibility, feature_visibility_samples
    scene = make_demo_scene()
    cam = CameraModel()
    x, z = 2.0, 0.0
    yaw = float(np.arctan2(scene.feature.center[0] - x,
                           scene.feature.center[2] - z))
    coarse = estimate_feature_visibility(scene, (x, z), yaw, cam, samples_per_axis=3)
    fine = estimate_feature_visibility(scene, (x, z), yaw, cam, samples_per_axis=7)
    assert 0.0 <= coarse <= 1.0
    assert 0.0 <= fine <= 1.0
    assert abs(fine - coarse) < 0.5

    points, in_fov, visible = feature_visibility_samples(
        scene, (x, z), yaw + np.pi, cam, samples_per_axis=5)
    assert len(points) > 0
    assert not np.any(in_fov)
    assert not np.any(visible)
