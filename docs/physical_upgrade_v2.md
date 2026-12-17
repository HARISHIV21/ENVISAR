# Physical upgrade v2: detection, frames, RGB-D, Spot adapter and evaluation

This is an incremental extension. `python main.py` remains the simulation baseline.

## 1. Real instance segmentation (optional)

The physical pipeline can use Ultralytics YOLO instance segmentation when you provide a segmentation checkpoint trained to recognize your container classes:

```bash
pip install -r requirements-vision.txt
python physical_main.py --session data/physical_session --detector-weights models/container-seg.pt --detector-class bin
```

The checkpoint is not bundled and is never downloaded automatically. A generic pretrained detector is not guaranteed to recognize industrial containers or their handles. Handle masks should remain annotated unless you train a handle-specific segmentation model. Without `--detector-weights`, the pipeline uses the supplied `target_mask.png` masks.

## 2. Camera, object and world frames

All transforms use homogeneous matrices with the convention `T_A_B` maps points from frame B into frame A. `camera.json` must include `camera_to_world`, a 4x4 rigid transform with translation in metres and a right-handed orthonormal rotation. The loader rejects malformed matrices. `pose_source` should be one of `arkit`, `app_export`, `calibrated`, `measured`, `manual_estimate`, or `unspecified`.

The pipeline projects depth pixels into camera XYZ using depth-image intrinsics, transforms them into world XYZ, and estimates a PCA object frame from target points. PCA axes describe geometry and may flip/sign-swap between captures; they are not semantic object axes. For robust cross-view comparison, use a common world frame and calibrated camera poses from ARKit/app export or a surveyed calibration procedure. An identity matrix or hand-estimated pose is not accurate registration.

## 3. iPhone/iPad LiDAR RGB-D

Export aligned RGB and metric depth from the LiDAR capture app. Use original depth, not a colourized preview. RGB and depth dimensions must match. Supply intrinsics for the depth image resolution. Supported depth formats: single-channel PNG/TIFF, `.npy` (metres by default), or raw float32 `.bin` with `depth_shape` metadata. For 16-bit millimetre PNG, set `depth_scale` to `0.001`.

Required per-view files:

```text
data/physical_session/view_00/rgb.png
 data/physical_session/view_00/depth.png
 data/physical_session/view_00/camera.json
```

Optional: `target_mask.png`, `handle_mask.png`. `camera.json` also supports `observed_label`, `ground_truth_label`, and `strategy` for evaluation. Example:

```json
{
  "depth_scale": 0.001,
  "intrinsics": {"fx": 580, "fy": 580, "cx": 320, "cy": 240},
  "camera_to_world": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
  "pose_source": "manual_estimate",
  "pose_note": "Replace with ARKit/app-exported pose before reporting metric travel",
  "observed_label": "bin_loop_handle",
  "ground_truth_label": "bin_loop_handle",
  "strategy": "semantic"
}
```

The matrix above is only a format example, not calibration data. Replace all intrinsics and pose values with values from the actual capture.

## 4. Spot SDK adapter (guarded)

Install the Boston Dynamics SDK version compatible with the robot:

```bash
pip install -r requirements-spot.txt
```

Dry-run (no robot command):

```bash
python physical_main.py --session data/physical_session --spot-step 0.2 0.0 0.0
```

Actual command requires explicit opt-in and credentials supplied as environment variables (`SPOT_HOSTNAME`, `BOSDYN_CLIENT_USERNAME`, `BOSDYN_CLIENT_PASSWORD`):

```bash
python physical_main.py --session data/physical_session --spot-step 0.2 0.0 0.0 --execute-spot
```

This sends one body-relative step, not a complete Spot autonomy/GraphNav planner. Only execute on an authorized robot in a clear test area with an operator supervising, approved speed/limits and emergency stop available. SDK/API compatibility must be confirmed against the robot software version. Do not execute based solely on a generated viewpoint score.

## 5. Physical evaluation

Each capture's `strategy`, `observed_label`, `ground_truth_label`, and camera pose feed `results/physical/physical_evaluation.csv` and `summary.json`. The evaluation reports correct, incorrect and unresolved captured observations and accuracy among labelled captures. Travel distance is the translation difference from the initial camera pose; it is only meaningful when poses share a calibrated world frame.

The code ranks only viewpoints that were actually captured. It does not claim to evaluate an uncaptured hypothetical view. To compare fixed, predefined, geometric and semantic strategies fairly, perform repeated trials from the same initial scene, capture the selected view for each strategy, record the strategy in metadata, and include ground truth labels. Keep simulation and physical results in separate reports.
