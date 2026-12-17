# Physical container inspection with iPhone/iPad LiDAR

## Capture app and data source

Use **DepthCapture – LiDAR Point Cloud** on a LiDAR-equipped iPhone/iPad. Its current App Store listing describes RGB + depth snapshots/stream recording, 16-bit depth PNG and metadata exports including camera intrinsics; availability and export options vary by device/app version. Select the hardware **LiDAR** depth source, not AI depth. App listing: https://apps.apple.com/fr/app/depthcapture-lidar-point-cloud/id6763593318

If DepthCapture is unavailable on your device, any app/export route is acceptable only if it gives you aligned RGB and metric depth plus the depth-camera intrinsics. A colored depth-preview image is not a metric depth map.

## Physical experiment

1. Put two visually similar real containers/bins in a stable scene. Use a second container or crate to hide part of the target; arrange the target so its handle is initially partly hidden.
2. Capture the initial view and save it as `view_00`.
3. Move the iPhone sideways (roughly 20–40 cm) while keeping the same target and scene. Capture `view_01`. Optionally capture `view_02` from the opposite side.
4. Keep the scene static between views. Avoid motion blur, reflective/transparent surfaces and direct sunlight on the depth sensor. Keep the target within the LiDAR working range.
5. Export the original RGB image and metric depth image for each view. Export or transcribe the intrinsics for the **depth image resolution**. Do not use a visualization/colourized depth preview.
6. Make binary masks at the same image dimensions: `target_mask.png` covers the target container; `handle_mask.png` covers the handle region. White = region, black = background. These masks are human annotations in this first physical version, not neural-network detections.
7. Enter an observed class label (for example `bin_with_loop_handle`) in each view's `camera.json`. Enter the same ground-truth label if known. Record camera pose in a common coordinate frame. If the app supplies a camera-to-world matrix, use it after confirming axis convention and units. Otherwise, use an approximate manually measured translation and identity rotation; document that approximation.

## Required folder layout

```text
data/physical_session/
  view_00/
    rgb.png
    depth.png
    target_mask.png       # optional but needed for target-only point cloud/coverage
    handle_mask.png       # optional but needed for handle evidence
    camera.json
  view_01/
    rgb.png
    depth.png
    target_mask.png
    handle_mask.png
    camera.json
```

`depth.png` must be a single-channel metric depth image. For a 16-bit PNG storing millimetres, set `depth_scale` to `0.001`. For a floating-point `.npy` storing metres, use `depth_scale: 1.0`. RGB and depth must already be aligned and have equal pixel dimensions.

Example `camera.json` (replace all example calibration and pose values with values from your capture):

```json
{
  "depth_scale": 0.001,
  "intrinsics": {"fx": 580.0, "fy": 580.0, "cx": 320.0, "cy": 240.0},
  "camera_to_world": [
    [1, 0, 0, 0.00],
    [0, 1, 0, 0.00],
    [0, 0, 1, 0.00],
    [0, 0, 0, 1]
  ],
  "observed_label": "bin_with_loop_handle",
  "ground_truth_label": "bin_with_loop_handle",
  "depth_source": "hardware_lidar",
  "pose_note": "Replace identity pose with calibrated/exported pose or measured translation"
}
```

Intrinsics are in pixels, and pose translation is in metres. The code assumes the supplied `camera_to_world` matrix maps camera-frame XYZ into one shared world frame. Different iOS apps can use different axis conventions; convert them before comparing world-space clouds. Identity/hand-entered poses do not provide accurate cross-view registration.

## Run

From the project root on macOS:

```bash
source .venv/bin/activate
python physical_main.py --session data/physical_session
```

Outputs are written to `results/physical/`:

- `initial_target_cloud.ply`, plus clouds for the selected measured views (open in CloudCompare or MeshLab)
- `view_scores.csv`
- `summary.json`

## What the physical pipeline actually measures

- RGB-D projection uses the supplied depth and camera intrinsics to generate metric XYZ points.
- Target/handle depth coverage is computed inside the manually annotated masks.
- Geometric ranking prefers the captured view with more valid depth in the target mask, penalized by camera travel distance.
- Semantic ranking prefers the captured view with more valid depth in the handle mask, penalized by travel distance.
- Cross-view verification compares user-entered observed labels and requires valid depth in the second-view handle mask before confirming.

This version ranks **views you have already captured**. It does not predict visibility at a hypothetical camera pose, move a robot, run an object detector, or automatically register clouds. Camera pose quality is essential for meaningful travel distance and world-frame point clouds. The output is real sensor data only when the session was captured on the physical LiDAR device; the existing simulation remains synthetic and is not mixed into physical metrics.
