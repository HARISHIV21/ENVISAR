# Software-only workflow (no robot or depth camera required)

This project can be developed and evaluated without owning a Spot robot, RGB-D camera, or LiDAR device. Keep the two evidence tracks separate:

1. **Synthetic simulation:** run `python main.py`. This validates the NBV planner, visibility model, simulated reachability and decision logic. It is not real sensor or robot evidence.
2. **Recorded RGB-D data:** use a public dataset or a prepared RGB-D capture session. This tests depth projection and measured-view analysis on recorded observations. It does not test physical robot navigation.

## Dataset choices

- **NYU Depth V2:** indoor RGB-D imagery with aligned depth and semantic annotations. It is a reasonable starting point for indoor RGB-D processing. It does not by itself provide the exact handle-specific labels or a complete set of robot candidate viewpoints required by this project.
  - Official page: https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html
- **ScanNet:** RGB-D sequences, camera poses, reconstructed surfaces and instance-level semantic annotations. Access requires accepting the dataset terms and requesting the data. This is the stronger option when camera trajectories and 3D scene context matter.
  - Official page: https://www.scan-net.org/
- **ARKitScenes:** real indoor RGB-D/LiDAR data captured using supported iPad Pro devices. Use only if its data format and access terms suit the experiment; no Apple hardware is needed to process downloaded recordings.

Dataset licensing and access conditions must be followed. Do not redistribute dataset files in this repository.

## Convert a dataset sequence into this project's session format

The current measured-view loader expects one directory per view:

```text
data/recorded_session/
  view_00/
    rgb.png
    depth.npy
    camera.json
    target_mask.png       # optional, recommended
    handle_mask.png       # optional, required for meaningful handle score
  view_01/
    rgb.png
    depth.npy
    camera.json
    target_mask.png
    handle_mask.png
```

`depth.npy` must contain metric depth in metres. `camera.json` must contain depth-image intrinsics in pixels and a camera-to-world transform:

```json
{
  "intrinsics": {"fx": 580.0, "fy": 580.0, "cx": 319.5, "cy": 239.5},
  "camera_to_world": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
  "pose_source": "calibrated",
  "pose_note": "Replace example values with dataset calibration and pose.",
  "observed_label": "bin_with_handle",
  "ground_truth_label": "bin_with_handle",
  "strategy": "semantic"
}
```

The values above are format examples only, not calibration values for a particular dataset. Never use an identity pose for all views unless that is genuinely correct: travel distances and world point clouds depend on valid poses. RGB and depth must be aligned and have the same dimensions. Masks must align with the depth image.

Run the existing measured-view analysis after preparing at least two views:

```bash
python physical_main.py --session data/recorded_session --output results/recorded_session
```

The script ranks **captured** views by measured target and handle depth coverage. It does not generate unseen candidate images or predict visibility at a view that was never captured. A missing handle mask produces a zero handle-coverage score; therefore, create handle masks consistently before making semantic-NBV claims. Manual labels are not an independent detector evaluation.

## Recommended evaluation design

For a fair comparison, use the same initial observation and candidate-view set for both strategies. Record: target depth coverage, handle depth coverage, travel distance from the initial pose, final verification decision, and whether the decision agrees with the dataset ground truth. Report the number of views and objects, missing/invalid depth rate, mask-generation method, pose source, and any excluded samples.

A dataset with no handle annotations cannot directly validate handle visibility. In that case, report it as a general RGB-D pipeline test, and retain the controlled synthetic scene for the handle-specific NBV comparison. Do not combine synthetic and recorded-data metrics into one headline score.
