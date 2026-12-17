# Real RGB-D dataset workflow (software-only)

## What this benchmark does

`dataset_benchmark.py` ranks **recorded camera views** from an RGB-D sequence. It uses the supplied calibrated depth, camera intrinsics, camera-to-world poses, and optional object/handle masks. It does not invent unseen camera poses, synthesize new observations, or claim that a robot physically moved.

For this CESI topic, use ScanNet as the preferred real-data source because its RGB-D sequences include camera poses and instance-level semantic annotations. Access is subject to the ScanNet terms of use and its data agreement. See https://www.scan-net.org/.

NYU Depth V2 is useful for indoor RGB-D/depth processing, but individual labeled RGB-depth pairs do not by themselves provide a robot trajectory of candidate viewpoints. Do not treat unrelated still images as sequential viewpoints.

## Required exported session format

Export a ScanNet sequence (or another RGB-D sequence with calibrated poses) into this layout:

```text
my_rgbd_session/
  view_00/
    rgb.png
    depth.png              # or depth.npy; depth in metres, or set depth_scale
    camera.json
    target_mask.png        # optional but needed for object-specific geometric coverage
    handle_mask.png        # required for meaningful handle-specific semantic scoring
  view_01/
    ...
  view_02/
    ...
```

Each `camera.json` must contain:

```json
{
  "intrinsics": {"fx": 580.0, "fy": 580.0, "cx": 319.5, "cy": 239.5},
  "camera_to_world": [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
  ],
  "depth_scale": 0.001,
  "pose_source": "calibrated",
  "observed_label": "bin_with_handle",
  "ground_truth_label": "bin_with_handle"
}
```

Replace the example intrinsics, pose, scale and labels with the values from the actual exported sequence. The example is a schema illustration, not dataset calibration data. The camera pose must be the camera-to-world transform for that frame. Align RGB and depth before importing them. Masks must be binary images aligned to the depth image.

## Run the real RGB-D recorded-view benchmark

```bash
python dataset_benchmark.py /path/to/my_rgbd_session --output results/real_rgbd
```

Outputs:

- `rgbd_contact_sheet.png`: actual RGB frames and their depth maps.
- `recorded_view_ranking.png`: geometric and semantic scores for the same recorded candidate views.
- `recorded_view_scores.csv`: per-view coverage, travel and score values.
- `summary.json`: data provenance and mask availability.

Important interpretation:

- Without `target_mask.png`, the geometric score uses valid-depth fraction as a coarse fallback, not object-specific visibility.
- Without `handle_mask.png`, handle visibility is zero and semantic NBV scores are not scientifically meaningful. Create a consistent handle mask for every frame before comparing semantic scores.
- These are recorded-view rankings. A true next-best-view experiment over a real dataset needs calibrated sequential frames and a defensible target/feature annotation protocol. It is not a physical robot experiment.

## Dataset provenance

ScanNet is an RGB-D video dataset with camera poses, surface reconstructions and instance-level semantic segmentations. Its official website describes access through a data agreement. Cite the ScanNet paper (Dai et al., CVPR 2017) in any report using it.

NYU Depth V2 contains indoor RGB-D data and is useful for depth/scene processing. It should only be used as a viewpoint sequence when the chosen release provides the temporal ordering and camera poses needed by the experiment.
