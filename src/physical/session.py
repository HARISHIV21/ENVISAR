"""Load portable RGB-D capture sessions exported from iPhone/iPad LiDAR apps.

Canonical session layout:
  session/view_00/{rgb.png, depth.png|depth.npy, camera.json,
                   target_mask.png, handle_mask.png}
Masks are optional. Depth must be metric (metres by default; set depth_scale in
camera.json for integer PNG/BIN encodings). See docs/iphone_lidar_workflow.md.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from PIL import Image
from src.geometry.transforms import validate_transform

@dataclass
class RGBDFrame:
    name: str
    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsics: dict
    pose: np.ndarray
    target_mask: np.ndarray | None
    handle_mask: np.ndarray | None
    metadata: dict


def _read_depth(path: Path, scale: float) -> np.ndarray:
    if path.suffix.lower() == '.npy':
        arr = np.load(path).astype(np.float32)
    elif path.suffix.lower() == '.bin':
        # Raw float32 depth is supported when shape is supplied in camera.json.
        arr = np.fromfile(path, dtype=np.float32)
    else:
        arr = np.asarray(Image.open(path)).astype(np.float32)
    return arr * scale


def _mask(path: Path, shape: tuple[int, int]) -> np.ndarray | None:
    if not path.exists():
        return None
    m = Image.open(path).convert('L')
    if m.size != (shape[1], shape[0]):
        m = m.resize((shape[1], shape[0]), Image.Resampling.NEAREST)
    return np.asarray(m) > 0


def load_frame(folder: str | Path) -> RGBDFrame:
    folder = Path(folder)
    meta_path = folder / 'camera.json'
    if not meta_path.exists():
        raise FileNotFoundError(f'Missing {meta_path}; see the iPhone LiDAR workflow guide.')
    meta = json.loads(meta_path.read_text())
    rgb_path = next((p for p in (folder/'rgb.png', folder/'rgb.jpg', folder/'color.png', folder/'color.jpg') if p.exists()), None)
    depth_path = next((p for p in (folder/'depth.npy', folder/'depth.png', folder/'depth.tiff', folder/'depth.tif', folder/'depth.bin') if p.exists()), None)
    if rgb_path is None or depth_path is None:
        raise FileNotFoundError(f'{folder} must contain rgb.(png|jpg) and depth.(npy|png|tif|bin).')
    rgb = np.asarray(Image.open(rgb_path).convert('RGB'))
    scale = float(meta.get('depth_scale', 1.0))
    depth = _read_depth(depth_path, scale)
    if depth.ndim == 1:
        shape = meta.get('depth_shape')
        if not shape or len(shape) != 2:
            raise ValueError('depth_shape [height, width] is required for raw .bin depth.')
        depth = depth.reshape(tuple(shape))
    if depth.ndim != 2:
        raise ValueError('Depth image must be a single-channel 2D array.')
    intr = meta.get('intrinsics', meta)
    required = ('fx', 'fy', 'cx', 'cy')
    if not all(k in intr for k in required):
        raise ValueError('camera.json must provide intrinsics fx, fy, cx, cy in pixel units.')
    if depth.shape != rgb.shape[:2]:
        # RGB and depth can differ in resolution; intrinsics are explicitly depth-image intrinsics.
        raise ValueError('RGB and depth dimensions must match. Export aligned RGB/depth or resize before import.')
    if 'camera_to_world' not in meta:
        raise ValueError(f'{meta_path} must explicitly provide camera_to_world; do not silently assume identity.')
    pose = validate_transform(meta['camera_to_world'], 'camera_to_world')
    pose_source = str(meta.get('pose_source', 'unspecified')).lower()
    if pose_source not in {'arkit', 'app_export', 'calibrated', 'measured', 'manual_estimate', 'unspecified'}:
        raise ValueError('pose_source must be arkit, app_export, calibrated, measured, manual_estimate or unspecified')
    return RGBDFrame(folder.name, rgb, depth, {k: float(intr[k]) for k in required}, pose,
                     _mask(folder/'target_mask.png', depth.shape),
                     _mask(folder/'handle_mask.png', depth.shape), meta)


def load_session(root: str | Path) -> list[RGBDFrame]:
    root = Path(root)
    frames = [load_frame(p) for p in sorted(root.iterdir()) if p.is_dir() and (p/'camera.json').exists()]
    if not frames:
        raise ValueError(f'No view folders containing camera.json found under {root}')
    return frames
