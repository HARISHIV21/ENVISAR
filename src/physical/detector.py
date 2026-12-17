"""Optional real instance segmentation using Ultralytics YOLO-seg.

No model is downloaded implicitly. Supply a segmentation checkpoint trained for
containers/bins, e.g. --detector-weights /path/to/best-seg.pt. Handle masks can
still be annotated separately because generic COCO weights do not segment handles.
"""
from pathlib import Path
import numpy as np


def segment_target(rgb, weights, class_name=None, confidence=0.35):
    if not weights or not Path(weights).is_file():
        raise FileNotFoundError('Provide an existing YOLO segmentation checkpoint with --detector-weights')
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError('Install optional dependencies: pip install -r requirements-vision.txt') from exc
    model = YOLO(str(weights))
    result = model.predict(source=np.asarray(rgb), conf=confidence, verbose=False)[0]
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        raise RuntimeError('The segmentation model found no target instances')
    names = result.names
    candidates = []
    for i, cls in enumerate(result.boxes.cls.cpu().numpy().astype(int)):
        name = names[int(cls)] if isinstance(names, dict) else names[int(cls)]
        if class_name and str(name).lower() != class_name.lower():
            continue
        mask = result.masks.data[i].cpu().numpy()
        # Resize nearest-neighbour to source image dimensions without requiring OpenCV.
        from PIL import Image
        mask_img = Image.fromarray((mask * 255).astype('uint8')).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)
        candidates.append((float(result.boxes.conf[i].cpu()), str(name), np.asarray(mask_img) > 0))
    if not candidates:
        raise RuntimeError(f'No instance matched class {class_name!r}')
    conf, name, mask = max(candidates, key=lambda x: x[0])
    return mask, {'model': str(weights), 'class_name': name, 'confidence': conf, 'method': 'YOLO instance segmentation'}
