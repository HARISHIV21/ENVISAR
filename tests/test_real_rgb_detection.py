import numpy as np
from PIL import Image
from src.physical.rgb_detection import load_rgb_image, annotate_detections


def test_load_rgb_image_returns_rgb_uint8(tmp_path):
    path = tmp_path / "rgb.png"
    pixels = np.zeros((5, 7, 3), dtype=np.uint8)
    pixels[..., 0] = 220
    pixels[..., 2] = 30
    Image.fromarray(pixels, mode="RGB").save(path)
    loaded = load_rgb_image(path)
    assert loaded.shape == (5, 7, 3)
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded[0, 0], [220, 0, 30])


def test_annotate_detections_preserves_image_shape():
    rgb = np.zeros((40, 50, 3), dtype=np.uint8)
    detections = [{
        "class_name": "bottle",
        "confidence": 0.91,
        "bbox_xyxy": [5, 5, 30, 35],
    }]
    out = annotate_detections(rgb, detections)
    assert out.shape == rgb.shape
    assert out.dtype == np.uint8
