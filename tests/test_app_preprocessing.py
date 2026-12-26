"""Unit tests for BrandGuard Streamlit preprocessing and binary softmax helpers."""

import numpy as np
from PIL import Image

from app.streamlit_app import SAMPLE_IMAGES, preprocess_logo, softmax_binary


def test_preprocess_logo_outputs_imagenet_nchw_tensor():
    img = Image.new("RGB", (400, 300), color=(120, 80, 200))
    tensor, crop = preprocess_logo(img)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert crop.size == (224, 224)
    assert np.isfinite(tensor).all()


def test_softmax_binary_preserves_order_and_sums_to_one():
    p_fake, p_real = softmax_binary(np.array([[2.0, 0.0]]))
    assert p_fake > p_real
    assert abs((p_fake + p_real) - 1.0) < 1e-6


def test_builtin_sample_images_exist():
    for label, path in SAMPLE_IMAGES.items():
        assert path.is_file(), f"Missing sample image for {label}: {path}"
