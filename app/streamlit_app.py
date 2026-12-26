"""BrandGuard live Streamlit demo — zero PyTorch, pure ONNX Runtime CPU inference."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODEL_PATH = REPO_ROOT / "artifacts" / "brandguard_resnet18.onnx"
CACHE_MODEL_PATH = Path("/tmp/brandguard_resnet18.onnx")

SAMPLE_IMAGES = {
    "Authentic Nike": REPO_ROOT / "images/original_logo/Nike/Nike10(1).png",
    "Subtle Fake (LOW)": (
        REPO_ROOT / "images/counterfeit/Nike/Nike10_fake_0_LOW_s0.51_edgejitter.jpg"
    ),
    "Typo Fake (HIGH)": (
        REPO_ROOT / "images/counterfeit/Nike/Nike10_fake_10_HIGH_s0.84_thin_typo-NYKE.jpg"
    ),
}


def preprocess_logo(image: Image.Image) -> tuple[np.ndarray, Image.Image]:
    """Match torchvision Resize(256) -> CenterCrop(224) -> Normalize exactly."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if w < h:
        new_w, new_h = 256, max(256, round(256 * h / max(1, w)))
    else:
        new_h, new_w = 256, max(256, round(256 * w / max(1, h)))
    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    crop = resized.crop((left, top, left + 224, top + 224))

    arr = np.asarray(crop, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, 224, 224)
    return tensor.astype(np.float32), crop


def softmax_binary(logits: np.ndarray) -> tuple[float, float]:
    """Return (prob_fake, prob_real) matching ImageFolder order 0=Fake, 1=Real."""
    vec = np.asarray(logits, dtype=np.float64).reshape(-1)
    shifted = vec - np.max(vec)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))
    return float(probs[0]), float(probs[1])


def _get_setting(key: str, default: str = "") -> str:
    val = os.environ.get(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        return str(st.secrets.get(key, default)).strip()
    except Exception:
        return default


def _ensure_model_file(model_url: str) -> Path:
    if LOCAL_MODEL_PATH.is_file():
        return LOCAL_MODEL_PATH
    if CACHE_MODEL_PATH.is_file() and CACHE_MODEL_PATH.stat().st_size > 1_000_000:
        return CACHE_MODEL_PATH
    if not model_url:
        raise RuntimeError(
            "No ONNX model found. Set BRANDGUARD_MODEL_URL in Streamlit Secrets "
            "(e.g. a GitHub Release asset URL for brandguard_resnet18.onnx) "
            "or place the file at artifacts/brandguard_resnet18.onnx."
        )
    import httpx

    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        resp = client.get(model_url)
        resp.raise_for_status()
        CACHE_MODEL_PATH.write_bytes(resp.content)
    return CACHE_MODEL_PATH


def main() -> None:
    import onnxruntime as ort
    import streamlit as st

    st.set_page_config(page_title="BrandGuard", page_icon="👟", layout="wide")

    @st.cache_resource(show_spinner="Loading BrandGuard ResNet18 ONNX model...")
    def load_session(model_url: str):
        path = _ensure_model_file(model_url)
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    st.title("BrandGuard — Footwear Counterfeit Detection")
    st.caption(
        "PyTorch ResNet18 exported to ONNX Runtime (zero PyTorch at serving) · "
        "Verified matched-brand Nike ablation: 100.0% stratified → 93.87% GroupShuffleSplit "
        "(0.917 ROC-AUC, 0.962 Fake F1)"
    )

    model_url = _get_setting("BRANDGUARD_MODEL_URL", "")
    with st.sidebar:
        st.subheader("Model & Scope")
        st.write("**Backbone:** ResNet18 (`ONNX`, CPU)")
        st.write("**Training split:** Leakage-free `GroupShuffleSplit`")
        st.write("**Classes:** `0 = Fake` · `1 = Real`")
        st.info(
            "Trained on matched **Nike** vs. **Nike** logo close-ups "
            "(300 authentic, 1,006 SDXL + procedural fakes). "
            "Portfolio demo only — not for financial authentication."
        )

    st.subheader("Pick a Sample or Upload a Logo Image")
    cols = st.columns(len(SAMPLE_IMAGES))
    for col, (label, path) in zip(cols, SAMPLE_IMAGES.items(), strict=False):
        if col.button(label, use_container_width=True, disabled=not path.is_file()):
            st.session_state["sample_path"] = str(path)

    uploaded = st.file_uploader(
        "Upload a footwear logo close-up (PNG, JPG, WEBP)",
        type=["png", "jpg", "jpeg", "webp"],
    )

    image: Image.Image | None = None
    source_label = ""
    if uploaded is not None:
        image = Image.open(uploaded)
        source_label = f"Uploaded: `{uploaded.name}`"
    elif st.session_state.get("sample_path"):
        p = Path(st.session_state["sample_path"])
        if p.is_file():
            image = Image.open(p)
            source_label = f"Sample: `{p.name}`"

    if image is None:
        st.caption("Choose one of the sample Nike logos above or upload your own image.")
        return

    try:
        session = load_session(model_url)
    except Exception as exc:
        st.error(str(exc))
        return

    tensor, crop = preprocess_logo(image)
    input_name = session.get_inputs()[0].name
    t0 = time.perf_counter()
    logits = session.run(None, {input_name: tensor})[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    prob_fake, prob_real = softmax_binary(logits)
    verdict = "COUNTERFEIT (Fake)" if prob_fake >= prob_real else "AUTHENTIC (Real)"
    confidence = max(prob_fake, prob_real)

    m1, m2, m3 = st.columns(3)
    with m1:
        with st.container(border=True):
            st.metric("Verdict", "FAKE" if prob_fake >= prob_real else "REAL")
    with m2:
        with st.container(border=True):
            st.metric("Confidence", f"{confidence:.1%}")
    with m3:
        with st.container(border=True):
            st.metric("ONNX CPU Latency", f"{latency_ms:.1f} ms")

    left, right = st.columns([1, 1.4])
    with left:
        with st.container(border=True):
            st.image(
                crop,
                caption=f"Preprocessed 224×224 input ({source_label})",
                use_container_width=True,
            )
    with right:
        with st.container(border=True):
            st.subheader(verdict)
            st.write(f"**Counterfeit (`Fake`):** `{prob_fake:.4f}`")
            st.progress(min(1.0, max(0.0, prob_fake)))
            st.write(f"**Authentic (`Real`):** `{prob_real:.4f}`")
            st.progress(min(1.0, max(0.0, prob_real)))


if __name__ == "__main__":
    main()
