"""Demo app (plan section 10), RNN side.

    streamlit run app/streamlit_app.py

Tabs: Hide, Reveal, Analyze (LSB plane, chi-square heatmap, cumulative curve,
RNN score). Set STEGO_RNN_CKPT to a model_pXXX.pt from src.train_rnn.
"""
import io
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cv.chisquare import block_heatmap, chi_square_p, cumulative_curve  # noqa: E402
from src.stego import capacity, decode, encode  # noqa: E402

st.set_page_config(page_title="LSB Stego · RNN", layout="wide")

st.markdown("""
<style>
html, body, [class*="css"] { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
h1 { letter-spacing: -0.02em; line-height: 1.05; font-weight: 700; }
h2, h3 { letter-spacing: -0.01em; line-height: 1.15; }
p, li, label { line-height: 1.5; }
.stButton > button, .stDownloadButton > button {
  border-radius: 10px; transition: transform 100ms ease-out;
}
.stButton > button:active, .stDownloadButton > button:active { transform: scale(0.97); }
.note {
  padding: .75rem 1rem; border-radius: 12px;
  background: rgba(255, 196, 0, .12); border: 1px solid rgba(255, 196, 0, .35);
  backdrop-filter: blur(12px) saturate(160%);
}
@media (prefers-reduced-motion: reduce) {
  .stButton > button, .stDownloadButton > button { transition: none; }
  .stButton > button:active, .stDownloadButton > button:active { transform: none; }
}
@media (prefers-reduced-transparency: reduce) {
  .note { backdrop-filter: none; background: #fff6d6; }
}
@media (prefers-contrast: more) { .note { border: 2px solid #8a6d00; } }
</style>
""", unsafe_allow_html=True)


def to_gray(file):
    im = Image.open(file)
    return np.array(im.convert("L"), dtype=np.uint8), im.mode != "L"


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def parse_key(text):
    text = text.strip()
    if not text:
        return None
    if not text.lstrip("-").isdigit():
        st.error("The key must be a whole number (or empty for sequential placement).")
        st.stop()
    return int(text)


@st.cache_resource
def load_rnn(path):
    from src.robustness import rnn_scorer
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return rnn_scorer(path), ck


def plot_heatmap(hm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(hm, vmin=0, vmax=1, cmap="magma")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, label="p (near 1 = suspicious)")
    return fig


st.title("LSB steganography & steganalysis")
st.markdown('<div class="note">Experimental detector, tested only on LSB replacement in '
            'grayscale 256×256 BOSSbase-style images. The key chooses pixel positions; '
            'it is <b>not</b> encryption.</div>', unsafe_allow_html=True)

hide, reveal, analyze = st.tabs(["Hide", "Reveal", "Analyze"])

with hide:
    f = st.file_uploader("Cover image", type=["png", "pgm", "bmp", "tif", "tiff", "jpg", "jpeg"],
                         key="hide_up")
    msg = st.text_area("Message")
    key = st.text_input("Key (integer; empty = sequential)", "42", key="hide_key")
    if f:
        img, conv = to_gray(f)
        if conv:
            st.info("Converted to grayscale.")
        st.caption(f"Capacity: {capacity(img):,} bytes")
        if st.button("Hide message"):
            try:
                out = encode(img, msg.encode("utf-8"), parse_key(key))
            except ValueError as e:
                st.error(str(e))
            else:
                c1, c2 = st.columns(2)
                c1.image(img, caption="cover", clamp=True)
                c2.image(out, caption="stego", clamp=True)
                st.download_button("Download stego PNG", png_bytes(out), "stego.png", "image/png")

with reveal:
    f = st.file_uploader("Stego PNG", type=["png"], key="rev_up")
    key = st.text_input("Key", "42", key="rev_key")
    if f:
        img, conv = to_gray(f)
        if conv:
            st.warning("Image was not grayscale; converted, which may destroy the message.")
        result = decode(img, parse_key(key))
        if result is None:  # never `if not result`: b"" is a valid empty message
            st.error("No valid message.")
        else:
            st.success(f"Found {len(result)} bytes.")
            st.code(result.decode("utf-8", errors="replace") or "(empty message)")

with analyze:
    f = st.file_uploader("Image to analyze", type=["png", "pgm", "bmp", "tif", "tiff"], key="an_up")
    if f:
        img, conv = to_gray(f)
        if conv:
            st.info("Converted to grayscale.")
        c1, c2, c3 = st.columns(3)
        c1.image(img, caption="image", clamp=True)
        c2.image(((img & 1) * 255).astype(np.uint8), caption="LSB plane", clamp=True)
        c3.pyplot(plot_heatmap(block_heatmap(img)))
        st.metric("Whole-image chi-square p", f"{chi_square_p(img):.3f}")
        xs, ps = cumulative_curve(img)
        st.line_chart({"chi-square p": ps}, x_label="fraction of pixels scanned ×20")
        ckpt = os.environ.get("STEGO_RNN_CKPT", "")
        if ckpt and Path(ckpt).exists():
            if img.shape != (256, 256):
                st.warning("The RNN was trained on 256×256 images; the score may be meaningless.")
            scorer, ck = load_rnn(ckpt)
            s = float(scorer([img])[0])
            st.metric(f"{ck['kind'].upper()} logit (threshold {ck['threshold']:.3f})", f"{s:.3f}",
                      "stego" if s >= ck["threshold"] else "cover")
        else:
            st.caption("Set STEGO_RNN_CKPT to a trained checkpoint to see the RNN score.")
