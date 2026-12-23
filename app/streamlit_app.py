"""Demo app (plan section 10), RNN side.

    streamlit run app/streamlit_app.py

Tabs: Try an example, Hide, Reveal, Analyze (LSB plane, chi-square heatmap, cumulative
curve, RNN score). The score uses models/rnn.pt (facts in models/card.json). Set
STEGO_RNN_CKPT to use another model_pXXX.pt from src.train_rnn.
"""
import io
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cv.chisquare import block_heatmap, chi_square_p, cumulative_curve  # noqa: E402
from src.demo import (EXAMPLES, PAYLOADS, hide_random, load_card, load_example,  # noqa: E402
                      model_view, outcome, verdict)
from src.stego import capacity, decode, encode  # noqa: E402

CKPT = Path(os.environ.get("STEGO_RNN_CKPT") or ROOT / "models" / "rnn.pt")
CARD = load_card(ROOT / "models" / "card.json")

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


def model_note():
    c = CARD
    return (f"{c['name']}. **Preliminary**: {c['run']}, trained on {c['trained_on']}. "
            f"Test AUC {c['test_auc']:.3f} on BOSSbase at that payload.")


st.title("LSB steganography & steganalysis")
st.markdown('<div class="note">Experimental detector, tested only on LSB replacement in '
            'grayscale 256×256 BOSSbase-style images. The key chooses pixel positions; '
            'it is <b>not</b> encryption.</div>', unsafe_allow_html=True)

example, hide, reveal, analyze = st.tabs(["Try an example", "Hide", "Reveal", "Analyze"])

with example:
    st.write("Pick a photo and a message size. The app hides **random data**, as in our "
             "experiments, then asks the detector about both versions.")
    c1, c2 = st.columns(2)
    name = c1.radio("Photo", list(EXAMPLES))
    size = c2.radio("Share of the pixels used", list(PAYLOADS), horizontal=True)
    if st.button("Hide and detect", type="primary"):
        cover = load_example(ROOT / "app" / "examples", name)
        stego = hide_random(cover, PAYLOADS[size])
        with st.spinner("Asking the detector…"):
            results = [(cover, False, "Original"), (stego, True, "With hidden data")]
            for col, (img, is_stego, title) in zip(st.columns(2), results):
                col.image(img, caption=title, clamp=True)
                scorer, ck = load_rnn(str(CKPT))
                score, thr = float(scorer([img])[0]), ck["threshold"]
                col.metric("GRU says", verdict(score, thr))
                col.write(outcome(score, thr, is_stego).capitalize())
                col.caption(f"Score {score:+.2f}, threshold {thr:+.2f}")
                col.metric("Chi-square p (near 1 = suspicious)", f"{chi_square_p(img):.3f}")
        st.download_button("Download the image with hidden data", png_bytes(stego),
                           "example_stego.png", "image/png")
        st.caption("Upload it in the Analyze tab here, or in the other track's demo.")
    st.caption("These photos are not from BOSSbase, so mistakes are expected and shown as they "
               "are. The model was trained on full images (100 %): it often misses smaller messages. "
               "Gravel already looks like noise, which makes it hard.")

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
                st.caption("Send the PNG as a file: messaging apps recompress images, which "
                           "destroys the message.")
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
        st.caption("Chi-square expects random-looking bits. Plain text is not random, so typed "
                   "messages can stay near 0 even in a full image.")
        crop = model_view(img)
        if crop is None:
            st.warning("The GRU needs an image of at least 256×256 pixels.")
        else:
            if crop.shape != img.shape:
                st.info("The GRU looks at the central 256×256 pixels, as in training.")
            scorer, ck = load_rnn(str(CKPT))
            score = float(scorer([crop])[0])
            st.metric(f"{ck['kind'].upper()} says", verdict(score, ck["threshold"]))
            st.caption(f"Score {score:+.2f}, threshold {ck['threshold']:+.2f}")
            st.caption(model_note())
