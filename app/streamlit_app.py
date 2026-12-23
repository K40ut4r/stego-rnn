"""Demo app (plan section 10), RNN side.

    streamlit run app/streamlit_app.py

Tabs: How it works (live explainer), Report (the project in one page), Try an example, Where is it? (maps of the hidden data), Hide, Reveal, Analyze (LSB plane, chi-square heatmap, cumulative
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
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

from src.cv.chisquare import block_heatmap, chi_square_p, cumulative_curve  # noqa: E402
from src.cv.sample_pairs import MAP_THRESHOLD, usage, usage_map  # noqa: E402
from src.demo import (EXAMPLES, PAYLOADS, found, hide_in_area, hide_random, load_card,  # noqa: E402
                      load_example, model_view, outcome, outline, read_photo, tint, verdict)
from src.stego import capacity, decode, encode  # noqa: E402

CKPT = Path(os.environ.get("STEGO_RNN_CKPT") or ROOT / "models" / "rnn.pt")
CARD = load_card(ROOT / "models" / "card.json")
AREAS = {"Small": 64, "Medium": 112, "Large": 160, "Hide nothing": 0}

st.set_page_config(page_title="LSB Stego · RNN", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,600&display=swap');
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp button,
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stCaptionContainer"] {
  font-family: Literata, Georgia, serif; }
.block-container { max-width: 1180px; padding-top: 3.2rem; }
h1 { font-size: clamp(2rem, 4vw, 3rem) !important; letter-spacing: -0.02em; line-height: 1.05; font-weight: 600; }
h2, h3 { letter-spacing: -0.012em; line-height: 1.15; font-weight: 600; }
p, li, label { line-height: 1.5; }
.stTabs [data-baseweb="tab-list"] { gap: 1.4rem; }
.stTabs [data-baseweb="tab"] p { font-size: 1.05rem; }
[data-testid="stImage"], [data-testid="stImage"] > div { width: 100%; }
[data-testid="stImage"] img { width: 100% !important; border-radius: 4px; }
[data-testid="stMetricValue"] { font-size: 2rem; font-weight: 600; letter-spacing: -0.02em; }
.stButton > button, .stDownloadButton > button {
  border-radius: 8px; min-height: 44px; transition: transform 100ms ease-out;
}
.stButton > button:active, .stDownloadButton > button:active { transform: scale(0.97); }
.note { padding: .7rem 1rem; border-radius: 8px; background: #f4f4f2; color: #10131a; }
@media (prefers-reduced-motion: reduce) {
  .stButton > button, .stDownloadButton > button { transition: none; }
  .stButton > button:active, .stDownloadButton > button:active { transform: none; }
}
@media (prefers-contrast: more) { .note { border: 2px solid #10131a; } }
</style>
""", unsafe_allow_html=True)


PHOTOS = ["png", "pgm", "bmp", "tif", "tiff", "jpg", "jpeg"]
MIN_PIXELS = 200  # the header and CRC need 96 bits
KEY = 42  # fixed: it spreads the message over the photo, and both tabs must agree on it


def upload(label, key, types, note="Converted to grayscale."):
    """File picker that returns a grayscale array, or None with a message if it cannot be read."""
    f = st.file_uploader(label, type=types, key=key)
    if f is None:
        return None
    try:
        img, converted = read_photo(f)
    except ValueError as e:
        st.error(str(e))
        return None
    if converted:
        st.info(note)
    return img


def show_map(col, title, img, strength, truth, marked):
    """One map: the photo tinted red where the method points, the true area outlined in blue."""
    col.image(outline(tint(img, strength), truth), caption=title, width="stretch")
    hit, extra = found(truth, marked)
    if truth.any():
        col.write(f"Found **{hit:.0%}** of the area. Wrongly marked **{extra:.0%}** of the rest.")
    else:
        col.write(f"Nothing is hidden. Wrongly marked **{extra:.0%}** of the photo.")


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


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
    im = ax.imshow(hm, vmin=0, vmax=1, cmap="Blues")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, label="p (near 1 = suspicious)")
    return fig


def model_note():
    c = CARD
    return (f"{c['name']}. **Preliminary**: {c['run']}, trained on {c['trained_on']}. "
            f"Test AUC {c['test_auc']:.3f} on BOSSbase at that payload.")


st.title("Hidden data in photos: Kaoutar’s detectors")
st.markdown('<div class="note">Experimental detector, tested only on LSB replacement in '
            'grayscale 256×256 BOSSbase-style images. Messages are <b>not</b> encrypted: '
            'anyone with this app can read them.</div>', unsafe_allow_html=True)

example, where, hide, reveal, analyze, how, report = st.tabs(
    ["Try an example", "Where is it?", "Hide", "Reveal", "Analyze",
     "How it works", "Report"])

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
                col.image(img, caption=title, clamp=True, width="stretch")
                scorer, ck = load_rnn(str(CKPT))
                score, thr = float(scorer([img])[0]), ck["threshold"]
                col.metric(f"{ck['kind'].upper()} says", verdict(score, thr))
                col.write(outcome(score, thr, is_stego).capitalize())
                col.caption(f"Score {score:+.2f}, threshold {thr:+.2f}")
                col.metric("Chi-square p (near 1 = suspicious)", f"{chi_square_p(img):.3f}")
        st.download_button("Download the image with hidden data", png_bytes(stego),
                           "example_stego.png", "image/png", on_click="ignore")
        st.caption("Upload it in the Analyze tab here, or in the other track's demo.")
    st.caption("These photos are not from BOSSbase, so mistakes are expected and shown as they "
               "are. The model was trained on full images (100 %): it often misses smaller messages. "
               "Gravel already looks like noise, which makes it hard.")

with where:
    st.write("The app hides random data in **one square** of the photo. The methods below do not know "
             "where: they get only the changed photo.")
    c1, c2 = st.columns(2)
    name = c1.radio("Photo", list(EXAMPLES), key="where_photo")
    side = AREAS[c2.radio("Size of the area", list(AREAS), index=1, horizontal=True)]
    if st.button("Hide and find", type="primary"):
        cover = load_example(ROOT / "app" / "examples", name)
        stego, area = hide_in_area(cover, side)
        c1, c2 = st.columns(2)
        c1.image(stego, caption="What the methods see", clamp=True, width="stretch")
        c2.image(outline(tint(cover, cover != stego), area),
                 caption="The truth: changed pixels (red), about half of the area (blue)" if side
                 else "The truth: nothing is hidden", width="stretch")
        usage, reliable = usage_map(stego, with_reliable=True)
        blocks = np.kron(block_heatmap(stego), np.ones((16, 16)))
        c1, c2 = st.columns(2)
        show_map(c1, "Chi-square, block by block", stego, blocks * (blocks >= 0.5), area, blocks >= 0.5)
        show_map(c2, "Sample Pairs Analysis, in a sliding window", stego,
                 usage * (usage >= MAP_THRESHOLD), area, usage >= MAP_THRESHOLD)
        if reliable.mean() < 0.5:
            st.warning("This photo looks like noise almost everywhere, so Sample Pairs Analysis cannot "
                       "be trusted on it.")
    st.caption("Red: where the method points. Blue: the true area. Both are formulas without training. "
               "The GRU gives one answer for the whole photo, so it has no map here.")

with hide:
    msg = st.text_area("Message")
    img = upload("Cover image", "hide_up", PHOTOS)
    if img is not None:
        if img.size < MIN_PIXELS:
            st.error("This image is too small to hold a message.")
        else:
            st.caption(f"Capacity: {capacity(img):,} bytes")
        if img.size >= MIN_PIXELS and st.button("Hide message"):
            try:
                out = encode(img, msg.encode("utf-8"), KEY)
            except ValueError as e:
                st.error(str(e))
            else:
                c1, c2 = st.columns(2)
                c1.image(img, caption="cover", clamp=True, width="stretch")
                c2.image(out, caption="stego", clamp=True, width="stretch")
                st.caption("Send the PNG as a file: messaging apps recompress images, which "
                           "destroys the message.")
                st.download_button("Download stego PNG", png_bytes(out), "stego.png", "image/png",
                                   on_click="ignore")

with reveal:
    img = upload("Stego PNG", "rev_up", ["png"],
                 "Image was not grayscale; converted, which may destroy the message.")
    if img is not None:
        result = decode(img, KEY) if img.size >= MIN_PIXELS else None
        if result is None:  # never `if not result`: b"" is a valid empty message
            st.error("No message hidden with this app was found.")
        else:
            st.success(f"Found {len(result)} bytes.")
            st.code(result.decode("utf-8", errors="replace") or "(empty message)")

with analyze:
    img = upload("Image to analyze", "an_up", PHOTOS[:5])
    if img is not None:
        c1, c2, c3 = st.columns(3)
        c1.image(img, caption="image", clamp=True, width="stretch")
        c2.image(((img & 1) * 255).astype(np.uint8), caption="LSB plane", clamp=True, width="stretch")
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
            if CKPT == ROOT / "models" / "rnn.pt":
                st.caption(model_note())
            st.metric("Sample Pairs Analysis: estimated share of pixels used",
                      f"{min(max(usage(crop), 0), 1):.0%}")
            um, reliable = usage_map(crop, with_reliable=True)
            c1, c2 = st.columns(2)
            c1.image(tint(crop, um * (um >= MAP_THRESHOLD)), caption="Where data seems to be (red)", width="stretch")
            c2.image(tint(crop, ~reliable, color=(120, 120, 120)),
                     caption="Too textured for this test (gray)", width="stretch")

with how:
    from streamlit.components.v1 import html
    html((ROOT / "app" / "how_it_works.html").read_text(encoding="utf-8"), height=860, scrolling=True)

with report:
    from report_page import show_report
    show_report()
