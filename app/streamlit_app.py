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
from i18n import _, choice_names, choose_language, fill, french  # noqa: E402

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
.st-key-lang { display: flex; justify-content: flex-end; }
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
        st.error(_(str(e)))
        return None
    if converted:
        st.info(_(note))
    return img


def show_map(col, title, img, strength, truth, marked):
    """One map: the photo tinted red where the method points, the true area outlined in blue."""
    col.image(outline(tint(img, strength), truth), caption=title, width="stretch")
    hit, extra = found(truth, marked)
    if truth.any():
        col.write(fill("Found **{hit:.0%}** of the area. Wrongly marked **{extra:.0%}** of the rest.",
                       hit=hit, extra=extra))
    else:
        col.write(fill("Nothing is hidden. Wrongly marked **{extra:.0%}** of the photo.", extra=extra))


def show_page(page):
    if hasattr(st, "iframe"):
        st.iframe(page, height=860)
    else:  # older Streamlit
        from streamlit.components.v1 import html
        html(page, height=860, scrolling=True)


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
    fig.colorbar(im, ax=ax, fraction=0.046, label=_("p (near 1 = suspicious)"))
    return fig


def model_note():
    c = CARD
    return fill("{name}. **Preliminary**: {run}, trained on {trained_on}. Test AUC {auc:.3f} on "
                "BOSSbase at that payload.", name=_(c["name"]), run=_(c["run"]),
                trained_on=_(c["trained_on"]), auc=c["test_auc"])


choose_language()
st.title(_("Hidden data in photos: Kaoutar’s detectors"))
st.markdown(_('<div class="note">Experimental detector, tested only on LSB replacement in '
            'grayscale 256×256 BOSSbase-style images. Messages are <b>not</b> encrypted: '
            'anyone with this app can read them.</div>'), unsafe_allow_html=True)

example, where, hide, reveal, analyze, how, report = st.tabs([_(n) for n in (
    "Try an example", "Where is it?", "Hide", "Reveal", "Analyze", "How it works", "Report")])

with example:
    st.write(_("Pick a photo and a message size. The app hides **random data**, as in our "
             "experiments, then asks the detector about both versions."))
    c1, c2 = st.columns(2)
    name = c1.radio(_("Photo"), list(EXAMPLES), key="photo", format_func=choice_names())
    size = c2.radio(_("Share of the pixels used"), list(PAYLOADS), horizontal=True)
    if st.button(_("Hide and detect"), type="primary"):
        cover = load_example(ROOT / "app" / "examples", name)
        stego = hide_random(cover, PAYLOADS[size])
        with st.spinner(_("Asking the detector…")):
            results = [(cover, False, _("Original")), (stego, True, _("With hidden data"))]
            for col, (img, is_stego, title) in zip(st.columns(2), results):
                col.image(img, caption=title, clamp=True, width="stretch")
                scorer, ck = load_rnn(str(CKPT))
                score, thr = float(scorer([img])[0]), ck["threshold"]
                col.metric(fill("{model} says", model=ck["kind"].upper()), _(verdict(score, thr)))
                col.write(_(outcome(score, thr, is_stego).capitalize()))
                col.caption(fill("Score {score:+.2f}, threshold {thr:+.2f}", score=score, thr=thr))
                col.metric(_("Chi-square p (near 1 = suspicious)"), fill("{v:.3f}", v=chi_square_p(img)))
        st.download_button(_("Download the image with hidden data"), png_bytes(stego),
                           "example_stego.png", "image/png", on_click="ignore")
        st.caption(_("Upload it in the Analyze tab here, or in the other track's demo."))
    st.caption(_("These photos are not from BOSSbase, so mistakes are expected and shown as they "
               "are. The model was trained on full images (100 %): it often misses smaller messages. "
               "Gravel already looks like noise, which makes it hard."))

with where:
    st.write(_("The app hides random data in **one square** of the photo. The methods below do not know "
             "where: they get only the changed photo."))
    c1, c2 = st.columns(2)
    name = c1.radio(_("Photo"), list(EXAMPLES), key="where_photo", format_func=choice_names())
    side = AREAS[c2.radio(_("Size of the area"), list(AREAS), index=1, horizontal=True, key="area",
                          format_func=choice_names())]
    if st.button(_("Hide and find"), type="primary"):
        cover = load_example(ROOT / "app" / "examples", name)
        stego, area = hide_in_area(cover, side)
        c1, c2 = st.columns(2)
        c1.image(stego, caption=_("What the methods see"), clamp=True, width="stretch")
        c2.image(outline(tint(cover, cover != stego), area),
                 caption=_("The truth: changed pixels (red), about half of the area (blue)") if side
                 else _("The truth: nothing is hidden"), width="stretch")
        share, reliable = usage_map(stego, with_reliable=True)
        blocks = np.kron(block_heatmap(stego), np.ones((16, 16)))
        c1, c2 = st.columns(2)
        show_map(c1, _("Chi-square, block by block"), stego, blocks * (blocks >= 0.5), area, blocks >= 0.5)
        show_map(c2, _("Sample Pairs Analysis, in a sliding window"), stego,
                 share * (share >= MAP_THRESHOLD), area, share >= MAP_THRESHOLD)
        if reliable.mean() < 0.5:
            st.warning(_("This photo looks like noise almost everywhere, so Sample Pairs Analysis cannot "
                       "be trusted on it."))
    st.caption(_("Red: where the method points. Blue: the true area. Both are formulas without training. "
               "The GRU gives one answer for the whole photo, so it has no map here."))

with hide:
    msg = st.text_area(_("Message"))
    img = upload(_("Cover image"), "hide_up", PHOTOS)
    if img is not None:
        if img.size < MIN_PIXELS:
            st.error(_("This image is too small to hold a message."))
        else:
            st.caption(fill("Capacity: {n:,} bytes", n=capacity(img)).replace(",", " " if french() else ","))
        if img.size >= MIN_PIXELS and st.button(_("Hide message")):
            try:
                out = encode(img, msg.encode("utf-8"), KEY)
            except ValueError as e:
                st.error(_(str(e)))
            else:
                c1, c2 = st.columns(2)
                c1.image(img, caption=_("Before"), clamp=True, width="stretch")
                c2.image(out, caption=_("After: the message is inside"), clamp=True, width="stretch")
                st.caption(_("Send the PNG as a file: messaging apps recompress images, which "
                           "destroys the message."))
                st.download_button(_("Download stego PNG"), png_bytes(out), "stego.png", "image/png",
                                   on_click="ignore")

with reveal:
    img = upload(_("Stego PNG"), "rev_up", ["png"],
                 "Image was not grayscale; converted, which may destroy the message.")
    if img is not None:
        result = decode(img, KEY) if img.size >= MIN_PIXELS else None
        if result is None:  # never `if not result`: b"" is a valid empty message
            st.error(_("No message hidden with this app was found."))
        else:
            st.success(fill("Found {n} bytes.", n=len(result)))
            st.code(result.decode("utf-8", errors="replace") or _("(empty message)"))

with analyze:
    img = upload(_("Image to analyze"), "an_up", PHOTOS[:5])
    if img is not None:
        c1, c2, c3 = st.columns(3)
        c1.image(img, caption=_("The image"), clamp=True, width="stretch")
        c2.image(((img & 1) * 255).astype(np.uint8), caption=_("Last bits only"), clamp=True, width="stretch")
        c3.pyplot(plot_heatmap(block_heatmap(img)))
        st.metric(_("Whole-image chi-square p"), fill("{v:.3f}", v=chi_square_p(img)))
        xs, ps = cumulative_curve(img)
        st.line_chart({_("chi-square p"): ps}, x_label=_("fraction of pixels scanned ×20"))
        st.caption(_("Chi-square expects random-looking bits. Plain text is not random, so typed "
                   "messages can stay near 0 even in a full image."))
        crop = model_view(img)
        if crop is None:
            st.warning(fill("The {model} needs an image of at least 256×256 pixels.", model="GRU"))
        else:
            if crop.shape != img.shape:
                st.info(fill("The {model} looks at the central 256×256 pixels, as in training.", model="GRU"))
            scorer, ck = load_rnn(str(CKPT))
            score = float(scorer([crop])[0])
            st.metric(fill("{model} says", model=ck["kind"].upper()), _(verdict(score, ck["threshold"])))
            st.caption(fill("Score {score:+.2f}, threshold {thr:+.2f}", score=score, thr=ck["threshold"]))
            if CKPT == ROOT / "models" / "rnn.pt":
                st.caption(model_note())
            st.metric(_("Sample Pairs Analysis: estimated share of pixels used"),
                      fill("{v:.0%}", v=min(max(usage(crop), 0), 1)))
            um, reliable = usage_map(crop, with_reliable=True)
            c1, c2 = st.columns(2)
            c1.image(tint(crop, um * (um >= MAP_THRESHOLD)), caption=_("Where data seems to be (red)"), width="stretch")
            c2.image(tint(crop, ~reliable, color=(120, 120, 120)),
                     caption=_("Too textured for this test (gray)"), width="stretch")

with how:
    page = "how_it_works_fr.html" if french() else "how_it_works.html"
    show_page((ROOT / "app" / page).read_text(encoding="utf-8"))

with report:
    from report_page import show_report
    show_report()
