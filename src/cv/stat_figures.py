"""Statistical figures for the computer vision report (Owner: Kaoutar).

    python -m src.cv.stat_figures --splits data/splits.csv --out results/figures
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.cv.chisquare import chi_square_p
from src.cv.sample_pairs import usage
from src.utils import load_gray, pyplot

NAMES = {"none": "no change", "sp_0.1%": "salt and pepper 0.1 %", "sp_1%": "salt and pepper 1 %",
         "jpeg95": "JPEG 95", "jpeg75": "JPEG 75", "median3": "median 3×3", "gblur3": "Gaussian blur 3×3",
         "resize0.75": "resize 0.75 and back", "gauss_s1": "noise, σ = 1", "gauss_s3": "noise, σ = 3"}


def usage_figure(test, path):
    """Estimated against true share of used pixels, over all the test photos."""
    plt = pyplot()
    d = test[(test.label == 0) | (test.placement == "random")].copy()
    d["estimate"] = [100 * usage(load_gray(p)) for p in d.path]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    groups = sorted(d.payload.unique())
    data = [d.estimate[d.payload == g] for g in groups]
    for i, (g, v) in enumerate(zip(groups, data)):
        x = i + np.random.default_rng(0).uniform(-0.18, 0.18, len(v))
        ax.scatter(x, v, s=7, alpha=0.35, color="#257de0", linewidths=0)
        ax.hlines(100 * g, i - 0.32, i + 0.32, color="#191919", linewidth=1.5)
    ax.annotate("true value", (0.33, 0), (0.42, 14), color="#191919", fontsize=9)
    ax.set_xticks(range(len(groups)), ["clean" if g == 0 else f"{g:.0%} used" for g in groups])
    ax.set_ylabel("estimated share of pixels used (%)")
    ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def clean_false_positives(covers, path, n=5):
    """Clean photos that the chi-square attack finds most suspicious."""
    plt = pyplot()
    imgs = [load_gray(p) for p in covers.path]
    p = np.array([chi_square_p(im) for im in imgs])
    fig, axes = plt.subplots(1, n, figsize=(2.7 * n, 3.1))
    for ax, i in zip(axes, np.argsort(-p, kind="stable")[:n]):
        ax.imshow(imgs[i], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"chi-square p = {p[i]:.3f}\nestimate {100 * usage(imgs[i]):.0f} % used")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def robustness_figure(tables, path, payload=1.0):
    """AUC after each transformation, one dot per detector. ``tables``: name -> robustness.csv."""
    plt = pyplot()
    frames = {k: pd.read_csv(f).query("payload == @payload").set_index("transform") for k, f in tables.items()}
    order = [t for t in NAMES if all(t in f.index for f in frames.values())]
    fig, ax = plt.subplots(figsize=(6.6, 4))
    y = np.arange(len(order))[::-1]
    values = np.array([[f.auc[t] for t in order] for f in frames.values()])
    ax.hlines(y, values.min(0), values.max(0), color="#d5d5d5", linewidth=2, zorder=1)
    for name, v in zip(frames, values):
        ax.scatter(v, y, s=64, label=name, edgecolor="white", linewidth=1.5, zorder=2)
    ax.axvline(0.5, color="#5c5c5c", linewidth=1.5, linestyle=(0, (4, 3)), zorder=0)
    ax.text(0.505, len(order) - 0.45, "chance", color="#5c5c5c", fontsize=9)
    ax.set_yticks(y, [NAMES[t] for t in order])
    ax.set_xlabel(f"test AUC at {payload:.0%} payload")
    ax.set_xlim(0.46, 1.02)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--chisquare", help="robustness.csv of the chi-square attack")
    ap.add_argument("--rnn", help="robustness.csv of the LSTM")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.splits)
    test = df[df.split == "test"]
    usage_figure(test, out / "usage_estimates.png")
    clean_false_positives(test[test.label == 0].sort_values("source_id"), out / "clean_false_positives.png")
    if a.chisquare and a.rnn:
        robustness_figure({"chi-square": a.chisquare, "LSTM": a.rnn}, out / "robustness.png")
    print("figures in", out)


if __name__ == "__main__":
    main()
