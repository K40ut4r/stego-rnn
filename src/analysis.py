"""Person B analysis: figures and errors by transformation / block order.

    python -m src.analysis figures --splits data/splits.csv --out results/figures
    python -m src.analysis table   --runs results/*_s* --out results/main_table.csv
    python -m src.analysis order   --runs results/rnn_lstm_s[0-9]* results/rnn_lstm_shuffled_s* results/rnn_mlp_s*
    python -m src.analysis robust  --csv results/robustness_chisquare_s0/robustness.csv

figures: pair histogram, chi-square heatmaps (sequential vs random, all payloads),
         Westfeld cumulative curve, block-feature distributions cover vs stego.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.cv.block_features import FEATURES, block_features
from src.cv.chisquare import cumulative_curve, heatmap_figure, pair_histogram_figure
from src.utils import load_gray


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def figures(splits, out, example=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(splits)
    test = df[df.split == "test"]
    sid = example or sorted(test.source_id.unique())[0]  # chosen before any score is seen
    rows = df[df.source_id.astype(str) == str(sid)]  # --example is text, BOSSbase ids are ints
    cover = load_gray(rows[rows.label == 0].path.iloc[0])
    st = rows[rows.label == 1].sort_values(["placement", "payload"])
    pair_histogram_figure(cover, load_gray(st.path.iloc[-1]), out / f"pair_hist_{sid}.png")
    panels = [(cover, "cover")] + [(load_gray(r.path), f"{r.placement} {r.payload:.0%}")
                                   for _, r in st.iterrows()]
    heatmap_figure(panels, out / f"chi_heatmaps_{sid}.png")

    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for img, lab in panels:
        x, p = cumulative_curve(img)
        ax.plot(x, p, label=lab)
    ax.set_xlabel("fraction of pixels scanned (raster order)")
    ax.set_ylabel("chi-square p")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"cumulative_{sid}.png", dpi=150)
    plt.close(fig)

    # feature distributions on validation (never test) at the largest payload
    va = df[df.split == "val"]
    pmax = va.payload.max()
    sel = va[(va.label == 0) | ((va.payload == pmax) & (va.placement == "random"))]
    F = np.stack([block_features(load_gray(p)).mean(0) for p in sel.path])
    fig, axes = plt.subplots(3, 3, figsize=(9, 7))
    for k, ax in enumerate(axes.ravel()):
        for lab, name in ((0, "cover"), (1, f"stego {pmax:.0%}")):
            ax.hist(F[sel.label.values == lab, k], bins=20, alpha=0.6, label=name)
        ax.set_title(FEATURES[k], fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "block_feature_distributions.png", dpi=150)
    plt.close(fig)


def _collect(runs):
    rows = []
    for r in runs:
        f = Path(r) / "metrics.csv"
        if f.exists():
            m = pd.read_csv(f)
            m["run"] = Path(r).name
            rows.append(m)
    if not rows:
        raise SystemExit("no metrics.csv found")
    return pd.concat(rows)


def table(runs, out):
    m = _collect(runs)
    # deep models write test_auc (they also log val_auc); baselines write auc on test
    m["final_auc"] = m["test_auc"] if "test_auc" in m else float("nan")
    if "auc" in m:
        m["final_auc"] = m["final_auc"].fillna(m["auc"])
    keys = ["model", "payload"] + (["placement"] if "placement" in m else [])
    g = (m.groupby(keys, dropna=False)["final_auc"].agg(["mean", "std", "count"])
         .reset_index().rename(columns={"mean": "test_auc_mean", "std": "test_auc_std"}))
    g.to_csv(out, index=False)
    print(g.to_string(index=False))


def order(runs):
    """Ordered vs shuffled vs MLP: does block order matter? (Q3)"""
    m = _collect(runs)
    col = "test_auc" if "test_auc" in m else "val_auc"
    print(m.groupby(["model", "payload"])[col].agg(["mean", "std"]).unstack("payload"))


def robust(csv):
    r = pd.read_csv(csv)
    print(r.pivot_table(index="transform", columns="payload", values=["auc", "decode_success"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("figures")
    f.add_argument("--splits", default="data/splits.csv")
    f.add_argument("--out", default="results/figures")
    f.add_argument("--example", default=None)
    t = sub.add_parser("table")
    t.add_argument("--runs", nargs="+", required=True)
    t.add_argument("--out", default="results/main_table.csv")
    o = sub.add_parser("order")
    o.add_argument("--runs", nargs="+", required=True)
    rb = sub.add_parser("robust")
    rb.add_argument("--csv", required=True)
    a = ap.parse_args()
    {"figures": lambda: figures(a.splits, a.out, a.example),
     "table": lambda: table(a.runs, a.out),
     "order": lambda: order(a.runs),
     "robust": lambda: robust(a.csv)}[a.cmd]()


if __name__ == "__main__":
    main()
