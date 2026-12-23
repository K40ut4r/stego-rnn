"""The duel, Kaoutar's side: can the chi-square hunter find texture-adaptive hiding?

    python -m src.adaptive                              # once, writes data/splits_adaptive.csv
    python -m src.duel --config configs/duel.yaml

Round 1  random hiding, whole-image chi-square (reference)
Round 2  adaptive hiding, whole-image chi-square (nothing to retrain, so also round 3)
Round 4  adaptive hiding, chi-square on the most textured quarter only
Control  round 4 hunter on random hiding

The score is minus chi-square per degree of freedom, not the p-value: p-values of clean
images underflow to zero and would tie. Round 1 can therefore differ slightly from the
chi-square row of the main table.
The predictions are in PREDICTIONS.md and were written before the first BOSSbase run.
"""
import argparse

import numpy as np
import pandas as pd

from src.adaptive import tier_map
from src.cv.chisquare import chi_square_stat
from src.metrics import compare_auc
from src.utils import load_config, load_gray, make_run_dir

COMPARISONS = [("P4", "1", "2"), ("P5", "2", "4"), ("control", "1", "control"),
               ("winner", "control", "4")]


def hunter_scores(img):
    """(whole image, most textured quarter); higher = more suspicious."""
    out = []
    for px in (img, img[tier_map(img) == 0]):
        stat, dof = chi_square_stat(px)
        out.append(-stat / dof if dof else -1e9)  # too little data: not suspicious
    return out


def run(cfg, seed=0):
    df = pd.read_csv(cfg["splits_csv"])
    te = df[df.split == "test"].sort_values("source_id")
    run_dir = make_run_dir(cfg["results_dir"], cfg["name"], cfg, seed, cfg["splits_csv"])

    covers = te[te.label == 0]

    def scores(d):
        # a missing row would pair a cover with the stego of another image
        if not len(d) or list(d.source_id) != list(covers.source_id):
            raise SystemExit(f"{cfg['splits_csv']}: covers and stegos do not match, "
                             "run python -m src.adaptive again")
        return np.array([hunter_scores(load_gray(p)) for p in d.path]).T

    cover = scores(covers)
    rounds, comps, saved = [], [], []
    for payload in cfg["payloads"]:
        rnd, ada = (scores(te[(te.placement == pl) & np.isclose(te.payload, payload)])
                    for pl in ("random", "adaptive"))
        S = {"1": (cover[0], rnd[0]), "2": (cover[0], ada[0]),
             "4": (cover[1], ada[1]), "control": (cover[1], rnd[1])}
        for r, (c, s) in S.items():
            rounds.append({"round": r, "payload": payload,
                           "auc": compare_auc(c, s, c, s, n_boot=1)["auc_a"]})
            saved.append(pd.DataFrame({"round": r, "payload": payload,
                                       "source_id": list(covers.source_id), "cover": c, "stego": s}))
        for name, a, b in COMPARISONS:
            comps.append({"prediction": name, "from": a, "to": b, "payload": payload,
                          **compare_auc(*S[a], *S[b], n_boot=cfg.get("n_boot", 1000))})
    rounds, comps = pd.DataFrame(rounds), pd.DataFrame(comps)
    rounds.to_csv(run_dir / "rounds.csv", index=False)
    comps.to_csv(run_dir / "comparisons.csv", index=False)
    pd.concat(saved).to_csv(run_dir / "test_scores.csv", index=False)
    print(rounds.pivot(index="round", columns="payload", values="auc").round(4).to_string())
    print(comps.round(4).to_string(index=False))
    return rounds, comps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/duel.yaml")
    a = ap.parse_args()
    run(load_config(a.config))


if __name__ == "__main__":
    main()
