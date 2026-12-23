"""Robustness study (plan section 9).

Each transformation is applied to BOTH cover and stego test images, without
retraining. Detection (AUC) and decoding (success rate) are measured
separately. LSB is fragile: expect both to collapse in many cases; that is a
finding, not a bug.

    python -m src.robustness --config configs/robustness.yaml
    python -m src.robustness --config configs/robustness.yaml --rnn results/rnn_lstm_s0/model_p100.pt
"""
import argparse

import cv2
import numpy as np
import pandas as pd

from src.cv.chisquare import image_score
from src.metrics import detection_metrics
from src.stego import decode
from src.utils import load_config, load_gray, make_run_dir


def gaussian_noise(img, sigma, rng):
    return np.clip(np.round(img + rng.normal(0, sigma, img.shape)), 0, 255).astype(np.uint8)


def salt_pepper(img, amount, rng):
    out = img.copy()
    m = rng.random(img.shape)
    out[m < amount / 2] = 0
    out[(m >= amount / 2) & (m < amount)] = 255
    return out


def resize_back(img, scale):
    h, w = img.shape
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg(img, quality):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def transforms():
    """name -> f(img, rng)."""
    return {
        "none": lambda im, r: im,
        "gauss_s1": lambda im, r: gaussian_noise(im, 1, r),
        "gauss_s3": lambda im, r: gaussian_noise(im, 3, r),
        "sp_0.1%": lambda im, r: salt_pepper(im, 0.001, r),
        "sp_1%": lambda im, r: salt_pepper(im, 0.01, r),
        "median3": lambda im, r: cv2.medianBlur(im, 3),
        "gblur3": lambda im, r: cv2.GaussianBlur(im, (3, 3), 0),
        "resize0.75": lambda im, r: resize_back(im, 0.75),
        "jpeg95": lambda im, r: jpeg(im, 95),
        "jpeg75": lambda im, r: jpeg(im, 75),
    }


def chi_scorer(mode="whole"):
    return lambda imgs: np.array([image_score(im, mode) for im in imgs])


def rnn_scorer(ckpt_path):
    import torch
    from src.cv.block_features import block_features
    from src.models.rnn import build_model
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ck["kind"], ck["n_features"], **ck.get("model_kw", {}))
    model.load_state_dict(ck["state"])
    model.eval()

    def score(imgs):
        X = np.stack([block_features(im) for im in imgs])
        X = ((X - ck["norm_mean"]) / ck["norm_std"]).astype(np.float32)
        if ck.get("shuffle_order"):  # score a shuffled model the way it was trained
            rng = np.random.default_rng(0)
            X = np.stack([x[rng.permutation(len(x))] for x in X])
        with torch.no_grad():
            return model(torch.from_numpy(X)).numpy()
    return score


def run(cfg, scorer, scorer_name, seed=0):
    df = pd.read_csv(cfg["splits_csv"])
    run_dir = make_run_dir(cfg["results_dir"], f"{cfg['name']}_{scorer_name}", cfg, seed,
                           cfg["splits_csv"])
    te = df[df.split == "test"]
    tf = transforms()
    names = cfg.get("transforms", list(tf))
    rows = []
    for placement in cfg.get("placements", ["random"]):
        for payload in cfg["payloads"]:
            sub = te[(te.label == 0) | (np.isclose(te.payload, payload) & (te.placement == placement))]
            imgs = [load_gray(p) for p in sub.path]
            for name in names:
                rng = np.random.default_rng(seed)
                t_imgs = [tf[name](im, rng) for im in imgs]
                s = scorer(t_imgs)
                m = detection_metrics(sub.label, s, np.median(s))
                st = sub.label.values == 1
                keys = [int(k) if pl == "random" else None
                        for k, pl in zip(sub.seed[st], sub.placement[st])]
                st_imgs = [im for im, is_st in zip(t_imgs, st) if is_st]
                ok = [decode(im, k) is not None for im, k in zip(st_imgs, keys)]
                rows.append({"scorer": scorer_name, "placement": placement, "payload": payload,
                             "transform": name, "auc": m["auc"],
                             "decode_success": float(np.mean(ok)) if ok else float("nan")})
                print(rows[-1])
    res = pd.DataFrame(rows)
    res.to_csv(run_dir / "robustness.csv", index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/robustness.yaml")
    ap.add_argument("--rnn", default=None, help="RNN checkpoint; default is the chi-square scorer")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.rnn:
        # one checkpoint scores every payload; run.json records which one
        run({**cfg, "checkpoint": a.rnn}, rnn_scorer(a.rnn), "rnn")
    else:
        run(cfg, chi_scorer(cfg.get("chi_mode", "whole")), "chisquare")


if __name__ == "__main__":
    main()
