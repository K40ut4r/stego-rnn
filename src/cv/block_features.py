"""Per-block features for the RNN track (plan section 7).

Each 256x256 image is cut into 16x16 blocks read left-to-right, top-to-bottom,
giving a sequence of 256 steps with these features per block:

 0 lsb_ones        fraction of ones in the LSB plane
 1 lsb_flips_h     horizontal bit changes in the LSB plane
 2 lsb_flips_v     vertical bit changes in the LSB plane
 3 mean_abs_diff   mean |neighbour difference| (horizontal + vertical)
 4 variance        pixel variance
 5 entropy         Shannon entropy of the block histogram (bits)
 6 chi2_stat       pairs-of-values chi-square statistic / dof; low = equalised = suspicious.
                   Also 0 when a block has too few repeated values (very noisy or saturated),
                   a known weakness: fixing it needs new features and retraining
 7 kv_mean_abs     mean |KV residual|
 8 kv_std          std of the KV residual

    python -m src.cv.block_features --splits data/splits.csv --out data/features.npz
"""
import argparse
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.cv.chisquare import chi_square_stat
from src.filters import KV, residual
from src.utils import file_sha, load_gray

FEATURES = ["lsb_ones", "lsb_flips_h", "lsb_flips_v", "mean_abs_diff", "variance",
            "entropy", "chi2_stat", "kv_mean_abs", "kv_std"]


def _blocks(a, b):
    h, w = a.shape
    return (a[:h - h % b, :w - w % b]
            .reshape(h // b, b, w // b, b).swapaxes(1, 2).reshape(-1, b, b))


def block_features(img, block=16):
    """(n_blocks, 9) float32 in raster order."""
    res = residual(img, KV)
    blocks = _blocks(img, block)
    rblocks = _blocks(res, block)
    out = np.zeros((len(blocks), len(FEATURES)), np.float32)
    for k, (b, r) in enumerate(zip(blocks, rblocks)):
        lsb = b & 1
        bi = b.astype(np.int16)
        hist = np.bincount(b.ravel(), minlength=256) / b.size
        nz = hist[hist > 0]
        stat, dof = chi_square_stat(b)
        out[k] = [
            lsb.mean(),
            (lsb[:, 1:] != lsb[:, :-1]).mean(),
            (lsb[1:, :] != lsb[:-1, :]).mean(),
            0.5 * (np.abs(np.diff(bi, axis=1)).mean() + np.abs(np.diff(bi, axis=0)).mean()),
            b.var(),
            -(nz * np.log2(nz)).sum(),
            stat / dof if dof else 0.0,
            np.abs(r).mean(),
            r.std(),
        ]
    return out


FEATURE_VERSION = 1  # raise it when block_features changes, so that old caches are rebuilt


def _cache_key(splits, block):
    """splits.csv holds every path and embedding seed, but not the crop size, so the first
    image is part of the key too."""
    first = pd.read_csv(splits, nrows=1).path.iloc[0]
    return f"{file_sha(splits)}-{file_sha(first)}-{block}-v{FEATURE_VERSION}"


def extract(splits, out, block=16):
    df = pd.read_csv(splits)
    feats = np.stack([block_features(load_gray(p), block) for p in df.path])
    part = Path(str(out) + ".part.npz")  # a disconnect must not leave half a file
    np.savez_compressed(part, X=feats, key=_cache_key(splits, block))
    os.replace(part, out)
    return feats


def load_features(splits, cache=None, block=16):
    """Features aligned with the rows of splits.csv; cached in an .npz."""
    df = pd.read_csv(splits)
    if cache and Path(cache).exists():
        try:
            with np.load(cache, allow_pickle=False) as z:
                if "key" in z and str(z["key"]) == _cache_key(splits, block):
                    return df, z["X"]
        except (OSError, ValueError, zipfile.BadZipFile):
            print(f"{cache}: damaged cache, computing the features again")
    if cache:
        return df, extract(splits, cache, block)
    return df, np.stack([block_features(load_gray(p), block) for p in df.path])


class Normalizer:
    """Per-feature z-score fitted on the training split only."""

    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.mean, self.std = flat.mean(0), flat.std(0) + 1e-6
        return self

    def __call__(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--out", default="data/features.npz")
    ap.add_argument("--block", type=int, default=16)
    a = ap.parse_args()
    X = extract(a.splits, a.out, a.block)
    print("features", X.shape, "->", a.out)


if __name__ == "__main__":
    main()
