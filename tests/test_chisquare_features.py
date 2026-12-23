import numpy as np
import pytest

from src.cv.block_features import FEATURES, Normalizer, block_features
from src.cv.chisquare import block_heatmap, chi_square_p, cumulative_curve, image_score
from src.stego import encode, message_length

rng = np.random.default_rng(0)
# smooth-ish natural-like image: strong pair imbalance in the cover
y, x = np.mgrid[0:128, 0:128]
cover = np.clip(100 + 40 * np.sin(x / 9) + 30 * np.cos(y / 13) + rng.normal(0, 2, x.shape),
                0, 255).astype(np.uint8)
cover = (cover & 0xFE)  # even values only: an extreme, clearly 'clean' histogram


def test_chi_square_flags_full_payload():
    st = encode(cover, rng.bytes(message_length(cover, 1.0)), 5)
    assert chi_square_p(st) > 0.5
    assert chi_square_p(cover) < 0.01


def test_too_little_data_returns_zero():
    assert chi_square_p(np.zeros((2, 2), np.uint8)) == 0.0


def test_sequential_heatmap_marks_top():
    st = encode(cover, rng.bytes(message_length(cover, 0.5)), None)  # top half
    hm = block_heatmap(st, 16)
    assert hm[:3].mean() > hm[-3:].mean()


def test_cumulative_curve_shape():
    xs, ps = cumulative_curve(cover, steps=10)
    assert len(xs) == len(ps) == 10 and xs[-1] == 1.0


def test_block_features_shape_and_order():
    img = rng.integers(0, 256, (256, 256), dtype=np.uint8)
    f = block_features(img)
    assert f.shape == (256, len(FEATURES))
    # first block = top-left 16x16
    assert np.isclose(f[0, 0], (img[:16, :16] & 1).mean())
    assert np.isclose(f[1, 0], (img[:16, 16:32] & 1).mean())


def test_lsb_features_move_with_embedding():
    st = encode(cover, rng.bytes(message_length(cover, 1.0)), 3)
    assert block_features(st)[:, 0].mean() > block_features(cover)[:, 0].mean() + 0.3


def test_normalizer_fit_on_train_only():
    tr = rng.normal(5, 2, (10, 4, 3)).astype(np.float32)
    n = Normalizer().fit(tr)
    z = n(tr).reshape(-1, 3)
    assert np.allclose(z.mean(0), 0, atol=1e-4) and np.allclose(z.std(0), 1, atol=1e-3)


def test_image_score_modes():
    assert 0 <= image_score(cover, "whole") <= 1
    assert 0 <= image_score(cover, "block_mean") <= 1


def test_feature_cache_roundtrip(tmp_path):
    """The .npz cache must load with allow_pickle=False and be reused."""
    from src.build_dataset import build
    from src.cv.block_features import extract, load_features
    cfg = {"out_dir": str(tmp_path / "d"), "seed": 0, "crop": 32,
           "splits": {"train": 0.5, "val": 0.25, "test": 0.25},
           "payloads": [1.0], "placements": ["random"]}
    build(cfg, synthetic=4)
    splits = tmp_path / "d" / "splits.csv"
    cache = tmp_path / "f.npz"
    X1 = extract(splits, cache)
    df, X2 = load_features(splits, cache)
    assert X2.shape == X1.shape and np.allclose(X1, X2)


def test_chi_square_by_hand():
    """Pairs (10, 0) and (10, 10): expected 5 and 10, so 25/5 + 0 = 5 with 1 degree of freedom."""
    from scipy.stats import chi2
    from src.cv.chisquare import chi_square_p, chi_square_stat
    px = np.repeat([0, 2, 3], 10).astype(np.uint8)
    assert chi_square_stat(px) == (5.0, 1)
    assert np.isclose(chi_square_p(px), chi2.sf(5.0, 1))


def test_feature_cache_notices_changes(tmp_path):
    """Another embedding seed or block size must not return the old features."""
    from src.build_dataset import build
    from src.cv.block_features import load_features
    cfg = {"out_dir": str(tmp_path), "seed": 0, "crop": 32, "payloads": [1.0],
           "placements": ["random"], "splits": {"train": 0.5, "val": 0.25, "test": 0.25}}
    build(cfg, synthetic=4)
    splits, cache = tmp_path / "splits.csv", tmp_path / "f.npz"
    X = load_features(splits, cache)[1]
    assert load_features(splits, cache, block=8)[1].shape[1] == 4 * X.shape[1]
    build({**cfg, "seed": 1}, synthetic=4)
    assert not np.array_equal(load_features(splits, cache)[1], X)
