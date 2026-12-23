import numpy as np
import pytest
import torch

from src.models.rnn import build_model, n_params
from src.robustness import jpeg, resize_back, salt_pepper, transforms
from src.stego import decode, encode
from src.train_rnn import maybe_shuffle


@pytest.mark.parametrize("kind", ["lstm", "gru", "mlp"])
def test_model_shapes(kind):
    m = build_model(kind, 9, hidden=16).eval()
    assert m(torch.randn(3, 256, 9)).shape == (3,)
    assert n_params(m) > 0


def test_mlp_ignores_order():
    m = build_model("mlp", 9).eval()
    x = torch.randn(2, 256, 9)
    xs = maybe_shuffle(x, True, torch.Generator().manual_seed(0))
    assert torch.allclose(m(x), m(xs), atol=1e-5)
    assert not torch.equal(x, xs)


def test_shuffle_keeps_block_contents():
    x = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    xs = maybe_shuffle(x, True, torch.Generator().manual_seed(1))
    assert not torch.equal(x, xs)
    for before, after in zip(x, xs):  # whole blocks move; their features stay together
        assert sorted(map(tuple, before.tolist())) == sorted(map(tuple, after.tolist()))


def test_lstm_learns_toy_task():
    torch.manual_seed(0)
    x = torch.randn(64, 32, 4)
    y = (x[:, :, 0].mean(1) > 0).float()
    m = build_model("lstm", 4, hidden=16, layers=1, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(150):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x), y)
        loss.backward(); opt.step()
    assert ((m(x) > 0).float() == y).float().mean() > 0.9


def test_transforms_keep_shape_and_dtype():
    img = np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8)
    rng = np.random.default_rng(0)
    for name, f in transforms().items():
        out = f(img, rng)
        assert out.shape == img.shape and out.dtype == np.uint8, name


def test_robustness_run_decodes(tmp_path):
    """End to end on a tiny synthetic set: no transform -> every stego decodes."""
    from src.build_dataset import build
    from src.robustness import chi_scorer, run
    cfg = {"out_dir": str(tmp_path / "d"), "seed": 0, "crop": 64,
           "splits": {"train": 0.4, "val": 0.2, "test": 0.4},
           "payloads": [1.0], "placements": ["random"]}
    build(cfg, synthetic=6)
    res = run({"name": "rb", "splits_csv": str(tmp_path / "d" / "splits.csv"),
               "results_dir": str(tmp_path / "r"), "payloads": [1.0],
               "transforms": ["none", "jpeg75"]}, chi_scorer(), "chisquare")
    r = res.set_index("transform")
    assert r.loc["none", "decode_success"] == 1.0
    assert r.loc["jpeg75", "decode_success"] == 0.0


def test_lsb_is_fragile():
    img = np.random.default_rng(1).integers(0, 256, (64, 64), dtype=np.uint8)
    st = encode(img, b"hello world", 9)
    assert decode(transforms()["none"](st, None), 9) == b"hello world"
    assert decode(jpeg(st, 75), 9) is None
    assert decode(resize_back(st, 0.75), 9) is None
