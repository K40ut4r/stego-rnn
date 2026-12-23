"""The rules behind every number: train only for fitting, validation for the threshold."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

import src.train_rnn as train_rnn
from src.analysis import compare
from src.build_dataset import build
from src.cv import chisquare
from src.metrics import choose_threshold
from src.models.rnn import build_model
from src.utils import load_config, load_gray

SPLITS = {"train": 0.4, "val": 0.3, "test": 0.3}


@pytest.fixture
def data(tmp_path):
    build({"out_dir": str(tmp_path), "seed": 0, "crop": 64, "payloads": [1.0, 0.1],
           "placements": ["random", "sequential"], "splits": SPLITS}, synthetic=20)
    return tmp_path


def config(data, **over):
    cfg = load_config("configs/rnn_smoke.yaml")
    cfg.update(splits_csv=str(data / "splits.csv"), results_dir=str(data), features_cache=None,
               curriculum=[{"payload": 1.0, "epochs": 1}], model_kw={"hidden": 4, "layers": 1})
    return {**cfg, **over}


def test_select_takes_only_the_requested_rows(data):
    df = pd.read_csv(data / "splits.csv")
    got = df.iloc[train_rnn.select(df, "val", 0.1, "sequential")]
    n = df[(df.split == "val") & (df.label == 0)].source_id.nunique()
    assert set(got.split) == {"val"} and len(got) == 2 * n
    stego = got[got.label == 1]
    assert set(stego.payload) == {0.1} and set(stego.placement) == {"sequential"}


def test_fit_on_train_and_threshold_on_validation(data, monkeypatch):
    """Shift each split by a different amount: a leak would change the saved mean or threshold."""
    df = pd.read_csv(data / "splits.csv")
    shift = df.split.map({"train": 0.0, "val": 3.0, "test": 50.0}).values[:, None, None]
    X = (np.random.default_rng(0).normal(size=(len(df), 16, 9)) + shift).astype(np.float32)
    X[df.label.values == 1] += 0.5
    monkeypatch.setattr(train_rnn, "load_features", lambda *a: (df, X))
    seen, real = [], train_rnn.train_stage
    monkeypatch.setattr(train_rnn, "train_stage",
                        lambda m, a, b, c, d, *r: (seen.append((a, c)), real(m, a, b, c, d, *r))[1])
    train_rnn.run(config(data), 0, "configs/rnn_smoke.yaml", do_test=True)

    ck = torch.load(data / "rnn_smoke_s0" / "model_p100.pt", weights_only=False)
    train = X[(df.split == "train").values].reshape(-1, 9)
    assert np.allclose(ck["norm_mean"], train.mean(0), atol=1e-4)
    Xn = ((X - ck["norm_mean"]) / ck["norm_std"]).astype(np.float32)
    tr, va = (train_rnn.select(df, s, 1.0, "random") for s in ("train", "val"))
    assert np.allclose(seen[0][0], Xn[tr], atol=1e-4) and np.allclose(seen[0][1], Xn[va], atol=1e-4)
    model = build_model(ck["kind"], 9, **ck["model_kw"])
    model.load_state_dict(ck["state"])
    want = choose_threshold(df.label.values[va], train_rnn.predict(model, Xn[va], "cpu"))
    assert ck["threshold"] == pytest.approx(want, abs=1e-5)


def test_chi_square_threshold_comes_from_validation(data):
    cfg = {"name": "chi", "splits_csv": str(data / "splits.csv"), "results_dir": str(data),
           "payloads": [1.0], "placements": ["random"]}
    res = chisquare.evaluate(cfg)
    df = pd.read_csv(data / "splits.csv")
    va = df.iloc[train_rnn.select(df, "val", 1.0, "random")]
    want = choose_threshold(va.label, [chisquare.image_score(load_gray(p)) for p in va.path])
    assert res.threshold.iloc[0] == pytest.approx(want)


def test_compare_refuses_unfinished_and_unequal_runs(data):
    for name in ("a", "b"):
        train_rnn.run(config(data, name=name), 0, "configs/rnn_smoke.yaml", do_test=True)
    a, b = data / "a_s0", data / "b_s0"
    assert len(compare(a, b)) == 1
    meta = json.loads((b / "run.json").read_text())
    assert meta["environment"]["numpy"] == np.__version__
    meta["config"]["curriculum"][0]["epochs"] = 99
    (b / "run.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="not a fair comparison"):
        compare(a, b)
    (a / "metrics.csv").unlink()
    with pytest.raises(SystemExit, match="unfinished"):
        compare(a, b)
