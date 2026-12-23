import numpy as np
import pandas as pd
from PIL import Image

import src.train_rnn as train_rnn
from src.analysis import compare, figures, order
from src.build_dataset import build
from src.utils import load_config


def test_figures_accepts_numeric_example_id(tmp_path):
    """BOSSbase ids are read from CSV as integers, but --example arrives as text."""
    rng = np.random.default_rng(0)
    rows = []
    for sid, split in ((7, "test"), (12, "test"), (3, "val")):
        for label, payload, placement in ((0, 0.0, "none"), (1, 1.0, "random"),
                                          (1, 1.0, "sequential")):
            p = tmp_path / f"{sid}_{label}_{placement}.png"
            Image.fromarray(rng.integers(90, 150, (64, 64)).astype(np.uint8)).save(p)
            rows.append(dict(source_id=sid, split=split, label=label, payload=payload,
                             placement=placement, path=str(p)))
    csv = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    figures(csv, tmp_path / "fig", example="12")
    assert (tmp_path / "fig" / "pair_hist_12.png").exists()


def test_order_keeps_runs_without_a_placement_column(tmp_path, capsys):
    for name, extra in (("new", {"placement": "random"}), ("old", {})):
        (tmp_path / name).mkdir()
        pd.DataFrame([{"model": f"{name}_model", "payload": 0.1, "test_auc": 0.6, **extra}]).to_csv(
            tmp_path / name / "metrics.csv", index=False)
    order([tmp_path / "new", tmp_path / "old"])
    out = capsys.readouterr().out
    assert "new_model" in out and "old_model" in out


def test_shuffle_control_differs_only_in_block_order(tmp_path, monkeypatch, capsys):
    """Train both real configs on tiny images, then compare the files they write."""
    build({"out_dir": str(tmp_path), "seed": 0, "crop": 64, "payloads": [0.1],
           "placements": ["sequential"], "splits": {"train": 0.4, "val": 0.3, "test": 0.3}}, synthetic=10)
    flags, real = [], train_rnn.maybe_shuffle
    monkeypatch.setattr(train_rnn, "maybe_shuffle",
                        lambda x, on, gen: (flags.append(on), real(x, on, gen))[1])
    names = ["rnn_lstm_sequential", "rnn_lstm_sequential_shuffled"]
    cfgs = [load_config(f"configs/{n}.yaml") for n in names]
    assert {k for k in cfgs[0] if cfgs[0][k] != cfgs[1][k]} == {"name", "shuffle_order"}
    for c, n, on in zip(cfgs, names, (False, True)):
        flags.clear()
        c.update(splits_csv=str(tmp_path / "splits.csv"), features_cache=None, results_dir=str(tmp_path),
                 curriculum=[{"payload": 0.1, "epochs": 1}], model_kw={"hidden": 4, "layers": 1})
        train_rnn.run(c, 0, f"configs/{n}.yaml", do_test=True)
        assert flags == [on] * 4  # train, val, threshold, test: one batch each
    res = compare(tmp_path / f"{names[0]}_s0", tmp_path / f"{names[1]}_s0")
    assert list(res.payload) == [0.1]
    assert "settings that differ: name, shuffle_order" in capsys.readouterr().out


def test_statistical_figures(tmp_path, monkeypatch):
    from src.cv import stat_figures
    build({"out_dir": str(tmp_path), "seed": 0, "crop": 64, "payloads": [1.0],
           "placements": ["random"], "splits": {"train": 0.2, "val": 0.2, "test": 0.6}}, synthetic=10)
    for name in ("chi", "rnn"):
        pd.DataFrame({"payload": 1.0, "transform": ["none", "jpeg95"], "auc": [0.9, 0.6]}).to_csv(
            tmp_path / f"{name}.csv", index=False)
    monkeypatch.setattr("sys.argv", ["x", "--splits", str(tmp_path / "splits.csv"), "--out",
                                     str(tmp_path / "f"), "--chisquare", str(tmp_path / "chi.csv"),
                                     "--rnn", str(tmp_path / "rnn.csv")])
    stat_figures.main()
    assert {p.name for p in (tmp_path / "f").iterdir()} == {
        "usage_estimates.png", "clean_false_positives.png", "robustness.png"}
