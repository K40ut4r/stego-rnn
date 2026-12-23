import numpy as np
import pandas as pd
import pytest

from src.adaptive import build_adaptive, tier_map
from src.analysis import compare
from src.build_dataset import build
from src.cv.chisquare import chi_square_stat
from src.duel import hunter_scores, run
from src.utils import load_gray


def test_hunter_scores_use_whole_image_and_textured_quarter():
    img = np.random.default_rng(0).integers(90, 110, (64, 64)).astype(np.uint8)
    whole, quarter = hunter_scores(img)
    s, d = chi_square_stat(img)
    assert whole == -s / d
    s, d = chi_square_stat(img[tier_map(img) == 0])
    assert quarter == -s / d
    assert hunter_scores(np.full((64, 64), 7, np.uint8)) == [-1e9, -1e9]


def auc_of(rounds, name):
    return rounds[(rounds["round"] == name) & (rounds.payload == 0.1)].auc.iloc[0]


def test_duel_runs_end_to_end(tmp_path):
    build({"out_dir": str(tmp_path), "seed": 0, "crop": 64, "payloads": [1.0, 0.1],
           "placements": ["random"], "splits": {"train": 0.3, "val": 0.2, "test": 0.5}}, synthetic=12)
    build_adaptive(tmp_path / "splits.csv", tmp_path)
    rounds, comps = run({"name": "duel", "splits_csv": str(tmp_path / "splits_adaptive.csv"),
                         "results_dir": str(tmp_path / "r"), "payloads": [1.0, 0.1], "n_boot": 20})
    assert set(rounds["round"]) == {"1", "2", "4", "control"} and len(rounds) == 8
    # each round uses the right images and the right hunter (0 = whole image, 1 = quarter)
    df = pd.read_csv(tmp_path / "splits_adaptive.csv")
    te = df[df.split == "test"].set_index(["source_id", "placement", "payload"]).path
    saved = pd.read_csv(next((tmp_path / "r").glob("duel_s*")) / "test_scores.csv")
    for rnd, placement, k in (("1", "random", 0), ("2", "adaptive", 0), ("4", "adaptive", 1),
                              ("control", "random", 1)):
        for r in saved[(saved["round"] == rnd) & (saved.payload == 0.1)].itertuples():
            assert r.cover == pytest.approx(hunter_scores(load_gray(te[r.source_id, "none", 0.0]))[k])
            assert r.stego == pytest.approx(hunter_scores(load_gray(te[r.source_id, placement, 0.1]))[k])
    # P4 is whole image on random -> adaptive; P5 is whole image -> quarter, both on adaptive
    at10 = comps[comps.payload == 0.1].set_index("prediction")
    assert at10.auc_a["P4"] == auc_of(rounds, "1") and at10.auc_b["P4"] == auc_of(rounds, "2")
    assert at10.auc_a["P5"] == auc_of(rounds, "2") and at10.auc_b["P5"] == auc_of(rounds, "4")
    assert at10.auc_a["winner"] == auc_of(rounds, "control")
    assert at10.auc_b["winner"] == auc_of(rounds, "4")
    # at 100 % both placements write the same number of bits to every pixel: scores stay close
    auc = rounds.set_index(["round", "payload"]).auc
    assert abs(auc["1", 1.0] - auc["2", 1.0]) < 0.3
    assert (comps.ci_low <= comps.ci_high).all()
    # one cover and one stego of different images missing: same length, wrong pairs
    ids = sorted(df[df.split == "test"].source_id.unique())
    bad = df[~((df.source_id == ids[0]) & (df.label == 0)) & ~((df.source_id == ids[-1]) & (df.label == 1))]
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(SystemExit):
        run({"name": "bad", "splits_csv": str(tmp_path / "bad.csv"), "results_dir": str(tmp_path / "r"),
             "payloads": [0.1], "n_boot": 5})


def _scores(folder, ids, stego):
    folder.mkdir()
    pd.DataFrame({"source_id": ids * 2, "label": [0] * len(ids) + [1] * len(ids),
                  "payload": [0.0] * len(ids) + [0.1] * len(ids),
                  "score": [0.0] * len(ids) + stego}).to_csv(folder / "test_scores_p010.csv", index=False)
    (folder / "metrics.csv").write_text("model\n")  # written last by a finished run
    return folder


def test_compare_pairs_runs_by_source(tmp_path):
    a = _scores(tmp_path / "a", [1, 2, 3, 4], [1.0, 1.0, 1.0, 1.0])
    b = _scores(tmp_path / "b", [4, 3, 2, 1], [1.0, 1.0, -1.0, -1.0])
    r = compare(a, b).iloc[0]
    assert (r.payload, r.auc_a, r.auc_b, r["diff"]) == (0.1, 1.0, 0.5, -0.5)
    with pytest.raises(SystemExit):
        compare(a, _scores(tmp_path / "c", [1, 2, 3, 9], [1.0] * 4))
