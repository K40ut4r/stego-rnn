"""Train and evaluate LSTM / GRU / MLP on block-feature sequences (plan 7, 8).

    python -m src.train_rnn --config configs/rnn_lstm.yaml --test
    python -m src.train_rnn --config configs/rnn_gru.yaml --test
    python -m src.train_rnn --config configs/rnn_mlp.yaml --test
    python -m src.train_rnn --config configs/rnn_lstm_shuffled.yaml --test   # order test
    python -m src.train_rnn --config configs/rnn_lstm_sequential.yaml --test # sequential placement

Same curriculum, early stopping and frozen-threshold rules as the CNN track.
Feature normalisation is fitted on train only. With ``shuffle_order: true``
every sequence gets its own random block order (new ones at each training epoch,
fixed ones in val and test), so the model cannot use position or order.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.cv.block_features import Normalizer, load_features
from src.metrics import choose_threshold, detection_metrics
from src.models.rnn import build_model, n_params
from src.utils import (clear_outputs, copy_config, finished_run, load_config, make_run_dir,
                       seed_everything)


def select(df, split, payload, placement):
    m = (df.split == split) & ((df.label == 0) | (np.isclose(df.payload, payload)
                                                  & (df.placement == placement)))
    return np.where(m.values)[0]


def maybe_shuffle(x, on, gen):
    if not on:
        return x
    perm = torch.argsort(torch.rand(x.shape[0], x.shape[1], generator=gen), dim=1)
    return torch.gather(x, 1, perm.unsqueeze(-1).expand_as(x))


@torch.no_grad()
def predict(model, X, device, shuffle=False, seed=0, bs=128):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, len(X), bs):
        x = maybe_shuffle(torch.from_numpy(X[i:i + bs]), shuffle, gen)
        out.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_stage(model, Xtr, ytr, Xva, yva, cfg, device, seed, log):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32)))
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    gen = torch.Generator().manual_seed(seed + 1)
    shuffle = cfg.get("shuffle_order", False)
    best, state, bad = -1.0, None, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl:
            x = maybe_shuffle(x, shuffle, gen).to(device)
            y = y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        auc = detection_metrics(yva, predict(model, Xva, device, shuffle, seed), 0.0)["auc"]
        log.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_auc": auc,
                    "sec": time.time() - t0})
        print(f"  epoch {epoch:3d} loss {tot / max(n, 1):.4f} val_auc {auc:.4f}")
        if auc > best + 1e-4:
            best, bad = auc, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.get("patience", 10):
                break
    if state:
        model.load_state_dict(state)
    return best


def run(cfg, seed, cfg_path, do_test=False, force=False):
    done = None if force else finished_run(cfg["results_dir"], cfg["name"], cfg, seed,
                                           cfg["splits_csv"], do_test)
    if done is not None:
        return done
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, X = load_features(cfg["splits_csv"], cfg.get("features_cache"), cfg.get("block", 16))
    run_dir = make_run_dir(cfg["results_dir"], cfg["name"], cfg, seed, cfg["splits_csv"])
    clear_outputs(run_dir)
    copy_config(cfg_path, run_dir)
    norm = Normalizer().fit(X[(df.split == "train").values])  # train only
    Xn = norm(X)
    y = df.label.values
    placement = cfg.get("placement", "random")
    shuffle = cfg.get("shuffle_order", False)
    model = build_model(cfg["kind"], X.shape[-1], **cfg.get("model_kw", {})).to(device)
    print(f"{cfg['kind']}: {n_params(model):,} parameters, sequence {X.shape[1]} x {X.shape[2]}")

    rows, log, t0 = [], [], time.time()
    for st in cfg["curriculum"]:
        p = st["payload"]
        print(f"stage payload={p}")
        scfg = {**cfg, **st}
        tr, va = select(df, "train", p, placement), select(df, "val", p, placement)
        slog = []
        best = train_stage(model, Xn[tr], y[tr], Xn[va], y[va], scfg, device, seed, slog)
        log += [{**r, "payload": p} for r in slog]
        thr = choose_threshold(y[va], predict(model, Xn[va], device, shuffle, seed))
        tag = f"p{int(p * 100):03d}"
        torch.save({"kind": cfg["kind"], "state": model.state_dict(), "threshold": thr,
                    "norm_mean": norm.mean, "norm_std": norm.std, "n_features": X.shape[-1],
                    "model_kw": cfg.get("model_kw", {}), "shuffle_order": shuffle}, run_dir / f"model_{tag}.pt")
        row = {"model": cfg["kind"] + ("_shuffled" if shuffle else ""), "placement": placement,
               "seed": seed, "payload": p, "val_auc": best, "threshold": thr,
               "params": n_params(model)}
        if do_test:
            te = select(df, "test", p, placement)
            s = predict(model, Xn[te], device, shuffle, seed)
            m = detection_metrics(y[te], s, thr)
            row.update({f"test_{k}": v for k, v in m.items()})
            out = df.iloc[te][["source_id", "path", "label", "payload", "placement"]].copy()
            out["score"], out["pred"], out["model"] = s, (s >= thr).astype(int), row["model"]
            out.to_csv(run_dir / f"test_scores_{tag}.csv", index=False)
            out[out.pred != out.label].to_csv(run_dir / f"errors_{tag}.csv", index=False)
        rows.append(row)
    pd.DataFrame(log).to_csv(run_dir / "train_log.csv", index=False)
    res = pd.DataFrame(rows)
    res["train_sec_total"] = time.time() - t0
    res.to_csv(run_dir / "metrics.csv", index=False)
    print(res.to_string(index=False))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--force", action="store_true", help="train again even if this run is finished")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for s in a.seeds or cfg.get("seeds", [0]):
        run(cfg, s, a.config, a.test, a.force)


if __name__ == "__main__":
    main()
