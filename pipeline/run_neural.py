import os
if os.path.isdir("/media/ghaedi/Data/amazonDA"):
    os.chdir("/media/ghaedi/Data/amazonDA")      # the folder that contains parquet/

import time
import numpy as np
import pandas as pd
import duckdb
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

from features import PairFeatures
from neural_data import prepare
from run_supervised import boot, ci, best_threshold, prf

SEED = 42
N_TRIALS = 6          # random-search trials per architecture (seed 0, selected on validation)
N_SEEDS = 3           # final models per family, different seeds -> variability
MAX_EPOCHS = 40
PATIENCE = 6          # early stopping on validation PR-AUC
BATCH = 512
N_BOOT = 200
SPACE = {"hidden": [128, 256, 512], "dropout": [0.2, 0.3, 0.5],
         "lr": [3e-4, 1e-3], "wd": [1e-5, 1e-4, 1e-3]}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PairMLP(nn.Module):
    def __init__(self, d_in, h, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Siamese(nn.Module):
    """One shared encoder per item; the pair representation is symmetric in (A, B):
    [h_a * h_b, |h_a - h_b|, h_a + h_b, cosine of the raw text embeddings]."""

    def __init__(self, d_item, h, p):
        super().__init__()
        z = h // 2
        self.enc = nn.Sequential(nn.Linear(d_item, h), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h, z), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(3 * z + 1, z), nn.ReLU(), nn.Dropout(p),
                                  nn.Linear(z, 1))

    def forward(self, xa, xb, cos):
        ha, hb = self.enc(xa), self.enc(xb)
        return self.head(torch.cat([ha * hb, (ha - hb).abs(), ha + hb, cos[:, None]], 1)).squeeze(-1)


class Data:
    """All tensors live on the device; a batch is a gather over row indices."""

    def __init__(self, d, y):
        self.E = torch.tensor(d["E"], device=dev)
        self.IM = torch.tensor(d["IM"], device=dev)
        self.XS = torch.tensor(d["XS"], device=dev)
        self.ia = torch.tensor(d["ia"], device=dev)
        self.ib = torch.tensor(d["ib"], device=dev)
        self.y = torch.tensor(np.nan_to_num(y.astype(np.float32)), device=dev)

    def inputs(self, kind, idx):
        a, b = self.ia[idx], self.ib[idx]
        u, v = self.E[a], self.E[b]
        cos = (u * v).sum(1)
        if kind == "siamese":
            return (self.IM[a], self.IM[b], cos)
        parts = []
        if kind in ("text", "hybrid"):
            parts += [u * v, (u - v).abs(), cos[:, None]]
        if kind in ("struct", "hybrid"):
            parts.append(self.XS[idx])
        return (torch.cat(parts, 1),)


def build(kind, cfg, data):
    probe = data.inputs(kind, torch.arange(2, device=dev))
    if kind == "siamese":
        return Siamese(probe[0].shape[1], cfg["hidden"], cfg["dropout"]).to(dev)
    return PairMLP(probe[0].shape[1], cfg["hidden"], cfg["dropout"]).to(dev)


@torch.no_grad()
def predict(model, kind, data, idx):
    model.eval()
    out = []
    for s in range(0, len(idx), 8192):
        out.append(torch.sigmoid(model(*data.inputs(kind, idx[s:s + 8192]))).cpu())
    return torch.cat(out).numpy()


def train(kind, cfg, seed, data, tr, va, yva):
    torch.manual_seed(seed)
    model = build(kind, cfg, data)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    loss_fn = nn.BCEWithLogitsLoss()
    best, state, bad = -1.0, None, 0
    for _ in range(MAX_EPOCHS):
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        for s in range(0, len(perm), BATCH):
            b = perm[s:s + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(*data.inputs(kind, b)), data.y[b])
            loss.backward()
            opt.step()
        ap = average_precision_score(yva, predict(model, kind, data, va))
        if ap > best:
            best, bad = ap, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    return model, best


def rank01(s):
    return pd.Series(s).rank().to_numpy() / len(s)


def main():
    rng = np.random.default_rng(SEED)
    con = duckdb.connect()
    ds, Xs, Xt, ns, nt = PairFeatures(con, "parquet").build()
    role, y = ds["role"].to_numpy(), ds["label"].to_numpy()
    tr_np = np.where(role == "train_labeled")[0]
    V = np.where(role == "val")[0]
    T = np.where(role == "test")[0]
    yva, yte = y[V].astype(int), y[T].astype(int)

    d = prepare(con, ds, Xs)
    data = Data(d, y)
    tr = torch.tensor(tr_np, device=dev)
    va = torch.tensor(V, device=dev)
    te = torch.tensor(T, device=dev)
    print(f"device {dev} | labeled train {len(tr_np):,} | val {len(V):,} | test {len(T):,} "
          f"| item matrix {d['IM'].shape}")

    # ---- tuning (validation only) ----
    log, best_cfg = [], {}
    for kind in ("hybrid", "siamese"):
        best = (-1, None)
        for t in range(N_TRIALS):
            cfg = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
            t0 = time.time()
            _, ap = train(kind, cfg, 0, data, tr, va, yva)
            log.append({"arch": kind, "params": str(cfg), "val_pr_auc": ap})
            print(f"tune {kind} {t + 1}/{N_TRIALS} val PR-AUC {ap:.4f} ({time.time() - t0:.0f}s) {cfg}")
            if ap > best[0]:
                best = (ap, cfg)
        best_cfg[kind] = best[1]
    best_cfg["text"] = best_cfg["struct"] = best_cfg["hybrid"]   # same config for the ablations

    # ---- final models: N_SEEDS seeds per family ----
    families = {"mlp_struct": "struct", "mlp_text": "text", "mlp_hybrid": "hybrid", "siamese": "siamese"}
    val_s, test_s, per_seed = {}, {}, {}
    for name, kind in families.items():
        vs, ts, aps = [], [], []
        for s in range(N_SEEDS):
            m, _ = train(kind, best_cfg[kind], 100 + s, data, tr, va, yva)
            vs.append(predict(m, kind, data, va))
            ts.append(predict(m, kind, data, te))
            aps.append(average_precision_score(yte, ts[-1]))
        val_s[name], test_s[name], per_seed[name] = np.mean(vs, 0), np.mean(ts, 0), aps
        print(f"trained {name}: test PR-AUC per seed {np.round(aps, 4)}")

    # ---- references from the boosting run (same test rows, same order) ----
    P = con.execute("SELECT * FROM 'reports/test_predictions.parquet'").df()
    assert (P["item_a"].to_numpy() == ds.loc[T, "item_a"].to_numpy()).all() and \
           (P["item_b"].to_numpy() == ds.loc[T, "item_b"].to_numpy()).all(), "row order mismatch"
    test_s["hybrid_HGB"], test_s["hybrid_LR"] = P["hybrid_HGB"].to_numpy(), P["hybrid_LR"].to_numpy()

    # ---- ensembles (fixed a priori, not chosen on the test set) ----
    val_s["neural_ensemble"] = (val_s["mlp_hybrid"] + val_s["siamese"]) / 2
    test_s["neural_ensemble"] = (test_s["mlp_hybrid"] + test_s["siamese"]) / 2
    test_s["full_ensemble"] = np.mean([rank01(test_s[k]) for k in
                                       ("hybrid_HGB", "hybrid_LR", "mlp_hybrid", "siamese")], axis=0)

    cold = ds.loc[T, "cold"].to_numpy()
    unseen = ~ds.loc[T, "seen_in_train"].to_numpy()
    idx = rng.integers(0, len(yte), (N_BOOT, len(yte)))
    rows, boots = [], {}
    for name, st in test_s.items():
        bp = boot(yte, st, idx, average_precision_score)
        ba = boot(yte, st, idx, roc_auc_score)
        boots[name] = bp
        row = {"model": name, "test_roc_auc": roc_auc_score(yte, st), "roc_ci": "%.3f-%.3f" % ci(ba),
               "test_pr_auc": average_precision_score(yte, st), "pr_ci": "%.3f-%.3f" % ci(bp)}
        if name in per_seed:
            row["pr_auc_seed_mean"] = float(np.mean(per_seed[name]))
            row["pr_auc_seed_std"] = float(np.std(per_seed[name], ddof=1))
        if name in val_s:                                   # threshold chosen on validation only
            p_, r_, f_ = prf(yte, st, best_threshold(yva, val_s[name]))
            row.update({"val_pr_auc": average_precision_score(yva, val_s[name]),
                        "precision": p_, "recall": r_, "f1": f_})
        for tag, m in (("cold", cold), ("unseen", unseen)):
            row[f"pr_auc_{tag}"] = average_precision_score(yte[m], st[m])
        rows.append(row)
    R = pd.DataFrame(rows)
    os.makedirs("reports", exist_ok=True)
    R.to_csv("reports/results_neural.csv", index=False)
    pd.DataFrame(log).to_csv("reports/neural_tuning_log.csv", index=False)
    out = ds.loc[T, ["item_a", "item_b", "cat_a", "cat_b", "label", "cold", "seen_in_train"]].reset_index(drop=True)
    for k, v in test_s.items():
        out[k] = v
    con.register("out_df", out)
    con.execute("COPY (SELECT * FROM out_df) TO 'reports/test_predictions_neural.parquet' (FORMAT parquet)")

    pd.set_option("display.width", 250)
    print(R.round(3).to_string(index=False))
    print("\nsearch space:", SPACE, f"| {N_TRIALS} trials per architecture | selection: val PR-AUC")
    print("chosen configs:", {k: best_cfg[k] for k in ("hybrid", "siamese")})
    print("\npaired bootstrap of test PR-AUC differences (95% CI, test pairs only):")
    for a, b in (("mlp_hybrid", "hybrid_HGB"), ("siamese", "hybrid_HGB"), ("neural_ensemble", "hybrid_HGB"),
                 ("full_ensemble", "hybrid_HGB"), ("mlp_hybrid", "mlp_text"), ("mlp_hybrid", "mlp_struct")):
        dd = boots[a] - boots[b]
        lo, hi = ci(dd)
        print(f"  {a} - {b}: {np.nanmean(dd):+.4f} [{lo:+.4f}, {hi:+.4f}] "
              f"{'significant' if lo > 0 or hi < 0 else 'not significant'}")


if __name__ == "__main__":
    main()