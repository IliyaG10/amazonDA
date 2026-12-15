import os
if os.path.isdir("/media/ghaedi/Data/amazonDA"):
    os.chdir("/media/ghaedi/Data/amazonDA")      # the folder that contains parquet/

import time
import numpy as np
import pandas as pd
import duckdb
from sklearn.metrics import average_precision_score

import run_semisupervised as rs
from features import PairFeatures

SEED = 42
FRACTIONS = [0.01, 0.05]
N_REPEAT = 2
# one-factor-at-a-time around the previous default (cap 20000, weight 0.5, tau 0.8, both sources)
# k = max pseudo-labels per class per round, as a multiple of the number of real labels
CONFIGS = [
    {"name": "previous_default", "source": "both", "tau": 0.8, "cap": 20000, "w": 0.5},
    {"name": "source=hidden_only", "source": "hidden", "tau": 0.8, "cap": 20000, "w": 0.5},
    {"name": "source=pool_only", "source": "pool", "tau": 0.8, "cap": 20000, "w": 0.5},
    {"name": "budget=1x labels", "source": "both", "tau": 0.8, "k": 1, "w": 0.5},
    {"name": "budget=5x labels", "source": "both", "tau": 0.8, "k": 5, "w": 0.5},
    {"name": "budget=20x labels", "source": "both", "tau": 0.8, "k": 20, "w": 0.5},
    {"name": "weight=0.1", "source": "both", "tau": 0.8, "cap": 20000, "w": 0.1},
    {"name": "weight=0.25", "source": "both", "tau": 0.8, "cap": 20000, "w": 0.25},
    {"name": "tau=0.90", "source": "both", "tau": 0.90, "cap": 20000, "w": 0.5},
    {"name": "tau=0.95", "source": "both", "tau": 0.95, "cap": 20000, "w": 0.5},
    {"name": "tau=0.99", "source": "both", "tau": 0.99, "cap": 20000, "w": 0.5},
    {"name": "conservative(5x,w=.25,tau=.95)", "source": "both", "tau": 0.95, "k": 5, "w": 0.25},
]


def main():
    con = duckdb.connect()
    ds, Xs, Xt, ns, nt = PairFeatures(con, "parquet").build()
    Xh = np.hstack([Xs, Xt])
    role, y = ds["role"].to_numpy(), ds["label"].to_numpy()
    Lall = np.where(role == "train_labeled")[0]
    pool = np.where(role == "train_unlabeled")[0]
    V, T = np.where(role == "val")[0], np.where(role == "test")[0]
    yva, yte = y[V].astype(int), y[T].astype(int)

    rows, shifts = [], []
    for frac in FRACTIONS:
        for rep in range(N_REPEAT):
            r_ = np.random.default_rng(SEED + 1000 * rep + int(frac * 1000))
            keep = [r_.choice(Lall[y[Lall] == c],
                              max(int(round(frac * (y[Lall] == c).sum())), 5), replace=False)
                    for c in (0, 1)]
            Lf = np.sort(np.concatenate(keep))
            hid = np.setdiff1d(Lall, Lf)
            ytr = y[Lf].astype(int)

            m0 = rs.fit(Xh[Lf], ytr)                       # supervised reference
            sup_val = average_precision_score(yva, rs.proba(m0, Xh[V]))
            sup_test = average_precision_score(yte, rs.proba(m0, Xh[T]))
            # does the model treat the pool like the hidden-labeled pairs?
            ph, pp = rs.proba(m0, Xh[hid]), rs.proba(m0, Xh[pool])
            shifts.append({"fraction": frac, "repeat": rep,
                           "true_positive_rate_hidden": float((y[hid] == 1).mean()),
                           "predicted_positive_rate_hidden": float((ph >= 0.5).mean()),
                           "predicted_positive_rate_pool": float((pp >= 0.5).mean()),
                           "mean_prob_hidden": float(ph.mean()),
                           "mean_prob_pool": float(pp.mean())})

            for cfg in CONFIGS:
                t0 = time.time()
                src = {"both": np.concatenate([hid, pool]), "hidden": hid, "pool": pool}[cfg["source"]]
                U = src if len(src) <= rs.U_MAX else r_.choice(src, rs.U_MAX, replace=False)
                hidden = np.full(len(U), np.nan)
                is_hid = np.isin(U, hid)
                hidden[is_hid] = y[U[is_hid]]
                rs.CAP = int(cfg["k"] * len(Lf)) if "k" in cfg else cfg["cap"]
                rs.W_PSEUDO = cfg["w"]
                ctx = {"diag": [], "key": (frac, rep)}
                m = rs.self_train(Xh[Lf], ytr, Xh[U], cfg["tau"], hidden, ctx)
                v = average_precision_score(yva, rs.proba(m, Xh[V]))
                t = average_precision_score(yte, rs.proba(m, Xh[T]))
                last = ctx["diag"][-1] if ctx["diag"] else {"n_pos": 0, "n_neg": 0}
                rows.append({"fraction": frac, "repeat": rep, "config": cfg["name"],
                             "val_delta": v - sup_val, "test_delta": t - sup_test,
                             "test_pr_auc": t, "sup_test_pr_auc": sup_test,
                             "pseudo_pos_last_round": last["n_pos"],
                             "pseudo_neg_last_round": last["n_neg"]})
                print(f"f={frac:g} rep={rep} {cfg['name']:34s} test delta {t - sup_test:+.4f} "
                      f"({time.time() - t0:.0f}s)")

    os.makedirs("reports", exist_ok=True)
    R, S = pd.DataFrame(rows), pd.DataFrame(shifts)
    R.to_csv("reports/semisup_ablation.csv", index=False)
    S.to_csv("reports/semisup_pool_shift.csv", index=False)
    pd.set_option("display.width", 250)
    print("\npool vs hidden-labeled pairs under the supervised model (round 0):")
    print(S.groupby("fraction").mean(numeric_only=True).round(3).to_string())
    print("\nself-training minus supervised hybrid (PR-AUC, mean over repeats):")
    G = R.groupby(["fraction", "config"], sort=False)[["val_delta", "test_delta"]].mean().round(4)
    print(G.to_string())


if __name__ == "__main__":
    main()