import os
if os.path.isdir("/media/ghaedi/Data/amazonDA"):
    os.chdir("/media/ghaedi/Data/amazonDA")      # the folder that contains parquet/

import time
import numpy as np
import pandas as pd
import duckdb
from sklearn.metrics import roc_auc_score, average_precision_score

import run_semisupervised as rs
from run_supervised import boot, ci
from features import PairFeatures

SEED = 42
FRACTIONS = [0.01, 0.05, 0.10]
N_REPEAT = 5                                   # different random labeled subsets
W = 0.25                                       # pseudo-label weight (fixed)
# (tau, k): confidence threshold and pseudo-label budget per class per round,
# as a multiple of the number of REAL labels. Chosen from the ablation: a small budget is what matters.
SELF_GRID = [(0.90, 1), (0.90, 5), (0.95, 1), (0.95, 5)]
CO_GRID = [(0.95, 1), (0.95, 5)]
N_BOOT = 200


def main():
    rng = np.random.default_rng(SEED)
    con = duckdb.connect()
    ds, Xs, Xt, ns, nt = PairFeatures(con, "parquet").build()
    Xh = np.hstack([Xs, Xt])
    role, y = ds["role"].to_numpy(), ds["label"].to_numpy()
    Lall = np.where(role == "train_labeled")[0]
    pool = np.where(role == "train_unlabeled")[0]
    V, T = np.where(role == "val")[0], np.where(role == "test")[0]
    yva, yte = y[V].astype(int), y[T].astype(int)
    boot_idx = rng.integers(0, len(yte), (N_BOOT, len(yte)))

    def ev(sv, st):
        return {"val_pr_auc": average_precision_score(yva, sv),
                "test_pr_auc": average_precision_score(yte, st),
                "test_roc_auc": roc_auc_score(yte, st)}

    rs.W_PSEUDO = W
    rows, tuning, diag, keep, chosen = [], [], [], {}, {}
    for frac in FRACTIONS:
        for rep in range(N_REPEAT):
            t0 = time.time()
            r_ = np.random.default_rng(SEED + 1000 * rep + int(frac * 1000))
            sel = [r_.choice(Lall[y[Lall] == c],
                             max(int(round(frac * (y[Lall] == c).sum())), 5), replace=False)
                   for c in (0, 1)]
            Lf = np.sort(np.concatenate(sel))
            hid = np.setdiff1d(Lall, Lf)
            U = np.concatenate([hid, pool])
            if len(U) > rs.U_MAX:
                U = r_.choice(U, rs.U_MAX, replace=False)
            hidden = np.full(len(U), np.nan)
            is_hid = np.isin(U, hid)
            hidden[is_hid] = y[U[is_hid]]
            ytr = y[Lf].astype(int)
            ctx = {"diag": diag, "key": (frac, rep)}

            mS, mT, mH = rs.fit(Xs[Lf], ytr), rs.fit(Xt[Lf], ytr), rs.fit(Xh[Lf], ytr)
            res = {"sup_struct": (rs.proba(mS, Xs[V]), rs.proba(mS, Xs[T])),
                   "sup_text": (rs.proba(mT, Xt[V]), rs.proba(mT, Xt[T])),
                   "sup_hybrid": (rs.proba(mH, Xh[V]), rs.proba(mH, Xh[T]))}
            res["sup_avg"] = (rs.avg_score(res["sup_struct"][0], res["sup_text"][0]),
                              rs.avg_score(res["sup_struct"][1], res["sup_text"][1]))
            used = {}

            # ---- self-training (grid tuned on val at repeat 0, then reused) ----
            grid = SELF_GRID if rep == 0 else [chosen[(frac, "self")]]
            best = (-1, None)
            for tau, k in grid:
                rs.CAP = max(int(k * len(Lf)), 1)
                m = rs.self_train(Xh[Lf], ytr, Xh[U], tau, hidden, ctx)
                sv, st = rs.proba(m, Xh[V]), rs.proba(m, Xh[T])
                s = average_precision_score(yva, sv)
                if rep == 0:
                    tuning.append({"fraction": frac, "method": "selftrain_hybrid",
                                   "tau": tau, "k": k, "val_pr_auc": s})
                if s > best[0]:
                    best = (s, ((tau, k), sv, st))
            chosen[(frac, "self")] = best[1][0]
            res["selftrain_hybrid"] = best[1][1:]
            used["selftrain_hybrid"] = best[1][0]

            # ---- co-training ----
            grid = CO_GRID if rep == 0 else [chosen[(frac, "co")]]
            best = (-1, None)
            for tau, k in grid:
                rs.CAP = max(int(k * len(Lf)), 1)
                a, b = rs.co_train(Xs[Lf], Xt[Lf], ytr, Xs[U], Xt[U], tau, hidden, ctx)
                sv = rs.avg_score(rs.proba(a, Xs[V]), rs.proba(b, Xt[V]))
                st = rs.avg_score(rs.proba(a, Xs[T]), rs.proba(b, Xt[T]))
                s = average_precision_score(yva, sv)
                if rep == 0:
                    tuning.append({"fraction": frac, "method": "cotrain_avg",
                                   "tau": tau, "k": k, "val_pr_auc": s})
                if s > best[0]:
                    best = (s, ((tau, k), sv, st))
            chosen[(frac, "co")] = best[1][0]
            res["cotrain_avg"] = best[1][1:]
            used["cotrain_avg"] = best[1][0]

            for name, (sv, st) in res.items():
                tk = used.get(name, (np.nan, np.nan))
                rows.append({"fraction": frac, "repeat": rep, "method": name,
                             "tau": tk[0], "k": tk[1], **ev(sv, st)})
                if rep == 0:
                    keep[(frac, name)] = st
            print(f"fraction {frac:g} repeat {rep} ({time.time() - t0:.0f}s) "
                  f"self {used['selftrain_hybrid']} co {used['cotrain_avg']}")

    os.makedirs("reports", exist_ok=True)
    R = pd.DataFrame(rows)
    R.to_csv("reports/results_semisup_final.csv", index=False)
    pd.DataFrame(tuning).to_csv("reports/semisup_final_tuning.csv", index=False)
    pd.DataFrame(diag).to_csv("reports/pseudo_label_diag_final.csv", index=False)

    order = ["sup_struct", "sup_text", "sup_hybrid", "sup_avg", "selftrain_hybrid", "cotrain_avg"]
    print(f"\ntest PR-AUC, mean +/- std over {N_REPEAT} repeats (prevalence 0.25)")
    for frac in FRACTIONS:
        print(f"  labeled fraction {frac:g}:")
        for m in order:
            v = R[(R["fraction"] == frac) & (R["method"] == m)]["test_pr_auc"]
            print(f"    {m:18s} {v.mean():.4f} +/- {v.std():.4f}")

    print("\ngain over the matching supervised model, per repeat (test PR-AUC):")
    for frac in FRACTIONS:
        for a, b in (("selftrain_hybrid", "sup_hybrid"), ("cotrain_avg", "sup_avg")):
            A = R[(R["fraction"] == frac) & (R["method"] == a)].sort_values("repeat")["test_pr_auc"].to_numpy()
            B = R[(R["fraction"] == frac) & (R["method"] == b)].sort_values("repeat")["test_pr_auc"].to_numpy()
            d = A - B
            print(f"  f={frac:g} {a} - {b}: mean {d.mean():+.4f}, std {d.std(ddof=1):.4f}, "
                  f"better in {int((d > 0).sum())}/{len(d)} repeats")

    print("\npaired bootstrap over test pairs (repeat 0), 95% CI of the difference:")
    for frac in FRACTIONS:
        for a, b in (("selftrain_hybrid", "sup_hybrid"), ("cotrain_avg", "sup_avg")):
            d = boot(yte, keep[(frac, a)], boot_idx, average_precision_score) - \
                boot(yte, keep[(frac, b)], boot_idx, average_precision_score)
            lo, hi = ci(d)
            print(f"  f={frac:g} {a} - {b}: {np.nanmean(d):+.4f} [{lo:+.4f}, {hi:+.4f}] "
                  f"{'significant' if lo > 0 or hi < 0 else 'not significant'}")
    print("\nchosen (tau, k) by validation PR-AUC:", chosen)
    print(f"search space: self-training (tau,k) in {SELF_GRID}; co-training in {CO_GRID}; "
          f"pseudo-label weight {W}; selection: PR-AUC on the validation set")


if __name__ == "__main__":
    main()