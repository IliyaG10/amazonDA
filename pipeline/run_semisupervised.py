import os
if os.path.isdir("/media/ghaedi/Data/amazonDA"):
    os.chdir("/media/ghaedi/Data/amazonDA")      # the folder that contains parquet/

import time
import numpy as np
import pandas as pd
import duckdb
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier

from features import PairFeatures
from run_supervised import boot, ci, logit

SEED = 42
FRACTIONS = [0.01, 0.05, 0.10]       # share of the labeled train pairs whose label is KEPT
N_REPEAT = 3                          # different random labeled subsets per fraction
TAUS = [0.80, 0.90, 0.95]             # pseudo-label confidence thresholds (tuned on val)
ROUNDS = 3
W_PSEUDO = 0.5                        # sample weight of a pseudo-labeled pair
CAP = 20000                           # max pseudo-labels per class per round
U_MAX = 120000                        # max unlabeled pairs used per run
N_BOOT = 200


def hgb(n, seed=SEED):
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20,
        l2_regularization=1.0, early_stopping=bool(n >= 200),
        validation_fraction=0.15, n_iter_no_change=10, random_state=seed)


def fit(X, y, w=None):
    m = hgb(len(y))
    m.fit(X, y, sample_weight=w)
    return m


def proba(m, X):
    return m.predict_proba(X)[:, 1]


def select(p, tau):
    """Most confident pseudo-labels, at most CAP per class."""
    pos = np.where(p >= tau)[0]
    neg = np.where(p <= 1 - tau)[0]
    if len(pos) > CAP:
        pos = pos[np.argsort(-p[pos])[:CAP]]
    if len(neg) > CAP:
        neg = neg[np.argsort(p[neg])[:CAP]]
    idx = np.concatenate([pos, neg]).astype(int)
    lab = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(int)
    return idx, lab


def diag_row(frac, rep, method, rnd, tau, idx, lab, hidden):
    h = hidden[idx]
    known = ~np.isnan(h)
    prec_pos = ((h[known] == 1) & (lab[known] == 1)).sum() / max((lab[known] == 1).sum(), 1)
    prec_neg = ((h[known] == 0) & (lab[known] == 0)).sum() / max((lab[known] == 0).sum(), 1)
    return {"fraction": frac, "repeat": rep, "method": method, "round": rnd, "tau": tau,
            "n_pos": int((lab == 1).sum()), "n_neg": int((lab == 0).sum()),
            "correct_share_pos": prec_pos, "correct_share_neg": prec_neg}


def self_train(Xl, yl, Xu, tau, hidden, ctx):
    m = fit(Xl, yl)
    for r in range(ROUNDS):
        idx, lab = select(proba(m, Xu), tau)
        if len(idx) == 0:
            break
        ctx["diag"].append(diag_row(*ctx["key"], "selftrain_hybrid", r + 1, tau, idx, lab, hidden))
        X = np.vstack([Xl, Xu[idx]])
        y = np.concatenate([yl, lab])
        w = np.concatenate([np.ones(len(yl)), np.full(len(idx), W_PSEUDO)])
        m = fit(X, y, w)
    return m


def co_train(XlS, XlT, yl, XuS, XuT, tau, hidden, ctx):
    mS, mT = fit(XlS, yl), fit(XlT, yl)
    for r in range(ROUNDS):
        iS, lS = select(proba(mS, XuS), tau)      # struct model teaches the text model
        iT, lT = select(proba(mT, XuT), tau)      # text model teaches the struct model
        if len(iS) == 0 and len(iT) == 0:
            break
        ctx["diag"].append(diag_row(*ctx["key"], "cotrain_struct_teaches", r + 1, tau, iS, lS, hidden))
        ctx["diag"].append(diag_row(*ctx["key"], "cotrain_text_teaches", r + 1, tau, iT, lT, hidden))
        w = lambda n: np.concatenate([np.ones(len(yl)), np.full(n, W_PSEUDO)])
        new_T = fit(np.vstack([XlT, XuT[iS]]), np.concatenate([yl, lS]), w(len(iS)))
        new_S = fit(np.vstack([XlS, XuS[iT]]), np.concatenate([yl, lT]), w(len(iT)))
        mS, mT = new_S, new_T
    return mS, mT


def avg_score(pS, pT):
    z = (logit(pS) + logit(pT)) / 2
    return 1 / (1 + np.exp(-z))


def main():
    rng = np.random.default_rng(SEED)
    con = duckdb.connect()
    ds, Xs, Xt, ns, nt = PairFeatures(con, "parquet").build()
    Xh = np.hstack([Xs, Xt])
    role = ds["role"].to_numpy()
    y = ds["label"].to_numpy()

    Lall = np.where(role == "train_labeled")[0]
    pool = np.where(role == "train_unlabeled")[0]
    V = np.where(role == "val")[0]
    T = np.where(role == "test")[0]
    yva, yte = y[V].astype(int), y[T].astype(int)
    print(f"labeled train {len(Lall):,} | unlabeled pool {len(pool):,} | "
          f"val {len(V):,} | test {len(T):,}")

    def evaluate(sv, st):
        return {"val_pr_auc": average_precision_score(yva, sv),
                "test_pr_auc": average_precision_score(yte, st),
                "test_roc_auc": roc_auc_score(yte, st)}

    rows, diag, tuning, keep = [], [], [], {}
    boot_idx = rng.integers(0, len(yte), (N_BOOT, len(yte)))

    # ---- reference: supervised on ALL labels ----
    mS, mT, mH = fit(Xs[Lall], y[Lall].astype(int)), fit(Xt[Lall], y[Lall].astype(int)), \
        fit(Xh[Lall], y[Lall].astype(int))
    for name, (sv, st) in {
        "sup_struct": (proba(mS, Xs[V]), proba(mS, Xs[T])),
        "sup_text": (proba(mT, Xt[V]), proba(mT, Xt[T])),
        "sup_hybrid": (proba(mH, Xh[V]), proba(mH, Xh[T])),
        "sup_avg": (avg_score(proba(mS, Xs[V]), proba(mT, Xt[V])),
                    avg_score(proba(mS, Xs[T]), proba(mT, Xt[T])))}.items():
        rows.append({"fraction": 1.0, "repeat": 0, "method": name, "tau": np.nan,
                     **evaluate(sv, st)})
    print("full-label reference done")

    best_tau = {}
    for frac in FRACTIONS:
        for rep in range(N_REPEAT):
            t0 = time.time()
            r_ = np.random.default_rng(SEED + 1000 * rep + int(frac * 1000))
            # stratified labeled subset: keep the label of `frac` of pos and neg
            keep_idx = []
            for c in (0, 1):
                ids = Lall[y[Lall] == c]
                keep_idx.append(r_.choice(ids, max(int(round(frac * len(ids))), 5), replace=False))
            Lf = np.sort(np.concatenate(keep_idx))
            hid = np.setdiff1d(Lall, Lf)                   # labels hidden -> unlabeled
            U = np.concatenate([hid, pool])
            if len(U) > U_MAX:
                U = r_.choice(U, U_MAX, replace=False)
            hidden = np.full(len(U), np.nan)               # true labels, only for diagnostics
            is_hid = np.isin(U, hid)
            hidden[is_hid] = y[U[is_hid]]
            ytr = y[Lf].astype(int)
            ctx = {"diag": diag, "key": (frac, rep)}

            # supervised on the small labeled subset
            mS, mT, mH = fit(Xs[Lf], ytr), fit(Xt[Lf], ytr), fit(Xh[Lf], ytr)
            res = {
                "sup_struct": (proba(mS, Xs[V]), proba(mS, Xs[T])),
                "sup_text": (proba(mT, Xt[V]), proba(mT, Xt[T])),
                "sup_hybrid": (proba(mH, Xh[V]), proba(mH, Xh[T])),
            }
            res["sup_avg"] = (avg_score(res["sup_struct"][0], res["sup_text"][0]),
                              avg_score(res["sup_struct"][1], res["sup_text"][1]))

            # semi-supervised: tau tuned on val for repeat 0, then reused
            taus = TAUS if rep == 0 else [best_tau[(frac, "self")]]
            best = (-1, None)
            for tau in taus:
                m = self_train(Xh[Lf], ytr, Xh[U], tau, hidden, ctx)
                sv, st = proba(m, Xh[V]), proba(m, Xh[T])
                s = average_precision_score(yva, sv)
                if rep == 0:
                    tuning.append({"fraction": frac, "method": "selftrain_hybrid",
                                   "tau": tau, "val_pr_auc": s})
                if s > best[0]:
                    best = (s, (tau, sv, st))
            best_tau[(frac, "self")] = best[1][0]
            res["selftrain_hybrid"] = (best[1][1], best[1][2])
            taus_used = {"selftrain_hybrid": best[1][0]}

            taus = TAUS if rep == 0 else [best_tau[(frac, "co")]]
            best = (-1, None)
            for tau in taus:
                mS2, mT2 = co_train(Xs[Lf], Xt[Lf], ytr, Xs[U], Xt[U], tau, hidden, ctx)
                sv = avg_score(proba(mS2, Xs[V]), proba(mT2, Xt[V]))
                st = avg_score(proba(mS2, Xs[T]), proba(mT2, Xt[T]))
                s = average_precision_score(yva, sv)
                if rep == 0:
                    tuning.append({"fraction": frac, "method": "cotrain_avg",
                                   "tau": tau, "val_pr_auc": s})
                if s > best[0]:
                    best = (s, (tau, sv, st))
            best_tau[(frac, "co")] = best[1][0]
            res["cotrain_avg"] = (best[1][1], best[1][2])
            taus_used["cotrain_avg"] = best[1][0]

            for name, (sv, st) in res.items():
                rows.append({"fraction": frac, "repeat": rep, "method": name,
                             "tau": taus_used.get(name, np.nan), **evaluate(sv, st)})
                if rep == 0:
                    keep[(frac, name)] = st
            print(f"fraction {frac:g} repeat {rep}: labeled {len(Lf):,}, unlabeled {len(U):,} "
                  f"({time.time() - t0:.0f}s)")

    os.makedirs("reports", exist_ok=True)
    R = pd.DataFrame(rows)
    R.to_csv("reports/results_semisup.csv", index=False)
    pd.DataFrame(diag).to_csv("reports/pseudo_label_diag.csv", index=False)
    pd.DataFrame(tuning).to_csv("reports/semisup_tuning.csv", index=False)

    pd.set_option("display.width", 250)
    order = ["sup_struct", "sup_text", "sup_hybrid", "sup_avg", "selftrain_hybrid", "cotrain_avg"]
    g = R[R["fraction"] < 1].groupby(["fraction", "method"])["test_pr_auc"].agg(["mean", "std"])
    print("\ntest PR-AUC, mean and std over repeats (prevalence = 0.25)")
    for frac in FRACTIONS:
        print(f"  labeled fraction {frac:g}:")
        for m in order:
            a = g.loc[(frac, m)]
            print(f"    {m:18s} {a['mean']:.4f} +/- {a['std']:.4f}")
    full = R[R["fraction"] == 1.0].set_index("method")["test_pr_auc"]
    print("  all labels (supervised reference): " +
          ", ".join(f"{m} {full[m]:.4f}" for m in order[:4]))

    print("\npaired bootstrap on test PR-AUC (repeat 0), 95% CI of the difference:")
    for frac in FRACTIONS:
        for a, b in (("selftrain_hybrid", "sup_hybrid"), ("cotrain_avg", "sup_avg"),
                     ("cotrain_avg", "sup_hybrid")):
            d = boot(yte, keep[(frac, a)], boot_idx, average_precision_score) - \
                boot(yte, keep[(frac, b)], boot_idx, average_precision_score)
            lo, hi = ci(d)
            print(f"  f={frac:g}  {a} - {b}: {np.nanmean(d):+.4f} [{lo:+.4f}, {hi:+.4f}] "
                  f"{'significant' if lo > 0 or hi < 0 else 'not significant'}")

    print("\nchosen tau (tuned on val):", {k: v for k, v in best_tau.items()})
    print("pseudo-label quality (share of pseudo-labels that match the hidden true label):")
    D = pd.DataFrame(diag)
    if len(D):
        print(D[D["repeat"] == 0].groupby(["fraction", "method", "round"])[
            ["n_pos", "n_neg", "correct_share_pos", "correct_share_neg"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()