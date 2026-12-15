import os
if os.path.isdir("/media/ghaedi/Data/amazonDA"):
    os.chdir("/media/ghaedi/Data/amazonDA")      # the folder that contains parquet/

import numpy as np
import pandas as pd
import duckdb
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_fscore_support, precision_recall_curve)
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict

from features import PairFeatures

SEED = 42
N_ITER = 8            # random-search trials per gradient-boosting model
N_BOOT = 200          # bootstrap resamples of the test set
MIN_CAT_PAIRS = 200   # smallest test subset used for per-category results
LR_C = [0.01, 0.1, 1.0, 10.0]
HGB_SPACE = {
    "learning_rate": [0.03, 0.06, 0.1],
    "max_depth": [None, 4, 6, 8],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [20, 50, 100],
    "l2_regularization": [0.0, 1.0, 5.0],
}
SELECTION_METRIC = "PR-AUC on the validation set"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return t[int(np.argmax(f1))] if len(t) else 0.5


def prf(y, s, thr):
    pred = (s >= thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary",
                                                 zero_division=0)
    return p, r, f


def boot(y, s, idx, fn):
    out = np.empty(len(idx))
    for i, b in enumerate(idx):
        yb = y[b]
        out[i] = fn(yb, s[b]) if 0 < yb.sum() < len(yb) else np.nan
    return out


def ci(a):
    a = a[~np.isnan(a)]
    return np.percentile(a, 2.5), np.percentile(a, 97.5)


# ---------- model fitting with documented tuning ----------
def fit_lr(Xtr, ytr, Xva, yva, log, name):
    best, best_s = None, -1
    for C in LR_C:
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=C, max_iter=2000))
        m.fit(Xtr, ytr)                                   # imputer/scaler fit on train only
        s = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        log.append({"model": name, "params": f"C={C}", "val_pr_auc": s})
        if s > best_s:
            best, best_s = m, s
    return best


def fit_hgb(Xtr, ytr, Xva, yva, log, name, rng):
    best, best_s = None, -1
    for _ in range(N_ITER):
        params = {k: v[rng.integers(len(v))] for k, v in HGB_SPACE.items()}
        m = HistGradientBoostingClassifier(max_iter=300, early_stopping=True,
                                           random_state=SEED, **params)
        m.fit(Xtr, ytr)
        s = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        log.append({"model": name, "params": str(params), "val_pr_auc": s})
        if s > best_s:
            best, best_s = m, s
    return best


def main(frac=1.0):
    rng = np.random.default_rng(SEED)
    con = duckdb.connect()
    ds, Xs, Xt, ns, nt = PairFeatures(con, "parquet").build()
    Xh = np.hstack([Xs, Xt])

    L = ((ds["role"] == "train_labeled") & (ds["u"] < frac)).to_numpy()
    V = (ds["role"] == "val").to_numpy()
    T = (ds["role"] == "test").to_numpy()
    y = ds["label"].to_numpy()
    ytr, yva, yte = y[L].astype(int), y[V].astype(int), y[T].astype(int)
    print(f"labeled train {L.sum():,} | val {V.sum():,} | test {T.sum():,} "
          f"| test prevalence {yte.mean():.3f}")

    log, scores = [], {}                       # scores[name] = (val_scores, test_scores)

    # ---- baselines ----
    scores["majority"] = (np.full(V.sum(), ytr.mean()), np.full(T.sum(), ytr.mean()))
    j = ns.index("min_log_reviews")
    scores["popularity_rule"] = (Xs[V][:, j], Xs[T][:, j])
    tr = ds[L]
    key = lambda d: d["cat_a"].where(d["cat_a"] < d["cat_b"], d["cat_b"]) + "|" + \
                    d["cat_b"].where(d["cat_a"] < d["cat_b"], d["cat_a"])
    rate = pd.Series(tr["label"].to_numpy(), index=key(tr).to_numpy()).groupby(level=0).mean()
    scores["category_pair_prior"] = tuple(
        key(ds[m]).map(rate).fillna(ytr.mean()).to_numpy() for m in (V, T))

    # ---- model families ----
    blocks = {"struct": Xs, "text": Xt, "hybrid": Xh}
    for b, X in blocks.items():
        m = fit_lr(X[L], ytr, X[V], yva, log, f"{b}_LR")
        scores[f"{b}_LR"] = (m.predict_proba(X[V])[:, 1], m.predict_proba(X[T])[:, 1])
        m = fit_hgb(X[L], ytr, X[V], yva, log, f"{b}_HGB", rng)
        scores[f"{b}_HGB"] = (m.predict_proba(X[V])[:, 1], m.predict_proba(X[T])[:, 1])
        print("trained", b)

    # ---- late fusion: meta-LR over the two single-modality HGB models ----
    zv = np.column_stack([logit(scores["struct_HGB"][0]), logit(scores["text_HGB"][0])])
    zt = np.column_stack([logit(scores["struct_HGB"][1]), logit(scores["text_HGB"][1])])
    meta = LogisticRegression(max_iter=1000)
    v_cv = cross_val_predict(meta, zv, yva, cv=5, method="predict_proba")[:, 1]
    meta.fit(zv, yva)
    scores["hybrid_late_fusion"] = (v_cv, meta.predict_proba(zt)[:, 1])

    # ---- evaluation ----
    cold = ds.loc[T, "cold"].to_numpy()
    unseen = ~ds.loc[T, "seen_in_train"].to_numpy()
    idx = rng.integers(0, len(yte), (N_BOOT, len(yte)))
    rows, boots = [], {}
    for name, (sv, st) in scores.items():
        thr = best_threshold(yva, sv)                    # threshold chosen on VAL only
        p, r, f = prf(yte, st, thr)
        bp = boot(yte, st, idx, average_precision_score)
        ba = boot(yte, st, idx, roc_auc_score)
        boots[name] = bp
        row = {"model": name,
               "val_pr_auc": average_precision_score(yva, sv),
               "test_roc_auc": roc_auc_score(yte, st),
               "roc_ci": "%.3f-%.3f" % ci(ba),
               "test_pr_auc": average_precision_score(yte, st),
               "pr_ci": "%.3f-%.3f" % ci(bp),
               "precision": p, "recall": r, "f1": f}
        for tag, m in (("cold", cold), ("unseen", unseen)):
            row[f"pr_auc_{tag}"] = (average_precision_score(yte[m], st[m])
                                    if 0 < yte[m].sum() < m.sum() else np.nan)
        rows.append(row)
    res = pd.DataFrame(rows)
    os.makedirs("reports", exist_ok=True)
    tag = f"_frac{frac:g}" if frac < 1 else ""
    res.to_csv(f"reports/results_supervised{tag}.csv", index=False)
    pd.DataFrame(log).to_csv(f"reports/tuning_log{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    print(f"\nsearch space: LR C={LR_C}; HGB {HGB_SPACE}; selection: {SELECTION_METRIC}")

    # ---- is the modality gain real? paired bootstrap on PR-AUC ----
    print("\npaired bootstrap of test PR-AUC differences (95% CI):")
    for a, b in (("hybrid_HGB", "struct_HGB"), ("hybrid_HGB", "text_HGB"),
                 ("struct_HGB", "popularity_rule"), ("hybrid_late_fusion", "hybrid_HGB")):
        d = boots[a] - boots[b]
        lo, hi = ci(d)
        print(f"  {a} - {b}: {np.nanmean(d):+.4f}  [{lo:+.4f}, {hi:+.4f}]"
              f"  {'significant' if lo > 0 or hi < 0 else 'not significant'}")

    # ---- does the second modality help in every category? ----
    tdf = ds[T].reset_index(drop=True)
    per = []
    for c in sorted(set(tdf["cat_a"]) | set(tdf["cat_b"])):
        m = ((tdf["cat_a"] == c) | (tdf["cat_b"] == c)).to_numpy()
        if m.sum() < MIN_CAT_PAIRS or not (0 < yte[m].sum() < m.sum()):
            continue
        r = {"category": c, "test_pairs": int(m.sum()), "prevalence": yte[m].mean()}
        for n_ in ("struct_HGB", "text_HGB", "hybrid_HGB"):
            r[n_] = average_precision_score(yte[m], scores[n_][1][m])
        r["hybrid_minus_struct"] = r["hybrid_HGB"] - r["struct_HGB"]
        r["hybrid_minus_text"] = r["hybrid_HGB"] - r["text_HGB"]
        per.append(r)
    per = pd.DataFrame(per)
    if len(per):
        per = per.sort_values("test_pairs", ascending=False)
        per.to_csv(f"reports/per_category{tag}.csv", index=False)
        print("\nper-category PR-AUC:")
        print(per.round(3).to_string(index=False))
    else:
        print("\nno category has enough test pairs for a per-category table")

    # ---- keep test predictions for the error analysis ----
    out = tdf[["item_a", "item_b", "cat_a", "cat_b", "label", "cold", "seen_in_train"]].copy()
    for name, (_, st) in scores.items():
        out[name] = st
    con.register("out_df", out)
    con.execute(f"COPY (SELECT * FROM out_df) TO 'reports/test_predictions{tag}.parquet' "
                "(FORMAT parquet)")


if __name__ == "__main__":
    main()