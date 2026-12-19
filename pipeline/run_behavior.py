import os
if os.path.isdir("/media/ghaedi/Data/amazonDA"):
    os.chdir("/media/ghaedi/Data/amazonDA")      # the folder that contains parquet/

import time
import numpy as np
import pandas as pd
import duckdb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from database.feature_builder import FeatureBuilder
from labels import LabelBuilder
from ranking_eval import Setup, priors, metrics, boot_ci, MODES, LAMBDAS, N_BOOT
from run_supervised import boot, ci
import behavior_graph as bg

# ------------------------------------------------------------------------------------------
# MODEL B (behaviour signals). Nothing of the existing model is changed or overwritten:
# all new files are named *beh* and all reports go to reports/behavior_*.
#
# Leak-safe design (graph period -> label period):
#   training : graph = sessions BEFORE c1, labels = sessions in [c1, t1)   (c1 = t1 - LABEL_DAYS)
#   validation: graph = all sessions before t1,  labels = the existing validation pairs
#   test      : graph = all sessions before t2,  labels = the existing test pairs
# Features never see the sessions that define the label, and the direct edge a-b is removed.
# ------------------------------------------------------------------------------------------
OUT = "parquet"
SEED = 42
LABEL_DAYS = 365
GRAPH_MIN = 2            # an edge needs at least this many shared sessions
POS_MIN_SESSIONS = 3     # positives of the training labels
TOP_K = 50               # mutual top-K hub filter for the training positives
NEG_RATIO = 3
CHUNK = 50000
NREL = len(bg.REL)
GROUPS = ["A_base", "rel_only", "deg_only", "A_base+rel", "A_base+rel+deg"]


def cols(name, base, g):
    return {"A_base": base, "rel_only": g[:, :NREL], "deg_only": g[:, NREL:],
            "A_base+rel": np.hstack([base, g[:, :NREL]]),
            "A_base+rel+deg": np.hstack([base, g])}[name]


def mutual_topk(P, k):
    P = P.copy()
    P["score"] = P["src_npmi"] * np.log1p(P["src_sessions"])
    a = P[["item_a", "item_b", "score"]].rename(columns={"item_a": "item", "item_b": "partner"})
    b = P[["item_b", "item_a", "score"]].rename(columns={"item_b": "item", "item_a": "partner"})
    L = pd.concat([a, b], ignore_index=True)
    L["r"] = L.groupby("item")["score"].rank(method="first", ascending=False)
    ra, rb = L["r"].to_numpy()[:len(P)], L["r"].to_numpy()[len(P):]
    return P[(ra <= k) & (rb <= k)].drop(columns="score")


def build_train(con, S):
    lb = LabelBuilder(con, OUT, seed=SEED)
    lb.items = lb.items[lb.items.index.isin(S.row_of.index)]      # only items that have text embeddings
    lb.pools = {}
    for (c, b, h), g in lb.items.reset_index().groupby(["cat", "pop_bucket", "holdout"]):
        lb.pools[f"{c}|{b}|{int(h)}"] = g["parent_asin"].to_numpy(dtype=object)
    P = lb._load_pairs(f"{OUT}/pairs_behL0.parquet",
                       f"AND NOT ia.holdout AND NOT ib.holdout AND p.npmi > 0 "
                       f"AND p.n_sessions >= {POS_MIN_SESSIONS}")
    P = P[P["item_a"].isin(S.row_of.index) & P["item_b"].isin(S.row_of.index)].reset_index(drop=True)
    n0 = len(P)
    P = mutual_topk(P, TOP_K).reset_index(drop=True)
    forbid = set()
    for p in ("train", "val", "test", "behL0"):
        forbid |= lb._raw_keys(p)
    N = lb._sample_negatives(P, forbid, NEG_RATIO)
    d = pd.concat([P.assign(label=1), N.assign(label=0)], ignore_index=True)[
        ["item_a", "item_b", "cat_a", "cat_b", "label"]]
    ra, rb = S.rows(d["item_a"]), S.rows(d["item_b"])
    d = d[(S.catidx[ra] >= 0) & (S.catidx[rb] >= 0)].reset_index(drop=True)
    print(f"training pairs for model B: {int((d.label == 1).sum()):,} positives "
          f"({n0:,} before the hub filter), {int((d.label == 0).sum()):,} sampled negatives")
    return d


def blocks(S, G, node_of_row, ra, rb):
    base = S.X(ra, rb)
    g = G.features(node_of_row[ra], node_of_row[rb], S.catidx[ra], S.catidx[rb])
    return base, g


def logit(p):
    return np.log(np.clip(p, 1e-6, 1)) - np.log(np.clip(1 - p, 1e-6, 1))


def score_candidates(S, G, node_of_row, models, q, allc):
    n_inst, m = allc.shape
    ra, rb = np.repeat(q, m), allc.ravel()
    out = {k: np.empty(len(ra), np.float32) for k in models}
    for s in range(0, len(ra), CHUNK):
        sl = slice(s, s + CHUNK)
        base, g = blocks(S, G, node_of_row, ra[sl], rb[sl])
        for name, mdl in models.items():
            out[name][sl] = logit(mdl.predict_proba(cols(name, base, g))[:, 1])
    return {k: v.reshape(n_inst, m) for k, v in out.items()}


def main():
    pd.set_option("display.width", 250)
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute("SET threads TO 4")
    S = Setup(con)                                    # existing dataset, embeddings, base features
    t1, t2 = con.execute(f"SELECT t1, t2 FROM '{OUT}/cutoffs.parquet'").fetchone()
    c1 = t1 - LABEL_DAYS * 86400000

    # ---- new session windows and training labels ----
    bg.make_sessions(con, OUT, 0, c1, "behG0")
    bg.make_sessions(con, OUT, c1, t1, "behL0")
    FeatureBuilder(con, None, OUT).build_pairs("behL0", min_sessions=2)
    idx_of, n_nodes = bg.item_index(con, OUT)
    cat = con.execute(f"SELECT parent_asin, cat FROM '{OUT}/items_split.parquet'").df()
    pos = {c: i for i, c in enumerate(S.cats)}
    node_cat = np.full(n_nodes, -1, dtype=np.int64)
    node_cat[idx_of.reindex(cat["parent_asin"]).to_numpy()] = cat["cat"].map(pos).fillna(-1).to_numpy().astype(int)
    node_of_row = idx_of.reindex(S.ids).to_numpy().astype(np.int64)

    def graph(name, files):
        t0 = time.time()
        a, b, n = bg.edge_arrays(con, files, GRAPH_MIN, f"{OUT}/beh_edges_{name}_min{GRAPH_MIN}.npz")
        G = bg.Graph(a, b, n, n_nodes, node_cat, len(S.cats))
        print(f"graph '{name}' ready ({time.time() - t0:.0f}s)")
        return G

    d = build_train(con, S)
    con.register("beh_train_df", d)
    con.execute(f"COPY (SELECT * FROM beh_train_df) TO '{OUT}/beh_train_pairs.parquet' (FORMAT parquet)")
    con.unregister("beh_train_df")

    G = graph("pre", [f"{OUT}/sessions_behG0.parquet"])
    ra, rb = S.rows(d["item_a"]), S.rows(d["item_b"])
    base, g = blocks(S, G, node_of_row, ra, rb)
    ytr = d["label"].to_numpy().astype(int)
    print("direct-edge share among training pairs (removed from the features): "
          f"{float((np.asarray(G.B[node_of_row[ra], node_of_row[rb]]).ravel() > 0).mean()):.3f}")
    del G

    models = {}
    for name in GROUPS:
        models[name] = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=50,
            l2_regularization=1.0, early_stopping=True, random_state=SEED
        ).fit(cols(name, base, g), ytr)
        print("trained", name)
    del base, g

    # ---- evaluation, split by split (one graph in memory at a time) ----
    rng = np.random.default_rng(SEED)
    cls_rows, rk = [], {m: {} for m in MODES}
    saved = {}
    for split, files in (("val", [f"{OUT}/sessions_train.parquet"]),
                         ("test", [f"{OUT}/sessions_train.parquet", f"{OUT}/sessions_val.parquet"])):
        G = graph(split, files)
        e = S.ds[S.ds["role"] == split]
        ra, rb = S.rows(e["item_a"]), S.rows(e["item_b"])
        y = e["label"].to_numpy().astype(int)
        base, g = blocks(S, G, node_of_row, ra, rb)
        print(f"[{split}] share of pairs where at least one item has no neighbour: "
              f"{G.coverage(node_of_row[ra], node_of_row[rb]):.3f} | mean log-degree (min item): "
              f"positives {g[y == 1, NREL].mean():.2f}, negatives {g[y == 0, NREL].mean():.2f}")
        unseen, cold = ~e["seen_in_train"].to_numpy(), e["cold"].to_numpy()
        # control for the "activity" artifact: pairs where BOTH items already have neighbours
        act = (G.deg[node_of_row[ra]] > 0) & (G.deg[node_of_row[rb]] > 0)
        print(f"[{split}] share with a no-neighbour item: positives {1 - act[y == 1].mean():.3f}, "
              f"negatives {1 - act[y == 0].mean():.3f} | active-active subset: {int(act.sum()):,} pairs, "
              f"positive share {y[act].mean():.3f}")
        sc = {}
        for name, mdl in models.items():
            sc[name] = mdl.predict_proba(cols(name, base, g))[:, 1]
            row = {"split": split, "model": name, "pr_auc": average_precision_score(y, sc[name]),
                   "roc_auc": roc_auc_score(y, sc[name]),
                   "pr_auc_unseen": average_precision_score(y[unseen], sc[name][unseen]),
                   "pr_auc_active_only": average_precision_score(y[act], sc[name][act])}
            if split == "test":
                row["pr_auc_cold"] = average_precision_score(y[cold], sc[name][cold])
            cls_rows.append(row)
        if split == "test":
            idx = rng.integers(0, len(y), (N_BOOT, len(y)))
            bp = {k: boot(y, v, idx, average_precision_score) for k, v in sc.items()}
            for r in cls_rows:
                if r["split"] == "test":
                    r["pr_ci"] = "%.3f-%.3f" % ci(bp[r["model"]])
            saved["cls_boot"] = bp
            ya = y[act]
            ia_ = rng.integers(0, len(ya), (N_BOOT, len(ya)))
            saved["act_diff"] = (boot(ya, sc["A_base+rel"][act], ia_, average_precision_score)
                                 - boot(ya, sc["A_base"][act], ia_, average_precision_score))
        del base, g

        for mode in MODES:                                   # ranking on the SAME candidates as model A
            z = np.load(f"reports/ranking_{mode}_{split}.npz")
            q, allc = z["q"], z["allc"]
            sc_r = score_candidates(S, G, node_of_row, models, q, allc)
            sc_r = {f"B:{k}": v for k, v in sc_r.items()}
            for k in ("random", "popularity", "category_prior_lift", "item_model"):
                sc_r[k] = z[k]
            sc_r["_q"], sc_r["_allc"] = q, allc
            rk[mode][split] = sc_r
        del G

    C = pd.DataFrame(cls_rows)
    os.makedirs("reports", exist_ok=True)
    C.to_csv("reports/behavior_classification.csv", index=False)
    print("\nCLASSIFICATION on the existing validation / test pairs (same pairs as model A):")
    print(C.round(3).to_string(index=False))
    for a_, b_ in (("A_base+rel", "A_base"), ("A_base+rel+deg", "A_base+rel")):
        dd = saved["cls_boot"][a_] - saved["cls_boot"][b_]
        lo, hi = ci(dd)
        print(f"  test PR-AUC {a_} - {b_}: {np.nanmean(dd):+.4f} [{lo:+.4f}, {hi:+.4f}] "
              f"{'significant' if lo > 0 or hi < 0 else 'not significant'}")

    lo, hi = ci(saved["act_diff"])
    print(f"  test PR-AUC A_base+rel - A_base on the ACTIVE-ONLY subset (both items have neighbours): "
          f"{np.nanmean(saved['act_diff']):+.4f} [{lo:+.4f}, {hi:+.4f}] "
          f"{'significant' if lo > 0 or hi < 0 else 'not significant'}")

    # ---- ranking: item-level scores, plus the category prior chosen on validation only ----
    pri = priors(con, S.cats)
    out_rows = []
    for mode in MODES:
        v, t = rk[mode]["val"], rk[mode]["test"]
        for name in ("item_model", "B:A_base+rel", "B:A_base+rel+deg"):
            best = (-1, None)
            for kind in ("cond", "lift"):
                for lam in LAMBDAS:
                    sv = v[name] + lam * pri[kind][S.catidx[v["_q"]][:, None], S.catidx[v["_allc"]]]
                    n = metrics(sv)["NDCG@10"].mean()
                    if n > best[0]:
                        best = (n, (kind, lam))
            kind, lam = best[1]
            t[name + " + prior"] = t[name] + lam * pri[kind][S.catidx[t["_q"]][:, None], S.catidx[t["_allc"]]]
            print(f"  [{mode}] prior for {name}: {kind}, lambda={lam}")
        n_inst = len(t["_q"])
        idx = rng.integers(0, n_inst, (N_BOOT, n_inst))
        per = {k: metrics(x) for k, x in t.items() if not k.startswith("_")}
        for name, m_ in per.items():
            r = {"mode": mode, "model": name, "instances": n_inst}
            for k, x in m_.items():
                lo, hi = boot_ci(x, idx)
                r[k], r[k + "_ci"] = x.mean(), f"{lo:.3f}-{hi:.3f}"
            out_rows.append(r)
        print(f"\nRANKING TEST, candidates = {mode}: model B versus model A (paired bootstrap of NDCG@10)")
        for a_, b_ in (("B:A_base+rel", "item_model"), ("B:A_base+rel + prior", "item_model + prior"),
                       ("B:A_base+rel+deg", "B:A_base+rel"), ("B:A_base", "item_model")):
            dd = per[a_]["NDCG@10"] - per[b_]["NDCG@10"]
            lo, hi = np.percentile(dd[idx].mean(1), [2.5, 97.5])
            print(f"  {a_} - {b_}: {dd.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] "
                  f"{'significant' if lo > 0 or hi < 0 else 'not significant'}")
    R = pd.DataFrame(out_rows)
    R.to_csv("reports/behavior_ranking.csv", index=False)
    for mode in MODES:
        print(f"\nRANKING TEST, candidates = {mode}")
        print(R[R["mode"] == mode].drop(columns=["mode"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()