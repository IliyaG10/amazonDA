"""Model C ablations, forward chaining and sampled-candidate comparisons."""
import os

import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from amazon_recs.data.convert import connect
from amazon_recs.data.labels import LabelBuilder
from amazon_recs.models import behavior_graph as bg
from amazon_recs.models.catalogue import Setup
from amazon_recs.models.model_c_graph import GraphC, deg_bucket
from amazon_recs.models.ranker import (
    CHUNK, EMB_DIM, GRAPH_MIN, NEG_RATIO, POS_MIN_SESSIONS, SEED, TOP_K,
    blocks, cols, mutual_topk, new_model, set_matching,
)
from amazon_recs.workflow import windows
from amazon_recs.workflow.windows import K_WINDOWS
from .ranking import metrics, boot_ci, N_INST, N_NEG, N_BOOT
from .supervised import boot, ci
from .behavior import logit

# ------------------------------------------------------------------------------------------
# MODEL C = model B + (1) rolling windows, (2) activity-matched negatives, (4) snapshot embeddings.
# Separate from models A and B: only new files (*behW*, *beh_edges_c*) and reports/modelc_* are written.
#   window j (0 = newest): labels from sessions in [t1-(j+1)L, t1-jL), graph = ALL sessions before it.
#   validation / test: same as model B (graph before t1 / before t2, existing evaluation pairs).
# ------------------------------------------------------------------------------------------
OUT = "parquet"
GROUPS = ["base", "base+rel", "base+emb", "base+rel+emb"]
COLS = ["item_a", "item_b", "cat_a", "cat_b", "label"]


def cls_row(y, s, edge, act, extra=None):
    r = {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s)}
    for tag, m in (("no_edge", ~edge), ("active_only", act)):
        r[f"pr_auc_{tag}"] = average_precision_score(y[m], s[m]) if 0 < y[m].sum() < m.sum() else np.nan
    if extra is not None:
        r["pr_auc_cold"] = average_precision_score(y[extra], s[extra])
    return r


def matched_instances(S, G, node_of_row, popb, hold, split, rng):
    """Ranking instances whose negatives are matched on category-pair exclusion, popularity,
    graph degree and holdout flag of the TRUE partner."""
    d = S.ds[(S.ds["role"] == split) & (S.ds["label"] == 1)]
    if len(d) > N_INST:
        d = d.sample(N_INST, random_state=SEED)
    a, b = S.rows(d["item_a"]), S.rows(d["item_b"])
    flip = rng.random(len(d)) < 0.5
    q, p = np.where(flip, b, a), np.where(flip, a, b)
    comp = popb * 10 + deg_bucket(G.deg[node_of_row])
    pool_items = S.ds.loc[S.ds["role"] == split, ["item_a", "item_b"]].to_numpy().ravel()
    pool = np.unique(S.rows(pd.Series(pool_items)))
    pool = pool[S.catidx[pool] >= 0]
    draw = N_NEG + 40
    cand = np.zeros((len(q), draw), dtype=np.int64)
    okrow = np.zeros(len(q), dtype=bool)
    key = pd.DataFrame({"c": S.catidx[q], "b": comp[p], "h": hold[p]})
    for (c, bk, h), idx in key.groupby(["c", "b", "h"]).groups.items():
        idx = np.asarray(idx)
        rows = pool[(S.catidx[pool] != c) & (comp[pool] == bk) & (hold[pool] == h)]
        if len(rows) < N_NEG:
            continue
        cand[idx] = rows[rng.integers(0, len(rows), (len(idx), draw))]
        okrow[idx] = True
    bad = np.isin(S.key(q[:, None], cand), S.forbid[split]) | (cand == p[:, None])
    order = np.argsort(bad, axis=1, kind="stable")
    ok = okrow & ((~bad).sum(1) >= N_NEG)
    cand = np.take_along_axis(cand, order, axis=1)[:, :N_NEG]
    print(f"  {split}/matched: {int(ok.sum()):,} instances kept of {len(q):,}")
    return q[ok], np.hstack([p[:, None], cand])[ok]


def score_candidates(S, G, node_of_row, models, q, allc):
    n_inst, m = allc.shape
    ra, rb = np.repeat(q, m), allc.ravel()
    out = {k: np.empty(len(ra), np.float32) for k in models}
    for s in range(0, len(ra), CHUNK):
        sl = slice(s, s + CHUNK)
        base, rel, emb, _ = blocks(S, G, node_of_row, ra[sl], rb[sl])
        for name, mdl in models.items():
            out[name][sl] = logit(mdl.predict_proba(cols(name, base, rel, emb))[:, 1])
    return {k: v.reshape(n_inst, m) for k, v in out.items()}


def main():
    pd.set_option("display.width", 250)
    rng = np.random.default_rng(SEED)
    con = connect()
    S = Setup(con)
    windows.prepare(con)

    idx_of, n_nodes = bg.item_index(con, OUT)
    cat = con.execute(f"SELECT parent_asin, cat FROM '{OUT}/items_split.parquet'").df()
    pos = {c: i for i, c in enumerate(S.cats)}
    node_cat = np.full(n_nodes, -1, dtype=np.int64)
    node_cat[idx_of.reindex(cat["parent_asin"]).to_numpy()] = cat["cat"].map(pos).fillna(-1).to_numpy().astype(int)
    node_of_row = idx_of.reindex(S.ids).to_numpy().astype(np.int64)

    lb = LabelBuilder(con, OUT, seed=SEED)
    lb.items = lb.items[lb.items.index.isin(S.row_of.index)]
    pop0 = lb.items["pop_bucket"].copy()
    popb = pop0.reindex(S.ids).fillna(0).to_numpy().astype(int)
    hold = lb.items["holdout"].reindex(S.ids).fillna(False).to_numpy().astype(bool)
    forbid = lb._raw_keys('train')  # for the legacy classification evaluation only

    def graph(name, files):
        t0 = time.time()
        a, b, n = bg.edge_arrays(con, files, GRAPH_MIN, f"{OUT}/beh_edges_{name}_min{GRAPH_MIN}.npz")
        G = GraphC(a, b, n, n_nodes, node_cat, len(S.cats))
        G.add_embeddings(node_cat, len(S.cats), dim=EMB_DIM, seed=SEED)
        print(f"graph '{name}' ready ({time.time() - t0:.0f}s)")
        return G

    # ---- 2) one labelled dataset per window ----
    W = []
    for j in range(K_WINDOWS):
        older = [f"{OUT}/sessions_behW{k}.parquet" for k in range(K_WINDOWS - 1, j, -1)]
        G = graph(f"c{j}", [f"{OUT}/sessions_behH.parquet"] + older)
        P = lb._load_pairs(f"{OUT}/pairs_behW{j}.parquet",
                           f"AND NOT ia.holdout AND NOT ib.holdout AND p.npmi > 0 "
                           f"AND p.n_sessions >= {POS_MIN_SESSIONS}")
        P = P[P["item_a"].isin(S.row_of.index) & P["item_b"].isin(S.row_of.index)].reset_index(drop=True)
        P = mutual_topk(P, TOP_K).reset_index(drop=True)
        with windows.as_of(con, S, j) as pop:
            set_matching(lb, pop.reindex(lb.items.index), idx_of, G.deg)
            N = windows.sample(lb, P, j, G, idx_of, NEG_RATIO)
            d = pd.concat([P.assign(label=1), N.assign(label=0)], ignore_index=True)[COLS]
            ra, rb = S.rows(d["item_a"]), S.rows(d["item_b"])
            base, rel, emb, edge = blocks(S, G, node_of_row, ra, rb)
        act = (G.deg[node_of_row[ra]] > 0) & (G.deg[node_of_row[rb]] > 0)
        W.append({"y": d["label"].to_numpy().astype(int), "base": base, "rel": rel, "emb": emb,
                  "edge": edge, "act": act})
        print(f"window {j}: {int((d.label == 1).sum()):,} positives, {int((d.label == 0).sum()):,} "
              f"matched negatives, direct-edge share {edge.mean():.3f}")
        del G

    def stack(ws):
        return {k: np.concatenate([w[k] for w in ws]) for k in ("y", "base", "rel", "emb", "edge", "act")}

    # ---- 3) forward-chaining backtest: train on OLDER windows, evaluate on window o ----
    rows = []
    for o in range(0, K_WINDOWS - 2):
        tr, te = stack(W[o + 1:]), W[o]
        for name in GROUPS:
            m = new_model().fit(cols(name, tr["base"], tr["rel"], tr["emb"]), tr["y"])
            s = m.predict_proba(cols(name, te["base"], te["rel"], te["emb"]))[:, 1]
            rows.append({"origin_window": o, "train_windows": f"{o + 1}..{K_WINDOWS - 1}", "model": name,
                         **cls_row(te["y"], s, te["edge"], te["act"])})
    BT = pd.DataFrame(rows)
    os.makedirs("reports", exist_ok=True)
    BT.to_csv("reports/modelc_backtest.csv", index=False)
    print("\nFORWARD-CHAINING BACKTEST (window 0 is the newest; negatives matched on activity):")
    print(BT.round(3).to_string(index=False))

    # ---- 4) final models on all windows ----
    tr = stack(W)
    models = {name: new_model().fit(cols(name, tr["base"], tr["rel"], tr["emb"]), tr["y"]) for name in GROUPS}
    print(f"\nfinal training set: {int(tr['y'].sum()):,} positives, {int((tr['y'] == 0).sum()):,} negatives")

    # ---- 5) evaluation on validation / test snapshots ----
    cls_rows, boots, rank_rows = [], {}, []
    rk = {}
    for split, files in (("val", [f"{OUT}/sessions_train.parquet"]),
                         ("test", [f"{OUT}/sessions_train.parquet", f"{OUT}/sessions_val.parquet"])):
        G = graph(split, files)
        e = S.ds[S.ds["role"] == split]
        # (a) the existing evaluation pairs, (b) the same positives with activity-matched negatives
        posdf = e[e["label"] == 1][["item_a", "item_b", "cat_a", "cat_b"]].copy()
        posdf["hold_a"] = lb.items["holdout"].reindex(posdf["item_a"]).fillna(False).to_numpy().astype(bool)
        posdf["hold_b"] = lb.items["holdout"].reindex(posdf["item_b"]).fillna(False).to_numpy().astype(bool)
        set_matching(lb, pop0, idx_of, G.deg)
        forbid.update(lb._raw_keys(split))
        Nm = lb._sample_negatives(posdf.reset_index(drop=True), forbid, NEG_RATIO)
        em = pd.concat([posdf.assign(label=1), Nm.assign(label=0)], ignore_index=True)
        em["cold"] = em["item_a"].map(lb.items["holdout"]).fillna(False).to_numpy().astype(bool) | \
                     em["item_b"].map(lb.items["holdout"]).fillna(False).to_numpy().astype(bool)
        for tag, df in (("orig", e), ("matched", em)):
            ra, rb = S.rows(df["item_a"]), S.rows(df["item_b"])
            keep = (S.catidx[ra] >= 0) & (S.catidx[rb] >= 0)
            df, ra, rb = df[keep], ra[keep], rb[keep]
            y = df["label"].to_numpy().astype(int)
            base, rel, emb, edge = blocks(S, G, node_of_row, ra, rb)
            act = (G.deg[node_of_row[ra]] > 0) & (G.deg[node_of_row[rb]] > 0)
            cold = df["cold"].to_numpy().astype(bool) if split == "test" else None
            sc = {n_: m.predict_proba(cols(n_, base, rel, emb))[:, 1] for n_, m in models.items()}
            print(f"[{split}/{tag}] {len(y):,} pairs, positive share {y.mean():.3f}, direct-edge share "
                  f"{edge.mean():.3f}, mean log-degree of the less active item: positives "
                  f"{np.log1p(np.minimum(G.deg[node_of_row[ra]], G.deg[node_of_row[rb]]))[y == 1].mean():.2f}, "
                  f"negatives {np.log1p(np.minimum(G.deg[node_of_row[ra]], G.deg[node_of_row[rb]]))[y == 0].mean():.2f}")
            for n_, s in sc.items():
                cls_rows.append({"split": split, "eval_set": tag, "model": n_, **cls_row(y, s, edge, act, cold)})
            if split == "test":
                idx = rng.integers(0, len(y), (N_BOOT, len(y)))
                boots[tag] = {n_: boot(y, s, idx, average_precision_score) for n_, s in sc.items()}

        # (c) ranking: the existing uniform / popular candidates plus new matched candidates
        sets = {}
        for mode in ("uniform", "popular"):
            z = np.load(f"reports/ranking_{mode}_{split}.npz")
            sets[mode] = (z["q"], z["allc"], z["item_model"])
        q, allc = matched_instances(S, G, node_of_row, popb, hold, split, rng)
        sets["matched"] = (q, allc, None)
        for mode, (q, allc, a_scores) in sets.items():
            sc_r = score_candidates(S, G, node_of_row, models, q, allc)
            sc_r["random"] = rng.random(allc.shape)
            sc_r["popularity"] = S.pop[allc] + rng.random(allc.shape) * 1e-9
            if a_scores is not None:
                sc_r["model_A_item_model"] = a_scores
            rk.setdefault(mode, {})[split] = sc_r
        del G

    C = pd.DataFrame(cls_rows)
    C.to_csv("reports/modelc_classification.csv", index=False)
    print("\nCLASSIFICATION (existing evaluation pairs = orig; activity-matched negatives = matched)")
    print(C.round(3).to_string(index=False))
    for tag in ("orig", "matched"):
        for a_, b_ in (("base+rel", "base"), ("base+emb", "base"), ("base+rel+emb", "base+rel")):
            dd = boots[tag][a_] - boots[tag][b_]
            lo, hi = ci(dd)
            print(f"  test PR-AUC [{tag}] {a_} - {b_}: {np.nanmean(dd):+.4f} [{lo:+.4f}, {hi:+.4f}] "
                  f"{'significant' if lo > 0 or hi < 0 else 'not significant'}")

    for mode in ("uniform", "popular", "matched"):
        t = rk[mode]["test"]
        n_inst = len(next(iter(t.values())))
        idx = rng.integers(0, n_inst, (N_BOOT, n_inst))
        per = {k: metrics(x) for k, x in t.items()}
        for name, m_ in per.items():
            r = {"mode": mode, "model": name, "instances": n_inst}
            for k, x in m_.items():
                lo, hi = boot_ci(x, idx)
                r[k], r[k + "_ci"] = x.mean(), f"{lo:.3f}-{hi:.3f}"
            rank_rows.append(r)
        print(f"\nRANKING TEST, candidates = {mode}: paired bootstrap of NDCG@10")
        for a_, b_ in (("base+rel", "base"), ("base+emb", "base"), ("base+rel+emb", "base+rel")):
            dd = per[a_]["NDCG@10"] - per[b_]["NDCG@10"]
            lo, hi = np.percentile(dd[idx].mean(1), [2.5, 97.5])
            print(f"  {a_} - {b_}: {dd.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] "
                  f"{'significant' if lo > 0 or hi < 0 else 'not significant'}")
    R = pd.DataFrame(rank_rows)
    R.to_csv("reports/modelc_ranking.csv", index=False)
    for mode in ("uniform", "popular", "matched"):
        print(f"\nRANKING TEST, candidates = {mode}")
        print(R[R["mode"] == mode].drop(columns=["mode"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
