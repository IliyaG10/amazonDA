import os
if os.path.isdir("/media/ghaedi/Data/amazonDA"):
    os.chdir("/media/ghaedi/Data/amazonDA")      # the folder that contains parquet/

import argparse
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score, roc_auc_score

import suggest as sg
import run_model_c as mc
import behavior_graph as bg
from database.feature_builder import FeatureBuilder
from labels import LabelBuilder, pair_key
from run_behavior import mutual_topk
from run_supervised import boot, ci

# ------------------------------------------------------------------------------------------
# MODEL D: SAME-CATEGORY ('similar items') model, a separate pipeline next to model C.
# Same design as model C (rolling windows, graph snapshots, activity-matched negatives, store statistics,
# graph features, embeddings) but every pair -- positives AND negatives -- lies INSIDE one category.
# Near-variants of the same product (identical normalised title prefix) are removed, and the suggestion
# list skips near-duplicate titles. Saved to parquet/modeld_same.joblib; models A, B and C are untouched.
# ------------------------------------------------------------------------------------------
OUT = sg.OUT
SEED = 42
MODEL_D_PATH = f"{OUT}/modeld_same.joblib"
MAX_POS_PER_WINDOW = 15000


class SameCatBuilder(LabelBuilder):
    """LabelBuilder for pairs inside ONE category."""

    def _load_pairs(self, path, where=""):
        return self.con.execute(f"""
            SELECT p.item_a, p.item_b, p.n_sessions AS src_sessions, p.npmi AS src_npmi,
                   ia.cat AS cat_a, ib.cat AS cat_b, ia.holdout AS hold_a, ib.holdout AS hold_b
            FROM '{path}' p
            JOIN '{self.items_path}' ia ON p.item_a = ia.parent_asin
            JOIN '{self.items_path}' ib ON p.item_b = ib.parent_asin
            WHERE ia.cat <> 'Other' AND ib.cat <> 'Other' AND ia.cat = ib.cat
              AND ia.ntitle <> ib.ntitle
              {where}
        """).df()

    def _sample_negatives(self, pos, forbid, ratio, pool_holdout_matched=True):
        """Keep one item of each positive pair and replace the other by a random item of the SAME
        category, popularity/activity bucket and holdout status that was never observed with it."""
        rep = pos.loc[pos.index.repeat(ratio)].reset_index(drop=True)
        n = len(rep)
        side = self.rng.random(n) < 0.5
        anchor = np.where(side, rep["item_a"], rep["item_b"]).astype(object)
        old = np.where(side, rep["item_b"], rep["item_a"]).astype(object)
        old_cat = np.where(side, rep["cat_b"], rep["cat_a"])
        old_hold = np.where(side, rep["hold_b"], rep["hold_a"]).astype(int)
        anchor_nt = self.items["ntitle"].reindex(anchor).to_numpy()
        old_bucket = self.items["pop_bucket"].reindex(old).to_numpy()
        gkey = (pd.Series(old_cat).astype(str) + "|" + pd.Series(old_bucket).astype(str) + "|" +
                pd.Series(old_hold).astype(str)).to_numpy()
        chosen = np.full(n, None, dtype=object)
        done = np.zeros(n, dtype=bool)
        for _ in range(12):
            pending = np.where(~done)[0]
            if len(pending) == 0:
                break
            cand = np.full(len(pending), None, dtype=object)
            sub = pd.Series(gkey[pending])
            for k, idx in sub.groupby(sub).groups.items():
                pool = self.pools.get(k)
                if pool is None:
                    continue
                pos_in = np.asarray(idx)
                cand[pos_in] = pool[self.rng.integers(0, len(pool), len(pos_in))]
            has = np.array([c is not None for c in cand])
            if not has.any():
                break
            p2, c2 = pending[has], cand[has]
            keys = pair_key(anchor[p2], c2)
            cand_nt = self.items["ntitle"].reindex(c2).to_numpy()
            ok = (~pd.Series(keys).isin(forbid).to_numpy()) & (cand_nt != anchor_nt[p2]) & (c2 != anchor[p2])
            chosen[p2[ok]] = c2[ok]
            done[p2[ok]] = True
        a_item, b_item = anchor[done], chosen[done]
        lo = np.where(a_item < b_item, a_item, b_item)
        hi = np.where(a_item < b_item, b_item, a_item)
        neg = pd.DataFrame({"item_a": lo, "item_b": hi}).drop_duplicates().reset_index(drop=True)
        forbid.update(pair_key(neg["item_a"], neg["item_b"]))
        for c, col in (("cat_a", "item_a"), ("cat_b", "item_b")):
            neg[c] = self.items["cat"].reindex(neg[col]).to_numpy()
        neg["hold_a"] = self.items["holdout"].reindex(neg["item_a"]).to_numpy()
        neg["hold_b"] = self.items["holdout"].reindex(neg["item_b"]).to_numpy()
        neg["src_sessions"] = np.nan
        neg["src_npmi"] = np.nan
        return neg


def make_builder(env):
    lb = SameCatBuilder(env.con, OUT, seed=SEED)
    lb.items = lb.items[lb.items.index.isin(env.S.row_of.index)]
    pop0 = lb.items["pop_bucket"].copy()
    forbid = set()
    for p in ["train", "val", "test"] + [f"behW{j}" for j in range(mc.K_WINDOWS)]:
        forbid |= lb._raw_keys(p)
    return lb, pop0, forbid


def train_same(env):
    con, S = env.con, env.S
    t1, _ = con.execute(f"SELECT t1, t2 FROM '{OUT}/cutoffs.parquet'").fetchone()
    L = mc.WINDOW_DAYS * 86400000
    sess = {"H": (0, t1 - mc.K_WINDOWS * L)}
    for j in range(mc.K_WINDOWS):
        sess[f"W{j}"] = (t1 - (j + 1) * L, t1 - j * L)
    for name, (lo, hi) in sess.items():
        if not os.path.exists(f"{OUT}/sessions_beh{name}.parquet"):
            bg.make_sessions(con, OUT, lo, hi, f"beh{name}")
    for j in range(mc.K_WINDOWS):
        if not os.path.exists(f"{OUT}/pairs_behW{j}.parquet"):
            FeatureBuilder(con, None, OUT).build_pairs(f"behW{j}", min_sessions=2)
    lb, pop0, forbid = make_builder(env)
    parts = []
    for j in range(mc.K_WINDOWS):
        older = [f"{OUT}/sessions_behW{k}.parquet" for k in range(mc.K_WINDOWS - 1, j, -1)]
        G = env.graph(f"c{j}", [f"{OUT}/sessions_behH.parquet"] + older)
        P = lb._load_pairs(f"{OUT}/pairs_behW{j}.parquet",
                           f"AND NOT ia.holdout AND NOT ib.holdout AND p.npmi > 0 "
                           f"AND p.n_sessions >= {mc.POS_MIN_SESSIONS}")
        P = P[P["item_a"].isin(S.row_of.index) & P["item_b"].isin(S.row_of.index)].reset_index(drop=True)
        P = mutual_topk(P, mc.TOP_K).reset_index(drop=True)
        if len(P) > MAX_POS_PER_WINDOW:
            P = P.sample(MAX_POS_PER_WINDOW, random_state=SEED).reset_index(drop=True)
        mc.set_matching(lb, pop0, env.idx_of, G.deg)
        N = lb._sample_negatives(P, forbid, mc.NEG_RATIO)
        d = pd.concat([P.assign(label=1), N.assign(label=0)], ignore_index=True)[mc.COLS]
        ra, rb = S.rows(d["item_a"]), S.rows(d["item_b"])
        d = d[(S.catidx[ra] >= 0) & (S.catidx[rb] >= 0)].reset_index(drop=True)
        ra, rb = S.rows(d["item_a"]), S.rows(d["item_b"])
        base, rel, emb, _ = mc.blocks(S, G, env.node_of_row, ra, rb)
        parts.append((d["label"].to_numpy().astype(int), base, rel, emb))
        print(f"window {j}: {int((d.label == 1).sum()):,} same-category positives, {int((d.label == 0).sum()):,} negatives")
        del G
    y = np.concatenate([p[0] for p in parts])
    stack = [np.vstack([p[i] for p in parts]) for i in (1, 2, 3)]
    models = {"full": mc.new_model().fit(mc.cols("base+rel+emb", *stack), y),
              "base": mc.new_model().fit(mc.cols("base", *stack), y)}
    joblib.dump(models, MODEL_D_PATH)
    print(f"model D trained on {int(y.sum()):,} positives / {int((y == 0).sum()):,} negatives, saved to {MODEL_D_PATH}")
    return models


def test_positives(env, lb):
    """Same-category pairs co-reviewed in the TEST period that were not seen in train or validation."""
    S = env.S
    P = lb._load_pairs(f"{OUT}/pairs_test.parquet", "AND p.npmi > 0")
    P = P[P["item_a"].isin(S.row_of.index) & P["item_b"].isin(S.row_of.index)].reset_index(drop=True)
    seen = sg.period_keys(env, ["train", "val"])
    new = ~np.isin(S.key(S.rows(P["item_a"]), S.rows(P["item_b"])), seen)
    return P[new].reset_index(drop=True)


def classification_same(env, models, G, rng):
    S = env.S
    lb, pop0, forbid = make_builder(env)
    P = test_positives(env, lb)
    if len(P) > 20000:
        P = P.sample(20000, random_state=SEED).reset_index(drop=True)
    mc.set_matching(lb, pop0, env.idx_of, G.deg)
    N = lb._sample_negatives(P, forbid, mc.NEG_RATIO)
    d = pd.concat([P.assign(label=1), N.assign(label=0)], ignore_index=True)
    ra, rb = S.rows(d["item_a"]), S.rows(d["item_b"])
    keep = (S.catidx[ra] >= 0) & (S.catidx[rb] >= 0)
    d, ra, rb = d[keep], ra[keep], rb[keep]
    y = d["label"].to_numpy().astype(int)
    base, rel, emb, edge = mc.blocks(S, G, env.node_of_row, ra, rb)
    sc = {"model D (all features)": models["full"].predict_proba(mc.cols("base+rel+emb", base, rel, emb))[:, 1],
          "model D, store statistics + text only": models["base"].predict_proba(mc.cols("base", base, rel, emb))[:, 1],
          "text similarity only": (S.E[ra] * S.E[rb]).sum(1),
          "graph score only (Adamic-Adar)": rel[:, 1],
          "popularity rule": np.minimum(S.pop[ra], S.pop[rb])}
    rows = []
    for name, s in sc.items():
        r = {"model": name, "pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s)}
        r["pr_auc_no_direct_link"] = average_precision_score(y[~edge], s[~edge])
        rows.append(r)
    T = pd.DataFrame(rows)
    idx = rng.integers(0, len(y), (sg.N_BOOT, len(y)))
    f, t = (boot(y, sc[k], idx, average_precision_score) for k in ("model D (all features)", "text similarity only"))
    lo, hi = ci(f - t)
    print(f"\nSAME-CATEGORY CLASSIFICATION on test ({int(y.sum()):,} new related pairs, {int((y == 0).sum()):,} "
          f"activity-matched negatives, prevalence {y.mean():.2f})")
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False))
    print(f"  PR-AUC model D - text similarity: {np.nanmean(f - t):+.4f} [{lo:+.4f}, {hi:+.4f}] "
          f"{'significant' if lo > 0 or hi < 0 else 'not significant'}")
    os.makedirs("reports", exist_ok=True)
    T.to_csv("reports/same_category_classification.csv", index=False)


def relevant_sets(env, P):
    S, rel = env.S, {}
    a, b = S.rows(P["item_a"]), S.rows(P["item_b"])
    for x, y in zip(np.r_[a, b], np.r_[b, a]):
        rel.setdefault(int(x), set()).add(int(y))
    return rel


def show_both(env, sug_c, sug_d, asins, k):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    cols_ = ["rank", "score", "category", "title", "found_by"]
    for a in asins:
        c, d = sug_c.suggest(a, k), sug_d.suggest(a, k)
        print("GOES WELL WITH (other categories, model C):")
        print(c[cols_].to_string(index=False))
        print("SIMILAR ITEMS (same category, model D, near-duplicates skipped):")
        print(d[cols_].to_string(index=False))


def load_c(env):
    return joblib.load(sg.MODEL_PATH) if os.path.exists(sg.MODEL_PATH) else sg.train_final(env)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Same-category (similar items) model and both lists together")
    ap.add_argument("--item", help="parent_asin: print both lists for this item")
    ap.add_argument("--find", help="search item titles for a keyword")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--snapshot", choices=["test", "latest"])
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(SEED)
    env = sg.Env()
    S = env.S
    if args.find:
        m = np.array([args.find.lower() in t.lower() for t in env.titles])
        rows = np.where(m)[0]
        rows = rows[np.argsort(-S.pop[rows])][:15]
        print(pd.DataFrame({"parent_asin": S.ids[rows], "category": [S.cats[x] if x >= 0 else "" for x in S.catidx[rows]],
                            "title": [env.titles[x][:90] for x in rows]}).to_string(index=False))
        return
    models = joblib.load(MODEL_D_PATH) if (os.path.exists(MODEL_D_PATH) and not args.retrain) else train_same(env)
    G = env.snapshot(args.snapshot or ("latest" if args.item else "test"))
    sug_d = sg.Suggester(env, G, models["full"], same=True)
    if args.item:
        sug_c = sg.Suggester(env, G, load_c(env), same=False)
        show_both(env, sug_c, sug_d, [args.item], args.k)
        return
    classification_same(env, models, G, rng)
    rel = relevant_sets(env, test_positives(env, make_builder(env)[0]))
    Q, R, S_, rel = sg.evaluate(env, sug_d, rng, rel=rel, tag="_same")
    sg.demo(env, sug_d, Q, R, S_, rel, rng, tag="_same")
    sug_c = sg.Suggester(env, G, load_c(env), same=False)
    print("\n\nBOTH LISTS FOR A FEW ITEMS")
    show_both(env, sug_c, sug_d, [S.ids[int(q)] for q in Q[:3]], 8)


if __name__ == "__main__":
    main()