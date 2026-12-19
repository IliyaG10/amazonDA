import os
if os.path.isdir("/media/ghaedi/Data/amazonDA"):
    os.chdir("/media/ghaedi/Data/amazonDA")      # the folder that contains parquet/

import numpy as np
import pandas as pd
import duckdb
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier

from features import NUM
from category_relations import relations

OUT = "parquet"
SEED = 42
N_INST = 8000         # evaluation instances per split (a query item and one true partner)
N_NEG = 99            # sampled cross-category candidates per instance -> 100 candidates in total
N_BOOT = 200
LAMBDAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
MODES = ["uniform", "popular"]      # how the negative candidates are drawn
CHUNK = 100_000


class Setup:
    def __init__(self, con):
        self.con = con
        self.ds = con.execute(f"SELECT * FROM '{OUT}/pair_dataset.parquet'").df()
        self.ds["label"] = pd.to_numeric(self.ds["label"], errors="coerce")
        self.ids = np.load(f"{OUT}/emb/dataset_ids.npy", allow_pickle=True)
        self.E = np.asarray(np.load(f"{OUT}/emb/dataset_emb.npy", mmap_mode="r"), dtype=np.float32)
        self.row_of = pd.Series(np.arange(len(self.ids)), index=self.ids)
        self.cats = sorted(set(self.ds["cat_a"]) | set(self.ds["cat_b"]))
        pos = {c: i for i, c in enumerate(self.cats)}
        cat = con.execute(f"SELECT parent_asin, cat FROM '{OUT}/items_split.parquet'").df() \
            .set_index("parent_asin")["cat"].reindex(self.ids)
        self.catidx = cat.map(pos).fillna(-1).to_numpy().astype(int)
        items = con.execute(f"SELECT parent_asin, {', '.join(NUM)} FROM '{OUT}/item_features.parquet'"
                            ).df().set_index("parent_asin").astype("float32")
        self.N = items.reindex(self.ids)[NUM].to_numpy(dtype=np.float32)
        self.pop = np.nan_to_num(self.N[:, NUM.index("log_reviews")], nan=0.0)

        # PCA fitted on items of TRAIN pairs only
        tr = self.ds["role"].isin(["train_labeled", "train_unlabeled"])
        tr_rows = np.unique(np.concatenate([self.rows(self.ds.loc[tr, "item_a"]),
                                            self.rows(self.ds.loc[tr, "item_b"])]))
        self.P = PCA(n_components=64, random_state=SEED).fit(self.E[tr_rows]).transform(self.E).astype(np.float32)

        # every observed pair of every period: never used as a negative candidate
        keys = []
        for p in ("train", "val", "test"):
            d = con.execute(f"SELECT item_a, item_b FROM '{OUT}/pairs_{p}.parquet'").df()
            a, b = self.row_of.reindex(d["item_a"]).to_numpy(), self.row_of.reindex(d["item_b"]).to_numpy()
            ok = ~(np.isnan(a) | np.isnan(b))
            keys.append(self.key(a[ok].astype(np.int64), b[ok].astype(np.int64)))
        self.forbid = np.unique(np.concatenate(keys))

    def rows(self, items):
        return self.row_of.reindex(items).to_numpy().astype(np.int64)

    def key(self, a, b):
        return np.minimum(a, b) * len(self.ids) + np.maximum(a, b)

    def X(self, ra, rb):
        A, B = self.N[ra], self.N[rb]
        S = np.hstack([np.minimum(A, B), np.maximum(A, B), np.abs(A - B)])
        C = np.zeros((len(ra), len(self.cats)), dtype=np.float32)
        r = np.arange(len(ra))
        C[r, self.catidx[ra]] += 1
        C[r, self.catidx[rb]] += 1
        T = np.hstack([(self.E[ra] * self.E[rb]).sum(1, keepdims=True),
                       self.P[ra] * self.P[rb], np.abs(self.P[ra] - self.P[rb])])
        return np.hstack([S, C, T]).astype(np.float32)


def priors(con, cats):
    """log P(target category | source category) and log lift, from TRAIN sessions only."""
    R = relations(con, "train")
    K = len(cats)
    pos = {c: i for i, c in enumerate(cats)}
    cond, lift = np.full((K, K), np.nan), np.full((K, K), np.nan)
    for r in R.itertuples():
        if r.cat_a in pos and r.cat_b in pos:
            a, b = pos[r.cat_a], pos[r.cat_b]
            cond[a, b], cond[b, a] = r.p_b_given_a, r.p_a_given_b
            lift[a, b] = lift[b, a] = np.exp(r.pmi)
    for M in (cond, lift):
        M[np.isnan(M)] = np.nanmin(M[M > 0]) / 2
    return {"cond": np.log(cond), "lift": np.log(lift)}


def make_instances(S, split, mode, rng):
    ds = S.ds
    d = ds[(ds["role"] == split) & (ds["label"] == 1)]
    if len(d) > N_INST:
        d = d.sample(N_INST, random_state=SEED)
    a, b = S.rows(d["item_a"]), S.rows(d["item_b"])
    flip = rng.random(len(d)) < 0.5
    q, p = np.where(flip, b, a), np.where(flip, a, b)
    pool_items = ds.loc[ds["role"] == split, ["item_a", "item_b"]].to_numpy().ravel()
    pool = np.unique(S.rows(pd.Series(pool_items)))
    pool = pool[S.catidx[pool] >= 0]
    w = np.exp(S.pop[pool]) if mode == "popular" else np.ones(len(pool))
    draw = N_NEG + 40                                  # a buffer for collisions
    cand = np.zeros((len(q), draw), dtype=np.int64)
    for c in np.unique(S.catidx[q]):
        sel = np.where(S.catidx[q] == c)[0]
        m = S.catidx[pool] != c
        rows, cw = pool[m], np.cumsum(w[m])
        u = rng.random((len(sel), draw)) * cw[-1]
        cand[sel] = rows[np.minimum(np.searchsorted(cw, u), len(rows) - 1)]
    bad = np.isin(S.key(q[:, None], cand), S.forbid) | (cand == p[:, None])
    order = np.argsort(bad, axis=1, kind="stable")
    ok = (~bad).sum(1) >= N_NEG
    cand = np.take_along_axis(cand, order, axis=1)[:, :N_NEG]
    allc = np.hstack([p[:, None], cand])[ok]
    print(f"  {split}/{mode}: {ok.sum():,} instances kept of {len(q):,} "
          f"(candidates: {allc.shape[1]} per query)")
    return q[ok], allc


def item_scores(S, model, q, allc):
    ra = np.repeat(q, allc.shape[1])
    rb = allc.ravel()
    out = np.empty(len(ra), dtype=np.float32)
    for s in range(0, len(ra), CHUNK):
        p = model.predict_proba(S.X(ra[s:s + CHUNK], rb[s:s + CHUNK]))[:, 1]
        out[s:s + CHUNK] = np.log(np.clip(p, 1e-6, 1)) - np.log(np.clip(1 - p, 1e-6, 1))
    return out.reshape(allc.shape)


def metrics(Sc):
    pos = Sc[:, [0]]
    rank = 1 + (Sc[:, 1:] > pos).sum(1) + 0.5 * (Sc[:, 1:] == pos).sum(1)
    return {"HR@1": (rank <= 1).astype(float), "HR@10": (rank <= 10).astype(float),
            "NDCG@10": np.where(rank <= 10, 1 / np.log2(rank + 1), 0.0), "MRR": 1 / rank}


def boot_ci(x, idx):
    m = x[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    rng = np.random.default_rng(SEED)
    con = duckdb.connect()
    S = Setup(con)
    pri = priors(con, S.cats)

    tr = S.ds[S.ds["role"] == "train_labeled"]
    Xtr = S.X(S.rows(tr["item_a"]), S.rows(tr["item_b"]))
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                           min_samples_leaf=50, l2_regularization=1.0,
                                           early_stopping=True, random_state=SEED)
    model.fit(Xtr, tr["label"].to_numpy().astype(int))
    print("item model trained on", len(tr), "labeled train pairs")

    rows = []
    for mode in MODES:
        print(f"\ncandidate mode: {mode}")
        sc = {}
        for split in ("val", "test"):
            q, allc = make_instances(S, split, mode, rng)
            qc, cc = S.catidx[q][:, None], S.catidx[allc]
            pop = S.pop[allc]
            it = item_scores(S, model, q, allc)
            noise = rng.random(allc.shape) * 1e-9
            sc[split] = {
                "random": rng.random(allc.shape),
                "popularity": pop + noise,
                "category_prior_cond": pri["cond"][qc, cc] + noise,
                "category_prior_lift": pri["lift"][qc, cc] + noise,
                "item_model": it,
                "_it": it, "_qc": qc, "_cc": cc, "_q": q, "_allc": allc}
        # two-stage: item score + lambda * log prior, setting chosen on VALIDATION only
        best, log = (-1, None), []
        v = sc["val"]
        for kind in ("cond", "lift"):
            for lam in LAMBDAS:
                s = v["_it"] + lam * pri[kind][v["_qc"], v["_cc"]]
                n = metrics(s)["NDCG@10"].mean()
                log.append((kind, lam, round(float(n), 4)))
                if n > best[0]:
                    best = (n, (kind, lam))
        kind, lam = best[1]
        print(f"  two-stage setting chosen on validation: prior={kind}, lambda={lam} "
              f"(val NDCG@10 {best[0]:.4f}; item model alone {metrics(v['item_model'])['NDCG@10'].mean():.4f})")
        t = sc["test"]
        t["two_stage"] = t["_it"] + lam * pri[kind][t["_qc"], t["_cc"]]

        os.makedirs("reports", exist_ok=True)
        for split in ("val", "test"):      # candidate sets + scores, so other models can be scored on the SAME candidates
            np.savez(f"reports/ranking_{mode}_{split}.npz", q=sc[split]["_q"], allc=sc[split]["_allc"],
                     **{k: v for k, v in sc[split].items() if not k.startswith("_")})
        n_inst = len(t["item_model"])
        idx = rng.integers(0, n_inst, (N_BOOT, n_inst))
        per = {name: metrics(s) for name, s in t.items() if not name.startswith("_")}
        for name, m in per.items():
            r = {"mode": mode, "model": name, "instances": n_inst}
            for k, x in m.items():
                lo, hi = boot_ci(x, idx)
                r[k] = x.mean()
                r[k + "_ci"] = f"{lo:.3f}-{hi:.3f}"
            rows.append(r)
        d = per["two_stage"]["NDCG@10"] - per["item_model"]["NDCG@10"]
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        print(f"  two_stage - item_model NDCG@10: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] "
              f"{'significant' if lo > 0 or hi < 0 else 'not significant'}")

    R = pd.DataFrame(rows)
    os.makedirs("reports", exist_ok=True)
    R.to_csv("reports/ranking_results.csv", index=False)
    pd.set_option("display.width", 250)
    for mode in MODES:
        print(f"\nTEST ranking, candidates = {mode} (1 true partner among {N_NEG + 1}; random HR@10 = 0.10)")
        print(R[R["mode"] == mode].drop(columns=["mode"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()