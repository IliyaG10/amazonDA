"""Retrieve, rank and diversify products using a specified graph snapshot."""
import os

import argparse
import json
import re
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib
from amazon_recs.data.convert import connect
from amazon_recs.workflow.retrieval import nearest, not_seen
from .catalogue import Setup
from .categories import priors
from . import ranker as mc
from . import behavior_graph as bg
from .model_c_graph import GraphC

# ------------------------------------------------------------------------------------------
# CROSS-CATEGORY SUGGESTION SYSTEM
#   1. retrieval : up to ~400 candidates from other categories out of the whole catalogue, from three sources
#                  (graph: shared co-review neighbors; content: nearest text embeddings;
#                   popular: frequently reviewed items in related categories)
#   2. ranking   : model C (store statistics + graph features + graph embeddings) scores every candidate
#   3. output    : top-K suggestions with a short reason
# Catalogue = eligible items with text embeddings.
# ------------------------------------------------------------------------------------------
OUT = "parquet"
SEED = 42
MODEL_PATH = f"{OUT}/modelc_final.joblib"
SETTINGS_PATH = "reports/suggestion_settings.json"      # written by models.tuning
N_GRAPH, N_CONTENT, N_NEIGH = 150, 150, 100
N_POP_CATS, N_POP = 3, 40
N_POP_MAX = 100


def default_cfg():
    """Retrieval budgets (read at call time so they can be changed from outside)."""
    return {"n_graph": N_GRAPH, "n_content": N_CONTENT, "n_emb": 0, "n_pop": N_POP, "n_neigh": N_NEIGH}
N_QUERIES = 3000
KS = (5, 10, 20)
CHUNK = 50000
N_BOOT = 200
SOURCES = {1: "graph", 2: "content", 4: "popular", 8: "embedding"}
DIVERSE_CROSS = True      # also skip near-variants / near-duplicate titles in the cross-category list
STOP = set("the and for with from this that your you are new set pack of in to a an by on at is it as or be "
           "black white pro plus inch".split())


def toks(t):
    return {w for w in re.findall(r"[a-z0-9]+", str(t).lower()) if len(w) >= 3 and w not in STOP}


def diversify(titles, q, cands, order, k, thr=0.6):
    """Walk down the ranking and skip near-variants of the query or of an already chosen suggestion
    (title token overlap >= thr). Used for the same-category list, where variants are common."""
    tq, chosen, kept = toks(titles[q]), [], []
    for j in order:
        tj = toks(titles[cands[j]])
        if len(tj | tq) and len(tj & tq) / len(tj | tq) >= thr:
            continue
        if any(len(tj | t) and len(tj & t) / len(tj | t) >= thr for t in kept):
            continue
        chosen.append(j)
        kept.append(tj)
        if len(chosen) == k:
            break
    return np.array(chosen, dtype=np.int64)


class Env:
    """Map catalogue rows to graph nodes. The CLI explicitly limits label access."""
    def __init__(self, pair_role='all', *, temp_dir=None):
        self.con = connect(temp_dir=temp_dir)
        self.S = S = Setup(self.con, pair_role=pair_role)
        self.lift = None
        self.idx_of, self.n_nodes = bg.item_index(self.con, OUT)
        cat = self.con.execute(f"SELECT parent_asin, cat FROM '{OUT}/items_split.parquet'").df()
        pos = {c: i for i, c in enumerate(S.cats)}
        self.node_cat = np.full(self.n_nodes, -1, dtype=np.int64)
        self.node_cat[self.idx_of.reindex(cat["parent_asin"]).to_numpy()] = \
            cat["cat"].map(pos).fillna(-1).to_numpy().astype(int)
        self.node_of_row = self.idx_of.reindex(S.ids).to_numpy().astype(np.int64)
        self.row_of_node = np.full(self.n_nodes, -1, dtype=np.int64)
        self.row_of_node[self.node_of_row] = np.arange(len(S.ids))
        if os.path.isfile(f'{OUT}/emb/catalogue.parquet'):
            details = self.con.execute(f"SELECT title, ntitle, holdout FROM '{OUT}/emb/catalogue.parquet' ORDER BY rid").fetchnumpy()
            self.titles, self.ntitle, self.hold = details['title'], details['ntitle'], details['holdout']
            return
        t = self.con.execute(f"SELECT parent_asin, title FROM '{OUT}/meta_clean.parquet'").df() \
            .drop_duplicates("parent_asin").set_index("parent_asin")["title"]
        self.titles = t.reindex(S.ids).fillna("").to_numpy()
        self.ntitle = self.con.execute(f"SELECT parent_asin, ntitle FROM '{OUT}/items_split.parquet'").df() \
            .set_index("parent_asin")["ntitle"].reindex(S.ids).fillna("").to_numpy()
        self.hold = self.con.execute(f"SELECT parent_asin, holdout FROM '{OUT}/items_split.parquet'").df() \
            .set_index("parent_asin")["holdout"].reindex(S.ids).fillna(False).to_numpy().astype(bool)

    def graph(self, name, files, *, persist_cache=True):
        t0 = time.time()
        a, b, n = bg.edge_arrays(self.con, files, mc.GRAPH_MIN, f"{OUT}/beh_edges_{name}_min{mc.GRAPH_MIN}.npz",
                                 persist_cache=persist_cache)
        G = GraphC(a, b, n, self.n_nodes, self.node_cat, len(self.S.cats))
        G.add_embeddings(self.node_cat, len(self.S.cats), dim=mc.EMB_DIM, seed=SEED)
        print(f"graph '{name}' ready ({time.time() - t0:.0f}s)")
        return G

    def snapshot(self, name, *, persist_cache=True):
        files = {"val": ["sessions_train"], "test": ["sessions_train", "sessions_val"],
                 "latest": ["sessions_train", "sessions_val", "sessions_test"]}[name]
        return self.graph(name, [f"{OUT}/{f}.parquet" for f in files], persist_cache=persist_cache)


def train_final(env):
    """Compatibility wrapper for callers of the original module."""
    from amazon_recs.workflow.training import train
    return train(env, ['cross'])['cross']


class Suggester:
    """Use C for other categories or D for same-category products."""
    def __init__(self, env, G, model, same=False, cfg=None, text_cap=None, min_score=None, lift=None):
        self.env, self.S, self.G, self.model = env, env.S, G, model
        self.same = same          # False: other categories only; True: the item's own category only
        self.cfg = {**default_cfg(), **(cfg or {})}
        self.text_cap = text_cap  # cross list only: drop candidates whose text similarity to the query is >= cap
        self.min_score = min_score  # suggest(): show only suggestions with a score >= min_score
        S = self.S
        self.cat_rows = np.where(S.catidx >= 0)[0]
        if lift is None and not same:
            if env.lift is None:
                env.lift = priors(env.con, S.cats)['lift']
            lift = env.lift
        self.related = {}
        self.pop_lists = {}
        for c in range(len(S.cats)):
            o = [] if same else [k for k in np.argsort(-lift[c]) if k != c][:N_POP_CATS]
            self.related[c] = o
            rows = np.where(S.catidx == c)[0]
            self.pop_lists[c] = rows[np.argsort(-S.pop[rows], kind='stable')][:N_POP_MAX]

    # ---------- 1. retrieval ----------
    def _graph_candidates(self, q, *, degree_adjust=False, limit=None, eligible=None):
        G, S = self.G, self.S
        u = self.env.node_of_row[q]
        row = G.Wl[u]
        if row.nnz == 0 or self.cfg['n_graph'] == 0:
            return {}
        nb, w = row.indices, row.data
        if len(nb) > self.cfg["n_neigh"]:
            sel = np.argpartition(-w, self.cfg["n_neigh"])[:self.cfg["n_neigh"]]
            nb, w = nb[sel], w[sel]
        score = sp.csr_matrix((G.aa_w[nb] * w).reshape(1, -1)) @ G.B[nb]      # weighted Adamic-Adar paths
        rows = self.env.row_of_node[score.indices]
        ok = (rows >= 0) & (rows != q)
        rows, val = rows[ok], score.data[ok]
        ok = (S.catidx[rows] == S.catidx[q]) if self.same else (S.catidx[rows] != S.catidx[q])
        ok &= S.catidx[rows] >= 0
        if eligible is not None:
            ok &= eligible[rows]
        rows, val = rows[ok], val[ok]
        # Optional retrieval experiment: change only the ordering of paths,
        # never the graph or the raw path value used by saved models.
        priority = val
        if degree_adjust:
            priority = val / np.sqrt(1 + G.deg[self.env.node_of_row[rows]])
        top = np.argsort(-priority)[:self.cfg['n_graph'] if limit is None else limit]
        return dict(zip(rows[top].tolist(), val[top].tolist()))

    sources = SOURCES

    def extra_candidates(self, queries):
        return {}

    def retrieve(self, Q, exclude=None, *, eligible=None, degree_adjust=False, content=None):
        """Optional item mask applies before source quotas. Reuse content only for identical Q/mask."""
        S = self.S
        extra = self.extra_candidates(Q)
        cats, pop_lists = S.catidx, self.pop_lists
        if eligible is not None:
            cats = np.where(eligible, cats, -1)
            pop_lists = {}
            for cat in self.pop_lists:
                rows = np.flatnonzero(cats == cat)
                pop_lists[cat] = rows[np.argsort(-S.pop[rows], kind='stable')[:N_POP_MAX]]
        if content is None:
            content = nearest(S.E, cats, Q, self.same, self.cfg['n_content'])
        emb_top = nearest(self.G.emb, cats, Q, self.same, self.cfg['n_emb'], self.env.node_of_row)
        out = []
        for i, q in enumerate(Q):
            src, gsc = {}, {}
            for r in emb_top.get(i, []):
                src[int(r)] = src.get(int(r), 0) | 8
            g = self._graph_candidates(q, degree_adjust=degree_adjust, eligible=eligible)
            for r, v in g.items():
                src[r] = src.get(r, 0) | 1
                gsc[r] = v
            for r in content[i]:
                src[int(r)] = src.get(int(r), 0) | 2
            for c in ([S.catidx[q]] if self.same else self.related[S.catidx[q]]):
                for r in pop_lists[c][:self.cfg["n_pop"]]:
                    src[int(r)] = src.get(int(r), 0) | 4
            for r in extra.get(i, ()):
                src[int(r)] = src.get(int(r), 0) | 16
            cands = np.array([r for r in src if r != q and (eligible is None or eligible[r])], dtype=np.int64)
            if exclude is not None and len(cands):
                cands = cands[not_seen(S.key(q, cands), exclude)]
            if len(cands):
                cands = cands[self.env.ntitle[cands] != self.env.ntitle[q]]      # drop variants of the same product
            if self.text_cap is not None and not self.same and len(cands):
                cands = cands[(S.E[cands] @ S.E[q]) < self.text_cap]          # very similar items belong in the similar-items list
            out.append({"q": int(q), "cands": cands,
                        "src": np.array([src[int(r)] for r in cands], dtype=np.int64),
                        "g": np.array([gsc.get(int(r), 0.0) for r in cands])})
        return out

    # ---------- 2. ranking ----------
    def rank(self, retrieved, extras=False):
        S, G = self.S, self.G
        ra = np.concatenate([np.full(len(r["cands"]), r["q"]) for r in retrieved]).astype(np.int64)
        rb = np.concatenate([r["cands"] for r in retrieved]).astype(np.int64)
        score = np.empty(len(ra), np.float32)
        info = np.zeros((len(ra), 3), np.float32)      # shared co-review neighbors, text similarity, direct link
        for s in range(0, len(ra), CHUNK):
            sl = slice(s, s + CHUNK)
            base, rel, emb, edge = mc.blocks(S, G, self.env.node_of_row, ra[sl], rb[sl])
            score[sl] = self.model.predict_proba(mc.cols("base+rel+emb", base, rel, emb))[:, 1]
            if extras:
                info[sl, 0] = np.expm1(rel[:, 0])
                info[sl, 1] = (S.E[ra[sl]] * S.E[rb[sl]]).sum(1)
                info[sl, 2] = edge
        parts, o = [], 0
        for r in retrieved:
            n = len(r["cands"])
            parts.append((score[o:o + n], info[o:o + n]))
            o += n
        return parts

    # ---------- 3. suggestions for one item ----------
    def suggest(self, asin, k=10):
        S = self.S
        if asin not in S.row_of.index:
            raise SystemExit(f"item {asin} is not in the catalogue (only items with text embeddings are covered)")
        q = int(S.row_of[asin])
        r = self.retrieve(np.array([q]))
        sc, info = self.rank(r, extras=True)[0]
        order = np.argsort(-sc, kind='stable')
        order = diversify(self.env.titles, q, r[0]["cands"], order, k) if (self.same or DIVERSE_CROSS) else order[:k]
        if self.min_score is not None:
            order = order[sc[order] >= self.min_score]
        c = r[0]["cands"][order]
        df = pd.DataFrame({
            "rank": np.arange(1, len(order) + 1), "score": sc[order].round(3),
            "category": [S.cats[x] for x in S.catidx[c]], "title": [self.env.titles[x][:80] for x in c],
            "shared_co_review_neighbors": info[order, 0].round(0).astype(int),
            "text_similarity": info[order, 1].round(2),
            "prior_co_review_edge": info[order, 2].astype(bool),
            "found_by": ["+".join(v for b_, v in self.sources.items() if s_ & b_) for s_ in r[0]["src"][order]],
            "asin": S.ids[c]})
        print(f"\nQuery: {self.env.titles[q][:100]}  [{S.cats[S.catidx[q]]}]")
        return df


def rank_metrics(scores, relmask, n_rel, rng):
    order = np.argsort(-(scores + rng.random(len(scores)) * 1e-9), kind="stable")
    r = relmask[order]
    out = {}
    for K in KS:
        top = r[:K]
        out[f"HR@{K}"] = float(top.any())
        out[f"Recall@{K}"] = float(top.sum() / n_rel)
        dcg = (top / np.log2(np.arange(2, len(top) + 2))).sum()
        idcg = (1 / np.log2(np.arange(2, min(n_rel, K) + 2))).sum()
        out[f"NDCG@{K}"] = float(dcg / idcg)
    first = np.where(r)[0]
    out["MRR"] = float(1 / (first[0] + 1)) if len(first) else 0.0
    return out


def period_keys(env, periods):
    S, keys = env.S, []
    for p in periods:
        d = env.con.execute(f"SELECT item_a, item_b FROM '{OUT}/pairs_{p}.parquet'").df()
        a, b = S.row_of.reindex(d["item_a"]).to_numpy(), S.row_of.reindex(d["item_b"]).to_numpy()
        ok = ~(np.isnan(a) | np.isnan(b))
        keys.append(S.key(a[ok].astype(np.int64), b[ok].astype(np.int64)))
    return np.unique(np.concatenate(keys))


def evaluate(env, sug, rng, rel=None, tag=""):
    """End-to-end test: for items with NEW test relations (pairs not seen in train or validation),
    retrieve from the whole catalogue, rank, and check how many true partners appear in the top K."""
    S = env.S
    seen = period_keys(env, ["train", "val"])
    if rel is None:
        pos = S.ds[(S.ds["role"] == "test") & (S.ds["label"] == 1)]
        a, b = S.rows(pos["item_a"]), S.rows(pos["item_b"])
        new = ~np.isin(S.key(a, b), seen)
        rel = {}
        for x, y in zip(np.r_[a[new], b[new]], np.r_[b[new], a[new]]):
            rel.setdefault(int(x), set()).add(int(y))
    Q = np.array(sorted(rel), dtype=np.int64)
    if len(Q) > N_QUERIES:
        Q = rng.choice(Q, N_QUERIES, replace=False)
    print(f"\nEND-TO-END EVALUATION on {len(Q):,} query items with new test relations "
          f"(catalogue {len(sug.cat_rows):,} items)")
    t0 = time.time()
    R = sug.retrieve(Q, exclude=seen)
    print(f"retrieval done ({time.time() - t0:.0f}s), mean candidates per query {np.mean([len(r['cands']) for r in R]):.0f}")
    S_ = sug.rank(R)
    print(f"ranking done ({time.time() - t0:.0f}s)")

    cov = {k: [] for k in ("any", "graph", "content", "popular", "embedding", "share")}
    per = {m: [] for m in ("ranker", "graph_score", "text_similarity", "popularity", "random")}
    if sug.same or DIVERSE_CROSS:
        per["ranker_diverse"] = []
    for q, r, (sc, _) in zip(Q, R, S_):
        relset = rel[int(q)]
        mask = np.isin(r["cands"], list(relset))
        n_rel = len(relset)
        cov["any"].append(mask.any())
        cov["share"].append(mask.sum() / n_rel)
        for bit, nm in SOURCES.items():
            cov[nm].append((mask & ((r["src"] & bit) > 0)).any())
        if len(r["cands"]) == 0:
            for m in per:
                per[m].append({f"{k}@{K}": 0.0 for K in KS for k in ("HR", "Recall", "NDCG")} | {"MRR": 0.0})
            continue
        scores = {"ranker": sc, "graph_score": r["g"], "text_similarity": S.E[r["cands"]] @ S.E[q],
                  "popularity": S.pop[r["cands"]], "random": rng.random(len(r["cands"]))}
        for m, s in scores.items():
            per[m].append(rank_metrics(np.asarray(s, dtype=float), mask, n_rel, rng))
        if sug.same or DIVERSE_CROSS:
            sel = diversify(env.titles, int(q), r["cands"], np.argsort(-sc), max(KS))
            per["ranker_diverse"].append(rank_metrics(-np.arange(len(sel)), mask[sel], n_rel, rng))

    print("\nRETRIEVAL: share of query items whose true partner is among the candidates")
    print({k: round(float(np.mean(v)), 3) for k, v in cov.items() if k != "share"},
          "| share of all true partners covered:", round(float(np.mean(cov["share"])), 3))
    idx = rng.integers(0, len(Q), (N_BOOT, len(Q)))
    rows = []
    for m, lst in per.items():
        D = pd.DataFrame(lst)
        row = {"model": m}
        for col in ("HR@5", "HR@10", "HR@20", "Recall@10", "NDCG@10", "MRR"):
            v = D[col].to_numpy()
            lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
            row[col], row[col + "_ci"] = v.mean(), f"{lo:.3f}-{hi:.3f}"
        rows.append(row)
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("\nFINAL SUGGESTION QUALITY (top-K out of the whole catalogue; true partners are incomplete labels)")
    print(T.round(3).to_string(index=False))
    os.makedirs("reports", exist_ok=True)
    T.to_csv(f"reports/suggestion_eval{tag}.csv", index=False)
    ranker = pd.DataFrame(per["ranker"])
    print("\nRANKER by type of query item (HR@10 / NDCG@10 / queries):")
    for name, m in (("cold items (never in training pairs)", env.hold[Q]),
                    ("items with no co-review history", sug.G.deg[env.node_of_row[Q]] == 0),
                    ("items with co-review history", sug.G.deg[env.node_of_row[Q]] > 0)):
        if m.sum():
            print(f"  {name}: {ranker.loc[m, 'HR@10'].mean():.3f} / {ranker.loc[m, 'NDCG@10'].mean():.3f} / {int(m.sum()):,}")
    return Q, R, S_, rel


def demo(env, sug, Q, R, S_, rel, rng, n=8, k=10, tag=""):
    S = env.S
    rows = []
    for i in rng.choice(len(Q), min(n, len(Q)), replace=False):
        q, r, (sc, _) = int(Q[i]), R[i], S_[i]
        order = np.argsort(-sc)
        order = diversify(env.titles, q, r["cands"], order, k) if (sug.same or DIVERSE_CROSS) else order[:k]
        print(f"\nQUERY: {env.titles[q][:90]} [{S.cats[S.catidx[q]]}]")
        for pos_, j in enumerate(order, 1):
            c = int(r["cands"][j])
            hit = "HIT" if c in rel[q] else "   "
            print(f"  {pos_:2d}. {hit} {sc[j]:.2f} [{S.cats[S.catidx[c]][:22]:22s}] {env.titles[c][:70]}")
            rows.append({"query": env.titles[q], "query_category": S.cats[S.catidx[q]], "rank": pos_,
                         "suggestion": env.titles[c], "suggestion_category": S.cats[S.catidx[c]],
                         "score": float(sc[j]), "true_partner": c in rel[q]})
    pd.DataFrame(rows).to_csv(f"reports/suggestion_examples{tag}.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cross-category suggestions")
    ap.add_argument("--item", help="parent_asin of the item to get suggestions for")
    ap.add_argument("--find", help="search item titles for a keyword (prints their parent_asin)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--snapshot", choices=["test", "latest"], help="graph snapshot (default: latest for --item, test otherwise)")
    ap.add_argument("--retrain", action="store_true", help="retrain model C even if a saved model exists")
    ap.add_argument("--improved", action="store_true", help="use the retrieval settings tuned by amazon_recs.models.tuning")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(SEED)
    env = Env(pair_role=None if args.item or args.find else 'test')
    if args.find:
        S = env.S
        m = np.array([args.find.lower() in t.lower() for t in env.titles])
        rows = np.where(m)[0]
        rows = rows[np.argsort(-S.pop[rows])][:15]
        print(pd.DataFrame({"parent_asin": S.ids[rows], "category": [S.cats[x] if x >= 0 else "" for x in S.catidx[rows]],
                            "title": [env.titles[x][:90] for x in rows]}).to_string(index=False))
        return
    model = train_final(env) if args.retrain else joblib.load(MODEL_PATH)
    G = env.snapshot(args.snapshot or ("latest" if args.item else "test"))
    kw = {}
    if args.improved and os.path.exists(SETTINGS_PATH):
        st = json.load(open(SETTINGS_PATH))
        kw = {"cfg": st["cfg"], "text_cap": st["text_cap"], "min_score": st["min_score"]}
        print("using improved settings:", kw)
    sug = Suggester(env, G, model, **kw)
    if args.item:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_colwidth", 80)
        print(sug.suggest(args.item, args.k).to_string(index=False))
        return
    Q, R, S_, rel = evaluate(env, sug, rng)
    demo(env, sug, Q, R, S_, rel, rng)


if __name__ == "__main__":
    main()
