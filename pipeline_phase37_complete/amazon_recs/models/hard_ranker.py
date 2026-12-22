"""Model C2: learn to rank retrieved candidates using difficult negatives."""
from pathlib import Path
from tempfile import TemporaryDirectory

import argparse
import json
import time
import numpy as np
import pandas as pd
import joblib
from amazon_recs.workflow import windows
from amazon_recs.workflow.artifacts import positive, save_model
from amazon_recs.workflow.evaluation import edge_keys, history_keys, period_queries
from scipy.stats import rankdata

from . import suggest as sg
from . import ranker as mc
from . import tuning as im
from amazon_recs.data.labels import LabelBuilder, pair_key

# ------------------------------------------------------------------------------------------
# MODEL C2: a ranker trained on the candidates that the RETRIEVAL stage really produces.
# Model C learned from random matched negatives, so text similarity is a very strong signal for it, but at
# suggestion time every candidate is already similar to the query and near-identical products rank first.
# C2 is trained as follows: in each rolling window, items with NEW relations are used as queries, the
# retrieval stage (graph + content + embedding + popular sources, on the graph of that window) produces
# candidates, a candidate is positive if the pair was really co-reviewed in the window, and the negatives
# are the hardest retrieved candidates (most text-similar, best graph score) plus random ones.
# Besides the pair features it sees context features of the candidate list (which sources found it, its
# rank percentile by text similarity and by graph score). Saved separately; model C is untouched.
# ------------------------------------------------------------------------------------------
OUT = sg.OUT
SEED = 42
MODEL_PATH = f"{OUT}/modelc2_hard.joblib"
SETTINGS_PATH = "reports/ranker_hard_settings.json"
N_TRAIN_Q = 3000
NEG_HARD = 15                  # per query: hardest negatives by text similarity and by graph score
NEG_RANDOM = 20
CHUNK = 50000
CTX = ["src_graph", "src_content", "src_popular", "src_embedding", "log_graph_score",
       "pct_text_similarity", "pct_graph_score"]
TRIALS = [
    dict(learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0),
    dict(learning_rate=0.10, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0),
    dict(learning_rate=0.06, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0),
    dict(learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=5.0),
    dict(learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=50, l2_regularization=1.0),
    dict(learning_rate=0.10, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=5.0),
]


def context_features(S, r):
    c, q = r["cands"], r["q"]
    if len(c) == 0:
        return np.zeros((0, len(CTX)), np.float32)
    src = r["src"]
    cos = S.E[c] @ S.E[q]
    return np.column_stack([(src & 1) > 0, (src & 2) > 0, (src & 4) > 0, (src & 8) > 0,
                            np.log1p(r["g"]), rankdata(cos) / len(c), rankdata(r["g"]) / len(c)]).astype(np.float32)


def pair_matrix(S, G, node_of_row, ra, rb, ctx):
    base, rel, emb, edge = mc.blocks(S, G, node_of_row, ra, rb)
    return np.hstack([base, rel, emb, ctx]).astype(np.float32), edge


class HardSuggester(sg.Suggester):
    """Suggester whose ranking model also sees the context features of the candidate list."""

    def context(self, r):
        return context_features(self.S, r)

    def score_block(self, X):
        return self.model.predict_proba(X)[:, 1]

    def flat(self, retrieved):
        ra = np.concatenate([np.full(len(r["cands"]), r["q"]) for r in retrieved]).astype(np.int64)
        rb = np.concatenate([r["cands"] for r in retrieved]).astype(np.int64)
        ctx = np.vstack([self.context(r) for r in retrieved])
        return ra, rb, ctx

    def feature_matrix(self, retrieved):
        ra, rb, ctx = self.flat(retrieved)
        return np.vstack([pair_matrix(self.S, self.G, self.env.node_of_row, ra[s:s + CHUNK], rb[s:s + CHUNK],
                                      ctx[s:s + CHUNK])[0] for s in range(0, len(ra), CHUNK)])

    @staticmethod
    def predict(model, X, use_ctx=True):
        n_c = X.shape[1] - len(CTX)
        Xm = X if use_ctx else X[:, :n_c]
        return np.concatenate([model.predict_proba(Xm[s:s + CHUNK])[:, 1] for s in range(0, len(Xm), CHUNK)])

    @staticmethod
    def split(score, retrieved):
        parts, o = [], 0
        for r in retrieved:
            n = len(r["cands"])
            parts.append((score[o:o + n], None))
            o += n
        return parts

    def rank(self, retrieved, extras=False):
        ra, rb, ctx = self.flat(retrieved)
        score = np.empty(len(ra), np.float32)
        info = np.zeros((len(ra), 3), np.float32)
        for s in range(0, len(ra), CHUNK):
            sl = slice(s, s + CHUNK)
            X, edge = pair_matrix(self.S, self.G, self.env.node_of_row, ra[sl], rb[sl], ctx[sl])
            score[sl] = self.score_block(X)
            if extras:
                nb = X.shape[1] - ctx.shape[1] - mc.NREL - mc.NEMB
                info[sl, 0] = np.expm1(X[:, nb])
                info[sl, 1] = (self.S.E[ra[sl]] * self.S.E[rb[sl]]).sum(1)
                info[sl, 2] = edge
        parts, o = [], 0
        for r in retrieved:
            n = len(r["cands"])
            parts.append((score[o:o + n], info[o:o + n]))
            o += n
        return parts


def window_data(env, lb, j, rng):
    G = windows.graph(env, j)
    with windows.as_of(env.con, env.S, j):
        return window_examples(env, lb, j, rng, G)


def new_relations(env, lb, j, G):
    """Eligible, non-holdout cross-category targets absent from the preceding graph."""
    S = env.S
    P = lb._load_pairs(f"{OUT}/pairs_behW{j}.parquet",
                       f"AND NOT ia.holdout AND NOT ib.holdout AND p.npmi > 0 AND p.n_sessions >= {mc.POS_MIN_SESSIONS}")
    P = P[P["item_a"].isin(S.row_of.index) & P["item_b"].isin(S.row_of.index)].reset_index(drop=True)
    a, b = S.rows(P["item_a"]), S.rows(P["item_b"])
    new = (S.catidx[a] >= 0) & (S.catidx[b] >= 0)
    new &= ~G.has_edge(env.node_of_row[a], env.node_of_row[b])
    a, b = a[new], b[new]
    rel = {}
    for x, y in zip(np.r_[a, b], np.r_[b, a]):
        rel.setdefault(int(x), set()).add(int(y))
    return rel


def window_examples(env, lb, j, rng, G):
    S = env.S
    rel = new_relations(env, lb, j, G)
    Q = np.array(sorted(rel), dtype=np.int64)
    if not len(Q):
        print(f'window {j}: no new training pairs; skipping')
        return None
    cap = positive('C2_TRAIN_Q', N_TRAIN_Q)
    if len(Q) > cap:
        Q = rng.choice(Q, cap, replace=False)
    lift = sg.priors(env.con, S.cats, windows.history(j))['lift']
    sug = sg.Suggester(env, G, None, lift=lift)
    observed = lb._raw_keys(f'behW{j}')
    t0 = time.time()
    R = sug.retrieve(Q, exclude=edge_keys(env, G))
    rows_a, rows_b, ctxs, ys = [], [], [], []
    covered = 0
    for q, r in zip(Q, R):
        c = r["cands"]
        if len(c) == 0:
            continue
        mask = np.isin(c, list(rel[int(q)]))
        covered += mask.any()
        keys = pair_key(S.ids[q], S.ids[c])
        eligible = np.fromiter((k not in observed for k in keys), dtype=bool, count=len(c))
        pos, neg = np.where(mask)[0], np.where(~mask & eligible & ~env.hold[c])[0]
        if len(neg) == 0:
            continue
        cos = S.E[c] @ S.E[q]
        hard = list(neg[np.argsort(-cos[neg])[:NEG_HARD]])
        gneg = neg[r["g"][neg] > 0]
        hard += list(gneg[np.argsort(-r["g"][gneg])[:NEG_HARD]])
        hard += list(rng.choice(neg, min(NEG_RANDOM, len(neg)), replace=False))
        keep = np.unique(np.concatenate([pos, np.array(hard, dtype=np.int64)]))
        ctx = context_features(S, r)
        rows_a.append(np.full(len(keep), int(q)))
        rows_b.append(c[keep])
        ctxs.append(ctx[keep])
        ys.append(mask[keep].astype(int))
    if not rows_a or not covered:
        print(f'window {j}: no usable retrieved positives/negatives; skipping')
        return None
    ra, rb = np.concatenate(rows_a), np.concatenate(rows_b)
    ctx, y = np.vstack(ctxs), np.concatenate(ys)
    X = np.vstack([pair_matrix(S, G, env.node_of_row, ra[s:s + CHUNK], rb[s:s + CHUNK], ctx[s:s + CHUNK])[0]
                   for s in range(0, len(ra), CHUNK)])
    print(f"window {j}: {len(Q):,} queries, a partner was retrievable for {covered / len(Q):.1%}, "
          f"{int(y.sum()):,} positives and {int((y == 0).sum()):,} negatives ({time.time() - t0:.0f}s)")
    return X, y


def new_c2(params):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, early_stopping=True, random_state=SEED, **params)


def quality(env, Q, R, S_, k=10):
    cos, share = [], []
    for q, r, (sc, _) in zip(Q, R, S_):
        if len(r["cands"]) == 0:
            continue
        top = r["cands"][np.argsort(-sc)[:k]]
        c = env.S.E[top] @ env.S.E[q]
        cos.append(c.mean())
        share.append((c >= 0.8).mean())
    return float(np.mean(cos)), float(np.mean(share))


def train_and_tune(env, model_c, rng):
    Path('reports').mkdir(exist_ok=True)
    windows.prepare(env.con)
    with TemporaryDirectory(dir='.', prefix='c2-validation-') as tmp:
        return tune(env, model_c, rng, Path(tmp))


def tune(env, model_c, rng, tmp):
    lb = LabelBuilder(env.con, OUT, seed=SEED)
    parts = [data for j in reversed(range(windows.K_WINDOWS)) if (data := window_data(env, lb, j, rng))]
    if not parts:
        raise ValueError('C2 needs retrievable cross-category training pairs. Inspect the window counts.')
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    del data, parts
    if min(y.sum(), len(y) - y.sum()) < 2 or len(y) < 20:
        raise ValueError('Too few C2 training examples.')
    print(f"\nranker C2 training set: {int(y.sum()):,} positives, {int((y == 0).sum()):,} hard and random negatives, "
          f"{X.shape[1]} features ({len(CTX)} context features)")

    graph = env.snapshot('val')
    seenv = history_keys(env, graph, 'val')
    Qv, relv = period_queries(env, 'cross', seenv, positive('QUERIES', 3000), 'val')
    if not len(Qv):
        raise ValueError('C2 requires new validation co-review pairs.')
    sug = HardSuggester(env, graph, None)
    Rv = sug.retrieve(Qv, exclude=seenv)
    n = sum(len(r['cands']) for r in Rv)
    if not n:
        raise ValueError('No validation candidates for C2.')
    Xv = np.memmap(tmp / 'features.f32', mode='w+', dtype=np.float32, shape=(n, X.shape[1]))
    offset = 0
    for i in range(0, len(Rv), 64):
        block = Rv[i:i + 64]
        if any(len(r['cands']) for r in block):
            feats = sug.feature_matrix(block)
            Xv[offset:offset + len(feats)] = feats
            offset += len(feats)
    rows = []
    sc_c = HardSuggester.split(HardSuggester.predict(model_c, Xv, use_ctx=False), Rv)
    M = im.per_query(env, Qv, Rv, sc_c, relv, rng)
    rows.append({"ranker": "model C (previous)", **im.summary(M)})
    best, best_hr = None, -1
    for i, params in enumerate(TRIALS):
        t0 = time.time()
        m = new_c2(params).fit(X, y)
        S_ = HardSuggester.split(HardSuggester.predict(m, Xv), Rv)
        M = im.per_query(env, Qv, Rv, S_, relv, rng)
        rows.append({"ranker": f"C2 trial {i + 1} {params}", **im.summary(M)})
        print(f"  trial {i + 1}: validation HR@10 {M['HR@10'].mean():.3f} ({time.time() - t0:.0f}s)")
        if M["HR@10"].mean() > best_hr:
            best, best_hr, best_params = m, M["HR@10"].mean(), params
    V = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print("\nVALIDATION: ranking of the same retrieved candidates")
    print(V.round(3).to_string(index=False))
    V.to_csv("reports/ranker_hard_validation.csv", index=False)
    save_model(MODEL_PATH, best)
    json.dump({"params": best_params, "validation_HR@10": best_hr}, open(SETTINGS_PATH, "w"), indent=2)
    print(f"-> chosen on validation: {best_params} (HR@10 {best_hr:.3f}); saved to {MODEL_PATH}")
    del Xv, X
    return best


def evaluate_test(env, model_c, model_c2, rng):
    Qt, relt, seent = im.queries_and_relevant(env, "test", rng)
    sug = HardSuggester(env, env.snapshot("test"), model_c2)
    Rt = sug.retrieve(Qt, exclude=seent)
    Xt = sug.feature_matrix(Rt)
    sc = {"model C (previous ranker)": HardSuggester.split(HardSuggester.predict(model_c, Xt, use_ctx=False), Rt),
          "model C2 (retrieval-aligned ranker)": HardSuggester.split(HardSuggester.predict(model_c2, Xt), Rt)}
    per, rows = {}, []
    for name, S_ in sc.items():
        M = im.per_query(env, Qt, Rt, S_, relt, rng)
        per[name] = M
        cos, share = quality(env, Qt, Rt, S_)
        rows.append({"ranker": name, **im.summary(M), "mean text similarity of top 10": cos,
                     "share of top-10 with text similarity >= 0.8": share})
    T = pd.DataFrame(rows)
    print(f"\nTEST: {len(Qt):,} queries, same retrieved candidates for both rankers (tested once)")
    print(T.round(3).to_string(index=False))
    T.to_csv("reports/ranker_hard_test.csv", index=False)
    a, b = per["model C2 (retrieval-aligned ranker)"], per["model C (previous ranker)"]
    idx = rng.integers(0, len(Qt), (200, len(Qt)))
    for col in ("HR@10", "NDCG@10", "MRR"):
        d = (a[col] - b[col]).to_numpy()
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        print(f"  C2 - C {col}: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] "
              f"{'significant' if lo > 0 or hi < 0 else 'not significant'}")
    return sug, Qt, relt


def show_examples(env, sug, Qt, relt, rng, n=8):
    sug.text_cap, sug.min_score = None, None
    for i in rng.choice(len(Qt), min(n, len(Qt)), replace=False):
        q = int(Qt[i])
        d = sug.suggest(env.S.ids[q], 10)
        hits = [int(x) in relt[q] for x in env.S.row_of.reindex(d["asin"]).to_numpy()]
        pd.set_option("display.max_colwidth", 70)
        print(d[["rank", "score", "category", "title", "found_by"]].assign(hit=hits).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Retrieval-aligned ranker (model C2)")
    ap.add_argument("--item", help="parent_asin: suggestions from model C2")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--snapshot", choices=["test", "latest"])
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(SEED)
    env = sg.Env(pair_role=None if args.item else 'val')
    if args.item:
        sug = HardSuggester(env, env.snapshot(args.snapshot or "latest"), joblib.load(MODEL_PATH))
        pd.set_option("display.width", 250)
        pd.set_option("display.max_colwidth", 80)
        print(sug.suggest(args.item, args.k).to_string(index=False))
        return
    model_c = joblib.load(sg.MODEL_PATH)
    model_c2 = train_and_tune(env, model_c, rng) if args.retrain else joblib.load(MODEL_PATH)
    env.S.ds = env.con.execute("SELECT * FROM 'parquet/pair_dataset.parquet' WHERE role='test'").df()
    sug, Qt, relt = evaluate_test(env, model_c, model_c2, rng)
    show_examples(env, sug, Qt, relt, rng)


if __name__ == "__main__":
    main()
