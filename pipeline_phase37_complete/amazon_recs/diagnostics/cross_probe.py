"""In a run directory: python -m amazon_recs.diagnostics.cross_probe --queries 500

Validation diagnostic, not a new production model. Uses the existing Phase 3
catalogue, default retrieval and validation snapshot (train reviews only).
A 'new' link here has no train graph edge (by default, fewer than two shared
sessions). This is stricter than period_keys(['train']) in suggest.py. It does
NOT rule out a single earlier co-review. The original catalogue and saved
models may themselves depend on future periods. Do not use these numbers as a
clean test benchmark. No retraining; Env may populate its normal graph cache.

Outputs reports/cross_probe_*.csv. Only load your own trusted joblib files.
The example pairs are weak positives for manual inspection, not orders.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp


def has_edge(env, G, q, rows):
    if not len(rows):
        return np.zeros(0, dtype=bool)
    a = np.full(len(rows), env.node_of_row[q], dtype=np.int64)
    return G.has_edge(a, env.node_of_row[rows])


def validation(env, G):
    S = env.S
    val = S.ds.loc[(S.ds.role == 'val') & (S.ds.label == 1)]
    a, b = S.rows(val.item_a), S.rows(val.item_b)
    ok = (S.catidx[a] >= 0) & (S.catidx[b] >= 0) & (S.catidx[a] != S.catidx[b])
    if len(a):
        ok &= ~G.has_edge(env.node_of_row[a], env.node_of_row[b])
    rel = {}
    for x, y in zip(a[ok], b[ok]):
        rel.setdefault(int(x), set()).add(int(y))
        rel.setdefault(int(y), set()).add(int(x))
    return rel


def baseline(env, G, r):
    keep = ~has_edge(env, G, r['q'], r['cands'])
    return {'q': r['q'], **{k: r[k][keep] for k in ('cands', 'src', 'g')}}


def bridge(env, G, r, anchors, n_anchor=20, n_swap=50):
    """Same-category text neighbors vote for their historical cross-category
    partners. Swap out only the weakest text-only results, never add slots.
    Model C does not consume source flags. Bit 16 is for diagnostics only.
    """
    q, S = r['q'], env.S
    pool = anchors[int(S.catidx[q])]
    slots = np.flatnonzero(r['src'] == 2)
    if not len(pool) or not len(slots):
        return r
    sim = S.E[pool] @ S.E[q]
    sim[(pool == q) | (env.ntitle[pool] == env.ntitle[q])] = -np.inf
    k = min(n_anchor, len(sim))
    ix = np.argpartition(-sim, k - 1)[:k]
    ix = ix[sim[ix] > 0]
    if not len(ix):
        return r
    nodes = env.node_of_row[pool[ix]]
    # Weight similar anchors more; downweight high-degree anchors and targets.
    weights = sim[ix] ** 2 / np.sqrt(G.deg[nodes])
    votes = sp.csr_matrix(weights[None, :]) @ G.Wl[nodes]
    target = env.row_of_node[votes.indices]
    score = votes.data / np.sqrt(np.maximum(G.deg[votes.indices], 1))
    valid = target >= 0
    target, score = target[valid], score[valid]
    valid = ((S.catidx[target] >= 0) & (S.catidx[target] != S.catidx[q])
             & (env.ntitle[target] != env.ntitle[q])
             & ~np.isin(target, r['cands']) & ~has_edge(env, G, q, target))
    target, score = target[valid], score[valid]
    n = min(n_swap, len(slots), len(target))
    if n == 0:
        return r
    drop = slots[np.argsort(S.E[r['cands'][slots]] @ S.E[q])[:n]]
    out = dict(r, cands=r['cands'].copy(), src=r['src'].copy())
    out['cands'][drop] = target[np.argsort(-score)[:n]]
    out['src'][drop] = 16  # slots previously text-only, so g is already zero
    return out


def measure(sg, env, G, rel, name, results, ranked):
    data = []
    for r, (scores, _) in zip(results, ranked):
        q, c = r['q'], r['cands']
        match = np.isin(c, list(rel[q]))
        record = dict(run=name, query=env.S.ids[q], category=env.S.cats[env.S.catidx[q]],
                      history=bool(G.deg[env.node_of_row[q]]), candidates=len(c),
                      swaps=int((r['src'] == 16).sum()), covered=int(match.any()),
                      candidate_recall=match.sum() / len(rel[q]))
        if scores is not None:
            order = np.argsort(-scores)
            chosen = sg.diversify(env.titles, q, c, order, 10)
            record.update(raw_hit10=int(match[order[:10]].any()),
                          shown_hit10=int(match[chosen].any()))
        data.append(record)
    return data


def report(df):
    d = dict(queries=len(df), mean_candidates=df.candidates.mean(), mean_swaps=df.swaps.mean(),
             coverage=df.covered.mean(), candidate_recall=df.candidate_recall.mean(),
             retrieval_misses=int((df.covered == 0).sum()))
    if 'raw_hit10' in df and df.raw_hit10.notna().any():
        d.update(raw_HR10=df.raw_hit10.mean(), shown_HR10=df.shown_hit10.mean(),
                 raw_HR10_if_covered=df.loc[df.covered == 1, 'raw_hit10'].mean(),
                 ranking_misses=int(((df.covered == 1) & (df.raw_hit10 == 0)).sum()))
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queries', type=int, default=500)
    args = parser.parse_args()
    if args.queries < 1:
        parser.error('--queries must be positive')
    from amazon_recs.models import suggest as sg
    from amazon_recs.models import hard_ranker as hr
    env = sg.Env(pair_role='val')
    S, G = env.S, env.snapshot('val')
    rel = validation(env, G)
    if not rel:
        raise SystemExit('No eligible validation pairs. Check pair_dataset and graph thresholds.')
    rng = np.random.default_rng(42)
    Q = rng.choice(sorted(rel), min(args.queries, len(rel)), replace=False)
    dest = Path('reports')
    dest.mkdir(exist_ok=True)
    samples = []
    for q in Q[:100]:
        p = rng.choice(sorted(rel[q]))
        samples.append(dict(query_id=S.ids[q], query_title=env.titles[q],
                            partner_id=S.ids[p], partner_title=env.titles[p],
                            judge_complement_substitute_unrelated_unsure=''))
    pd.DataFrame(samples).to_csv(dest / 'cross_probe_review.csv', index=False)
    anchors = {i: np.flatnonzero((S.catidx == i) & (G.deg[env.node_of_row] > 0))
               for i in np.unique(S.catidx[Q])}
    model = joblib.load(sg.MODEL_PATH) if Path(sg.MODEL_PATH).exists() else None
    if model is None:
        print('Model C not found: reporting retrieval only for the two candidate pools.')
    sug = sg.Suggester(env, G, model)
    base = [baseline(env, G, r) for r in sug.retrieve(Q)]
    alt = [bridge(env, G, r, anchors) for r in base]
    rows = []
    for name, results in [('default', base), ('bridge', alt)]:
        ranked = sug.rank(results) if model is not None else [(None, None)] * len(Q)
        rows.extend(measure(sg, env, G, rel, name, results, ranked))
    if Path(hr.MODEL_PATH).exists():
        # C2 has never seen source 16. Compare it on the baseline pool ONLY.
        hard = hr.HardSuggester(env, G, joblib.load(hr.MODEL_PATH))
        rows.extend(measure(sg, env, G, rel, 'default_C2', base, hard.rank(base)))
    df = pd.DataFrame(rows)
    df.to_csv(dest / 'cross_probe_queries.csv', index=False)
    summaries = []
    for name, group in df.groupby('run', sort=False):
        summaries.append(dict(run=name, segment='all', **report(group)))
        for key in ['history', 'category']:
            for value, sub in group.groupby(key):
                summaries.append(dict(run=name, segment=f'{key}={value}', **report(sub)))
    table = pd.DataFrame(summaries)
    table.to_csv(dest / 'cross_probe_summary.csv', index=False)
    print(table[table.segment == 'all'].round(4).to_string(index=False))
    print('See reports/cross_probe_*.csv. Scores measure co-review, not confirmed compatibility.')


if __name__ == '__main__':
    main()
