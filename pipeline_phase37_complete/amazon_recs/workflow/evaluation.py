"""Evaluate saved models on new co-review pairs, without fitting on test data."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from amazon_recs.models import suggest as sg
from . import modalities, reporting
from .artifacts import MODELS, check_models, load_suggester, positive
from .retrieval import not_seen


def edge_keys(env, graph):
    edges = sp.triu(graph.B, k=1, format='coo')
    a, b = env.row_of_node[edges.row], env.row_of_node[edges.col]
    ok = (a >= 0) & (b >= 0)
    return np.unique(env.S.key(a[ok], b[ok]))


def history_keys(env, graph, split):
    # A two-session edge can be missing from pairs_train (min. three).
    periods = ['train'] if split == 'val' else ['train', 'val']
    return np.union1d(sg.period_keys(env, periods), edge_keys(env, graph))


def period_queries(env, task, seen, limit, period):
    if period not in ('val', 'test'):
        raise ValueError('Expected a validation or test period')
    relation = '=' if task == 'same' else '<>'
    holdout = 'AND NOT a.holdout AND NOT b.holdout' if period == 'val' else ''
    pairs = env.con.execute(f"""
        SELECT a.rid AS x, b.rid AS y FROM 'parquet/pairs_{period}.parquet' p
        JOIN 'parquet/emb/catalogue.parquet' a ON p.item_a = a.parent_asin
        JOIN 'parquet/emb/catalogue.parquet' b ON p.item_b = b.parent_asin
        WHERE p.npmi > 0 AND p.n_sessions >= 2 AND a.cat {relation} b.cat
              AND a.ntitle <> b.ntitle {holdout}
    """).fetchnumpy()
    x, y = pairs['x'], pairs['y']
    keep = not_seen(env.S.key(x, y), seen)
    x, y = x[keep], y[keep]
    q = np.union1d(x, y)
    if not len(q):
        raise ValueError(f'No new {task} {period} pairs with positive NPMI and at least two sessions. '
                         'Check the category filters, cutoffs and review overlap.')
    if len(q) > limit:
        q = np.random.default_rng(sg.SEED).choice(q, limit, replace=False)
    relevant = {int(i): set() for i in q}
    for a, b in ((x, y), (y, x)):
        keep = np.isin(a, q)
        for i, j in zip(a[keep], b[keep]):
            relevant[int(i)].add(int(j))
    return q, relevant


def outcome(hit, order, selected):
    if hit[selected[:10]].any():
        return 'hit'
    if not len(hit):
        return 'empty_retrieval'
    if not hit.any():
        return 'retrieval_miss'
    return 'diversity_drop' if hit[order[:10]].any() else 'ranking_miss'


def score_queries(env, sug, queries, relevant, seen, controls=None):
    rng = np.random.default_rng(sg.SEED)
    S = env.S
    for start in range(0, len(queries), 128):
        retrieved = sug.retrieve(queries[start:start + 128], exclude=seen)
        for r, (scores, _) in zip(retrieved, sug.rank(retrieved)):
            q, c = r['q'], r['cands']
            truth = relevant[q]
            hit = np.isin(c, list(truth))
            common = dict(asin=S.ids[q], category=S.cats[S.catidx[q]], held_out=bool(env.hold[q]),
                          has_history=bool(sug.G.deg[env.node_of_row[q]]), relevant=len(truth),
                          candidates=len(c), candidate_hit=float(hit.any()), candidate_recall=hit.sum() / len(truth))
            for bit, name in sug.sources.items():
                common['hit_' + name] = float((hit & ((r['src'] & bit) != 0)).any())
            order = np.argsort(-scores, kind='stable')
            selected = sg.diversify(env.titles, q, c, order, max(sg.KS))
            for name, indices in [('ranker', order), ('displayed', selected)]:
                metrics = sg.rank_metrics(-np.arange(len(indices)), hit[indices], len(truth), rng)
                info = {}
                if name == 'displayed':
                    info = dict(failure=outcome(hit, order, selected),
                                top_asins=' '.join(S.ids[c[selected[:10]]]),
                                relevant_asins=' '.join(S.ids[sorted(truth)]))
                yield dict(**common, method=name, **info, **metrics)
            baselines = {'text': S.E[c].astype(np.float32) @ S.E[q], 'popularity': S.pop[c], 'graph': r['g']}
            if controls:
                baselines.update(modalities.predictions(S, q, c, controls))
            for name, baseline in baselines.items():
                yield dict(**common, method=name, **sg.rank_metrics(baseline, hit, len(truth), rng))


def evaluate(env, names, cross_models):
    limit = positive('QUERIES', 3000)
    repeats = positive('BOOTSTRAP', 1000)
    controls = None
    if 'cross' in names and 'c' in cross_models:
        check_models(['cross'], 'linear')
        controls = joblib.load(MODELS['linear'])
    graph = env.snapshot('test')  # explicitly pre-test, irrespective of SNAPSHOT
    seen = history_keys(env, graph, 'test')
    Path('reports').mkdir(exist_ok=True)
    for task in names:
        queries, relevant = period_queries(env, task, seen, limit, 'test')
        shown = {}
        for model in (cross_models if task == 'cross' else ['d']):
            print(f'\n{task.upper()} / {model.upper()}: {len(queries):,} queries with new test co-reviews')
            sug = load_suggester(env, graph, task, model)
            rows = score_queries(env, sug, queries, relevant, seen, controls if model == 'c' else None)
            shown[model] = reporting.write_reports(task, model, pd.DataFrame(rows), repeats)
        if len(shown) > 1:
            reporting.compare(shown)
    print('Relevance = observed co-reviews, not verified joint purchases. Displayed MRR uses up to 20 results.')
