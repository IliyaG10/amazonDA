"""Fit rankers independently of testing, using shared pre-window graph snapshots."""
import os

import joblib
import numpy as np
import pandas as pd

from amazon_recs.data.labels import LabelBuilder
from amazon_recs.models import ranker as mc
from . import windows
from .artifacts import MODELS, positive, save_model


def examples(env, lb, G, j, task):
    """Yield one window of pair features and binary targets, in bounded batches."""
    S = env.S
    lb.same_category = task == 'same'
    # Reset per task/window so TASK=cross and TASK=both give identical training sets.
    lb.rng = np.random.default_rng(mc.SEED + j)
    P = lb._load_pairs(f'parquet/pairs_behW{j}.parquet',
                       f'AND NOT ia.holdout AND NOT ib.holdout AND p.npmi > 0 '
                       f'AND p.n_sessions >= {mc.POS_MIN_SESSIONS}')
    available = lb.items.index[lb.items.pop_bucket >= 0]
    P = P[P.item_a.isin(available) & P.item_b.isin(available)]
    # The evaluation target is a new relation; repeats are not negatives either.
    a, b = (env.idx_of.reindex(P[col]).to_numpy() for col in ('item_a', 'item_b'))
    P = P.loc[~G.has_edge(a, b)]
    P = mc.mutual_topk(P.sort_values(['item_a', 'item_b']), mc.TOP_K).reset_index(drop=True)
    limit = positive('SAME_MAX_POS', 15000) if lb.same_category else int(os.getenv('CROSS_MAX_POS', '0'))
    if limit < 0:
        raise ValueError('CROSS_MAX_POS must be zero (no cap) or positive.')
    if limit and len(P) > limit:
        P = P.sample(limit, random_state=mc.SEED).reset_index(drop=True)
    if P.empty:
        print(f'window {j}, {task}: no positives; skipping')
        return
    N = windows.sample(lb, P, j, G, env.idx_of, mc.NEG_RATIO)
    print(f'window {j}, {task}: {len(P):,} positives / {len(N):,} matched negatives')
    if N.empty:
        return
    a = S.rows(pd.concat([P.item_a, N.item_a]))
    b = S.rows(pd.concat([P.item_b, N.item_b]))
    y = (np.arange(len(a)) < len(P)).astype(np.int8)
    for start in range(0, len(a), mc.CHUNK):
        sl = slice(start, start + mc.CHUNK)
        base, rel, emb, _ = mc.blocks(S, G, env.node_of_row, a[sl], b[sl])
        yield mc.cols('base+rel+emb', base, rel, emb), y[sl]


def fit(task, parts, n_categories):
    y = np.concatenate([p[1] for p in parts])
    if min(y.sum(), len(y) - y.sum()) < 2 or len(y) < 20:
        raise ValueError(f'Too few {task} training examples. Inspect the rolling-window counts.')
    X = np.vstack([p[0] for p in parts])
    parts.clear()
    model = mc.new_model().fit(X, y)
    if task == 'cross':
        from . import modalities
        modalities.fit(X, y, n_categories)
    if task == 'same':
        base = X[:, :X.shape[1] - mc.NREL - mc.NEMB]
        model = {'full': model, 'base': mc.new_model().fit(base, y)}
    path = MODELS['d' if task == 'same' else 'c']
    save_model(path, model)
    print(f'Saved {task}: {path} ({len(y):,} rows, {int(y.sum()):,} positives)')
    return model


def train(env, names):
    windows.prepare(env.con)
    lb = LabelBuilder(env.con, 'parquet', seed=mc.SEED)
    lb.items = lb.items.loc[lb.items.index.isin(env.S.row_of.index)].sort_index()
    parts = {name: [] for name in names}
    for j in reversed(range(windows.K_WINDOWS)):
        G = windows.graph(env, j)
        with windows.as_of(env.con, env.S, j) as pop:
            mc.set_matching(lb, pop.reindex(lb.items.index), env.idx_of, G.deg)
            for name in names:
                parts[name].extend(examples(env, lb, G, j, name))
        del G
    trained = {}
    for name in names:
        if parts[name]:
            trained[name] = fit(name, parts.pop(name), len(env.S.cats))
    if len(trained) < len(names):
        missing = ', '.join(sorted(set(names) - trained.keys()))
        raise ValueError(f'No trainable {missing} pairs. Check verified co-reviews, category sizes, '
                         'and activity in the 900 days before the training cutoff. '
                         'Use TASK=cross or TASK=same for a single model.')
    return trained


def train_c2(env):
    from amazon_recs.models.hard_ranker import train_and_tune
    return train_and_tune(env, joblib.load(MODELS['c']), np.random.default_rng(mc.SEED))
