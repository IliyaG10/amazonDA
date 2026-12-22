"""Shared features, negative matching and estimator for C, C2 and D."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .behavior_graph import REL
from .model_c_graph import EMB_NAMES, deg_bucket

SEED = 42
GRAPH_MIN = 2
POS_MIN_SESSIONS = 2
TOP_K = 50
NEG_RATIO = 3
EMB_DIM = 64
CHUNK = 50_000
NREL, NEMB = len(REL), len(EMB_NAMES)


def new_model():
    """Create a fresh histogram gradient booster for one model or ablation."""
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=True, random_state=SEED,
    )


def blocks(catalogue, graph, node_of_row, ra, rb):
    """Return base, graph and embedding features plus a direct-edge indicator.

    ra and rb index catalogue rows, not nodes of the larger behavior graph.
    """
    a, b = node_of_row[ra], node_of_row[rb]
    ca, cb = catalogue.catidx[ra], catalogue.catidx[rb]
    return (
        catalogue.X(ra, rb),
        graph.features(a, b, ca, cb)[:, :NREL],
        graph.emb_features(a, b, ca, cb),
        graph.has_edge(a, b),
    )


def cols(name, base, rel, emb):
    """Stack the requested feature blocks in the same order for fit and predict."""
    if name == 'base':
        return base
    groups = {'base': base, 'rel': rel, 'emb': emb}
    return np.hstack([groups[part] for part in name.split('+')])


def mutual_topk(pairs, k):
    """Retain a pair only if each endpoint ranks the other among its top k."""
    pairs = pairs.copy()
    weight = pairs.get('src_weight', pairs['src_sessions'])
    pairs['score'] = pairs['src_npmi'] * np.log1p(weight)
    # Stack both orientations so that each item has just one ranking.
    endpoints = pd.concat([
        pairs[[column, 'score']].rename(columns={column: 'item'})
        for column in ('item_a', 'item_b')
    ], ignore_index=True)
    ranks = endpoints.groupby('item')['score'].rank(method='first', ascending=False).to_numpy()
    left, right = np.split(ranks, 2)
    return pairs[(left <= k) & (right <= k)].drop(columns='score')


def set_matching(builder, popularity, idx_of, degree):
    """Group negative candidates by category, activity, degree and holdout flag."""
    nodes = idx_of.reindex(popularity.index).to_numpy()
    builder.items['pop_bucket'] = popularity.to_numpy() * 10 + deg_bucket(degree[nodes])
    # Negative buckets mark products not yet eligible at this cutoff.
    available = builder.items.loc[popularity >= 0]
    pools = available.reset_index().groupby(['cat', 'pop_bucket', 'holdout'])
    builder.pools = {
        f'{cat}|{bucket}|{int(held)}': group['parent_asin'].to_numpy(dtype=object)
        for (cat, bucket, held), group in pools
    }
