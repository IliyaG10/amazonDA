"""Model E: retrieve by predicted partner text, then rank whole query lists."""
from functools import lru_cache
import re

import numpy as np
from scipy.stats import rankdata

from amazon_recs.workflow.artifacts import positive
from amazon_recs.workflow.retrieval import nearest, unit_rows
from . import suggest as sg
from .features import NUM
from .hard_ranker import HardSuggester, context_features, CTX

PARTNER = 16
EXTRA = ['src_partner', 'partner_cosine', 'partner_percentile', 'reverse_partner_cosine',
         'log_category_lift', 'log_category_conditional', 'log_reverse_conditional',
         'candidate_log_reviews', 'relative_popularity', 'relative_log_price',
         'candidate_log_degree', 'source_count', 'title_overlap', 'shared_model_code']
PARTNER_COS = len(CTX) + EXTRA.index('partner_cosine')


def fit_projection(env, graph):
    """Ridge regression from an item's text to its historical cross-category partners.

    Accumulate only the two small normal-equation matrices. Each historical link
    contributes both directions; downweight hubs so they don't dominate the fit.
    There is no direct supervision from the window being predicted.
    """
    S = env.S
    width = S.P.shape[1]
    gram = np.zeros((width, width), dtype=np.float64)
    target = np.zeros_like(gram)
    edges = graph.Wl.tocoo(copy=False)
    for start in range(0, edges.nnz, 65536):
        sl = slice(start, start + 65536)
        u, v = edges.row[sl], edges.col[sl]
        a, b = env.row_of_node[u], env.row_of_node[v]
        keep = (a >= 0) & (b >= 0) & (u < v)
        ix = np.flatnonzero(keep)
        a, b = a[ix], b[ix]
        use = ((S.catidx[a] >= 0) & (S.catidx[b] >= 0) & (S.catidx[a] != S.catidx[b])
               & ~env.hold[a] & ~env.hold[b] & (env.ntitle[a] != env.ntitle[b]))
        ix = ix[use]
        if not ix.size:
            continue
        weight = edges.data[sl][ix] / np.sqrt(graph.deg[u[ix]] * graph.deg[v[ix]])
        scale = np.sqrt(weight[:, None])
        x = unit_rows(S.P[a[use]]) * scale
        y = unit_rows(S.P[b[use]]) * scale
        gram += x.T @ x + y.T @ y
        xy = x.T @ y
        target += xy + xy.T
    # With no usable edges the zero projection simply adds no candidates.
    penalty = 1.0 + 0.05 * gram.trace() / width
    return np.linalg.solve(gram + penalty * np.eye(width), target).astype(np.float32)


def history_model(env, graph, periods):
    return dict(projection=fit_projection(env, graph),
                priors=sg.priors(env.con, env.S.cats, periods),
                retrieval={**sg.default_cfg(), 'n_emb': 75, 'n_partner': 100})


@lru_cache(maxsize=65536)
def title_terms(title):
    terms = sg.toks(title)
    codes = {w for w in terms if re.search('[a-z]', w) and re.search('[0-9]', w)}
    return terms, codes


def lexical(titles, q, candidates):
    # Weak hints, not a guarantee of device/accessory compatibility.
    tokens, codes = title_terms(titles[q])
    out = np.zeros((len(candidates), 2), dtype=np.float32)
    for i, candidate in enumerate(candidates):
        other, identifiers = title_terms(titles[candidate])
        out[i] = len(tokens & other) / max(len(tokens | other), 1), not codes.isdisjoint(identifiers)
    return out


class PartnerSuggester(HardSuggester):
    sources = {**sg.SOURCES, PARTNER: 'partner'}

    def __init__(self, env, graph, bundle):
        self.projection = bundle['projection']
        self.priors = bundle['priors']
        self.threads = positive('AMAZON_THREADS', 2)
        super().__init__(env, graph, bundle.get('booster'), cfg=bundle['retrieval'], lift=self.priors['lift'])

    def extra_candidates(self, queries):
        if not self.projection.any():
            return {}
        S = self.S
        projected = unit_rows(S.P[queries]) @ self.projection
        return nearest(S.P, S.catidx, queries, False, self.cfg['n_partner'], projected=projected)

    def context(self, r):
        S, q, c = self.S, r['q'], r['cands']
        if not len(c):
            return np.zeros((0, len(CTX) + len(EXTRA)), dtype=np.float32)
        ca, cb = S.catidx[q], S.catidx[c]
        a, b = unit_rows(S.P[[q]]), unit_rows(S.P[c])
        forward = b @ unit_rows(a @ self.projection)[0]
        reverse = unit_rows(b @ self.projection) @ a[0]
        cond = self.priors['cond']
        price = S.N[:, NUM.index('log_price')]
        sources = sum((r['src'] & bit) != 0 for bit in self.sources)
        return np.column_stack([
            context_features(S, r), (r['src'] & PARTNER) != 0, forward, rankdata(forward) / len(c), reverse,
            self.priors['lift'][ca, cb], cond[ca, cb], cond[cb, ca], S.pop[c], S.pop[c] - S.pop[q],
            price[c] - price[q], np.log1p(self.G.deg[self.env.node_of_row[c]]), sources,
            lexical(self.env.titles, q, c),
        ]).astype(np.float32)

    def score_block(self, X):
        # LambdaMART produces uncalibrated scores, not class probabilities.
        return self.model.predict(X, num_threads=self.threads)
