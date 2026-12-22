"""Time boundaries and historical features shared by the rolling models."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from amazon_recs.models import behavior_graph as bg
from amazon_recs.data.feature_builder import FeatureBuilder
from amazon_recs.data.sessions import DAY_MS, K_WINDOWS, ROLLING_DAYS as WINDOW_DAYS
from amazon_recs.models.features import NUM

OUT = Path('parquet')


def bounds(con):
    t1, = con.execute("SELECT t1 FROM 'parquet/cutoffs.parquet'").fetchone()
    span = WINDOW_DAYS * DAY_MS
    periods = {'H': (0, t1 - K_WINDOWS * span)}
    for j in reversed(range(K_WINDOWS)):
        periods[f'W{j}'] = (t1 - (j + 1) * span, t1 - j * span)
    return periods


def prepare(con):
    # The build manifest pins the inputs; partial COPY outputs are never reused.
    fb = FeatureBuilder(con, None, str(OUT))
    for name, (lo, hi) in bounds(con).items():
        session = OUT / f'sessions_beh{name}.parquet'
        if not session.exists():
            bg.make_sessions(con, str(OUT), lo, hi, 'beh' + name)
        if name != 'H':
            pairs = OUT / f'pairs_beh{name}.parquet'
            if not pairs.exists() or pairs.stat().st_mtime_ns < session.stat().st_mtime_ns:
                fb.build_pairs('beh' + name, min_sessions=2)


def history(j):
    return ['behH', *(f'behW{k}' for k in range(K_WINDOWS - 1, j, -1))]


def graph(env, j):
    return env.graph(f'c{j}', [str(OUT / f'sessions_{p}.parquet') for p in history(j)])


def sample(lb, pos, j, G, idx_of, ratio):
    # Only today's label file and the graph *before* it. No pairs_train union:
    # that would include future windows. NPMI-filtered links also stay excluded.
    def linked(a, b):
        return G.has_edge(idx_of.reindex(a).to_numpy(), idx_of.reindex(b).to_numpy())
    return lb._sample_negatives(pos, lb._raw_keys(f'behW{j}'), ratio, history=linked)


@contextmanager
def as_of(con, S, j):
    """Use only items already eligible and features known before the label window."""
    lo, _ = bounds(con)[f'W{j}']
    path = OUT / f'stats_behW{j}.parquet'
    if not path.is_file():
        tmp = path.with_suffix('.partial')
        con.execute(f"""COPY (
            SELECT parent_asin, ln(1 + count(*)) AS log_reviews, ln(1 + count(*)) AS log_users,
                   avg(rating) AS rating_mean, coalesce(stddev(rating),0) AS rating_std,
                   avg(verified_purchase::INT) AS verified_ratio,
                   avg(text_len) AS review_len_mean,
                   (max(timestamp)-min(timestamp)) / {DAY_MS}.0 AS active_days
            FROM 'parquet/reviews_clean.parquet' WHERE period='train' AND timestamp < {lo}
            GROUP BY parent_asin
        ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)""")
        tmp.replace(path)
    # Old caches also contain helpful_mean, a mutable snapshot count, not an as-of feature.
    columns = NUM[NUM.index('log_reviews'):]
    stats = con.execute(f"SELECT parent_asin, {', '.join(columns)} FROM '{path}'").df()
    stats = stats.set_index('parent_asin').reindex(S.ids)
    original = S.N, S.pop, S.catidx
    eligible = (S.available_at < lo) & (S.catidx >= 0)
    S.N = S.N.copy()
    try:
        # Mask before top-k retrieval, not afterwards: future products must not displace candidates.
        S.catidx = np.where(eligible, S.catidx, -1)
        for col in stats:
            S.N[:, NUM.index(col)] = stats[col].to_numpy(dtype=np.float32)
        S.pop = np.nan_to_num(S.N[:, NUM.index('log_reviews')], nan=0.0)
        S.N[:, NUM.index('log_reviews')] = S.pop
        S.N[:, NUM.index('log_users')] = S.pop
        del stats
        fitted = S.pop[eligible & ~S.held_out]
        buckets = np.full(len(S.ids), -1, dtype=np.int64)
        if len(fitted):
            buckets[eligible] = np.searchsorted(np.quantile(fitted, [.2, .4, .6, .8]), S.pop[eligible])
        yield pd.Series(buckets, index=S.ids)
    finally:
        S.N, S.pop, S.catidx = original
