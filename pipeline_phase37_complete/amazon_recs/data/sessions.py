"""One session definition for calendar periods and rolling graph snapshots."""
import json
from pathlib import Path

DAY_MS = 86_400_000
WINDOW_DAYS = 14
ROLLING_DAYS = 180
K_WINDOWS = 5


def confidence_enabled(out_dir):
    config = Path(out_dir) / 'build.json'
    return config.exists() and json.loads(config.read_text(encoding='utf-8')).get('pair_policy') == 'confidence'


def evidence(weighted):
    """SQL for one pair of session rows aliased a,b. Support is always raw."""
    if not weighted:
        return '', '1.0 / a.size'
    # A k-item session allocates at most one total vote over all k(k-1)/2
    # pairs. The pair-level time constraint prevents long chains of reviews.
    return (f'AND abs(a.timestamp - b.timestamp) <= {WINDOW_DAYS * DAY_MS}',
            '''2.0 / (a.size * (a.size - 1)) * CASE
               WHEN a.rating <= 2 OR b.rating <= 2 THEN 0.25
               WHEN a.rating >= 4 AND b.rating >= 4 THEN 1.0 ELSE 0.6 END''')


def write_sessions(con, out_dir, name, *, bounds=None, window_days=WINDOW_DAYS,
                   max_group=20, use_verified=True):
    window_ms = int(window_days) * DAY_MS
    if bounds is None:
        if name not in ('train', 'val', 'test'):
            raise ValueError(name)
        where = f"r.period = '{name}'"
    else:
        lo, hi = map(int, bounds)
        where = f'r.timestamp >= {lo} AND r.timestamp < {hi}'
    # W labels and their historical graph segments must not depend on a
    # product reaching the review minimum in a later window.
    eligible = f"'{out_dir}/item_features.parquet'"
    if bounds is not None:
        at = lo if lo > 0 else hi
        eligible = f'(SELECT parent_asin FROM {eligible} WHERE available_at < {at})'
    ver = 'AND r.verified_purchase' if use_verified else ''
    out = f'{out_dir}/sessions_{name}.parquet'
    con.execute(f"""
        COPY (
            WITH base AS (
                SELECT r.user_id, r.parent_asin, r.timestamp, r.rating
                FROM '{out_dir}/reviews_clean.parquet' r
                SEMI JOIN {eligible} f USING (parent_asin)
                WHERE {where} {ver}
            ), gaps AS (
                SELECT *, CASE WHEN timestamp - LAG(timestamp) OVER w > {window_ms}
                               THEN 1 ELSE 0 END AS new_sess
                FROM base WINDOW w AS (PARTITION BY user_id ORDER BY timestamp, parent_asin)
            ), sess AS (
                SELECT *, SUM(new_sess) OVER (PARTITION BY user_id ORDER BY timestamp, parent_asin
                                              ROWS UNBOUNDED PRECEDING)::BIGINT AS session_id
                FROM gaps
            ), sized AS (
                SELECT *, COUNT(*) OVER (PARTITION BY user_id, session_id) AS size FROM sess
            )
            SELECT user_id, session_id, parent_asin, size, timestamp, rating FROM sized
            WHERE size BETWEEN 2 AND {int(max_group)}
        ) TO '{out}.partial' (FORMAT parquet, COMPRESSION zstd)
    """)
    Path(out + '.partial').replace(out)
    rows, sessions = con.execute(f"SELECT COUNT(*), ROUND(SUM(1.0 / size)) FROM '{out}'").fetchone()
    print(f'[{name}] {rows:,} items in {int(sessions or 0):,} sessions')
    return out
