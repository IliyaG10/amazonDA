"""Category-level co-review frequencies and log priors for candidate retrieval."""

import numpy as np


def relations(con, period):
    """Count each category once per session, keeping time segments distinct."""
    periods = [period] if isinstance(period, str) else period
    sessions = ' UNION ALL '.join(
        f"SELECT user_id, session_id, parent_asin, {i} AS segment FROM 'parquet/sessions_{p}.parquet'"
        for i, p in enumerate(periods))
    return con.execute(f"""
        WITH sc AS (
            SELECT DISTINCT s.user_id, s.session_id, s.segment, i.cat
            FROM ({sessions}) s
            JOIN 'parquet/items_split.parquet' i ON s.parent_asin = i.parent_asin
            WHERE i.cat <> 'Other'
        ),
        total AS (SELECT COUNT(*)::DOUBLE AS n
                  FROM (SELECT DISTINCT user_id, session_id, segment FROM sc)),
        nc AS (SELECT cat, COUNT(*)::DOUBLE AS n_c FROM sc GROUP BY cat),
        cc AS (
            SELECT a.cat AS cat_a, b.cat AS cat_b, COUNT(*)::DOUBLE AS n_ab
            FROM sc a JOIN sc b
              ON a.segment = b.segment AND a.user_id = b.user_id AND a.session_id = b.session_id AND a.cat < b.cat
            GROUP BY 1, 2
        )
        SELECT cc.cat_a, cc.cat_b, cc.n_ab, na.n_c AS n_a, nb.n_c AS n_b, total.n AS n_sessions,
               LN(cc.n_ab * total.n / (na.n_c * nb.n_c)) AS pmi,
               LN(cc.n_ab * total.n / (na.n_c * nb.n_c)) / -LN(cc.n_ab / total.n) AS npmi,
               cc.n_ab / na.n_c AS p_b_given_a,
               cc.n_ab / nb.n_c AS p_a_given_b
        FROM cc JOIN nc na ON cc.cat_a = na.cat JOIN nc nb ON cc.cat_b = nb.cat
        CROSS JOIN total
    """).df()


def priors(con, cats, periods='train'):
    """Compute conditional and lift scores from the specified history only."""
    pos = {c: i for i, c in enumerate(cats)}
    cond = np.full((len(cats), len(cats)), np.nan)
    lift = np.full_like(cond, np.nan)
    for row in relations(con, periods).itertuples():
        if row.cat_a in pos and row.cat_b in pos:
            a, b = pos[row.cat_a], pos[row.cat_b]
            cond[a, b], cond[b, a] = row.p_b_given_a, row.p_a_given_b
            lift[a, b] = lift[b, a] = np.exp(row.pmi)
    for matrix in (cond, lift):
        observed = matrix[matrix > 0]
        matrix[np.isnan(matrix)] = observed.min() / 2 if observed.size else 1.0
    return {'cond': np.log(cond), 'lift': np.log(lift)}
