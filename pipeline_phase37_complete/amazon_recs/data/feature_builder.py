"""Item statistics and session-level pair evidence in DuckDB."""
from pathlib import Path

from .sessions import DAY_MS, K_WINDOWS, ROLLING_DAYS, write_sessions, confidence_enabled, evidence


class FeatureBuilder:
    def __init__(self, con, meta_dir, out_dir):
        self.con = con
        self.meta_dir = meta_dir
        self.out_dir = out_dir

    # ---------- item features: TRAIN period only ----------
    def build_features(self, min_reviews=5):
        self.con.execute(f"""
               COPY (
                   WITH r AS (
                       SELECT parent_asin,
                              COUNT(*) AS n_reviews,
                              list_extract(min(timestamp, {int(min_reviews)}), {int(min_reviews)}) AS available_at,
                              COUNT(*) AS n_users, -- already unique by user and parent
                              AVG(rating) AS rating_mean,
                              STDDEV(rating) AS rating_std,
                              AVG(verified_purchase::INT) AS verified_ratio,
                              AVG(helpful_vote) AS helpful_mean,
                              AVG(text_len) AS review_len_mean,
                              (MAX(timestamp) - MIN(timestamp)) / 86400000.0
                                  AS active_days
                       FROM '{self.out_dir}/reviews_clean.parquet'
                       WHERE period = 'train'
                       GROUP BY parent_asin
                   )
                   SELECT m.parent_asin, m.main_category, m.item_text, r.available_at,
                          r.available_at < (SELECT t1 - {K_WINDOWS * ROLLING_DAYS * DAY_MS}
                                            FROM '{self.out_dir}/cutoffs.parquet') AS initial,
                          m.has_price, m.has_desc, m.category_path, m.product_type, m.subtitle,
                          LN(1 + m.price_filled) AS log_price,
                          m.n_cats,
                          LN(1 + r.n_reviews) AS log_reviews,
                          LN(1 + r.n_users) AS log_users,
                          r.rating_mean,
                          COALESCE(r.rating_std, 0) AS rating_std,
                          r.verified_ratio,
                          r.helpful_mean,
                          r.review_len_mean,
                          r.active_days
                   FROM '{self.out_dir}/meta_clean.parquet' m
                   JOIN r USING (parent_asin)
                   WHERE r.n_reviews >= {int(min_reviews)}
               )
               TO '{self.out_dir}/item_features.parquet'
               (FORMAT parquet, COMPRESSION zstd)
           """)

    # ---------- sessions: one file per period ----------
    def build_sessions(self, period, window_days=14, max_group=20, use_verified=True):
        return write_sessions(self.con, self.out_dir, period, window_days=window_days,
                              max_group=max_group, use_verified=use_verified)

    # ---------- pairs: PMI + NPMI, one file per period ----------
    def build_pairs(self, period, min_sessions=3):
        sess = f"'{self.out_dir}/sessions_{period}.parquet'"
        out = f"{self.out_dir}/pairs_{period}.parquet"
        weighted = confidence_enabled(self.out_dir) and period not in ('val', 'test')
        time_limit, vote = evidence(weighted)
        self.con.execute(f"""
            COPY (
                WITH n AS (
                    SELECT ROUND(SUM(1.0 / size))::DOUBLE AS N FROM {sess}
                ),
                ic AS (
                    SELECT parent_asin, COUNT(*)::DOUBLE AS c
                    FROM {sess}
                    GROUP BY parent_asin
                ),
                pc AS (
                    SELECT a.parent_asin AS item_a, b.parent_asin AS item_b,
                           COUNT(*)::DOUBLE AS n_sessions,
                           COUNT(*)::DOUBLE AS n_users, -- unique user/item in reviews_clean
                           SUM({vote}) AS weight
                    FROM {sess} a
                    JOIN {sess} b
                      ON a.user_id = b.user_id
                     AND a.session_id = b.session_id
                     AND a.parent_asin < b.parent_asin {time_limit}
                    GROUP BY a.parent_asin, b.parent_asin
                    HAVING COUNT(*) >= {min_sessions}
                ),
                mm AS (
                    SELECT parent_asin, main_category
                    FROM '{self.out_dir}/item_features.parquet'
                )
                SELECT pc.item_a, pc.item_b, pc.n_sessions, pc.n_users, pc.weight,
                       LN(pc.n_sessions * n.N / (ica.c * icb.c)) AS pmi,
                       LN(pc.n_sessions * n.N / (ica.c * icb.c))
                           / NULLIF(-LN(pc.n_sessions / n.N), 0) AS npmi,
                       ma.main_category AS cat_a,
                       mb.main_category AS cat_b,
                       (ma.main_category <> mb.main_category) AS cross_cat
                FROM pc
                CROSS JOIN n
                JOIN ic ica ON pc.item_a = ica.parent_asin
                JOIN ic icb ON pc.item_b = icb.parent_asin
                JOIN mm ma ON pc.item_a = ma.parent_asin
                JOIN mm mb ON pc.item_b = mb.parent_asin
            )
            TO '{out}.partial'
            (FORMAT parquet, COMPRESSION zstd)
        """)
        Path(out + '.partial').replace(out)
        print(f"[{period}] pairs:")
        print(self.con.execute(f"""
            SELECT COUNT(*) AS pairs,
                   SUM(cross_cat::INT) AS cross_category_pairs,
                   ROUND(AVG(npmi), 3) AS avg_npmi,
                   MAX(n_sessions) AS max_sessions
            FROM '{out}'
        """).df())

    def add_pair_features(self):
        """WARNING (Phase 3): do NOT call this and do NOT use n_pairs /
        cross_cat_share as model features. They are computed from the same
        pairs that create the labels, so a model would just rediscover the label."""
        self.con.execute(f"""
               COPY (
                   WITH long AS (
                       SELECT item_a AS parent_asin, cross_cat
                       FROM '{self.out_dir}/pairs_train.parquet'
                       UNION ALL
                       SELECT item_b AS parent_asin, cross_cat
                       FROM '{self.out_dir}/pairs_train.parquet'
                   ),
                   pf AS (
                       SELECT parent_asin,
                              COUNT(*) AS n_pairs,
                              AVG(cross_cat::INT) AS cross_cat_share
                       FROM long
                       GROUP BY parent_asin
                   )
                   SELECT f.*,
                          COALESCE(pf.n_pairs, 0) AS n_pairs,
                          COALESCE(pf.cross_cat_share, 0) AS cross_cat_share
                   FROM '{self.out_dir}/item_features.parquet' f
                   LEFT JOIN pf USING (parent_asin)
               )
               TO '{self.out_dir}/item_features_full.parquet'
               (FORMAT parquet, COMPRESSION zstd)
           """)

    def inspect_pairs(self, k=30, period="train"):
        pf = f"'{self.out_dir}/pairs_{period}.parquet'"
        base = f"""
            FROM {pf} p
            JOIN (SELECT DISTINCT ON (parent_asin) parent_asin, title
                  FROM '{self.out_dir}/meta_clean.parquet') a
              ON p.item_a = a.parent_asin
            JOIN (SELECT DISTINCT ON (parent_asin) parent_asin, title
                  FROM '{self.out_dir}/meta_clean.parquet') b
              ON p.item_b = b.parent_asin
        """
        cols = """p.n_sessions, ROUND(p.npmi, 2) AS npmi, p.cross_cat,
                  LEFT(a.title, 50) AS title_a, LEFT(b.title, 50) AS title_b"""

        print("TOP by sessions:")
        print(self.con.execute(
            f"SELECT {cols} {base} ORDER BY p.n_sessions DESC LIMIT {k}").df())
        print("RANDOM:")
        print(self.con.execute(
            f"SELECT {cols} {base} ORDER BY RANDOM() LIMIT {k}").df())
        print("RANDOM CROSS-CATEGORY:")
        print(self.con.execute(
            f"SELECT {cols} {base} WHERE p.cross_cat ORDER BY RANDOM() LIMIT {k}").df())

    def diagnose_pairs(self, period="train"):
        pf = f"'{self.out_dir}/pairs_{period}.parquet'"
        print(self.con.execute(f"""
            SELECT cat_a, cat_b, COUNT(*) AS pairs, ROUND(AVG(npmi), 2) AS avg_npmi
            FROM {pf}
            GROUP BY cat_a, cat_b ORDER BY pairs DESC LIMIT 20
        """).df())
        print(self.con.execute(f"""
            WITH long AS (
                SELECT item_a AS item FROM {pf}
                UNION ALL SELECT item_b FROM {pf})
            SELECT COUNT(*) AS items_with_pairs,
                   MAX(c) AS max_partners,
                   MEDIAN(c) AS median_partners
            FROM (SELECT item, COUNT(*) AS c FROM long GROUP BY item)
        """).df())

    # ---------- remove hubs (mutual top-K): CROSS-CATEGORY train pairs, NPMI > 0 ----------
    def filter_pairs(self, top_k=50, min_sessions=3):
        support = 'weight' if confidence_enabled(self.out_dir) else 'n_sessions'
        self.con.execute(f"""
            COPY (
                WITH p AS (
                    SELECT *, npmi * LN(1 + {support}) AS score
                    FROM '{self.out_dir}/pairs_train.parquet'
                    WHERE n_sessions >= {min_sessions} AND npmi > 0 AND cross_cat
                ),
                long AS (
                    SELECT item_a AS item, item_b AS partner, score FROM p
                    UNION ALL
                    SELECT item_b, item_a, score FROM p
                ),
                rk AS (
                    SELECT item, partner,
                           ROW_NUMBER() OVER (PARTITION BY item ORDER BY score DESC, partner) AS r
                    FROM long
                )
                SELECT p.*
                FROM p
                JOIN rk ra ON ra.item = p.item_a AND ra.partner = p.item_b
                JOIN rk rb ON rb.item = p.item_b AND rb.partner = p.item_a
                WHERE ra.r <= {top_k} AND rb.r <= {top_k}
            )
            TO '{self.out_dir}/pairs_filtered.parquet'
            (FORMAT parquet, COMPRESSION zstd)
        """)
        print(self.con.execute(f"""
            SELECT COUNT(*) AS pairs, ROUND(AVG(npmi), 3) AS avg_npmi
            FROM '{self.out_dir}/pairs_filtered.parquet'
        """).df())
