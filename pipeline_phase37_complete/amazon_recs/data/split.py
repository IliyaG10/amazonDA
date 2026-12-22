"""Group categories and select item holdouts after the temporal split."""
from .convert import sqlstr

# Raw `main_category` values that are the same area under two spellings.
CATEGORY_MERGE = {
    'Electronics': 'All Electronics',
    'Amazon Devices & Accessories': 'Amazon Devices',
    'Car & Vehicle Electronics': 'Car Electronics',
    'Remote & App Controlled Vehicles & Parts': 'Remote & App Controlled Vehicle Parts',
}


class Splitter:
    """Assign categories, deterministic popularity buckets and item holdouts in DuckDB."""
    def __init__(self, con, out_dir, seed=42, holdout_pct=12, min_cat_items=1000, n_buckets=5):
        self.con = con
        self.out_dir = out_dir
        self.seed = seed
        self.holdout_pct = holdout_pct
        self.min_cat_items = min_cat_items
        self.n_buckets = n_buckets

    def build_items(self, return_frame=True):
        cases = ' '.join(f'WHEN {sqlstr(k)} THEN {sqlstr(v)}' for k, v in CATEGORY_MERGE.items())
        out = f'{self.out_dir}/items_split.parquet'
        self.con.execute(f"""
            COPY (
                WITH base AS (
                    SELECT f.parent_asin, f.log_reviews, f.initial,
                           CASE f.main_category {cases} ELSE f.main_category END AS raw_cat,
                           LEFT(regexp_replace(lower(COALESCE(m.title, '')), '[^a-z0-9]', '', 'g'), 30) AS ntitle
                    FROM '{self.out_dir}/item_features.parquet' f
                    LEFT JOIN '{self.out_dir}/meta_clean.parquet' m USING (parent_asin)
                ), families AS (
                    SELECT *, hash(coalesce(nullif(ntitle, ''), parent_asin) || '|{self.seed}') % 100
                                < {int(self.holdout_pct)} AS holdout FROM base
                )
                SELECT parent_asin,
                       CASE WHEN count(*) FILTER (WHERE initial AND NOT holdout) OVER (PARTITION BY raw_cat)
                                 >= {int(self.min_cat_items)}
                                 AND raw_cat NOT IN ('', 'Unknown') THEN raw_cat ELSE 'Other' END AS cat,
                       (ntile({int(self.n_buckets)}) OVER (ORDER BY log_reviews, parent_asin) - 1)::INTEGER AS pop_bucket,
                       holdout, ntitle, initial
                FROM families
            ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)
        """)
        print(self.con.execute(f"""SELECT cat, COUNT(*) AS items, SUM(holdout::INT) AS held_out
                                   FROM '{out}' GROUP BY cat ORDER BY items DESC LIMIT 50""").df().to_string(index=False))
        if return_frame:
            return self.con.execute(f"SELECT * FROM '{out}'").df()

    def time_proof(self):
        times = self.con.execute(f"""
            SELECT period, MIN(timestamp), MAX(timestamp), COUNT(*)
            FROM '{self.out_dir}/reviews_clean.parquet' GROUP BY period
        """).fetchall()
        t = {p: (lo, hi) for p, lo, hi, n in times}
        print('Review counts:', {p: n for p, lo, hi, n in times})
        ok = (set(t) == {'train', 'val', 'test'} and t['train'][1] < t['val'][0]
              and t['val'][1] < t['test'][0])
        print('Three disjoint periods:', ok)
        return ok
