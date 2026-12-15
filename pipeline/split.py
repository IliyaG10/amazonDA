import pandas as pd

# Raw `main_category` values that are the same area under two spellings.
CATEGORY_MERGE = {
    "Electronics": "All Electronics",
    "Amazon Devices & Accessories": "Amazon Devices",
    "Car & Vehicle Electronics": "Car Electronics",
    "Remote & App Controlled Vehicles & Parts": "Remote & App Controlled Vehicle Parts",
}


class Splitter:
    """Builds items_split.parquet: one row per item with
       cat        merged category ('Other' = too small, excluded from labeling)
       pop_bucket popularity bucket from TRAIN review counts (0 = rare ... 4 = popular)
       holdout    True for ~holdout_pct % of items (deterministic hash).
                  Held-out items never appear in train/val pairs, only in test
                  (the 'cold item' check)
       ntitle     normalised title prefix, used to drop near-duplicate pairs"""

    def __init__(self, con, out_dir, seed=42, holdout_pct=12,
                 min_cat_items=1000, n_buckets=5):
        self.con = con
        self.out_dir = out_dir
        self.seed = seed
        self.holdout_pct = holdout_pct
        self.min_cat_items = min_cat_items
        self.n_buckets = n_buckets

    def build_items(self):
        df = self.con.execute(f"""
            SELECT f.parent_asin,
                   COALESCE(f.main_category, '') AS raw_cat,
                   f.log_reviews,
                   (hash(f.parent_asin || '{self.seed}') % 100
                        < {self.holdout_pct}) AS holdout,
                   LEFT(regexp_replace(lower(COALESCE(m.title, '')),
                                       '[^a-z0-9]', '', 'g'), 30) AS ntitle
            FROM '{self.out_dir}/item_features.parquet' f
            LEFT JOIN (SELECT DISTINCT ON (parent_asin) parent_asin, title
                       FROM '{self.out_dir}/meta_clean.parquet') m
              ON f.parent_asin = m.parent_asin
        """).df()

        df["cat"] = df["raw_cat"].replace(CATEGORY_MERGE)
        counts = df["cat"].value_counts()
        small = set(counts[counts < self.min_cat_items].index) | {""}
        df.loc[df["cat"].isin(small), "cat"] = "Other"

        rank = df["log_reviews"].rank(method="first")
        df["pop_bucket"] = pd.qcut(rank, self.n_buckets, labels=False).astype(int)
        df = df[["parent_asin", "cat", "pop_bucket", "holdout", "ntitle"]]

        self.con.register("items_df", df)
        self.con.execute(f"""
            COPY (SELECT * FROM items_df)
            TO '{self.out_dir}/items_split.parquet'
            (FORMAT parquet, COMPRESSION zstd)
        """)
        self.con.unregister("items_df")

        print("items:", len(df), "| held out:", int(df["holdout"].sum()))
        print(df.groupby("cat").size().sort_values(ascending=False).to_string())
        return df

    def time_proof(self):
        """Time check: the periods must not overlap."""
        t = self.con.execute(f"""
            SELECT period, MIN(timestamp) AS first_ts, MAX(timestamp) AS last_ts
            FROM '{self.out_dir}/reviews_clean.parquet'
            GROUP BY period
        """).df().set_index("period")
        ok = (t.loc["train", "last_ts"] < t.loc["val", "first_ts"]
              and t.loc["val", "last_ts"] < t.loc["test", "first_ts"])
        print("time periods do not overlap:", ok)
        return ok