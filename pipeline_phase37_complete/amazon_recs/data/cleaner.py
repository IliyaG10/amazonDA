from pathlib import Path
import shutil

from .convert import sqlstr


class Cleaner:
    """Works on the explicit raw_meta/raw_reviews views selected by Converter."""
    def __init__(self, con, meta_dir, rev_dir, out_dir, *, text_mode='enriched'):
        self.con = con
        self.meta_dir = meta_dir
        self.rev_dir = rev_dir
        self.out_dir = out_dir
        self.text_mode = text_mode

    def compute_cutoffs(self, q_train=0.70, q_val=0.85, fixed=None):
        if fixed is None:
            fixed = self.con.execute('''
                SELECT approx_quantile(timestamp, ?::FLOAT)::BIGINT,
                       approx_quantile(timestamp, ?::FLOAT)::BIGINT
                FROM raw_reviews
                WHERE timestamp IS NOT NULL AND user_id IS NOT NULL AND parent_asin IS NOT NULL
            ''', [q_train, q_val]).fetchone()
        t1, t2 = fixed
        if t1 is None or t2 is None or not 0 < t1 < t2:
            raise ValueError('Need two increasing time cutoffs in milliseconds. Use --cutoffs T1 T2.')
        self.con.execute(f"""COPY (SELECT {int(t1)}::BIGINT AS t1, {int(t2)}::BIGINT AS t2)
            TO '{self.out_dir}/cutoffs.parquet' (FORMAT parquet)""")
        print(f'Cutoffs (ms): --cutoffs {t1} {t2}')

    def _clean(self, name, batches, keys, projection, *, extra='', group_size=8192):
        """Stage one cache bucket at a time; keep wide strings out of the hash table."""
        root = Path(self.out_dir)
        work = root / ('_dedup' if name == 'reviews' else '_dedup_meta')
        work.mkdir(exist_ok=True)
        parts = []
        for batch, query in batches:
            # A previous version atomically finished individual review buckets as files.
            old = work / f'part_{batch}.parquet'
            if old.is_file():
                parts.append(str(old))
                continue
            done = work / f'part_{batch}'
            if not done.is_dir():
                print(f'clean {name} bucket {batch} (low-memory)', flush=True)
                old.with_suffix('.partial').unlink(missing_ok=True)
                pending = work / 'pending'
                if pending.exists():
                    shutil.rmtree(pending)
                pending.mkdir()
                self._write_shards(pending, query, keys, projection, extra, group_size)
                pending.rename(done)
            parts.extend(str(p) for p in sorted(done.glob('*.parquet')))

        print(f'merge {name} shards', flush=True)
        self.con.execute(f"""COPY (SELECT * FROM read_parquet(?, hive_partitioning=false))
            TO {sqlstr(root / (name + '_clean.parquet'))}
            (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {group_size})""", [parts])
        shutil.rmtree(work)

    def _write_shards(self, pending, query, keys, projection, extra, group_size):
        # Hash the complete deduplication key, not hash(user_id) % 16 again:
        # the latter is already constant within a default raw review bucket.
        stage = pending / 'stage'
        source = f'SELECT row_number() OVER () AS _rid, * FROM ({query}) data'
        threshold = self.con.execute("SELECT current_setting('partitioned_write_flush_threshold')").fetchone()[0]
        try:
            # The default can buffer over half a million long texts per worker.
            self.con.execute('SET partitioned_write_flush_threshold = 8192')
            self.con.execute(f"""COPY (SELECT *, hash({keys}) % 16 AS _shard FROM ({source}) rows_in)
                TO {sqlstr(stage)} (FORMAT parquet, PARTITION_BY (_shard),
                COMPRESSION zstd, ROW_GROUP_SIZE {group_size})""")
        finally:
            self.con.execute(f'SET partitioned_write_flush_threshold = {int(threshold)}')

        shards = sorted(stage.glob('_shard=*'))
        for i, shard in enumerate(shards or [None]):
            if shard is None:
                # All rows may be filtered out. Still emit the expected schema.
                selected = f'SELECT * EXCLUDE (_rid, _sort) FROM ({source}) empty_rows LIMIT 0'
            else:
                files = f'read_parquet({sqlstr(shard / "*.parquet")}, hive_partitioning=false)'
                # _rid is persisted once before partitioning. The build side reads
                # only keys, the compact sort key and row id; the probe side streams
                # the complete winning records (including text, images and subtitle).
                selected = f"""SELECT * EXCLUDE (_rid, _sort) FROM {files}
                    SEMI JOIN (SELECT arg_min(_rid, _sort) AS _rid FROM {files}
                               GROUP BY {keys}) winners USING (_rid)"""
            self.con.execute(f"""COPY (SELECT {projection} FROM ({selected}) c {extra})
                TO {sqlstr(pending / f'{i}.parquet')}
                (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {group_size})""")
            if shard is not None:
                shutil.rmtree(shard)
        if stage.exists():
            stage.rmdir()

    def clean_reviews(self):
        # First occurrence wins across ALL input files. Keep the original
        # verified-purchase and content tie breaks without sorting review bodies.
        buckets = self.con.execute('SELECT DISTINCT bucket FROM raw_reviews ORDER BY bucket').fetchall()
        batches = [(int(bucket), f"""
            SELECT user_id, parent_asin, timestamp, rating, verified_purchase,
                   helpful_vote, text, text_len, subtitle, (hash(user_id) % 10 = 0) AS is_test,
                   create_sort_key(timestamp, 'ASC NULLS LAST', verified_purchase, 'DESC NULLS LAST',
                       hash(rating, text_len, subtitle, text), 'ASC NULLS LAST') AS _sort
            FROM raw_reviews
            WHERE bucket = {int(bucket)} AND timestamp IS NOT NULL
              AND TRIM(user_id) <> '' AND TRIM(parent_asin) <> '' AND has_text
        """) for (bucket,) in buckets]
        projection = """c.*, CASE WHEN c.timestamp < q.t1 THEN 'train'
                                  WHEN c.timestamp < q.t2 THEN 'val' ELSE 'test' END AS period"""
        cutoffs = sqlstr(Path(self.out_dir) / 'cutoffs.parquet')
        self._clean('reviews', batches, 'user_id, parent_asin', projection, extra=f'CROSS JOIN {cutoffs} q')

    def clean_meta(self):
        # Keep a single coherent record, prioritising explicit categories and
        # richer text; never allow duplicate metadata to multiply reviews.
        text = "concat_ws(' ', title, feat_txt, LEFT(desc_txt, 800))"
        if self.text_mode == 'enriched':
            text = """concat_ws(' ', title, NULLIF(subtitle, title),
                       NULLIF(feat_txt, ''), LEFT(desc_txt, 800))"""
        query = """
                WITH candidates AS (
                    SELECT parent_asin, TRIM(title) AS title, NULLIF(TRIM(subtitle), '') AS subtitle,
                           average_rating, rating_number,
                           CASE WHEN isfinite(price) AND price >= 0 THEN price END AS price,
                           COALESCE(NULLIF(TRIM(main_category), ''),
                                    NULLIF(TRIM(categories[1]), ''), 'Unknown') AS main_category,
                           TRIM(array_to_string(features, ' ')) AS feat_txt,
                           TRIM(array_to_string(description, ' ')) AS desc_txt,
                           COALESCE(array_length(categories), 0) AS n_cats,
                           array_to_string(categories, ' > ') AS category_path,
                           NULLIF(TRIM(categories[-1]), '') AS product_type, images
                    FROM raw_meta WHERE TRIM(parent_asin) <> '' AND TRIM(title) <> ''
                )
                SELECT *, create_sort_key((main_category <> 'Unknown'), 'DESC NULLS LAST',
                              n_cats, 'DESC NULLS LAST',
                              length(concat(subtitle, feat_txt, desc_txt)), 'DESC NULLS LAST',
                              (price IS NOT NULL), 'DESC NULLS LAST',
                              hash(main_category, title, subtitle, category_path, feat_txt, desc_txt,
                                   price), 'ASC NULLS LAST') AS _sort
                FROM candidates
        """
        projection = f"""c.*, price IS NOT NULL AS has_price,
                         COALESCE(desc_txt <> '', false) AS has_desc,
                         COALESCE(price, 0.0) AS price_filled, TRIM({text}) AS item_text"""
        self._clean('meta', [(0, query)], 'parent_asin', projection, group_size=2048)
