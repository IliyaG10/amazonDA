"""Amazon Reviews 2023 JSON Lines -> independently reusable Parquet shards.

Point RAW_DIR at the downloads themselves, e.g. meta_Electronics.jsonl.gz
and Electronics.jsonl.gz. DuckDB decompresses while reading, without writing
extracted JSONL files. For matching siblings, discovery prefers the .gz file.
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

import duckdb

# Do not infer types from a sample: a price can be null throughout a category,
# arrays can be empty and details has a different object schema for each item.
META = dict(parent_asin='VARCHAR', title='VARCHAR', subtitle='VARCHAR',
            main_category='VARCHAR', average_rating='DOUBLE', rating_number='BIGINT',
            price='VARCHAR', categories='VARCHAR[]', features='VARCHAR[]',
            description='VARCHAR[]', images='JSON')
REVIEWS = dict(user_id='VARCHAR', parent_asin='VARCHAR', timestamp='BIGINT',
               rating='DOUBLE', verified_purchase='BOOLEAN', helpful_vote='BIGINT',
               text='VARCHAR', subtitle='VARCHAR')


def sqlstr(value):
    return "'" + str(value).replace("'", "''") + "'"


def connect(memory_limit=None, threads=None, temp_dir=None):
    con = duckdb.connect()
    temp = Path(temp_dir or os.getenv('AMAZON_TEMP', 'duckdb_tmp')).resolve()
    temp.mkdir(parents=True, exist_ok=True)
    con.execute('SET temp_directory = ?', [str(temp)])
    con.execute('SET memory_limit = ?', [memory_limit or os.getenv('AMAZON_MEMORY', '4GB')])
    con.execute('SET threads = ?', [int(threads or os.getenv('AMAZON_THREADS', '2'))])
    con.execute('SET preserve_insertion_order = false')
    con.execute('SET partitioned_write_max_open_files = 16')
    return con


def discover(raw_dir=None, meta=(), reviews=()):
    groups = {'meta': list(meta), 'reviews': list(reviews)}
    if raw_dir:
        root = Path(raw_dir).resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f'Expected a raw directory, got {root}')
        entries = sorted(root.rglob('*'))
        # Only suppress the exact uncompressed sibling, never another category or directory.
        gzip_siblings = {p.with_suffix('') for p in entries if p.suffix.lower() == '.gz' and p.is_file()}
        for path in entries:
            name = path.name.lower().removesuffix('.gz').removesuffix('.zst')
            if not path.is_file() or not name.endswith(('.jsonl', '.json', '.ndjson')):
                continue
            if path in gzip_siblings:
                print(f'Skipping extracted copy (using gzip): {path}', flush=True)
                continue
            dirs = {p.lower() for p in path.relative_to(root).parts[:-1]}
            is_meta = name.startswith(('meta_', 'meta.', 'meta-', 'metadata')) or bool(dirs & {'meta', 'metadata'})
            groups['meta' if is_meta else 'reviews'].append(path)
    result = {}
    for kind, values in groups.items():
        paths = sorted({Path(p).resolve(strict=True) for p in values})
        if not paths or not all(p.is_file() for p in paths):
            raise ValueError(f'Expected at least one {kind} file. Use --raw-dir or --meta and --reviews.')
        result[kind] = paths
    if set(result['meta']) & set(result['reviews']):
        raise ValueError('One input was specified as both metadata and reviews.')
    return result


def signature(path):
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding='utf-8')
    temp.replace(path)


class Converter:
    def __init__(self, raw_dir=None, seed=42, memory_limit=None, threads=None, *,
                 meta=(), reviews=(), cache_dir='raw_cache', temp_dir=None,
                 buckets=16, compact=False, skip_malformed=False):
        self.files = discover(raw_dir, meta, reviews)
        self.cache = Path(cache_dir).resolve()
        self.out_dir = 'parquet'
        self.seed = seed
        if not 1 <= buckets <= 1024:
            raise ValueError('Use 1..1024 review buckets')
        self.settings = dict(schema=1, duckdb=duckdb.__version__, buckets=buckets,
                             compact=compact, skip_malformed=skip_malformed)
        self.sources = {k: [signature(p) for p in v] for k, v in self.files.items()}
        self.con = connect(memory_limit, threads, temp_dir)
        self.rev_dir = self.cache / 'reviews'
        self.meta_dir = self.cache / 'meta'

    def protector_loc(self):
        return self.con, self.out_dir, self.rev_dir, self.meta_dir

    def make_file(self):
        for path in [Path(self.out_dir), self.rev_dir, self.meta_dir, Path('reports')]:
            path.mkdir(parents=True, exist_ok=True)

    def _convert(self, kind, src):
        meta = kind == 'meta'
        key = dict(source=src, kind=kind, **self.settings)
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24]
        dest = self.cache / kind / digest
        marker = dest / 'source.json'
        if marker.exists():
            stats = json.loads(marker.read_text(encoding='utf-8'))
            if stats['key'] != key or not all((dest / p).is_file() for p in stats['parts']):
                raise RuntimeError(f'Damaged cache entry: {dest}. Move it aside before retrying.')
            print(f"reuse {kind}: {src['path']} ({stats['rows']:,} rows)", flush=True)
            return [dest / p for p in stats['parts']]
        tmp = dest.with_suffix('.partial')
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        compression = 'gzip' if src['path'].lower().endswith('.gz') else 'auto_detect'
        note = ' (streaming gzip)' if compression == 'gzip' else ''
        print(f"convert {kind}: {src['path']}{note}", flush=True)
        columns = (META if meta else REVIEWS).copy()
        if self.settings['compact'] and meta:
            del columns['images']
        schema = ', '.join(f"'{k}':'{v}'" for k, v in columns.items())
        source = f"""read_json({sqlstr(src['path'])}, columns={{{schema}}},
                    format='newline_delimited', auto_detect=false, compression='{compression}',
                    ignore_errors={self.settings['skip_malformed']})"""
        if meta:
            images = 'NULL::JSON AS images' if self.settings['compact'] else 'images'
            select = f"""SELECT parent_asin, title, subtitle, main_category, average_rating,
                          rating_number, TRY_CAST(REPLACE(REPLACE(price, '$', ''), ',', '') AS DOUBLE) AS price,
                          categories, features, description, {images} FROM {source}"""
            target = tmp / 'data.parquet'
            extra = ''
        else:
            text = 'NULL::VARCHAR AS text' if self.settings['compact'] else 'text'
            select = f"""SELECT user_id, parent_asin, timestamp, rating, verified_purchase,
                          helpful_vote, subtitle, {text}, LENGTH(text) AS text_len,
                          COALESCE(TRIM(text) <> '', false) AS has_text,
                          (hash(user_id) % {self.settings['buckets']})::INTEGER AS bucket
                          FROM {source}"""
            target = tmp
            extra = ', PARTITION_BY (bucket)'
        self.con.execute(f"""COPY ({select}) TO {sqlstr(target)}
                           (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 32768{extra})""")
        parts = sorted(tmp.rglob('*.parquet'))
        if not parts:
            raise ValueError(f"No rows in {src['path']}")
        valid = 'title IS NOT NULL' if meta else 'user_id IS NOT NULL AND timestamp IS NOT NULL'
        rows, missing, good = self.con.execute(f"""
            SELECT COUNT(*), COUNT(*) - COUNT(parent_asin),
                   COUNT(*) FILTER (WHERE parent_asin IS NOT NULL AND {valid})
            FROM read_parquet(?, hive_partitioning=false)""", [[str(p) for p in parts]]).fetchone()
        if not good:
            raise ValueError(f"No usable {kind} in {src['path']}. Check file type and required fields.")
        if signature(Path(src['path'])) != src:
            raise RuntimeError(f"Input changed during conversion: {src['path']}")
        relative = [str(p.relative_to(tmp)) for p in parts]
        write_json(tmp / 'source.json', dict(key=key, rows=rows, missing_parent=missing, parts=relative))
        tmp.rename(dest)
        print(f'  {rows:,} rows; {missing:,} missing parent_asin (includes malformed rows if allowed)')
        return [dest / p for p in relative]

    def parquet_converter(self):
        # Never glob the cache: it can contain old revisions or unrelated categories.
        for kind, sources in self.sources.items():
            paths = [str(p) for src in sources for p in self._convert(kind, src)]
            self.con.read_parquet(paths, hive_partitioning=(kind == 'reviews')).create_view(
                f'raw_{kind}', replace=True)
