"""Run from an empty experiment directory. Repeat the command to resume."""
import argparse
from pathlib import Path

from .builder import Builder, STAGES


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-dir', help='Folder containing Amazon meta_*.jsonl and *.jsonl reviews')
    p.add_argument('--meta', action='append', default=[], help='Explicit metadata file (repeatable)')
    p.add_argument('--reviews', action='append', default=[], help='Explicit review file (repeatable)')
    p.add_argument('--cache-dir', default='raw_cache', help='Share this folder between experiment directories')
    p.add_argument('--temp-dir', help='DuckDB spill space, default AMAZON_TEMP or ./duckdb_tmp')
    p.add_argument('--memory-limit', help='DuckDB memory limit, default AMAZON_MEMORY or 4GB')
    p.add_argument('--threads', type=int, help='DuckDB workers, default AMAZON_THREADS or 2')
    p.add_argument('--buckets', type=int, default=16, help='User hash partitions for deduplication')
    p.add_argument('--compact', action='store_true', help='Keep text length/presence but not review bodies or images')
    p.add_argument('--skip-malformed', action='store_true', help='For damaged samples ONLY; default fails on invalid JSON')
    cut = p.add_mutually_exclusive_group()
    cut.add_argument('--cutoffs', nargs=2, type=int, metavar=('T1_MS', 'T2_MS'))
    cut.add_argument('--cutoffs-from', type=Path, help='Reuse cutoffs.parquet from the baseline run')
    p.add_argument('--min-reviews', type=int, default=5)
    p.add_argument('--min-cat-items', type=int, default=1000)
    p.add_argument('--text-mode', choices=['enriched', 'baseline'], default='enriched')
    p.add_argument('--pair-policy', choices=['baseline', 'confidence'], default='baseline')
    p.add_argument('--stop-after', choices=STAGES, default='dataset')
    options = vars(p.parse_args(argv))
    stop = options.pop('stop_after')
    cutoffs_from = options.pop('cutoffs_from')
    if cutoffs_from:
        import duckdb
        with duckdb.connect() as con:
            cuts = con.execute('SELECT t1,t2 FROM read_parquet(?)', [str(cutoffs_from.resolve(strict=True))]).fetchall()
        if len(cuts) != 1:
            p.error('Expected a single row in --cutoffs-from')
        options['cutoffs'] = cuts[0]
    if options['skip_malformed']:
        print('WARNING: --skip-malformed accepts bad JSON or conversions. Check source counts.')
    print('Run directory:', Path.cwd(), flush=True)
    try:
        builder = Builder(**options)
        try:
            builder.build(stop)
        finally:
            builder.con.close()
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))
    print('Finished through', stop)


if __name__ == '__main__':
    main()
