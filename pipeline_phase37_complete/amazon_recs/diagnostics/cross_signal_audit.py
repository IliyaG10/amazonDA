"""Read-only audit of Phase 3 inputs. Does not train a model or change parquet files.

Project: python -m amazon_recs.diagnostics.cross_signal_audit --parquet parquet
Rolling train window: add --sessions behW0
Small JSONL example: python -m amazon_recs.diagnostics.cross_signal_audit --sample META.txt REVIEWS.txt

Project mode uses DuckDB and your existing sessions, not a new session definition.
The sample mode uses sqlite3, keeps all review parents, and skips the time split
and catalogue filters. It is for inspecting review behaviour, not benchmarking.
Pair counts describe co-review evidence BEFORE NPMI, holdout and title filters.
"""
import argparse
import csv
import itertools
import json
import re
import sqlite3
from pathlib import Path


def dump(con, path, sql):
    cur = con.execute(sql)
    with path.open('w', encoding='utf-8', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow([d[0] for d in cur.description])
        writer.writerows(cur.fetchall())
    print('Wrote', path)


def project(folder, sessions, out):
    from amazon_recs.data.convert import connect
    con = connect()
    for name, stem in [('m', 'meta_clean'), ('i', 'items_split'),
                       ('r', 'reviews_clean'), ('s', 'sessions_' + sessions)]:
        path = (folder / (stem + '.parquet')).resolve(strict=True)
        con.read_parquet(str(path)).create_view(name)
    for name in ('m', 'i'):
        if con.execute(f'''SELECT parent_asin FROM {name} GROUP BY parent_asin
                           HAVING COUNT(*) > 1 LIMIT 1''').fetchone():
            raise SystemExit(f'Duplicate parent_asin in {name} (m=meta_clean, i=items_split). '
                             'Check overlapping category files before counting pair support.')
    dump(con, out / 'metadata.csv', '''
        WITH a AS (
            SELECT m.main_category, m.n_cats, i.cat, m.has_price,
                   TRIM(COALESCE(m.feat_txt,''))='' AND TRIM(COALESCE(m.desc_txt,''))='' AS bare
            FROM m LEFT JOIN i USING (parent_asin)
        )
        SELECT main_category, COUNT(*) AS meta_items,
               SUM(CASE WHEN bare THEN 1 ELSE 0 END) AS title_only,
               SUM(CASE WHEN bare AND n_cats>1 THEN 1 ELSE 0 END) AS title_only_with_path,
               SUM(CASE WHEN NOT has_price THEN 1 ELSE 0 END) AS no_price,
               COUNT(cat) AS in_items_split,
               SUM(CASE WHEN cat='Other' THEN 1 ELSE 0 END) AS sent_to_other,
               SUM(CASE WHEN cat<>'Other' THEN 1 ELSE 0 END) AS eligible,
               SUM(CASE WHEN cat<>'Other' AND bare AND n_cats>1 THEN 1 ELSE 0 END)
                   AS eligible_title_only_with_path
        FROM a GROUP BY main_category ORDER BY meta_items DESC''')
    dump(con, out / 'review_coverage.csv', '''
        SELECT COUNT(*) AS cleaned_train_reviews,
               COUNT(m.parent_asin) AS with_clean_meta,
               COUNT(i.parent_asin) AS in_items_split,
               SUM(CASE WHEN i.cat<>'Other' THEN 1 ELSE 0 END) AS eligible,
               SUM(CASE WHEN i.cat<>'Other' AND r.verified_purchase THEN 1 ELSE 0 END)
                   AS eligible_verified
        FROM r LEFT JOIN m USING (parent_asin) LEFT JOIN i USING (parent_asin)
        WHERE r.period='train' ''')
    con.execute('''CREATE TEMP TABLE obs AS
        SELECT s.user_id AS uid, s.session_id AS sid, s.parent_asin AS item,
               s.size AS n, i.cat AS cat, r.timestamp AS ms, r.rating AS stars
        FROM s JOIN i USING (parent_asin) JOIN r USING (user_id, parent_asin)
        WHERE r.period='train' ''')
    return con


def json_rows(path):
    with path.open('rb') as fp:
        for i, line in enumerate(fp, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if line.endswith(b'\n'):
                    raise
                print(f'{path}: ignored incomplete final line {i}')


def sample(meta, reviews, out):
    con = sqlite3.connect(':memory:')
    m = list(json_rows(meta))
    r = list(json_rows(reviews))
    ids = {x['parent_asin'] for x in m}
    bare = [x for x in m if not x.get('features') and not x.get('description')]
    counts = dict(metadata=len(m), reviews=len(r),
                  main_categories=len({x.get('main_category') for x in m}),
                  missing_bought_together=sum(not x.get('bought_together') for x in m),
                  missing_price=sum(x.get('price') is None for x in m),
                  title_only=len(bare),
                  title_only_with_path=sum(len(x.get('categories') or [])>1 for x in bare),
                  verified=sum(bool(x.get('verified_purchase')) for x in r),
                  reviews_matching_meta=sum(x.get('parent_asin') in ids for x in r),
                  reviews_with_asin_reference=sum('[[ASIN:' in (x.get('text') or '') for x in r))
    first = {}
    for x in sorted((x for x in r if x.get('timestamp') is not None), key=lambda x:x['timestamp']):
        if x.get('user_id') and x.get('parent_asin') and (x.get('text') or '').strip():
            first.setdefault((x['user_id'], x['parent_asin']), x)
    verified = sorted((v for v in first.values() if v.get('verified_purchase')),
                      key=lambda x:(x['user_id'], x['timestamp']))
    con.execute('CREATE TABLE obs(uid, sid, item, n, cat, ms, stars)')
    for uid, rows in itertools.groupby(verified, key=lambda x:x['user_id']):
        groups = []
        for x in rows:
            if not groups or x['timestamp']-groups[-1][-1]['timestamp'] > 14*86400000:
                groups.append([])
            groups[-1].append(x)
        for sid, group in enumerate(groups):
            if 2 <= len(group) <= 20:
                con.executemany('INSERT INTO obs VALUES (?,?,?,?,?,?,?)',
                    [(uid, sid, x['parent_asin'], len(group), 'sample', x['timestamp'], x['rating'])
                     for x in group])
    with (out / 'metadata.csv').open('w', encoding='utf-8', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=counts)
        w.writeheader()
        w.writerow(counts)
    print('Sample only, no time, category or catalogue filtering:', counts)
    return con


def summarize(con, out, raw):
    cross_count = '' if raw else 'SUM(CASE WHEN cats>1 THEN 1 ELSE 0 END) AS multi_category_sessions,'
    dump(con, out / 'sessions.csv', f'''
        WITH sizes AS (
            SELECT uid,sid,COUNT(*) AS num,MAX(ms)-MIN(ms) AS span_ms,
                   COUNT(DISTINCT CASE WHEN cat<>'Other' THEN cat END) AS cats
            FROM obs GROUP BY uid,sid
        )
        SELECT num AS items,COUNT(*) AS sessions,
               {cross_count}
               SUM(CASE WHEN span_ms<3600000 THEN 1 ELSE 0 END) AS under_1h,
               SUM(CASE WHEN span_ms>1209600000 THEN 1 ELSE 0 END) AS over_14d,
               MIN(span_ms)/1000.0 AS shortest_seconds,
               COUNT(*)*num*(num-1)/2 AS all_pair_events
        FROM sizes GROUP BY num ORDER BY num''')
    # Group at item-pair level first. Each user can contribute at most once to
    # any item pair because clean_reviews retains one (user_id, parent_asin).
    kind = "'sample_unclassified'" if raw else """CASE WHEN c1='Other' OR c2='Other' THEN 'excluded'
        WHEN c1=c2 THEN 'same' ELSE 'cross' END"""
    dump(con, out / 'pair_evidence.csv', f'''
        WITH p AS (
            SELECT a.item AS x,b.item AS y,
                   CASE WHEN a.cat<b.cat THEN a.cat ELSE b.cat END AS c1,
                   CASE WHEN a.cat<b.cat THEN b.cat ELSE a.cat END AS c2,
                   COUNT(*) AS hits,
                   SUM(CASE WHEN ABS(a.ms-b.ms)<3600000 THEN 1 ELSE 0 END) AS fast,
                   SUM(CASE WHEN ABS(a.ms-b.ms)>1209600000 THEN 1 ELSE 0 END) AS chained,
                   SUM(CASE WHEN a.stars<=2 OR b.stars<=2 THEN 1 ELSE 0 END) AS low,
                   SUM(CASE WHEN a.stars>=4 AND b.stars>=4 THEN 1 ELSE 0 END) AS liked,
                   SUM(CASE WHEN a.n>=5 THEN 1 ELSE 0 END) AS large_n
            FROM obs a JOIN obs b ON a.uid=b.uid AND a.sid=b.sid AND a.item<b.item
            GROUP BY 1,2,3,4
        )
        SELECT {kind} AS kind,c1,c2,SUM(hits) AS pair_events,SUM(fast) AS under_1h,
               SUM(chained) AS over_14d,SUM(low) AS either_rating_le2,
               SUM(liked) AS both_ratings_ge4,SUM(large_n) AS from_sessions_ge5,
               COUNT(*) AS unique_pairs,
               SUM(CASE WHEN hits>=2 THEN 1 ELSE 0 END) AS support_ge2,
               SUM(CASE WHEN hits>=3 THEN 1 ELSE 0 END) AS support_ge3,
               SUM(CASE WHEN liked>=2 THEN 1 ELSE 0 END) AS both_liked_support_ge2
        FROM p GROUP BY c1,c2 ORDER BY pair_events DESC''')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--parquet', type=Path, default=Path('parquet'))
    mode.add_argument('--sample', type=Path, nargs=2, metavar=('META','REVIEWS'))
    ap.add_argument('--out', type=Path)
    ap.add_argument('--sessions', default='train', help='train or behW0, behW1, etc.')
    args = ap.parse_args()
    if not re.fullmatch('train|behW[0-9]+', args.sessions) or (args.sample and args.sessions != 'train'):
        ap.error('Use train or a rolling training window. --sample uses neither split nor windows.')
    tag = 'sample' if args.sample else args.sessions
    out = args.out or Path('reports') / ('signal_audit_' + tag)
    out.mkdir(exist_ok=True, parents=True)
    con = sample(*args.sample, out) if args.sample else project(args.parquet, args.sessions, out)
    try:
        summarize(con, out, bool(args.sample))
    finally:
        con.close()


if __name__ == '__main__':
    main()
