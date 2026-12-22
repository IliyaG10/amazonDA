"""Offline integration test. Exercises the public Bash entry point in an isolated run."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
T1 = 1_600_000_000_000
DAY = 86_400_000
T2 = T1 + 180 * DAY


def fixture(raw):
    meta = raw / 'meta'
    reviews = raw / 'reviews'
    meta.mkdir(parents=True)
    reviews.mkdir()
    count = 36
    for group, cat in enumerate(('Computers', 'Office', 'Audio')):
        with (meta / f'{cat}.jsonl').open('w', encoding='utf-8') as out:
            for i in range(count):
                title = f'{cat} model{group}{i:02d} series{i // 3}'
                if group == 0:
                    title = f'ThinkPad T{i + 14} laptop code{i:03d}'
                obj = dict(parent_asin=f'P{group}{i:03d}', main_category=cat,
                           title=title, categories=[cat, 'Equipment'], price='$29.90')
                if group == 0:
                    obj['subtitle'] = 'Lightweight notebook'
                print(json.dumps(obj), file=out)
    # Disjoint relation patterns for early history, five rolling windows, val and test.
    with (reviews / 'reviews.jsonl').open('w', encoding='utf-8') as out:
        uid = 0
        for period in range(8):
            when = T1 + ((period - 6) * 180 + 20) * DAY
            for group in range(3):
                for i in range(count):
                    for target in (group, (group + 1) % 3):
                        for repeat in range(5 if period < 6 else 2):
                            uid += 1
                            for k, (g, n) in enumerate(((group, i), (target, (i + period + 1) % count))):
                                print(json.dumps(dict(user_id=f'U{uid}', parent_asin=f'P{g}{n:03d}',
                                                      timestamp=when + k * DAY + repeat, text='works',
                                                      rating=5 if repeat else 2, verified_purchase=True,
                                                      helpful_vote=repeat)), file=out)


def check_phase36(run, call, models):
    """Check validation isolation while test labels and sessions are unavailable."""
    pq = run / 'parquet'
    hidden = [pq / f'{p}.parquet' for p in ('pairs_test', 'sessions_test', 'pair_dataset')]
    assert not any(p.exists() for p in hidden)
    protected = [*models, *(p.with_suffix('.json') for p in models),
                 *sorted((pq / 'emb').iterdir()), pq / 'build.json', pq / 'pairs_val.parquet']

    def fingerprints():
        return {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest()) for p in protected}

    before = fingerprints()
    call('phase36', MP_TRAIN_Q='48', RAW_DIR=str(run / 'no-raw-files'))
    assert not any(p.exists() for p in hidden)
    assert (pq / 'modelmp_validation.joblib').is_file()
    with ZipFile(run / 'reports/phase36/phase36_results.zip') as z:
        assert z.testzip() is None
        details = json.loads(z.read('complete.json'))
        assert details['split'] == 'val' and details['validation_queries'] == 24
        assert details['crossed_pairs'] > 0 and not details['fallback_no_cross']
        rows = list(csv.DictReader(z.read('queries.csv').decode().splitlines()))
    coverage = {}
    for row in rows:
        values = tuple(row[k] for k in ('candidates', 'candidate_hit', 'candidate_recall', 'target_rows'))
        assert coverage.setdefault(row['query'], values) == values
    assert len(coverage) == 24 and len(rows) == 24 * 9 * 2
    assert 'validation-only' in call('test', CROSS='mp', error=True)
    assert 'validation-only' in call('compare', CROSS='mp', error=True)
    example = call('suggest', 'P0000', CROSS='mp', TASK='cross', SNAPSHOT='latest')
    assert 'snapshot: val' in example and 'recommendations (MP)' in example
    assert fingerprints() == before
    print('PASS: MP ran without test files. Existing model, sidecar and embedding fingerprints unchanged.')


def check_phase37(run, call):
    """Exercise reuse, missing graph cache, separated reports and validation-only access."""
    pq = run / 'parquet'
    out = run.parent / 'eligible validation'
    for name in ('pairs_test', 'sessions_test', 'pair_dataset'):
        assert not (pq / f'{name}.parquet').exists()
    # Only this throwaway fixture is manipulated. Prevent the phase from relying
    # on validation sessions, or silently re-creating an absent cache in RUN_DIR.
    hidden = [pq / 'sessions_val.parquet', *pq.glob('beh_edges_val_*.npz')]
    for p in hidden:
        p.rename(p.with_suffix('.hidden'))

    def state():
        return {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest() if p.is_file() else None)
                for p in [run, *run.rglob('*')]}

    before = state()
    assert 'outside' in call('phase37', PHASE37_OUT=str(run / 'bad'), error=True)
    opts = dict(PHASE37_OUT=str(out), P37_ANCHORS='48', RAW_DIR=str(run / 'absent'))
    assert 'Validation complete' in call('phase37', **opts)
    bundle = out / 'phase37_results.zip'
    original = bundle.read_bytes()
    assert 'Output exists' in call('phase37', error=True, **opts)
    assert bundle.read_bytes() == original and state() == before
    with ZipFile(bundle) as z:
        tables = ('across_pools anchors bands exposure feature_margins paired pools prior_support '
                  'probes queries query_dependence repeated retrieval summary').split()
        assert z.testzip() is None
        assert set(z.namelist()) == {'complete.json', *(name + '.csv' for name in tables)}
        assert all(z.read(f) == (out / f).read_bytes() for f in z.namelist())
        meta = json.loads(z.read('complete.json'))
        assert meta['phase'] == '3.7' and meta['split'] == 'val' and meta['cutoffs'] == [T1, T2]
        assert meta['catalogue_size'] == meta['eligible_size'] + meta['heldout_size'] == 108
        assert meta['heldout_size'] > 0 and meta['validation_queries'] == 24
        assert meta['anchor_queries'] == 48 and meta['phase36_reference'].startswith('matched')

        def rows(name):
            return list(csv.DictReader(z.read(name + '.csv').decode().splitlines()))

        assert all(int(r['heldout_slots']) == 0 for r in rows('retrieval'))
        exposure = rows('exposure')
        assert any(int(r['heldout_slots']) > 0 for r in exposure if r['pool'] == 'phase36_reference')
        pools = rows('pools')
        items = {(r['pool'], r['query']): r for r in pools}
        assert len(items) == len(pools) == 48
        rankers = {'c', 'c2', 'mp', 'mp_corrected', 'review_count', 'degree', 'mp_prior'}
        queries = rows('queries')
        assert len(queries) == len(items) * len(rankers) * 2
        targets = {}
        for r in queries:
            p = items[r['pool'], r['query']]
            assert all(r[k] == p[k] for k in ('candidates', 'candidate_hit', 'candidate_recall', 'retrieved'))
            assert targets.setdefault(r['query'], r['target_rows']) == r['target_rows']
            assert int(r['HR@10']) <= int(r['candidate_hit']) and int(r['hits']) <= int(r['retrieved'])
        assert len(targets) == 24
        for pool in ('standard', 'degree_adjusted'):
            subset = [r for r in exposure if r['pool'] == pool]
            assert len(subset) == len(rankers) * 2 and {r['model'] for r in subset} == rankers
            assert all(int(r['heldout_first']) == int(r['heldout_slots']) == 0 for r in subset)
            support = {r['anchor_band']: r for r in rows('prior_support') if r['pool'] == pool}
            overall = support.pop('all')
            assert int(overall['candidate_slots']) == sum(int(r['candidates']) for r in pools if r['pool'] == pool)
            for key in ('items', 'candidate_slots'):
                assert int(overall[key]) == sum(int(r[key]) for r in support.values())
            assert {r['probe'] for r in rows('feature_margins') if r['pool'] == pool} == {'matched', 'swap'}
        for r in rows('query_dependence'):
            if r['probe'] == 'swap' and r['model'] in {'mp_prior', 'review_count', 'degree'}:
                assert float(r['advantage']) == 0
    for p in hidden:
        p.with_suffix('.hidden').rename(p)
    print('PASS: Phase 3.7 used shared eligible pools and left the entire saved run unchanged.')


def smoke(tmp):
    raw, run = tmp / 'raw', tmp / 'run'
    fixture(raw)
    env = dict(os.environ, PYTHON=sys.executable, RAW_DIR=str(raw), RUN_DIR=str(run),
               CACHE_DIR=str(tmp / 'cache'), AMAZON_TEMP=str(tmp / 'spill'), ENCODER='hash',
               AMAZON_MEMORY='512MB', AMAZON_THREADS='1', MIN_REVIEWS='2', MIN_CAT_ITEMS='5',
               PAIR_POLICY='confidence', TEXT_MODE='enriched', COMPACT='1', BUCKETS='2',
               CUTOFFS=f'{T1} {T2}', CUTOFFS_FROM='', TASK='both', CROSS='c', PICK='1',
               SAME_MAX_POS='15000', CROSS_MAX_POS='0', C2_TRAIN_Q='48', E_TRAIN_Q='48',
               LINEAR_ROWS='5000', QUERIES='24', BOOTSTRAP='100',
               SNAPSHOT='latest', K='3', MATCHES='5', Q='', ASIN='')

    def call(*args, error=False, **options):
        result = subprocess.run(['bash', 'run.sh', *args], cwd=ROOT, env={**env, **options},
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if bool(result.returncode) != error:
            raise AssertionError(f'{args} (exit {result.returncode}):\n{result.stdout}')
        print('OK', *args, options, '(expected rejection)' if error else '', flush=True)
        return result.stdout

    assert 'Experiment missing' in call('train', error=True)
    call('data')
    pq = run / 'parquet'
    assert 'Reusing catalogue' in call('data')
    assert 'settings changed' in call('data', error=True, TEXT_MODE='baseline')
    assert 'P0000' in call('search', '--run-dir', str(run), 'T14 lightweight', RUN_DIR=str(tmp / 'other'))
    assert 'No catalogue matches' in call('search', 'nonexistent999')
    assert 'Missing saved model' in call('test', error=True)
    assert 'Unknown parent ASIN' in call('suggest', 'unknown', error=True)
    # Training and test-mode recommendation must not depend on held-out labels.
    held = ['pairs_val', 'pairs_test', 'pair_dataset', 'sessions_val', 'sessions_test']
    for stem in held:
        (pq / f'{stem}.parquet').rename(pq / f'{stem}.hidden')
    call('train')
    # A legacy cache may include a mutable helpful-vote statistic. C2 and E
    # must read the current feature columns by name and ignore the extra one.
    import duckdb
    stats = pq / 'stats_behW0.parquet'
    old = stats.with_suffix('.old')
    stats.rename(old)
    with duckdb.connect() as con:
        con.read_parquet(str(old)).project('*, 99.0 AS helpful_mean').write_parquet(str(stats))
    for stem in ['pairs_val', 'sessions_val']:
        (pq / f'{stem}.hidden').rename(pq / f'{stem}.parquet')
    call('train-c2')
    call('train-e')
    settings = json.loads((run / 'reports/ranker_e_settings.json').read_text())
    assert settings['objective'] == 'lambdarank' and settings['training_groups'] > 1
    with (run / 'reports/ranker_e_validation.csv').open() as f:
        trials = list(csv.DictReader(f))
    assert len(trials) == 2 and sum(t['selected'] == 'True' for t in trials) == 1
    assert settings['validation_ndcg'] == max(float(t['NDCG@10']) for t in trials)
    models = {p: p.stat().st_mtime_ns for p in pq.glob('*.joblib')}
    assert len(models) == 5
    check_phase36(run, call, models)
    check_phase37(run, call)
    assert 'P0000' in call('suggest', 'P0000', SNAPSHOT='test')
    (pq / 'pairs_test.hidden').rename(pq / 'pairs_test.parquet')
    # Test must not use test sessions for the graph, even if SNAPSHOT=latest.
    call('test', TASK='same')
    print(call('compare'))
    for name in ('cross_c', 'same_d', 'cross_c2', 'cross_e'):
        path = run / 'reports' / f'test_{name}.csv'
        with path.open(encoding='utf-8') as f:
            rows = {r['method']: r for r in csv.DictReader(f)}
        assert int(rows['ranker']['queries']) == 24
        assert 0 <= float(rows['displayed']['HR@10']) <= float(rows['ranker']['candidate_hit']) <= 1
    (pq / 'sessions_test.hidden').rename(pq / 'sessions_test.parquet')
    assert (run / 'reports/test_cross_c_modality.csv').exists()
    assert (run / 'reports/compare_cross_paired.csv').exists()
    response = call('find', 'ThinkPad T14')
    assert 'Selected P0000' in response
    cross, same = response.split('Similar items (D, same category)')

    def hits(text):
        return [r for r in text.splitlines() if '| score=' in r]

    assert len(hits(cross)) == len(hits(same)) == 3, response
    assert all('[Computers]' not in r and 'P0000' not in r for r in hits(cross))
    assert all('[Computers]' in r and 'P0000' not in r for r in hits(same))
    assert 'recommendations (C2)' in call('suggest', 'p0000', CROSS='c2')
    assert 'recommendations (E)' in call('suggest', 'p0000', CROSS='e')
    assert all(p.stat().st_mtime_ns == t for p, t in models.items())
    print('PASS: offline pipeline; test and lookup did not refit any model.')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='phase3 smoke ') as tmp:
        smoke(Path(tmp))
