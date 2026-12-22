"""Fit the Phase 3.6 controls and the matched + pairwise ranker on rolling TRAIN only."""
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from amazon_recs.data.convert import write_json
from amazon_recs.data.labels import LabelBuilder
from amazon_recs.models import matched, suggest as sg
from amazon_recs.models.hard_ranker import context_features, new_relations, pair_matrix
from . import windows
from .artifacts import MODELS, positive, save_model, stamp
from .evaluation import edge_keys

OUT = Path('reports/phase36')
PARAMS = dict(learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, lambda_l2=2.0,
              deterministic=True, force_col_wise=True, seed=sg.SEED, verbosity=-1)
ROUNDS = 100
VARIANTS = {'ordinary_binary': ('ordinary', 'binary'), 'matched_binary': ('matched', 'binary'),
            'ordinary_rank': ('ordinary', 'lambdarank'), 'matched_rank': ('matched', 'lambdarank'),
            'mp': ('combined', 'lambdarank')}


def observed_keys(env, retrieved, j):
    """Block even a single co-session for negative sampling, not just graph edges.

    Each join stays within a single rolling segment; user/session ids restart.
    This intentionally errs on the safe side for weak pair evidence. The
    current label window enters this filter, never features or retrieval.
    """
    S = env.S
    frames = [r for r in retrieved if len(r['cands'])]
    if not frames:
        return np.empty(0, dtype=np.int64)
    a = np.concatenate([np.full(len(r['cands']), r['q']) for r in frames])
    b = np.concatenate([r['cands'] for r in frames])
    candidates = pd.DataFrame(dict(anchor=S.ids[a], partner=S.ids[b], pair_id=S.key(a, b)))
    env.con.register('mp_candidates', candidates)
    result = []
    try:
        for period in [*windows.history(j), f'behW{j}']:
            path = f'parquet/sessions_{period}.parquet'
            rows = env.con.execute(f"""
                WITH anchors AS MATERIALIZED (
                    SELECT user_id, session_id, parent_asin AS anchor FROM '{path}'
                    SEMI JOIN mp_candidates ON parent_asin = anchor
                ), evidence AS (
                    SELECT a.anchor, b.parent_asin AS partner FROM anchors a
                    JOIN '{path}' b USING(user_id, session_id)
                    WHERE a.anchor <> b.parent_asin
                )
                SELECT DISTINCT pair_id FROM mp_candidates SEMI JOIN evidence USING(anchor, partner)
            """).fetchnumpy()
            result.append(rows['pair_id'])
    finally:
        env.con.unregister('mp_candidates')
    return np.unique(np.concatenate(result))


def training_pools(env, lb, j, graph, cap):
    rel = new_relations(env, lb, j, graph)
    queries = np.array(sorted(rel), dtype=np.int64)
    if len(queries) > cap:
        queries = np.random.default_rng(sg.SEED + j).choice(queries, cap, replace=False)
    info = dict(window=j, queries=len(queries), covered=0, groups=0, positives=0, crossed_pairs=0)
    if not len(queries):
        return [], info
    lift = sg.priors(env.con, env.S.cats, windows.history(j))['lift']
    sug = sg.Suggester(env, graph, None, lift=lift)
    pools = [r for r in sug.retrieve(queries, exclude=edge_keys(env, graph))
             if not rel[r['q']].isdisjoint(r['cands'])]
    info['covered'] = len(pools)
    forbidden = observed_keys(env, pools, j)
    groups = []
    for r in pools:
        g = matched.pool(env, graph, r, rel[r['q']], forbidden)
        if len(g.pos) and len(g.neg):
            groups.append(g)
    info.update(groups=len(groups), positives=sum(len(g.pos) for g in groups))
    return groups, info


class Design:
    """Compute a feature row once even if several controls or crosses use it."""

    def __init__(self):
        self.blocks = []
        self.targets = []
        self.indices = defaultdict(list)
        self.size = 0

    def add(self, env, graph, groups, selected):
        for start in range(0, len(groups), 128):
            batch = []
            for g, plans in zip(groups[start:start + 128], selected[start:start + 128]):
                ix = np.unique(np.concatenate(list(plans.values())))
                ctx = context_features(env.S, g.r)[ix]  # percentiles from unsampled pool
                batch.append((np.full(len(ix), g.r['q']), g.items[ix], ctx))
                y = np.isin(ix, g.pos).astype(np.int32)
                self.targets.append(y)
                for name, sub in plans.items():
                    local = np.searchsorted(ix, sub)
                    if not 0 < y[local].sum() < len(local):
                        raise ValueError('Every training group must contain both classes.')
                    self.indices[name].append(local + self.size)
                self.size += len(ix)
            q, c, ctx = (np.concatenate(col) for col in zip(*batch))
            X, _ = pair_matrix(env.S, graph, env.node_of_row, q, c, ctx)
            self.blocks.append(X)

    def fit(self):
        if len(self.indices['matched']) < 2 or self.size < 40:
            raise ValueError('Too few usable training groups. Increase MP_TRAIN_Q or check retrieval coverage.')
        X, y = np.vstack(self.blocks), np.concatenate(self.targets)
        self.blocks.clear()
        self.targets.clear()
        self.indices['combined'] = self.indices['matched'] + self.indices['cross']
        models = {}
        for name, (plan, objective) in VARIANTS.items():
            if plan == 'combined' and not self.indices['cross']:
                print('No eligible reciprocal pairs; MP is identical to matched_rank.')
                models[name] = models['matched_rank']
                continue
            ix = np.concatenate(self.indices[plan])
            params = dict(PARAMS, objective=objective, num_threads=positive('AMAZON_THREADS', 2))
            group = None
            if objective == 'lambdarank':
                group = [len(g) for g in self.indices[plan]]
                params.update(label_gain=[0, 1], lambdarank_truncation_level=13, ndcg_eval_at=[10])
            train = lgb.Dataset(X[ix], label=y[ix], group=group)
            models[name] = lgb.train(params, train, num_boost_round=ROUNDS)
            if models[name].num_trees() < 2:
                raise ValueError(f'{name}: no useful splits. Increase MP_TRAIN_Q or inspect training features.')
            print(f'  {name}: {len(ix):,} rows, {models[name].num_trees()} trees')
        return models


def fit_train(env, cap):
    windows.prepare(env.con)
    lb = LabelBuilder(env.con, 'parquet', seed=sg.SEED)
    design, rows = Design(), []
    for j in reversed(range(windows.K_WINDOWS)):
        graph = windows.graph(env, j)
        with windows.as_of(env.con, env.S, j):
            groups, info = training_pools(env, lb, j, graph, cap)
            plans, counts = matched.selections(groups, env.S, sg.SEED + j)
            design.add(env, graph, groups, plans)
            info['crossed_pairs'] = sum('cross' in p for p in plans) // 2
            for name, count in counts.items():
                rows.append(dict(**info, sampler=name, negatives=sum(count.values()),
                                 **{k: count[k] for k in ('strict', 'relaxed', 'semantic', 'graph', 'random', 'backfill')}))
            print('  MP:', info, 'matched:', dict(counts['matched']))
        del graph, groups, plans
    if not sum(row['strict'] + row['relaxed'] for row in rows):
        raise ValueError('No eligible matched negatives. Increase MP_TRAIN_Q or inspect retrieval.')
    return design.fit(), pd.DataFrame(rows)


def phase36(env):
    from .matched_validation import validate

    build = json.loads(Path('parquet/build.json').read_text(encoding='utf-8'))
    label = Path('parquet/pairs_val.parquet')
    if not label.is_file() or stamp(label) != build['done'].get(label.name):
        raise ValueError('Missing or changed validation pairs. Check RUN_DIR and build.json.')
    cap, limit = positive('MP_TRAIN_Q', 3000), positive('QUERIES', 3000)
    models, sampling = fit_train(env, cap)
    benchmarks = {key: joblib.load(MODELS[key]) for key in ('c', 'c2')}
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT, prefix='pending-') as td:
        tmp = Path(td)
        sampling.to_csv(tmp / 'sampling.csv', index=False)
        details = validate(env, {**benchmarks, **models}, limit, tmp)
        matched_rows = sampling[sampling.sampler == 'matched']
        crosses = int(matched_rows.crossed_pairs.sum())
        write_json(tmp / 'complete.json', dict(
            split='val', selection='fixed MP; no automatic promotion', seed=sg.SEED,
            training_queries_per_window=cap, training_groups=int(matched_rows.groups.sum()),
            crossed_pairs=crosses, cross_groups=2 * crosses, fallback_no_cross=not crosses,
            negative_budget=matched.BUDGET, training_params=PARAMS, rounds=ROUNDS,
            variants=VARIANTS, retrieval=sg.default_cfg(), cutoffs=build.get('cutoffs'),
            lightgbm=lgb.__version__, **details))
        # Publish only after all fits and validation have succeeded. This is a
        # new artifact, never a replacement for one of the benchmark models.
        files = sorted(tmp.iterdir())
        with ZipFile(tmp / 'phase36_results.zip', 'w', compression=ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, p.name)
        save_model(MODELS['mp'], models['mp'])
        (OUT / 'complete.json').unlink(missing_ok=True)
        for p in [*files, tmp / 'phase36_results.zip']:
            if p.name != 'complete.json':
                p.replace(OUT / p.name)
        (tmp / 'complete.json').replace(OUT / 'complete.json')
    print(f'Experimental model: {MODELS["mp"]} | Upload: {OUT}/phase36_results.zip')
