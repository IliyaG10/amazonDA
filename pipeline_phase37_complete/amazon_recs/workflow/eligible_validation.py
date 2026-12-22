"""Phase 3.7: read-only, validation-only comparison of saved cross-category rankers."""
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
import pandas as pd

from amazon_recs.data.convert import write_json
from amazon_recs.models import matched, suggest as sg
from amazon_recs.models.hard_ranker import HardSuggester
from amazon_recs.models.model_c_graph import DEG_EDGES
from . import eligible_diagnostics as diag
from . import matched_validation as mv
from .artifacts import INDEX, MODELS, check_embeddings, check_models, positive, stamp
from .evaluation import history_keys, period_queries
from .retrieval import nearest

# Fixed sensitivity experiment. Neither these constants nor the anchor sample
# are chosen using validation outcomes. No serialized model is edited or refit.
SHRINK = 10.0
STRENGTH = 0.5
ANCHOR_SEED = sg.SEED + 1


def inputs():
    """Check again before publishing, so a concurrent rebuild cannot pass silently."""
    state = check_embeddings()
    models = {}
    for key in ('c', 'c2', 'mp'):
        check_models(['cross'], key)
        models[key] = json.loads(MODELS[key].with_suffix('.json').read_text(encoding='utf-8'))
    build = json.loads(Path('parquet/build.json').read_text(encoding='utf-8'))
    label = Path('parquet/pairs_val.parquet')
    if not label.is_file() or stamp(label) != build['done'].get(label.name):
        raise ValueError('Missing or changed validation pairs. Check RUN_DIR and build.json.')
    return dict(index=stamp(INDEX), encoder=state['encoder']['name'], pair_policy=build['pair_policy'],
                pairs_val=stamp(label), models=models)


def eligibility(env):
    # build.json can have cutoffs=null for automatically determined splits.
    bounds = env.con.execute("SELECT t1, t2 FROM 'parquet/cutoffs.parquet'").fetchall()
    if len(bounds) != 1 or not 0 < bounds[0][0] < bounds[0][1]:
        raise ValueError('Invalid effective cutoffs.')
    cutoffs = list(bounds[0])
    S = env.S
    if (not np.array_equal(env.hold, S.held_out) or np.any(S.available_at >= cutoffs[0])
            or len(S.ids) != len(S.E) or len(S.ids) != len(S.P) or not S.row_of.index.is_unique):
        raise ValueError('Catalogue and training split are inconsistent.')
    eligible = (S.catidx >= 0) & ~env.hold
    if len(np.unique(S.catidx[eligible])) < 2:
        raise ValueError('Need at least two eligible categories.')
    return eligible, cutoffs


def centered_stats(size, pools, predictions):
    """Moments of the MP margin relative to the mean of each natural pool."""
    count = np.zeros(size, dtype=np.int64)
    total = np.zeros(size, dtype=np.float64)
    squares = np.zeros_like(total)
    for r, scores in zip(pools, predictions, strict=True):
        c = r['cands']
        if len(c) != len(scores) or len(c) != len(np.unique(c)):
            raise ValueError('Expected one MP score per unique candidate.')
        if len(c):
            centered = scores.astype(float) - scores.mean(dtype=float)
            count[c] += 1
            total[c] += centered
            squares[c] += centered ** 2
    denominator = np.maximum(count, 1)
    mean = total / denominator
    return count, mean, np.sqrt(np.maximum(0, squares / denominator - mean ** 2))


def anchor_prior(sug, model, eligible, seen, limit):
    """No validation pairs, target identities, or validation query distribution as inputs."""
    rows = np.flatnonzero(eligible)
    anchors = np.random.default_rng(ANCHOR_SEED).choice(rows, min(limit, len(rows)), replace=False)
    print(f'Computing label-free MP item offsets on {len(anchors):,} training-catalogue anchors...')
    pools = sug.retrieve(anchors, exclude=seen, eligible=eligible)
    scores = mv.score(sug, {'mp': model}, pools)['mp']
    count, mean, _ = centered_stats(len(eligible), pools, scores)
    prior = mean * count / (count + SHRINK)
    return anchors, count, prior


def fixed_pool(sug, models, pools, queries, truth, eligible, seen, forbidden, counts, bias, edges, repeats):
    env, graph = sug.env, sug.G
    pool_rows = diag.audit_pools(env, graph, queries, truth, pools, seen, eligible)
    predictions = mv.score(sug, models, pools)
    predictions['mp_prior'] = [bias[r['cands']] for r in pools]
    predictions['mp_corrected'] = [sc - STRENGTH * offset for sc, offset in
                                   zip(predictions['mp'], predictions['mp_prior'], strict=True)]
    frame, summary, bands, _ = mv.evaluate_lists(
        env, graph, pools, truth, predictions, eligible_size=int(eligible.sum()),
        extra_controls=('mp_prior',), review_edges=edges)
    summary = diag.add_ranking_metrics(frame, summary, pool_rows)
    # Only now use observed validation pairs to select diagnostic comparisons.
    groups = [matched.pool(env, graph, r, truth[r['q']], forbidden) for r in pools]
    probes, dependence = mv.compare_pairs(env, graph, groups, predictions)
    del groups
    lists = defaultdict(dict)
    for row in frame.itertuples():
        lists[row.model, row.list][row.query] = list(map(int, row.top_rows.split()))
    stats = centered_stats(len(eligible), pools, predictions['mp'])
    exposure, repeated = diag.exposure(env, graph, truth, lists, counts, bias, stats)
    support = diag.prior_support(counts, bias, *stats)
    return dict(summary=summary, queries=frame, pools=pool_rows, bands=bands,
                retrieval=diag.retrieval(env, graph, pools, truth), exposure=exposure,
                repeated=repeated, prior_support=support, probes=probes, query_dependence=dependence,
                feature_margins=diag.explain_mp(sug, models['mp'], pools, probes),
                paired=diag.paired(frame, probes, repeats))


def validate(env, out):
    limit = positive('QUERIES', 3000)
    repeats = positive('BOOTSTRAP', 1000)
    eligible, cutoffs = eligibility(env)
    size = len(eligible)
    print(f'Validation only | effective cutoffs (ms): {tuple(cutoffs)} | eligible: {eligible.sum():,}/{size:,}')
    models = {key: joblib.load(MODELS[key]) for key in ('c', 'c2', 'mp')}
    graph = env.snapshot('val', persist_cache=False)
    seen = history_keys(env, graph, 'val')
    sug = HardSuggester(env, graph, None)
    anchors, counts, bias = anchor_prior(sug, models['mp'], eligible, seen, positive('P37_ANCHORS', 512))
    pd.DataFrame({'query': anchors}).to_csv(out / 'anchors.csv', index=False)
    edges = np.quantile(env.S.pop[eligible], [.5, .9, .99])
    queries, truth = period_queries(env, 'cross', seen, limit, 'val')
    if not eligible[queries].all() or any(not eligible[list(t)].all() or not t for t in truth.values()):
        raise ValueError('Validation query or target outside the eligible catalogue.')
    forbidden = sg.period_keys(env, ['val'])  # unlabelled side of diagnostic probes only
    print(f'Retrieving shared eligible text neighbours for {len(queries):,} validation queries...')
    content = nearest(env.S.E, np.where(eligible, env.S.catidx, -1), queries, False, sug.cfg['n_content'])
    reports = defaultdict(list)
    for name in ('standard', 'degree_adjusted'):
        print(f'Scoring the {name} pool with all rankers and controls...')
        pools = sug.retrieve(queries, exclude=seen, eligible=eligible, degree_adjust=name == 'degree_adjusted',
                             content=content)
        tables = fixed_pool(sug, models, pools, queries, truth, eligible, seen, forbidden,
                            counts, bias, edges, repeats)
        del pools
        for key, table in tables.items():
            table.insert(0, 'pool', name)
            reports[key].append(table)
        summary = tables['summary']
        cols = ['model', 'candidate_hit', 'candidate_recall', 'HR@10', 'Recall@10', 'NDCG@10',
                'hr10_given_retrieval', 'ten_most_shown_share']
        print(summary.loc[summary['list'] == 'displayed', cols].round(4).to_string(index=False))
    diag.across_pools(*reports['queries'], repeats).to_csv(out / 'across_pools.csv', index=False)
    # An archived Phase 3.6 list is an optional exposure reference only, not
    # an extra ranker or part of either paired comparison.
    previous, status = diag.previous_lists(truth, size, cutoffs)
    if previous is not None:
        exposure, repeated = diag.exposure(env, graph, truth, previous)
        for key, table in [('exposure', exposure), ('repeated', repeated)]:
            table.insert(0, 'pool', 'phase36_reference')
            reports[key].append(table)
    for key, frames in reports.items():
        pd.concat(frames, ignore_index=True).to_csv(out / f'{key}.csv', index=False)
    return dict(phase='3.7', split='val', task='cross', cutoffs=cutoffs, seed=sg.SEED,
                catalogue_size=size, eligible_size=int(eligible.sum()), heldout_size=int(env.hold.sum()),
                validation_queries=len(queries), bootstrap=repeats, degree_edges=DEG_EDGES,
                log_review_quantiles=edges.tolist(), retrieval=sug.cfg, phase36_reference=status,
                anchor_queries=len(anchors), anchor_seed=ANCHOR_SEED, anchor_shrinkage=SHRINK,
                anchor_validation_overlap=len(np.intersect1d(queries, anchors)), correction_strength=STRENGTH,
                ranking='identical eligible pools within each retrieval condition',
                selection='diagnostic only; no automatic promotion or refit')


def phase37(output):
    """Publish a complete new directory only after checks pass; never write to RUN_DIR."""
    output = Path(output).resolve()
    if output.is_relative_to(Path.cwd().resolve()):
        raise ValueError('PHASE37_OUT must be outside the input RUN_DIR.')
    if output.exists():
        raise ValueError(f'Output exists: {output}. Choose a new PHASE37_OUT to keep previous results.')
    before = inputs()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.phase37-') as td:
        out = Path(td) / 'results'
        out.mkdir()
        env = sg.Env(pair_role=None, temp_dir=Path(td) / 'spill')
        try:
            details = validate(env, out)
        finally:
            env.con.close()
        if inputs() != before:
            raise RuntimeError('Run artifacts changed during validation; refusing to publish.')
        write_json(out / 'complete.json', dict(inputs=before, **details))
        bundle = out / 'phase37_results.zip'
        files = sorted(out.iterdir())
        with ZipFile(bundle, 'w', compression=ZIP_DEFLATED) as z:
            for path in files:
                z.write(path, path.name)
        with ZipFile(bundle) as z:
            if z.testzip() is not None:
                raise RuntimeError('Results ZIP integrity check failed.')
        out.rename(output)
    print('Validation complete. Future co-reviews are not evidence of joint purchase or compatibility.')
    print('Reports:', output / bundle.name)
