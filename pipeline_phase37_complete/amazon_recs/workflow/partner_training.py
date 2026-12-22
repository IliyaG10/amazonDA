"""Temporal, group-wise LambdaMART training. Test labels are never opened here."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from amazon_recs.data.convert import write_json
from amazon_recs.data.labels import LabelBuilder
from amazon_recs.models import suggest as sg
from amazon_recs.models.hard_ranker import new_relations, pair_matrix
from amazon_recs.models.partner import PARTNER_COS, PartnerSuggester, history_model
from . import windows
from .artifacts import MODELS, positive, save_model
from .evaluation import edge_keys, history_keys, period_queries
from .retrieval import not_seen

TRIALS = [dict(num_leaves=15, min_data_in_leaf=20, lambda_l2=2.0, rounds=80),
          dict(num_leaves=31, min_data_in_leaf=50, lambda_l2=5.0, rounds=150)]
BATCH = 64


def select_group(sug, r, truth, observed, rng):
    """Return one contiguous query group. Do not inject missing relevant items."""
    S, q, c = sug.S, r['q'], r['cands']
    hit = np.isin(c, list(truth))
    pos = np.flatnonzero(hit)
    if not len(pos):
        return None
    # An observed weak/ambiguous relation is not a safe negative. The exclusion
    # set comes from THIS label window, not a union over later windows.
    neg = np.flatnonzero(~hit & ~sug.env.hold[c] & not_seen(S.key(q, c), observed))
    if not len(neg):
        return None
    context = sug.context(r)  # compute ranks before sampling, as at serving time
    text = np.asarray(S.E[c[neg]], dtype=np.float32) @ S.E[q]
    graph = r['g'][neg]
    partner = context[neg, PARTNER_COS]
    selected = [pos, rng.choice(neg, min(len(neg), 20), replace=False)]
    for scores in (text, graph, partner):
        ix = np.flatnonzero(scores > 0)
        selected.append(neg[ix[np.argsort(-scores[ix], kind='stable')[:15]]])
    # Never put positives systematically first: ties in the initial tree matter.
    keep = rng.permutation(np.unique(np.concatenate(selected)))
    return np.full(len(keep), q), c[keep], context[keep], hit[keep].astype(np.int32)


def window_batches(env, lb, graph, j):
    rng = np.random.default_rng(sg.SEED + j)
    rel = new_relations(env, lb, j, graph)
    queries = np.array(sorted(rel), dtype=np.int64)
    if not len(queries):
        print(f'E window {j}: no new relations')
        return
    cap = positive('E_TRAIN_Q', 3000)
    if len(queries) > cap:
        queries = rng.choice(queries, cap, replace=False)
    sug = PartnerSuggester(env, graph, history_model(env, graph, windows.history(j)))
    seen, observed = edge_keys(env, graph), sg.period_keys(env, [f'behW{j}'])
    used = covered = 0
    for start in range(0, len(queries), BATCH):
        groups = []
        for r in sug.retrieve(queries[start:start + BATCH], exclude=seen):
            truth = rel[r['q']]
            covered += not truth.isdisjoint(r['cands'])
            group = select_group(sug, r, truth, observed, rng)
            if group is not None:
                groups.append(group)
        if groups:
            used += len(groups)
            a, b, ctx, y = (np.concatenate(col) for col in zip(*groups))
            X, _ = pair_matrix(env.S, graph, env.node_of_row, a, b, ctx)
            yield X, y, [len(g[3]) for g in groups]
    print(f'E window {j}: {len(queries):,} queries, {covered:,} retrieved positives (queries), {used:,} usable groups')


def fit_trials(env):
    lb = LabelBuilder(env.con, 'parquet', seed=sg.SEED)
    chunks, labels, groups = [], [], []
    for j in reversed(range(windows.K_WINDOWS)):
        graph = windows.graph(env, j)
        with windows.as_of(env.con, env.S, j):
            for X, y, sizes in window_batches(env, lb, graph, j):
                chunks.append(X)
                labels.append(y)
                groups.extend(sizes)
        del graph
    if len(groups) < 2 or sum(groups) < 40:
        raise ValueError('E needs more retrieved positive/negative groups. Check the rolling windows and E_TRAIN_Q.')
    train = lgb.Dataset(np.vstack(chunks), label=np.concatenate(labels), group=groups)
    chunks.clear()
    labels.clear()
    threads = positive('AMAZON_THREADS', 2)
    params = dict(objective='lambdarank', metric='ndcg', ndcg_eval_at=[10], lambdarank_truncation_level=13,
                  label_gain=[0, 1], learning_rate=0.05, feature_fraction=0.85, feature_pre_filter=False,
                  deterministic=True, force_col_wise=True, seed=sg.SEED, num_threads=threads, verbosity=-1)
    models = []
    for trial in TRIALS:
        p = {**params, **trial}
        models.append(lgb.train(p, train, num_boost_round=p.pop('rounds')))
    if not any(model.num_trees() > 1 for model in models):
        raise ValueError('E produced no usable trees. Increase training data or check for constant features.')
    print(f'E: {len(groups):,} query-window groups / {sum(groups):,} training rows')
    return models, len(groups)


def validate(env, models, sug, seen, queries, relevant):
    """Use identical complete candidate lists, including retrieval failures, for every trial."""
    rows = [[] for _ in models]
    rng = np.random.default_rng(sg.SEED)
    for start in range(0, len(queries), BATCH):
        results = sug.retrieve(queries[start:start + BATCH], exclude=seen)
        n = sum(len(r['cands']) for r in results)
        X = sug.feature_matrix(results) if n else None
        for trial, model in enumerate(models):
            scores = model.predict(X, num_threads=sug.threads) if n else np.empty(0)
            for r, (sc, _) in zip(results, sug.split(scores, results)):
                q, c = r['q'], r['cands']
                hit = np.isin(c, list(relevant[q]))
                order = sg.diversify(env.titles, q, c, np.argsort(-sc, kind='stable'), max(sg.KS))
                metrics = sg.rank_metrics(-np.arange(len(order)), hit[order], len(relevant[q]), rng)
                rows[trial].append(dict(candidate_recall=hit.sum() / len(relevant[q]), **metrics))
    table = pd.DataFrame([dict(trial=i + 1, queries=len(queries), **TRIALS[i],
                               **pd.DataFrame(row).mean().to_dict()) for i, row in enumerate(rows)])
    if not table['candidate_recall'].any():
        raise ValueError('E validation recovered no partners. Check category coverage and retrieval before tuning.')
    return table


def train_e(env):
    windows.prepare(env.con)
    models, groups = fit_trials(env)
    graph = env.snapshot('val')
    seen = history_keys(env, graph, 'val')
    queries, relevant = period_queries(env, 'cross', seen, positive('QUERIES', 3000), 'val')
    # Freeze the projection and category priors at the train boundary. Test and
    # lookup load them unchanged, even when their graph has been refreshed.
    bundle = history_model(env, graph, ['train'])
    results = validate(env, models, PartnerSuggester(env, graph, bundle), seen, queries, relevant)
    best = int(results['NDCG@10'].idxmax())
    results['selected'] = results.index == best
    Path('reports').mkdir(exist_ok=True)
    results.to_csv('reports/ranker_e_validation.csv', index=False)
    settings = dict(trial=best + 1, objective='lambdarank', validation_metric='displayed NDCG@10',
                    params=TRIALS[best], training_groups=groups, validation_queries=len(queries),
                    validation_ndcg=float(results.loc[best, 'NDCG@10']), retrieval=bundle['retrieval'])
    write_json(Path('reports/ranker_e_settings.json'), settings)
    save_model(MODELS['e'], dict(**bundle, booster=models[best], settings=settings))
    print(results[['trial', 'candidate_recall', 'HR@10', 'Recall@10', 'NDCG@10', 'selected']].to_string(index=False))
    print(f"Saved E: {MODELS['e']}. Trial {best + 1} selected on validation only.")
