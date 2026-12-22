"""Phase 3.7 reporting only. Nothing here changes a pool, feature or score."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from amazon_recs.models import ranker, suggest as sg
from amazon_recs.models.features import NUM
from amazon_recs.models.hard_ranker import CTX, context_features, pair_matrix
from .artifacts import positive
from .retrieval import not_seen

RANKERS = ('c', 'c2', 'mp', 'mp_corrected')
CONTRASTS = [('mp', 'c2'), ('mp', 'c'), ('mp_corrected', 'mp'), ('mp_corrected', 'c2'),
             ('mp', 'mp_prior'), ('mp', 'review_count'), ('mp', 'degree')]
QUALITY = ('HR@10', 'Recall@10', 'NDCG@10')


def audit_pools(env, graph, queries, truth, pools, seen, eligible):
    """Reject invalid pools before scoring. Preserve uncovered queries in all tables."""
    if len(pools) != len(queries):
        raise ValueError('Missing query pools.')
    S = env.S
    rows = []
    for q, r in zip(queries, pools):
        c, src = r['cands'], r['src']
        if (r['q'] != q or len(c) != len(np.unique(c)) or len(src) != len(c) or len(r['g']) != len(c)
                or np.any(c < 0) or np.any(c >= len(eligible)) or not eligible[c].all()
                or np.any(S.catidx[c] == S.catidx[q]) or np.any(env.ntitle[c] == env.ntitle[q])
                or not not_seen(S.key(q, c), seen).all()):
            raise ValueError(f'Invalid, repeated, held-out or historical candidate for query {q}.')
        hit = np.isin(c, sorted(truth[q]))
        digest = sha256(c.astype('<i8').tobytes()).hexdigest()
        rows.append(dict(query=q, query_degree=int(graph.deg[env.node_of_row[q]]), targets=len(truth[q]),
                         candidates=len(c), retrieved=int(hit.sum()), candidate_hit=int(hit.any()),
                         candidate_recall=hit.sum() / len(truth[q]), ordered_pool_sha256=digest,
                         retrieved_rows=' '.join(map(str, c[hit]))))
    return pd.DataFrame(rows)


def retrieval(env, graph, pools, truth):
    """Union and nonexclusive source statistics after history/title exclusions."""
    rows = []
    for bit, name in [(0, 'union'), *sg.SOURCES.items()]:
        found, candidates, hit, unique_hit = [], [], [], []
        for r in pools:
            c, src = r['cands'], r['src']
            keep = (src & bit) != 0 if bit else np.ones(len(c), dtype=bool)
            targets = truth[r['q']]
            matches = np.isin(c[keep], sorted(targets))
            candidates.append(c[keep])
            hit.append(int(matches.sum()))
            unique_hit.append(int(np.sum(matches & (src[keep] == bit))) if bit else hit[-1])
            found.append(hit[-1] / len(targets))
        ids = np.concatenate(candidates)
        if bit and not len(ids):
            continue
        rows.append(dict(source=name, queries=len(pools), slots=len(ids), distinct_items=len(np.unique(ids)),
                         heldout_slots=int(env.hold[ids].sum()), candidates=len(ids) / len(pools),
                         candidate_hit=np.mean(np.asarray(hit) > 0), candidate_recall=np.mean(found),
                         retrieved=sum(hit), exclusive_hits=sum(unique_hit) if bit else np.nan,
                         mean_log_reviews=env.S.pop[ids].mean() if len(ids) else np.nan,
                         mean_degree=graph.deg[env.node_of_row[ids]].mean() if len(ids) else np.nan))
    return pd.DataFrame(rows)


def add_ranking_metrics(frame, summary, pool_rows):
    """Distinguish all-query quality, conditional ranking and display filtering."""
    counts = pool_rows.set_index('query').retrieved
    frame['retrieved'] = frame['query'].map(counts)
    frame['hits'] = (frame['Recall@10'] * frame.relevant).round().astype(int)
    frame['ranking_recall10'] = frame.hits / frame.retrieved.replace(0, np.nan)
    raw = frame[frame['list'] == 'raw'].set_index(['model', 'query'])['HR@10']
    raw_hit = raw.reindex(pd.MultiIndex.from_frame(frame[['model', 'query']])).to_numpy()
    frame['outcome'] = np.select([frame['HR@10'] > 0, frame.candidates == 0, frame.retrieved == 0, raw_hit > 0],
                                 ['hit', 'empty_retrieval', 'retrieval_miss', 'diversity_drop'], 'ranking_miss')
    rows = []
    for (model, mode), sub in frame.groupby(['model', 'list']):
        covered = sub[sub.candidate_hit > 0]
        rows.append(dict(model=model, list=mode, covered_queries=len(covered),
                         hr10_given_retrieval=covered['HR@10'].mean(),
                         ranking_recall10=covered.ranking_recall10.mean(),
                         **{k: int((sub.outcome == k).sum()) for k in
                            ('empty_retrieval', 'retrieval_miss', 'ranking_miss', 'diversity_drop')}))
    return summary.merge(pd.DataFrame(rows), on=['model', 'list'], validate='1:1')


def difference(delta, repeats, **labels):
    """Percentile interval resampling identical paired units, not independent slots."""
    values = np.asarray(delta, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Incomplete paired observations.')
    rng = np.random.default_rng(sg.SEED)
    draws = np.concatenate([values[rng.integers(len(values), size=(min(64, repeats - i), len(values)))].mean(1)
                            for i in range(0, repeats, 64)])
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(**labels, queries=len(values), wins=int((values > 0).sum()), losses=int((values < 0).sum()),
                delta=values.mean(), low=lo, high=hi)


def paired(frame, probes, repeats):
    rows = []
    for mode, sub in frame.groupby('list'):
        for metric in (*QUALITY, 'ranking_recall10'):
            sample = sub if metric in QUALITY else sub[sub.candidate_hit == 1]
            if sample.empty:
                continue
            table = sample.pivot(index='query', columns='model', values=metric)
            for model, ref in CONTRASTS:
                rows.append(difference(table[model] - table[ref], repeats, list=mode, metric=metric,
                                       model=model, reference=ref))
    for kind, subset in probes.groupby('probe'):
        for metric in {'matched': ['own'], 'swap': ['advantage'], 'reciprocal': ['advantage', 'both_correct']}[kind]:
            table = subset.groupby(['query', 'model'])[metric].mean().unstack()
            for model, ref in CONTRASTS:
                rows.append(difference(table[model] - table[ref], repeats, list=kind, metric=metric,
                                       model=model, reference=ref))
    return pd.DataFrame(rows)


def across_pools(baseline, adjusted, repeats):
    """These are system deltas, NOT ranker comparisons on fixed candidates."""
    rows = []
    for metric in ('candidate_hit', 'candidate_recall', *QUALITY):
        for model in (('mp',) if metric.startswith('candidate') else RANKERS):
            for mode in (('raw',) if metric.startswith('candidate') else ('raw', 'displayed')):
                def values(frame):
                    sub = frame[(frame.model == model) & (frame['list'] == mode)]
                    return sub.set_index('query')[metric]
                union = metric.startswith('candidate')
                rows.append(difference(values(adjusted) - values(baseline), repeats,
                                       pool='degree_adjusted', reference_pool='standard',
                                       model='all' if union else model, list='pool' if union else mode, metric=metric))
    return pd.DataFrame(rows)


def previous_lists(truth, size, cutoffs):
    """Optional exposure reference only. Never feed an archived list to a ranker."""
    path = Path('reports/phase36/phase36_results.zip')
    if not path.is_file():
        return None, 'not present'
    try:
        with ZipFile(path) as archive:
            meta = json.loads(archive.read('complete.json'))
            if (meta['split'] != 'val' or meta['catalogue_size'] != size or meta['validation_queries'] != len(truth)
                    or meta.get('cutoffs') not in (None, cutoffs)):
                return None, 'different catalogue, query count or cutoffs'
            lists = defaultdict(dict)
            with TextIOWrapper(archive.open('queries.csv'), encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    model, mode = row['model'], row['list']
                    if model not in ('c', 'c2', 'mp') or mode not in ('raw', 'displayed'):
                        continue
                    q = int(row['query'])
                    items = list(map(int, row['top_rows'].split()))
                    if (q in lists[model, mode] or truth.get(q) != set(map(int, row['target_rows'].split()))
                            or len(items) > 10 or len(set(items)) != len(items) or any(i < 0 or i >= size for i in items)):
                        return None, 'query, target or row mismatch'
                    lists[model, mode][q] = items
            if len(lists) != 6 or any(set(data) != truth.keys() for data in lists.values()):
                return None, 'incomplete reference'
            return lists, 'matched by size, validation queries and targets; exposure reference only'
    except (OSError, BadZipFile, ValueError, KeyError, TypeError, AttributeError, csv.Error):
        return None, 'unreadable reference'


def exposure(env, graph, truth, lists, counts=None, bias=None, score_stats=None):
    """Use only catalogue row numbers. No ASINs, titles, reviewer IDs or text."""
    targets = Counter(x for values in truth.values() for x in values)
    summary, repeated = [], []
    for (model, mode), per_query in lists.items():
        slots, first, hits = Counter(), Counter(), Counter()
        for q, ids in per_query.items():
            slots.update(ids)
            first.update(ids[:1])
            hits.update(i for i in ids if i in truth[q])
        held = sum(v for i, v in slots.items() if env.hold[i])
        if counts is not None and held:
            raise ValueError('Held-out item in eligible recommendations.')
        summary.append(dict(model=model, list=mode, queries=len(per_query), slots=sum(slots.values()),
                            heldout_slots=held, first_positions=sum(first.values()),
                            heldout_first=sum(v for i, v in first.items() if env.hold[i])))
        for i, n in slots.most_common(50):
            data = dict(model=model, list=mode, item=i, holdout=bool(env.hold[i]), slots=n, first=first[i],
                        target_queries=targets[i], hits=hits[i], reviews=round(np.expm1(float(env.S.pop[i]))),
                        degree=int(graph.deg[env.node_of_row[i]]))
            if counts is not None:
                freq, mean, std = score_stats
                data.update(anchor_queries=int(counts[i]), mp_prior=bias[i], candidate_queries=int(freq[i]),
                            mp_centered_mean=mean[i], mp_centered_sd=std[i])
            repeated.append(data)
    return pd.DataFrame(summary), pd.DataFrame(repeated)


def prior_support(counts, bias, freq, mean, std):
    """Describe anchor coverage of retrieved items, including zero-support items.

    An item contributes once to the score statistics and once per retrieval to
    slot coverage. Within-item score variation needs at least two query pools.
    Validation scores describe the frozen prior; they never update it.
    """
    counts, bias, freq, mean, std = map(np.asarray, (counts, bias, freq, mean, std))
    if counts.ndim != 1 or any(x.shape != counts.shape for x in (bias, freq, mean, std)):
        raise ValueError('Anchor and validation statistics must align by catalogue row.')
    ids = np.flatnonzero(freq > 0)
    support = counts[ids]
    total = int(freq[ids].sum())
    rows = []
    for label, keep in [('all', np.ones(len(ids), dtype=bool)), ('0', support == 0),
                        ('1-4', (support >= 1) & (support < 5)),
                        ('5-9', (support >= 5) & (support < 10)), ('10+', support >= 10)]:
        selected = ids[keep]
        repeated = selected[freq[selected] >= 2]
        slots = int(freq[selected].sum())
        prior, observed = bias[selected], mean[selected]
        corr = np.nan
        if len(selected) > 1 and np.ptp(prior) > 0 and np.ptp(observed) > 0:
            corr = np.corrcoef(prior, observed)[0, 1]
        rows.append(dict(anchor_band=label, items=len(selected), candidate_slots=slots,
                         item_share=len(selected) / len(ids) if len(ids) else np.nan,
                         slot_share=slots / total if total else np.nan,
                         mean_abs_prior=np.abs(prior).mean() if len(selected) else np.nan,
                         mean_centered_mp=observed.mean() if len(selected) else np.nan,
                         prior_centered_correlation=corr, repeated_items=len(repeated),
                         mean_within_item_sd=std[repeated].mean() if len(repeated) else np.nan))
    return pd.DataFrame(rows)


def mp_groups(S):
    """Feature layout: Setup.X, ranker.blocks and HardSuggester.context, in that order."""
    numeric = ['review_volume' if f in ('log_reviews', 'log_users') else 'other_item_stats' for f in NUM]
    return np.asarray(numeric * 3 + ['category'] * len(S.cats) + ['text'] * (1 + 2 * S.P.shape[1])
                      + ['graph'] * ranker.NREL + ['graph_embedding'] * ranker.NEMB + ['pool_context'] * len(CTX))


def explain_mp(sug, model, pools, probes):
    """Group exact LightGBM contributions for strict matched and swapped comparisons.

    Reconstruct percentiles on full lists, then score only requested rows. For a
    swap, subtract the same pair's margin under the donor from the own margin.
    """
    columns = ['probe', 'block', 'pairs', 'queries', 'mean_margin', 'mean_absolute_margin']
    part = probes[(probes.model == 'mp') & probes.probe.isin(['matched', 'swap'])]
    if part.empty:
        return pd.DataFrame(columns=columns)
    need = defaultdict(set)
    for r in part.itertuples():
        need[r.query].update((r.positive, r.alternative))
        if r.probe == 'swap':
            need[int(r.other_query)].update((r.positive, r.alternative))
    groups = mp_groups(sug.S)
    names = np.unique(groups)
    proj = (groups[:, None] == names).astype(float)
    contrib = {}
    for start in range(0, len(pools), 128):
        features = []
        for r in pools[start:start + 128]:
            q = r['q']
            if q not in need:
                continue
            ix = np.flatnonzero(np.isin(r['cands'], sorted(need[q])))
            features.append((np.full(len(ix), q), r['cands'][ix], context_features(sug.S, r)[ix]))
        if not features:
            continue
        a, b, ctx = (np.concatenate(x) for x in zip(*features))
        X, _ = pair_matrix(sug.S, sug.G, sug.env.node_of_row, a, b, ctx)
        threads = positive('AMAZON_THREADS', 2)
        values = model.predict(X, pred_contrib=True, num_threads=threads)
        if values.shape[1] != len(groups) + 1 or not np.allclose(
                values.sum(axis=1), model.predict(X, raw_score=True, num_threads=threads), atol=1e-5):
            raise ValueError('MP contribution layout or additivity check failed.')
        contrib.update(zip(zip(a, b), values[:, :-1] @ proj))  # constant cancels in pair differences
    rows = []
    for probe, sub in part.groupby('probe'):
        deltas = []
        for r in sub.itertuples():
            diff = contrib[r.query, r.positive] - contrib[r.query, r.alternative]
            if probe == 'swap':
                j = int(r.other_query)
                diff -= contrib[j, r.positive] - contrib[j, r.alternative]
            deltas.append(diff)
        margins = pd.DataFrame(deltas, columns=names, index=sub['query'].to_numpy())
        margins['total'] = margins.sum(axis=1)
        avg = margins.groupby(level=0).mean().mean()
        magnitude = margins.abs().groupby(level=0).mean().mean()
        for block in margins:
            rows.append([probe, block, len(sub), sub['query'].nunique(), avg[block], magnitude[block]])
    return pd.DataFrame(rows, columns=columns)
