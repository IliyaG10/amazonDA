"""Validation on fixed, complete C2 pools. Labels are used only to evaluate scores."""
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from amazon_recs.models import matched, suggest as sg
from amazon_recs.models.hard_ranker import CTX, HardSuggester
from amazon_recs.models.model_c_graph import DEG_EDGES, deg_bucket
from .artifacts import positive
from .evaluation import history_keys, period_queries

DISC = 1 / np.log2(np.arange(2, 12))


def score(sug, models, pools):
    """C gets the pair block, C2 and all controls get that block plus C2 context."""
    scores = {k: [] for k in [*models, 'review_count', 'degree']}
    threads = positive('AMAZON_THREADS', 2)
    for start in range(0, len(pools), 64):
        batch = pools[start:start + 64]
        n = sum(len(r['cands']) for r in batch)
        if n:
            X = sug.feature_matrix(batch)
        for name, model in models.items():
            if not n:
                sc = np.empty(0)
            elif name in ('c', 'c2'):
                sc = model.predict_proba(X[:, :-len(CTX)] if name == 'c' else X)[:, 1]
            else:
                sc = model.predict(X, num_threads=threads)
            if len(sc) != n or not np.isfinite(sc).all():
                raise ValueError(f'{name}: invalid ranking scores.')
            scores[name].extend(x for x, _ in sug.split(sc.astype(np.float32), batch))
        for r in batch:
            scores['review_count'].append(sug.S.pop[r['cands']])
            scores['degree'].append(sug.G.deg[sug.env.node_of_row[r['cands']]])
    return scores


def compare_pairs(env, graph, groups, predictions):
    """Compare the exact same items in two natural pools, without rescoring a subset.

    A strict match has the same category and close historical review/degree.
    A donor has the same query category/history flag and both items unlabelled.
    Reciprocal pairs have an observed opposite preference in another group.
    """
    index = defaultdict(dict)
    for i, g in enumerate(groups):
        q = g.r['q']
        key = (int(env.S.catidx[q]), bool(graph.deg[env.node_of_row[q]]))
        for n in g.neg:
            index[key, int(g.items[n])][i] = n
    rng = np.random.default_rng(sg.SEED)
    probes = []
    for i, g in enumerate(groups):
        q = g.r['q']
        key = (int(env.S.catidx[q]), bool(graph.deg[env.node_of_row[q]]))
        for p in g.pos:
            ix, _ = g.matches(p)
            if not len(ix):
                continue
            probes.append(('matched', (i, p, ix[0]), None))
            donors = index.get((key, int(g.items[p])), {})
            if not donors:
                continue
            for n in ix:
                peers = index.get((key, int(g.items[n])), {})
                both = sorted(donors.keys() & peers.keys())
                if both:
                    j = int(rng.choice(both))
                    probes.append(('swap', (i, p, n), (j, donors[j], peers[j])))
                    break
    for left, right in matched.reciprocal(groups, sg.SEED):
        j, p, n = right
        # Evaluate x over y for both queries; y is the other query's target.
        probes.append(('reciprocal', left, (j, n, p)))
    del index

    def preference(sc, indices):
        i, p, n = indices
        a, b = sc[i][p], sc[i][n]
        return float(a > b) + .5 * float(a == b)

    rows = []
    for name, sc in predictions.items():
        for kind, own, donor in probes:
            i, p, n = own
            g = groups[i]
            win = preference(sc, own)
            other = preference(sc, donor) if donor else np.nan
            rows.append(dict(model=name, probe=kind, query=g.r['q'], positive=g.items[p],
                             alternative=g.items[n], other_query=groups[donor[0]].r['q'] if donor else None,
                             own=win, other=other, advantage=win - other,
                             both_correct=float(win == 1 and other == 0) if kind == 'reciprocal' else np.nan))
    frame = pd.DataFrame(rows, columns=['model', 'probe', 'query', 'positive', 'alternative', 'other_query',
                                        'own', 'other', 'advantage', 'both_correct'])
    summary = []
    for name in predictions:
        for kind in ('matched', 'swap', 'reciprocal'):
            part = frame[(frame.model == name) & (frame.probe == kind)]
            stats = dict(model=name, probe=kind, pairs=len(part), queries=part['query'].nunique())
            if len(part):
                avg = part.groupby('query')[['own', 'other', 'advantage', 'both_correct']].mean()
                stats.update(avg.mean().to_dict())
                if kind == 'reciprocal':
                    stats['two_sided_accuracy'] = (1 + stats['advantage']) / 2
            summary.append(stats)
    return frame, pd.DataFrame(summary)


def paired(frame, repeats):
    """Paired query bootstrap, exploratory only (products are not independent)."""
    rng = np.random.default_rng(sg.SEED)
    rows = []
    contrasts = [('mp', 'c2'), ('mp', 'c'), ('mp', 'matched_rank'), ('mp', 'ordinary_rank'),
                 ('matched_rank', 'ordinary_rank'), ('matched_binary', 'ordinary_binary'),
                 ('matched_rank', 'matched_binary'), ('ordinary_rank', 'ordinary_binary')]
    for mode, sub in frame.groupby('list'):
        for metric in ('HR@10', 'Recall@10', 'NDCG@10'):
            table = sub.pivot(index='query', columns='model', values=metric)
            for a, b in contrasts:
                delta = (table[a] - table[b]).to_numpy()
                draws = np.concatenate([delta[rng.integers(len(delta), size=(min(64, repeats - i), len(delta)))].mean(1)
                                        for i in range(0, repeats, 64)])
                lo, hi = np.quantile(draws, [.025, .975])
                rows.append(dict(list=mode, model=a, reference=b, metric=metric, queries=len(delta),
                                 wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                                 delta=delta.mean(), low=lo, high=hi))
    return pd.DataFrame(rows)


def evaluate_lists(env, graph, pools, truth, scores, *, eligible_size=None, extra_controls=(), review_edges=None):
    S = env.S
    denominator = len(S.ids) if eligible_size is None else eligible_size
    edges = np.quantile(S.pop, [.50, .90, .99]) if review_edges is None else np.asarray(review_edges)
    band = {'reviews': (np.searchsorted(edges, S.pop), ['<=p50', 'p50-p90', 'p90-p99', '>p99']),
            'degree': (deg_bucket(graph.deg[env.node_of_row]), ['0', '1-2', '3-9', '10-29', '30+'])}
    # For score-only controls, do not let retrieval order break ties.
    tie = np.random.default_rng(sg.SEED).permutation(len(S.ids))
    rows, summary, bins = [], [], []
    for name, predictions in scores.items():
        slots = {mode: Counter() for mode in ('raw', 'displayed')}
        mass = {(mode, attr): np.zeros((len(labels), 4), dtype=np.int64)
                for mode in slots for attr, (_, labels) in band.items()}
        start = len(rows)
        for r, sc in zip(pools, predictions):
            q, c = r['q'], r['cands']
            targets = np.array(sorted(truth[q]), dtype=np.int64)
            recovered = np.intersect1d(c, targets, assume_unique=True)
            if name in ('review_count', 'degree', *extra_controls):
                order = np.lexsort((tie[c], -sc))
            else:
                order = np.argsort(-sc, kind='stable')
            shown = sg.diversify(env.titles, q, c, order, 10)
            for mode, top in [('raw', c[order[:10]]), ('displayed', c[shown])]:
                hit = np.isin(top, targets)
                slots[mode].update(top.tolist())
                ndcg = (DISC[:len(hit)] @ hit) / DISC[:len(targets)].sum()
                rows.append({'query': q, 'model': name, 'list': mode, 'relevant': len(targets),
                             'candidates': len(c), 'candidate_hit': int(bool(len(recovered))),
                             'candidate_recall': len(recovered) / len(targets), 'HR@10': int(hit.any()),
                             'Recall@10': hit.sum() / len(targets), 'NDCG@10': ndcg,
                             'top_rows': ' '.join(map(str, top)), 'target_rows': ' '.join(map(str, targets))})
                for attr, (groups, labels) in band.items():
                    for col, ids in enumerate((targets, recovered, top, top[hit])):
                        mass[mode, attr][:, col] += np.bincount(groups[ids], minlength=len(labels))
        part = pd.DataFrame(rows[start:])
        for mode, counts in slots.items():
            frame = part[part['list'] == mode]
            n = sum(counts.values())
            measures = ['candidates', 'candidate_hit', 'candidate_recall', 'HR@10', 'Recall@10', 'NDCG@10']
            row = dict(model=name, list=mode, queries=len(frame), slots=n, distinct_items=len(counts),
                       catalogue_coverage=len(counts) / denominator,
                       ten_most_shown_share=sum(v for _, v in counts.most_common(10)) / n if n else np.nan,
                       **frame[measures].mean().to_dict())
            for attr, (_, labels) in band.items():
                rates = []
                for label, (total, found, offered, correct) in zip(labels, mass[mode, attr]):
                    recall = correct / total if total else np.nan
                    if total:
                        rates.append(recall)
                    bins.append(dict(model=name, list=mode, attribute=attr, band=label,
                                     targets=total, retrieved=found, slots=offered, hits=correct,
                                     retrieval_recall=found / total if total else np.nan,
                                     recall10=recall, recall10_given_retrieval=correct / found if found else np.nan,
                                     slot_share=offered / n if n else np.nan))
                if attr == 'reviews':
                    row['balanced_recall10'] = np.mean(rates)
                    tail, head = mass[mode, attr][[0, -1]]
                    row['tail_recall10'] = tail[3] / tail[0] if tail[0] else np.nan
                    row['above_p99_share'] = head[2] / n if n else np.nan
            summary.append(row)
    return pd.DataFrame(rows), pd.DataFrame(summary), pd.DataFrame(bins), edges.tolist()


def validate(env, models, limit, out):
    graph = env.snapshot('val')
    seen = history_keys(env, graph, 'val')
    queries, truth = period_queries(env, 'cross', seen, limit, 'val')
    sug = HardSuggester(env, graph, None)
    pools = sug.retrieve(queries, exclude=seen)
    if not any(not truth[r['q']].isdisjoint(r['cands']) for r in pools):
        raise ValueError('No retrievable validation targets. Check retrieval before comparing rankers.')
    predictions = score(sug, models, pools)
    frame, summary, bands, edges = evaluate_lists(env, graph, pools, truth, predictions)
    # These labels affect diagnostic probes only. Neither models nor pools change.
    forbidden = sg.period_keys(env, ['val'])
    groups = [matched.pool(env, graph, r, truth[r['q']], forbidden) for r in pools]
    probes, dependence = compare_pairs(env, graph, groups, predictions)
    repeats = positive('BOOTSTRAP', 1000)
    for name, table in [('summary', summary), ('bands', bands), ('queries', frame),
                        ('paired', paired(frame, repeats)), ('query_dependence', dependence), ('probes', probes)]:
        table.to_csv(out / f'{name}.csv', index=False)
    print('\nValidation only | common C2 pools | displayed lists')
    print(summary[summary['list'] == 'displayed'].round(4).to_string(index=False))
    print('\nFull-list preference probes (missing values = not applicable or insufficient overlap)')
    print(dependence[dependence.model.isin(['c', 'c2', 'mp'])].round(4).to_string(index=False))
    return dict(validation_queries=len(queries), bootstrap=repeats, catalogue_size=len(env.S.ids),
                log_review_quantiles=edges, degree_edges=DEG_EDGES)
