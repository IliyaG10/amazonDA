"""Query-level uncertainty, paired comparisons and failure reports."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import positive

METRICS = ['candidate_hit', 'candidate_recall', 'HR@5', 'HR@10', 'Recall@10', 'NDCG@10', 'MRR']


def intervals(values, repeats, seed=42):
    """Resample whole queries, not candidate pairs or positions within a list."""
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return np.full((2, x.shape[1]), np.nan)
    rng = np.random.default_rng(seed)
    means = np.empty((repeats, x.shape[1]))
    batch = max(1, min(64, 250000 // len(x)))
    for start in range(0, repeats, batch):
        stop = min(start + batch, repeats)
        idx = rng.integers(len(x), size=(stop - start, len(x)))
        means[start:stop] = x[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5], axis=0)


def estimate(frame, repeats, **fields):
    x = frame[METRICS].to_numpy(dtype=float)
    low, high = intervals(x, repeats)
    for name, val, lo, hi in zip(METRICS, x.mean(axis=0), low, high):
        yield dict(**fields, queries=len(x), metric=name, estimate=val, lower95=lo, upper95=hi,
                   bootstrap_repeats=repeats)


def paired(left, right, label, repeats):
    """Align by ASIN before differencing; never silently discard failed queries."""
    a = left.set_index('asin', verify_integrity=True).sort_index()
    b = right.set_index('asin', verify_integrity=True).sort_index()
    if not a.index.equals(b.index) or not a[['category', 'relevant']].equals(b[['category', 'relevant']]):
        raise ValueError(f'Unmatched queries for {label}')
    diff = a[METRICS] - b[METRICS]
    yield from estimate(diff, repeats, comparison=label, category='ALL')
    for cat, part in diff.groupby(a.category):
        yield from estimate(part, repeats, comparison=label, category=cat)


def write_reports(task, model, frame, repeats):
    prefix = Path(f'reports/test_{task}_{model}')
    methods = dict(tuple(frame.groupby('method', sort=False)))
    ci = pd.DataFrame([row for method, group in methods.items()
                       for row in estimate(group, repeats, method=method)])
    ci.to_csv(f'{prefix}_ci.csv', index=False)
    summary = frame.groupby('method', sort=False)[['candidates', *METRICS]].mean()
    summary.insert(0, 'queries', len(methods['displayed']))
    summary.to_csv(f'{prefix}.csv')
    frame.to_csv(f'{prefix}_queries.csv', index=False)
    print(summary.round(4).to_string())
    sections = []
    for key in ['category', 'held_out', 'has_history']:
        part = frame.groupby(['method', key])[METRICS].mean()
        part['queries'] = frame.groupby(['method', key]).size()
        sections.append(part.reset_index().rename(columns={key: 'group'}).assign(segment=key))
    pd.concat(sections).to_csv(f'{prefix}_segments.csv', index=False)
    shown = methods['displayed']
    errors = shown[shown.failure != 'hit'].sort_values(['failure', 'category', 'asin'])
    errors.to_csv(f'{prefix}_errors.csv', index=False)
    if 'linear_hybrid' in methods:
        deltas = [row for base in ('structured', 'text_only')
                  for row in paired(methods['linear_hybrid'], methods[base],
                                    f'linear_hybrid - {base}', repeats)]
        pd.DataFrame(deltas).to_csv(f'{prefix}_modality.csv', index=False)
    print(f'Wrote {prefix}.csv and per-query, confidence, segment and error reports.')
    return shown


def compare(shown):
    repeats = positive('BOOTSTRAP', 1000)
    rows = [r for a, b in combinations(shown, 2)
            for r in paired(shown[b], shown[a], f'{b} - {a}', repeats)]
    delta = pd.DataFrame(rows)
    delta.to_csv('reports/compare_cross_paired.csv', index=False)
    metrics = pd.concat([df.assign(model=model) for model, df in shown.items()])
    summary = metrics.groupby('model', sort=False)[['candidates', *METRICS]].mean()
    summary.insert(0, 'queries', metrics.groupby('model').size())
    summary.to_csv('reports/compare_cross.csv')
    print('\nDisplayed lists on identical queries:')
    print(summary.round(4).to_string())
    print('\nPaired changes with query-bootstrap 95% intervals:')
    print(delta[(delta.category == 'ALL') & delta.metric.isin(['candidate_recall', 'NDCG@10', 'HR@10'])]
          .round(4).to_string(index=False))
