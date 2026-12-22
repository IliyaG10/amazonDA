"""Model D: legacy classification/demo entry point. Use `make train TASK=same` to fit only."""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from amazon_recs.models import suggest as sg
from amazon_recs.models import ranker as mc
from amazon_recs.data.labels import LabelBuilder
from .supervised import boot, ci
from amazon_recs.workflow.artifacts import MODELS

OUT = sg.OUT
SEED = 42
MODEL_D_PATH = str(MODELS['d'])


class SameCatBuilder(LabelBuilder):
    """Use the shared negative sampler; anchors and replacements must share a category."""
    same_category = True


def make_builder(env):
    # Only used for the legacy test classification report; not used for fitting.
    lb = SameCatBuilder(env.con, OUT, seed=SEED)
    lb.items = lb.items[lb.items.index.isin(env.S.row_of.index)]
    forbid = set()
    for p in ('train', 'val', 'test'):
        forbid.update(lb._raw_keys(p))
    return lb, lb.items['pop_bucket'].copy(), forbid


def train_same(env):
    from amazon_recs.workflow.training import train
    return train(env, ['same'])['same']


def test_positives(env, lb):
    S = env.S
    P = lb._load_pairs(f'{OUT}/pairs_test.parquet', 'AND p.npmi > 0')
    P = P[P.item_a.isin(S.row_of.index) & P.item_b.isin(S.row_of.index)]
    seen = sg.period_keys(env, ['train', 'val'])
    new = ~np.isin(S.key(S.rows(P.item_a), S.rows(P.item_b)), seen)
    return P[new].reset_index(drop=True)


def classification_same(env, models, G, rng):
    S = env.S
    lb, pop0, forbid = make_builder(env)
    P = test_positives(env, lb)
    if len(P) > 20000:
        P = P.sample(20000, random_state=SEED).reset_index(drop=True)
    mc.set_matching(lb, pop0, env.idx_of, G.deg)
    N = lb._sample_negatives(P, forbid, mc.NEG_RATIO)
    if N.empty or P.empty:
        raise ValueError('Need test positives and matched negatives for same-category classification.')
    d = pd.concat([P.assign(label=1), N.assign(label=0)], ignore_index=True)
    ra, rb = S.rows(d.item_a), S.rows(d.item_b)
    y = d.label.to_numpy().astype(int)
    base, rel, emb, edge = mc.blocks(S, G, env.node_of_row, ra, rb)
    sc = {'model D (all features)': models['full'].predict_proba(mc.cols('base+rel+emb', base, rel, emb))[:, 1],
          'model D, store statistics + text only': models['base'].predict_proba(base)[:, 1],
          'text similarity only': (S.E[ra] * S.E[rb]).sum(1),
          'graph score only (Adamic-Adar)': rel[:, 1],
          'popularity rule': np.minimum(S.pop[ra], S.pop[rb])}
    rows = []
    for name, s in sc.items():
        r = {'model': name, 'pr_auc': average_precision_score(y, s), 'roc_auc': roc_auc_score(y, s)}
        r['pr_auc_no_direct_link'] = average_precision_score(y[~edge], s[~edge]) if (~edge).any() else np.nan
        rows.append(r)
    T = pd.DataFrame(rows)
    idx = rng.integers(0, len(y), (sg.N_BOOT, len(y)))
    f, t = (boot(y, sc[k], idx, average_precision_score) for k in ('model D (all features)', 'text similarity only'))
    lo, hi = ci(f - t)
    print(f'\nSAME-CATEGORY CLASSIFICATION on test ({len(P):,} new related pairs, {len(N):,} matched negatives)')
    print(T.round(3).to_string(index=False))
    print(f'  PR-AUC model D - text similarity: {np.nanmean(f - t):+.4f} [{lo:+.4f}, {hi:+.4f}]')
    os.makedirs('reports', exist_ok=True)
    T.to_csv('reports/same_category_classification.csv', index=False)
    return P


def relevant_sets(env, P):
    S, rel = env.S, {}
    a, b = S.rows(P.item_a), S.rows(P.item_b)
    for x, y in zip(np.r_[a, b], np.r_[b, a]):
        rel.setdefault(int(x), set()).add(int(y))
    return rel


def show_both(env, sug_c, sug_d, asins, k):
    for asin in asins:
        for label, sug in [('CROSS-CATEGORY (C)', sug_c), ('SIMILAR ITEMS (D)', sug_d)]:
            print(label)
            print(sug.suggest(asin, k).to_string(index=False))


def load_c(env):
    return joblib.load(sg.MODEL_PATH)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Same-category model and both lists together')
    ap.add_argument('--item')
    ap.add_argument('--find')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--snapshot', choices=['test', 'latest'])
    ap.add_argument('--retrain', action='store_true')
    args = ap.parse_args(argv)
    if args.find:
        return sg.main(['--find', args.find])
    rng = np.random.default_rng(SEED)
    env = sg.Env(pair_role=None)
    models = train_same(env) if args.retrain else joblib.load(MODEL_D_PATH)
    G = env.snapshot((args.snapshot or 'latest') if args.item else 'test')
    sug_d = sg.Suggester(env, G, models['full'], same=True)
    if args.item:
        return show_both(env, sg.Suggester(env, G, load_c(env)), sug_d, [args.item], args.k)
    P = classification_same(env, models, G, rng)
    rel = relevant_sets(env, P)
    Q, R, scores, rel = sg.evaluate(env, sug_d, rng, rel=rel, tag='_same')
    sg.demo(env, sug_d, Q, R, scores, rel, rng, tag='_same')
    if os.path.exists(sg.MODEL_PATH):
        show_both(env, sg.Suggester(env, G, load_c(env)), sug_d, env.S.ids[Q[:3]], 8)


if __name__ == '__main__':
    main()
