"""Matched cross-category rerankers: identical rows, learner and candidate pool."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from amazon_recs.models import ranker
from amazon_recs.models.features import NUM
from .artifacts import MODELS, positive, save_model


def fit(X, y, n_categories):
    # Sample only training rows, once for all arms. Never include graph features.
    cap = positive('LINEAR_ROWS', 200000)
    ix = np.random.default_rng(ranker.SEED).choice(len(y), min(cap, len(y)), replace=False)
    if len(np.unique(y[ix])) != 2:
        raise ValueError('Both classes required for modality baselines. Increase LINEAR_ROWS.')
    width = 3 * len(NUM) + n_categories
    base = X[ix, :X.shape[1] - ranker.NREL - ranker.NEMB]
    models = {}
    for name, cols in [('structured', slice(None, width)), ('text_only', slice(width, None)),
                       ('linear_hybrid', slice(None))]:
        model = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                              StandardScaler(), LogisticRegression(max_iter=500, C=1.0, random_state=ranker.SEED))
        models[name] = (cols, model.fit(base[:, cols], y[ix]))
    save_model(MODELS['linear'], models)
    print(f'Saved three logistic modality controls ({len(ix):,} common rows).')


def predictions(S, q, candidates, models):
    if not len(candidates):
        return {k: np.empty(0) for k in models}
    base = S.X(np.full(len(candidates), q), candidates)
    return {name: model.predict_proba(base[:, cols])[:, 1] for name, (cols, model) in models.items()}
