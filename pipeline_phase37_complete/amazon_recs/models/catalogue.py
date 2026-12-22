"""Align item metadata, text vectors, PCA and optional labels by catalogue row."""

from pathlib import Path

import numpy as np
import pandas as pd

from .features import NUM


class Setup:
    """Catalogue arrays shared by ranking experiments, training and serving.

    A row index always refers to dataset_ids.npy. The main workflow requests
    no sampled pairs. C2 and E load raw validation pairs independently.
    The 'all' mode is for the original sampled evaluation experiments.
    """

    def __init__(self, con, pair_role='all'):
        self.con = con
        self.ds = self._load_labels(pair_role) if pair_role is not None else None
        self.ids = np.load('parquet/emb/dataset_ids.npy', allow_pickle=True)
        self.row_of = pd.Series(np.arange(len(self.ids)), index=self.ids)
        self.E = np.load('parquet/emb/dataset_emb.npy', mmap_mode='r')
        pca_path = Path('parquet/emb/dataset_pca.npy')
        cat = con.execute("SELECT parent_asin, cat, holdout FROM 'parquet/items_split.parquet'").df()
        labels = cat.set_index('parent_asin').reindex(self.ids)
        self.held_out = labels['holdout'].fillna(False).to_numpy(dtype=bool)
        cat = labels['cat']
        if pca_path.is_file():
            self.P = np.load(pca_path, mmap_mode='r')
            self.cats = sorted(set(cat.dropna()) - {'Other'})
        else:
            self._legacy_projection(pair_role)

        pos = {c: i for i, c in enumerate(self.cats)}
        self.catidx = cat.map(pos).fillna(-1).to_numpy(dtype=int)
        items = con.execute(f"SELECT parent_asin, available_at, {', '.join(NUM)} "
                            "FROM 'parquet/item_features.parquet'").df().set_index('parent_asin').reindex(self.ids)
        self.available_at = items.pop('available_at').to_numpy(dtype=np.int64)
        self.N = items[NUM].to_numpy(dtype=np.float32)
        self.pop = np.nan_to_num(self.N[:, NUM.index('log_reviews')], nan=0.0)
        if pair_role == 'all':
            self.forbid = self._sampled_evaluation_keys()

    def _load_labels(self, role):
        query = "SELECT * FROM 'parquet/pair_dataset.parquet'"
        result = self.con.execute(query) if role == 'all' else self.con.execute(query + ' WHERE role = ?', [role])
        frame = result.df()
        frame['label'] = pd.to_numeric(frame['label'], errors='coerce')
        return frame

    def _legacy_projection(self, pair_role):
        """Support the original experiments with pair-only embedding folders."""
        if pair_role != 'all':
            raise FileNotFoundError('Missing catalogue PCA. Run make embed.')
        from sklearn.decomposition import PCA

        self.E = np.asarray(self.E, dtype=np.float32)
        self.cats = sorted(set(self.ds['cat_a']) | set(self.ds['cat_b']))
        train = self.ds['role'].isin(['train_labeled', 'train_unlabeled'])
        rows = np.unique(np.concatenate([self.rows(self.ds.loc[train, col]) for col in ('item_a', 'item_b')]))
        self.P = PCA(n_components=64, random_state=42).fit(self.E[rows]).transform(self.E).astype(np.float32)

    def _sampled_evaluation_keys(self):
        """Exclude previously observed links and positives from sampled negatives."""
        keys, forbidden = [], {}
        for period in ('train', 'val', 'test'):
            frame = self.con.execute(f"SELECT item_a, item_b FROM 'parquet/pairs_{period}.parquet'").df()
            a, b = (self.row_of.reindex(frame[col]).to_numpy() for col in ('item_a', 'item_b'))
            ok = ~(np.isnan(a) | np.isnan(b))
            keys.append(self.key(a[ok].astype(np.int64), b[ok].astype(np.int64)))
            if period != 'train':
                forbidden[period] = np.unique(np.concatenate(keys))
        return forbidden

    def rows(self, items):
        """Map parent ASINs to row indices, preserving order and duplicates."""
        return self.row_of.reindex(items).to_numpy().astype(np.int64)

    def key(self, a, b):
        """Give both orientations of a pair the same integer key."""
        return np.minimum(a, b) * len(self.ids) + np.maximum(a, b)

    def X(self, ra, rb):
        """Symmetric features: numeric statistics, categories, cosine and PCA."""
        a, b = self.N[ra], self.N[rb]
        numeric = [np.minimum(a, b), np.maximum(a, b), np.abs(a - b)]
        categories = np.zeros((len(ra), len(self.cats)), dtype=np.float32)
        rows = np.arange(len(ra))
        categories[rows, self.catidx[ra]] += 1
        categories[rows, self.catidx[rb]] += 1
        cosine = np.einsum('ij,ij->i', self.E[ra], self.E[rb], dtype=np.float32)
        text = [cosine[:, None], self.P[ra] * self.P[rb], np.abs(self.P[ra] - self.P[rb])]
        return np.hstack([*numeric, categories, *text]).astype(np.float32)
