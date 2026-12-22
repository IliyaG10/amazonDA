import numpy as np
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd

from . import behavior_graph as bg

DEG_EDGES = [1, 3, 10, 30]          # degree buckets 0 | 1-2 | 3-9 | 10-29 | 30+
EMB_NAMES = ["emb_cosine", "emb_cat_affinity_min", "emb_cat_affinity_max"]


def deg_bucket(deg):
    return np.digitize(deg, DEG_EDGES)


class GraphC(bg.Graph):
    """bg.Graph plus snapshot embeddings (PPMI + truncated SVD, the closed-form relative of
    skip-gram / node2vec). Only ROTATION-INVARIANT features are exposed (cosines), because
    embeddings of different snapshots live in different coordinate systems."""

    def add_embeddings(self, node_cat, n_cats, dim=64, alpha=0.75, seed=42):
        W = self.Wl.tocoo()
        if not W.nnz:
            # The earliest rolling window may have no preceding co-reviews.
            self.emb = np.zeros((W.shape[0], 1), dtype=np.float32)
            self.centroid = np.zeros((n_cats, 1), dtype=np.float32)
            return
        r = np.asarray(self.Wl.sum(1)).ravel()
        total = r.sum()
        cs = r ** alpha
        cs = cs / cs.sum() * total                      # smoothed context marginals
        pmi = np.log((W.data * total) / (np.maximum(r[W.row], 1e-9) * np.maximum(cs[W.col], 1e-9)))
        keep = pmi > 0
        M = sp.coo_matrix((pmi[keep].astype(np.float32), (W.row[keep], W.col[keep])),
                          shape=W.shape).tocsr()
        act = np.where(self.deg > 0)[0]
        Ma = M[act][:, act]
        k = int(min(dim, max(Ma.shape[0] - 1, 1)))
        U, S, _ = randomized_svd(Ma, n_components=k, n_iter=5, random_state=seed)
        E = U * np.sqrt(S)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        self.emb = np.zeros((W.shape[0], k), dtype=np.float32)
        self.emb[act] = E.astype(np.float32)
        self.centroid = np.zeros((n_cats, k), dtype=np.float32)
        for c in range(n_cats):
            m = (node_cat == c) & (self.deg > 0)
            if m.any():
                v = self.emb[m].mean(0)
                self.centroid[c] = v / max(np.linalg.norm(v), 1e-9)
        print(f"  embeddings: {len(act):,} items, {k} dimensions")

    def has_edge(self, a, b):
        if not len(a):
            return np.zeros(0, dtype=bool)
        return np.asarray(self.B[a, b]).ravel() > 0

    def emb_features(self, a, b, ca, cb):
        cos = (self.emb[a] * self.emb[b]).sum(1)
        aff_a = np.where(cb >= 0, (self.emb[a] * self.centroid[np.maximum(cb, 0)]).sum(1), 0.0)
        aff_b = np.where(ca >= 0, (self.emb[b] * self.centroid[np.maximum(ca, 0)]).sum(1), 0.0)
        return np.column_stack([cos, np.minimum(aff_a, aff_b), np.maximum(aff_a, aff_b)]).astype(np.float32)
