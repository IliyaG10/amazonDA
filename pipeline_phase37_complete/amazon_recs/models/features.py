import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

NUM = ["has_price", "has_desc", "log_price", "n_cats", "log_reviews", "log_users",
       "rating_mean", "rating_std", "verified_ratio",
       "review_len_mean", "active_days"]


class PairFeatures:
    """Pair features, symmetric in (A, B) so the order of the two items never matters.

    structured: per numeric item feature -> min(A,B), max(A,B), |A-B|; plus the
                two categories as a symmetric 'sum of one-hots'.
                Item stats are frozen at the TRAIN cutoff (item_features.parquet).
    text:       cosine(A,B), u*v and |u-v| after a PCA fitted ONLY on the embeddings
                of items that appear in train pairs.
    src_npmi / src_sessions are never used."""

    def __init__(self, con, out_dir, n_pca=64, seed=42):
        self.con = con
        self.out_dir = out_dir
        self.n_pca = n_pca
        self.seed = seed

    def build(self, use_cache=True):
        cache = f"{self.out_dir}/features_phase3.npz"
        ds = self.con.execute(
            f"SELECT * FROM '{self.out_dir}/pair_dataset.parquet'").df()
        ds["label"] = pd.to_numeric(ds["label"], errors="coerce")
        if use_cache and os.path.exists(cache):
            z = np.load(cache, allow_pickle=True)
            if len(z["X_struct"]) == len(ds):
                return (ds, z["X_struct"], z["X_text"],
                        list(z["names_struct"]), list(z["names_text"]))

        cols = ", ".join(NUM)
        items = self.con.execute(
            f"SELECT parent_asin, {cols} FROM '{self.out_dir}/item_features.parquet'"
        ).df().set_index("parent_asin")
        items = items.astype("float32")

        # ---- structured ----
        A = items.reindex(ds["item_a"]).to_numpy(dtype=np.float32)
        B = items.reindex(ds["item_b"]).to_numpy(dtype=np.float32)
        parts = [np.minimum(A, B), np.maximum(A, B), np.abs(A - B)]
        names_s = ([f"min_{c}" for c in NUM] + [f"max_{c}" for c in NUM]
                   + [f"absdiff_{c}" for c in NUM])
        tr = ds['role'].isin(['train_labeled', 'train_unlabeled'])
        cats = sorted(set(ds.loc[tr, 'cat_a']) | set(ds.loc[tr, 'cat_b']))
        pos = {c: i for i, c in enumerate(cats)}
        C = np.zeros((len(ds), len(cats)), dtype=np.float32)
        rows = np.arange(len(ds))
        for key in ('cat_a', 'cat_b'):
            col = ds[key].map(pos).fillna(-1).to_numpy(dtype=int)
            C[rows[col >= 0], col[col >= 0]] += 1
        parts.append(C)
        names_s += [f"cat_{c}" for c in cats]
        X_struct = np.hstack(parts).astype(np.float32)

        # ---- text ----
        ids = np.load(f"{self.out_dir}/emb/dataset_ids.npy", allow_pickle=True)
        emb = np.load(f"{self.out_dir}/emb/dataset_emb.npy", mmap_mode="r")
        row_of = pd.Series(np.arange(len(ids)), index=ids)
        ia = row_of.reindex(ds["item_a"]).to_numpy()
        ib = row_of.reindex(ds["item_b"]).to_numpy()
        assert not (np.isnan(ia).any() or np.isnan(ib).any()), "items missing embeddings"
        ia, ib = ia.astype(int), ib.astype(int)
        E = np.asarray(emb, dtype=np.float32)

        # PCA fitted on items of TRAIN pairs only (no val/test information)
        tr = ds["role"].isin(["train_labeled", "train_unlabeled"])
        tr_items = pd.unique(np.concatenate(
            [ds.loc[tr, "item_a"].to_numpy(), ds.loc[tr, "item_b"].to_numpy()]))
        self.n_pca = min(self.n_pca, len(tr_items) - 1)
        if self.n_pca < 1:
            raise ValueError('Not enough train items for the legacy PCA experiment.')
        pca = PCA(n_components=self.n_pca, random_state=self.seed)
        pca.fit(E[row_of.reindex(tr_items).to_numpy().astype(int)])
        P = pca.transform(E).astype(np.float32)
        cos = (E[ia] * E[ib]).sum(axis=1, keepdims=True)
        X_text = np.hstack([cos, P[ia] * P[ib], np.abs(P[ia] - P[ib])]).astype(np.float32)
        names_t = (["cosine"] + [f"prod_{i}" for i in range(self.n_pca)]
                   + [f"absdiff_{i}" for i in range(self.n_pca)])

        np.savez(cache, X_struct=X_struct, X_text=X_text,
                 names_struct=np.array(names_s), names_text=np.array(names_t))
        return ds, X_struct, X_text, names_s, names_t
