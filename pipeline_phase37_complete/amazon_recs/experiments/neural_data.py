"""Prepare item and pair arrays for the neural baseline."""
import numpy as np
import pandas as pd

from amazon_recs.models.features import NUM

TRAIN_ROLES = ("train_labeled", "train_unlabeled")


def prepare(con, ds, Xs, out_dir="parquet"):
    """Numpy side of the neural models (no torch needed).

    Returns a dict with
      E    (n_items, 384)   normalised item text embeddings
      IM   (n_items, D)     item matrix = [embedding | standardised item stats | category one-hot]
      XS   (n_pairs, d)     standardised structured PAIR features (same as the boosting models)
      ia, ib                row of item A / item B of every pair in the item matrix
    All imputation / standardisation statistics are computed on items and pairs that
    belong to the TRAIN roles only."""
    ids = np.load(f"{out_dir}/emb/dataset_ids.npy", allow_pickle=True)
    E = np.asarray(np.load(f"{out_dir}/emb/dataset_emb.npy", mmap_mode="r"), dtype=np.float32)
    row_of = pd.Series(np.arange(len(ids)), index=ids)
    ia = row_of.reindex(ds["item_a"]).to_numpy()
    ib = row_of.reindex(ds["item_b"]).to_numpy()
    assert not (np.isnan(ia).any() or np.isnan(ib).any()), "items missing embeddings"
    ia, ib = ia.astype(np.int64), ib.astype(np.int64)

    is_train = ds["role"].isin(TRAIN_ROLES).to_numpy()
    tr_items = np.unique(np.concatenate([ia[is_train], ib[is_train]]))

    # item statistics (frozen at the train cutoff), standardised with TRAIN-item statistics
    items = con.execute(
        f"SELECT parent_asin, {', '.join(NUM)} FROM '{out_dir}/item_features.parquet'"
    ).df().set_index("parent_asin").astype("float32")
    N = items.reindex(ids)[NUM].to_numpy(dtype=np.float32)
    med = np.nanmedian(N[tr_items], axis=0)
    N = np.where(np.isnan(N), med, N)
    sd = N[tr_items].std(axis=0)
    N = (N - med) / np.where(sd > 0, sd, 1.0)

    cat = con.execute(f"SELECT parent_asin, cat FROM '{out_dir}/items_split.parquet'"
                      ).df().set_index("parent_asin")["cat"].reindex(ids).fillna("Other")
    cats = sorted(cat.iloc[tr_items].unique())
    pos = {c: i for i, c in enumerate(cats)}
    C = np.zeros((len(ids), len(cats)), dtype=np.float32)
    cols = cat.map(pos).fillna(-1).to_numpy(int)
    rows = np.flatnonzero(cols >= 0)
    C[rows, cols[rows]] = 1.0
    IM = np.hstack([E, N.astype(np.float32), C]).astype(np.float32)

    # structured pair features, standardised with TRAIN-pair statistics
    med = np.nanmedian(Xs[is_train], axis=0)
    X = np.where(np.isnan(Xs), med, Xs)
    sd = X[is_train].std(axis=0)
    XS = ((X - med) / np.where(sd > 0, sd, 1.0)).astype(np.float32)
    return {"E": E, "IM": IM, "XS": XS, "ia": ia, "ib": ib}
