"""Exact cosine retrieval without materialising a query-by-catalogue matrix."""
import numpy as np


def unit_rows(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def nearest(vectors, categories, queries, same, k, nodes=None, *, block=16384, batch=128,
            projected=None):
    """Blocked cosine search. A projected query uses normalized catalogue PCA rows."""
    queries = np.asarray(queries, dtype=np.int64)
    if not len(queries) or k <= 0:
        return {i: np.empty(0, dtype=np.int64) for i in range(len(queries))}
    k = min(k, len(categories))
    out = {}
    for start in range(0, len(queries), batch):
        q = queries[start:start + batch]
        if projected is not None:
            query = unit_rows(projected[start:start + batch])
        else:
            query = np.asarray(vectors[q if nodes is None else nodes[q]], dtype=np.float32)
        active = np.any(query, axis=1) & (categories[q] >= 0)
        best = np.full((len(q), k), -np.inf, dtype=np.float32)
        rows = np.zeros_like(best, dtype=np.int64)
        for lo in range(0, len(categories), block):
            sl = slice(lo, lo + block)
            cat = categories[sl]
            items = np.asarray(vectors[sl if nodes is None else nodes[sl]], dtype=np.float32)
            if projected is not None:
                items = unit_rows(items)
            sim = query @ items.T
            match = categories[q, None] == cat
            sim[~match if same else match] = -np.inf
            sim[:, (cat < 0) | ~np.any(items, axis=1)] = -np.inf
            sim[~active] = -np.inf
            inside = np.flatnonzero((q >= lo) & (q < lo + len(cat)))
            sim[inside, q[inside] - lo] = -np.inf
            scores = np.hstack((best, sim))
            idx = np.argpartition(scores, -k, axis=1)[:, -k:]
            best = np.take_along_axis(scores, idx, axis=1)
            rows = np.where(idx < k, np.take_along_axis(rows, np.minimum(idx, k - 1), axis=1),
                            idx - k + lo)
        for i, scores in enumerate(best):
            order = np.lexsort((rows[i], -scores))
            out[start + i] = rows[i, order[np.isfinite(scores[order])]]
    return out


def not_seen(keys, sorted_keys):
    """Avoid sorting or scanning the entire historical pair list for every query."""
    if not len(sorted_keys):
        return np.ones(len(keys), dtype=bool)
    pos = np.searchsorted(sorted_keys, keys)
    return sorted_keys[np.minimum(pos, len(sorted_keys) - 1)] != keys
