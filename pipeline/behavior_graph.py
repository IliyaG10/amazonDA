import numpy as np
import pandas as pd
import scipy.sparse as sp

# relational (second-order) signals and plain degree signals, all computed WITHOUT the direct a-b edge
REL = ["log_common_neighbors", "adamic_adar", "resource_allocation", "jaccard",
       "weighted_cosine", "cat_affinity_min", "cat_affinity_max"]
DEG = ["log_degree_min", "log_degree_max"]


def make_sessions(con, out_dir, lo, hi, name, window_days=14, max_group=20, use_verified=True):
    """Same sessionisation as FeatureBuilder.build_sessions, but for an explicit time window
    [lo, hi) in ms. Writes {out_dir}/sessions_{name}.parquet (a NEW file)."""
    window_ms = window_days * 24 * 3600 * 1000
    ver = "AND r.verified_purchase" if use_verified else ""
    out = f"{out_dir}/sessions_{name}.parquet"
    con.execute(f"""
        COPY (
            WITH base AS (
                SELECT r.user_id, r.parent_asin, r.timestamp
                FROM '{out_dir}/reviews_clean.parquet' r
                JOIN '{out_dir}/item_features.parquet' f ON r.parent_asin = f.parent_asin
                WHERE r.timestamp >= {lo} AND r.timestamp < {hi} {ver}
            ),
            gaps AS (
                SELECT *, CASE WHEN timestamp - LAG(timestamp) OVER w > {window_ms}
                               THEN 1 ELSE 0 END AS new_sess
                FROM base WINDOW w AS (PARTITION BY user_id ORDER BY timestamp)
            ),
            sess AS (
                SELECT *, SUM(new_sess) OVER (PARTITION BY user_id ORDER BY timestamp
                                              ROWS UNBOUNDED PRECEDING) AS session_id
                FROM gaps
            ),
            sized AS (
                SELECT *, COUNT(*) OVER (PARTITION BY user_id, session_id) AS size FROM sess
            )
            SELECT user_id, session_id, parent_asin, size FROM sized
            WHERE size BETWEEN 2 AND {max_group}
        ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)
    """)
    print(f"[{name}] sessions:", con.execute(f"""
        SELECT COUNT(*) AS rows, COUNT(DISTINCT (user_id, session_id)) AS sessions
        FROM '{out}'""").df().to_dict("records")[0])
    return out


def item_index(con, out_dir):
    """Integer node id for every item of item_features.parquet."""
    con.execute(f"""CREATE OR REPLACE TEMP TABLE item_idx AS
        SELECT parent_asin, (ROW_NUMBER() OVER (ORDER BY parent_asin) - 1)::INTEGER AS idx
        FROM '{out_dir}/item_features.parquet'""")
    d = con.execute("SELECT parent_asin, idx FROM item_idx").df()
    return pd.Series(d["idx"].to_numpy(), index=d["parent_asin"]), len(d)


def edge_arrays(con, session_files, min_sessions, cache):
    """Item-item co-occurrence counts over one or several session files
    (items that share a session), as integer node ids. Needs item_index() first."""
    import os
    if cache and os.path.exists(cache):
        z = np.load(cache)
        return z["a"], z["b"], z["n"]
    union = " UNION ALL ".join(
        f"SELECT user_id, session_id, parent_asin, {i} AS src FROM '{p}'"
        for i, p in enumerate(session_files))
    d = con.execute(f"""
        WITH s AS ({union}),
        e AS (
            SELECT a.parent_asin AS pa, b.parent_asin AS pb, COUNT(*) AS n
            FROM s a JOIN s b
              ON a.src = b.src AND a.user_id = b.user_id AND a.session_id = b.session_id
             AND a.parent_asin < b.parent_asin
            GROUP BY 1, 2 HAVING COUNT(*) >= {min_sessions}
        )
        SELECT ia.idx AS a, ib.idx AS b, e.n::FLOAT AS n
        FROM e JOIN item_idx ia ON e.pa = ia.parent_asin
               JOIN item_idx ib ON e.pb = ib.parent_asin
    """).fetchnumpy()
    a, b, n = d["a"].astype(np.int64), d["b"].astype(np.int64), d["n"].astype(np.float32)
    if cache:
        np.savez(cache, a=a, b=b, n=n)
    return a, b, n


class Graph:
    """Undirected item graph; every feature is computed with the direct a-b edge removed,
    so a pair is never described by its own co-occurrence."""

    def __init__(self, a, b, n, n_nodes, node_cat, n_cats):
        W = sp.coo_matrix((n, (a, b)), shape=(n_nodes, n_nodes)).tocsr()
        W = (W + W.T).tocsr()
        self.B = (W > 0).astype(np.float32).tocsr()
        self.deg = np.asarray(self.B.sum(1)).ravel()
        self.Wl = W.copy()
        self.Wl.data = np.log1p(self.Wl.data).astype(np.float32)
        self.n2 = np.asarray(self.Wl.multiply(self.Wl).sum(1)).ravel()
        self.aa_w = (1.0 / np.log(np.maximum(self.deg, 2))).astype(np.float32)
        self.ra_w = (1.0 / np.maximum(self.deg, 1)).astype(np.float32)
        ok = node_cat >= 0
        C = sp.coo_matrix((np.ones(ok.sum(), dtype=np.float32), (np.where(ok)[0], node_cat[ok])),
                          shape=(n_nodes, n_cats)).tocsr()
        self.Wcat = (self.B @ C).tocsr()
        print(f"  graph: {int((self.deg > 0).sum()):,} items with neighbours, "
              f"{int(self.B.nnz // 2):,} edges")

    def _feat(self, a, b, ca, cb):
        e = np.asarray(self.B[a, b]).ravel()                  # direct edge (0/1)
        wab = np.asarray(self.Wl[a, b]).ravel()
        Ba, Bb = self.B[a], self.B[b]
        both = Ba.multiply(Bb).tocsr()
        cn = np.asarray(both.sum(1)).ravel()
        aa = np.asarray(both @ self.aa_w).ravel()
        ra = np.asarray(both @ self.ra_w).ravel()
        da, db = self.deg[a] - e, self.deg[b] - e
        jac = cn / np.maximum(da + db - cn, 1)
        num = np.asarray(self.Wl[a].multiply(self.Wl[b]).sum(1)).ravel()
        na = np.sqrt(np.maximum(self.n2[a] - wab ** 2, 0))
        nb = np.sqrt(np.maximum(self.n2[b] - wab ** 2, 0))
        wcos = np.where(na * nb > 0, num / np.maximum(na * nb, 1e-9), 0.0)
        ca_ok, cb_ok = ca >= 0, cb >= 0
        a_to_cb = np.asarray(self.Wcat[a, np.maximum(cb, 0)]).ravel() - e
        b_to_ca = np.asarray(self.Wcat[b, np.maximum(ca, 0)]).ravel() - e
        aff_a = np.where(cb_ok, np.maximum(a_to_cb, 0) / np.maximum(da, 1), 0.0)
        aff_b = np.where(ca_ok, np.maximum(b_to_ca, 0) / np.maximum(db, 1), 0.0)
        out = np.column_stack([
            np.log1p(cn), aa, ra, jac, wcos, np.minimum(aff_a, aff_b), np.maximum(aff_a, aff_b),
            np.log1p(np.minimum(da, db)), np.log1p(np.maximum(da, db))])
        return out.astype(np.float32)

    def features(self, a, b, ca, cb, chunk=50000):
        parts = [self._feat(a[s:s + chunk], b[s:s + chunk], ca[s:s + chunk], cb[s:s + chunk])
                 for s in range(0, len(a), chunk)]
        return np.vstack(parts) if parts else np.zeros((0, len(REL) + len(DEG)), np.float32)

    def coverage(self, a, b):
        """share of pairs where at least one item has no neighbour in this graph"""
        return float(((self.deg[a] == 0) | (self.deg[b] == 0)).mean())