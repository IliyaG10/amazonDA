"""Build positive co-review pairs and matched negative examples by period."""
import os
from .sessions import confidence_enabled
import numpy as np
import pandas as pd


def pair_key(a, b):
    a = np.asarray(a, dtype=object)
    b = np.asarray(b, dtype=object)
    lo = np.where(a < b, a, b)
    hi = np.where(a < b, b, a)
    return lo + "|" + hi


class LabelBuilder:
    """Builds pair_dataset.parquet for the semi-supervised task.

    role            label   meaning
    train_labeled   1 / 0   weak labels from TRAIN co-occurrence (positives) and
                            sampled negatives
    train_unlabeled NULL    other cross-category train pairs (the unlabeled pool)
    val / test      1 / 0   ground truth from the LATER period's own sessions;
                            used only for evaluation

    src_npmi / src_sessions are the statistics that created the label; they must
    NOT be used as model features."""

    same_category = False

    def __init__(self, con, out_dir, seed=42, pos_q=0.5, min_pos_sessions=5,
                 neg_ratio=3, eval_neg_ratio=3, match_category=True):
        self.con = con
        self.out_dir = out_dir
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.pos_q = pos_q
        self.min_pos_sessions = min_pos_sessions
        self.neg_ratio = neg_ratio
        self.eval_neg_ratio = eval_neg_ratio
        self.match_category = match_category
        self.support = 'p.weight' if confidence_enabled(out_dir) else 'p.n_sessions'
        self.items_path = f"{out_dir}/items_split.parquet"
        self._prepare_items()

    # ---------- helpers ----------
    def _prepare_items(self):
        items = self.con.execute(
            f"SELECT * FROM '{self.items_path}' WHERE cat <> 'Other'").df()
        self.items = items.set_index("parent_asin")
        self.pools = {}
        for (c, b, h), g in items.groupby(["cat", "pop_bucket", "holdout"]):
            self.pools[f"{c}|{b}|{int(h)}"] = g["parent_asin"].to_numpy(dtype=object)

    def _load_pairs(self, path, where=""):
        """Within or across merged categories, without near-duplicates."""
        return self.con.execute(f"""
            SELECT p.item_a, p.item_b, p.n_sessions AS src_sessions,
                   p.npmi AS src_npmi, {self.support} AS src_weight,
                   ia.cat AS cat_a, ib.cat AS cat_b,
                   ia.holdout AS hold_a, ib.holdout AS hold_b
            FROM '{path}' p
            JOIN '{self.items_path}' ia ON p.item_a = ia.parent_asin
            JOIN '{self.items_path}' ib ON p.item_b = ib.parent_asin
            WHERE ia.cat <> 'Other' AND ib.cat <> 'Other'
              AND ia.cat {'=' if self.same_category else '<>'} ib.cat
              AND ia.ntitle <> ib.ntitle
              {where}
        """).df()

    def _raw_keys(self, period):
        d = self.con.execute(
            f"SELECT item_a, item_b FROM '{self.out_dir}/pairs_{period}.parquet'").df()
        return set(pair_key(d["item_a"], d["item_b"]))

    # ---------- negative sampling ----------
    def _sample_negatives(self, pos, forbid, ratio, pool_holdout_matched=True, history=None):
        """For every positive pair keep one item (the anchor) and replace the other
        with a random item of the SAME category, SAME popularity bucket and SAME
        held-out status, so the model cannot win by learning category-pair,
        popularity or cold-item shortcuts. Never returns a pair in `forbid`."""
        rep = pos.loc[pos.index.repeat(ratio)].reset_index(drop=True)
        n = len(rep)
        side = self.rng.random(n) < 0.5                      # True: replace item_b
        anchor = np.where(side, rep["item_a"], rep["item_b"]).astype(object)
        old = np.where(side, rep["item_b"], rep["item_a"]).astype(object)
        old_cat = np.where(side, rep["cat_b"], rep["cat_a"])
        old_hold = np.where(side, rep["hold_b"], rep["hold_a"]).astype(int)
        anchor_cat = np.where(side, rep["cat_a"], rep["cat_b"])
        anchor_nt = self.items["ntitle"].reindex(anchor).to_numpy()
        old_bucket = self.items["pop_bucket"].reindex(old).to_numpy()

        gkey = (pd.Series(old_cat).astype(str) + "|" +
                pd.Series(old_bucket).astype(str) + "|" +
                pd.Series(old_hold).astype(str)).to_numpy()
        chosen = np.full(n, None, dtype=object)
        done = np.zeros(n, dtype=bool)

        for _ in range(12):
            pending = np.where(~done)[0]
            if len(pending) == 0:
                break
            cand = np.full(len(pending), None, dtype=object)
            sub = pd.Series(gkey[pending])
            for k, idx in sub.groupby(sub).groups.items():
                pool = self.pools.get(k)
                if pool is None:
                    continue
                pos_in = np.asarray(idx)
                cand[pos_in] = pool[self.rng.integers(0, len(pool), len(pos_in))]
            has = np.array([c is not None for c in cand])
            if not has.any():
                break
            p2 = pending[has]
            c2 = cand[has]
            keys = pair_key(anchor[p2], c2)
            cand_nt = self.items["ntitle"].reindex(c2).to_numpy()
            cand_cat = self.items["cat"].reindex(c2).to_numpy()
            ok = np.fromiter((k not in forbid for k in keys), dtype=bool, count=len(keys))
            ok &= (cand_nt != anchor_nt[p2]) & (c2 != anchor[p2])
            ok &= ((cand_cat == anchor_cat[p2]) == self.same_category)
            if history is not None:
                ok &= ~history(anchor[p2], c2)
            chosen[p2[ok]] = c2[ok]
            done[p2[ok]] = True

        keep = done
        a_item, b_item = anchor[keep], chosen[keep]
        lo = np.where(a_item < b_item, a_item, b_item)
        hi = np.where(a_item < b_item, b_item, a_item)
        neg = pd.DataFrame({"item_a": lo, "item_b": hi})
        neg = neg.drop_duplicates().reset_index(drop=True)
        forbid.update(pair_key(neg["item_a"], neg["item_b"]))
        neg["cat_a"] = self.items["cat"].reindex(neg["item_a"]).to_numpy()
        neg["cat_b"] = self.items["cat"].reindex(neg["item_b"]).to_numpy()
        neg["hold_a"] = self.items["holdout"].reindex(neg["item_a"]).to_numpy()
        neg["hold_b"] = self.items["holdout"].reindex(neg["item_b"]).to_numpy()
        neg["src_sessions"] = np.nan
        neg["src_npmi"] = np.nan
        return neg

    # ---------- main ----------
    def build(self):
        raw = {'train': self._raw_keys('train')}
        forbid = raw['train'].copy()  # later observations must not influence training negatives

        # 1) train pool (held-out items removed)
        U = self._load_pairs(f"{self.out_dir}/pairs_train.parquet",
                             "AND NOT ia.holdout AND NOT ib.holdout")
        F = self._load_pairs(f"{self.out_dir}/pairs_filtered.parquet",
                             "AND NOT ia.holdout AND NOT ib.holdout")
        U["key"] = pair_key(U["item_a"], U["item_b"])
        F["key"] = pair_key(F["item_a"], F["item_b"])

        # 2) weak positives: hub-filtered, enough support, strong NPMI
        Fc = F[F["src_sessions"] >= self.min_pos_sessions]
        thr = Fc["src_npmi"].quantile(self.pos_q)
        pos_keys = set(Fc.loc[Fc["src_npmi"] >= thr, "key"])
        is_pos = U["key"].isin(pos_keys)
        P = U[is_pos].copy()
        unl = U[~is_pos].copy()
        print(f"positive NPMI threshold: {thr:.3f} | labeled positives: {len(P):,} "
              f"| unlabeled pool: {len(unl):,}")

        # 3) train negatives
        N = self._sample_negatives(P, forbid, self.neg_ratio)

        def stamp(df, role, label, seen=None, cold=None):
            out = df[["item_a", "item_b", "cat_a", "cat_b",
                      "src_sessions", "src_npmi"]].copy()
            out["role"] = role
            out["label"] = pd.array([label] * len(out), dtype="Int64")
            out["seen_in_train"] = seen if seen is not None else False
            out["cold"] = cold if cold is not None else False
            return out

        parts = [stamp(P, "train_labeled", 1), stamp(N, "train_labeled", 0)]
        un = stamp(unl, "train_unlabeled", 0)
        un["label"] = pd.array([pd.NA] * len(un), dtype="Int64")
        parts.append(un)

        train_pos_keys = set(P["key"])
        # 4) val and test ground truth from their own period
        for period, where, hold_ok in (
                ("val", "AND NOT ia.holdout AND NOT ib.holdout AND p.npmi > 0", False),
                ("test", "AND p.npmi > 0", True)):
            forbid.update(self._raw_keys(period))
            E = self._load_pairs(f"{self.out_dir}/pairs_{period}.parquet", where)
            E["key"] = pair_key(E["item_a"], E["item_b"])
            E = E[~E["key"].isin(train_pos_keys)]          # never test on trained pairs
            seen = E["key"].isin(raw["train"]).to_numpy()
            cold = (E["hold_a"] | E["hold_b"]).to_numpy()
            Eneg = self._sample_negatives(E, forbid, self.eval_neg_ratio)
            parts.append(stamp(E, period, 1, seen, cold))
            parts.append(stamp(Eneg, period, 0, False,
                               (Eneg["hold_a"] | Eneg["hold_b"]).to_numpy()))

        ds = pd.concat(parts, ignore_index=True)
        ds['u'] = np.random.default_rng(self.seed).random(len(ds))  # independent of evaluation sampling
        ds["seen_in_train"] = ds["seen_in_train"].astype(bool)
        ds["cold"] = ds["cold"].astype(bool)

        self.con.register("ds_df", ds)
        self.con.execute(f"""
            COPY (SELECT * FROM ds_df)
            TO '{self.out_dir}/pair_dataset.parquet'
            (FORMAT parquet, COMPRESSION zstd)
        """)
        self.con.unregister("ds_df")
        self.proof(ds)
        return ds

    # ---------- proof table ----------
    def proof(self, ds):
        hold = set(self.items.index[self.items["holdout"]])
        in_hold = ds["item_a"].isin(hold) | ds["item_b"].isin(hold)
        rows = []
        for role in ("train_labeled", "train_unlabeled", "val", "test"):
            d = ds[ds["role"] == role]
            rows.append({
                "role": role,
                "pairs": len(d),
                "positives": int((d["label"] == 1).sum()),
                "negatives": int((d["label"] == 0).sum()),
                "pairs_with_heldout_item": int(in_hold[d.index].sum()),
                "same_category_pairs": int((d["cat_a"] == d["cat_b"]).sum()),
            })
        proof = pd.DataFrame(rows)
        tr = ds[ds["role"].isin(["train_labeled", "train_unlabeled"])]
        tr_keys = set(pair_key(tr["item_a"], tr["item_b"]))
        for role in ("val", "test"):
            d = ds[ds["role"] == role]
            ov = int(pd.Series(pair_key(d["item_a"], d["item_b"])).isin(tr_keys).sum())
            proof.loc[proof["role"] == role, "pairs_also_in_train_pool"] = ov
        print(proof.to_string(index=False))
        te = ds[ds["role"] == "test"]
        print("test cold pairs:", int(te["cold"].sum()), "of", len(te),
              "| test positives not seen in train:",
              int(((te["label"] == 1) & (~te["seen_in_train"])).sum()))
        os.makedirs("reports", exist_ok=True)
        proof.to_csv("reports/split_proof.csv", index=False)
