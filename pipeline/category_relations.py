import os
if os.path.isdir("/media/ghaedi/Data/amazonDA"):
    os.chdir("/media/ghaedi/Data/amazonDA")      # the folder that contains parquet/

import numpy as np
import pandas as pd
import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "parquet"
MIN_TRAIN = 50        # min sessions containing both categories (train period) to trust a relation
MIN_OTHER = 20        # same for the later period it is compared with
TOP_CATS = 18         # categories shown in the heatmap
PERIODS = ("train", "val", "test")


def relations(con, period):
    """Category-level co-occurrence from the sessions of one period.
    A session counts once for every category it contains."""
    return con.execute(f"""
        WITH sc AS (
            SELECT DISTINCT s.user_id, s.session_id, i.cat
            FROM '{OUT}/sessions_{period}.parquet' s
            JOIN '{OUT}/items_split.parquet' i ON s.parent_asin = i.parent_asin
            WHERE i.cat <> 'Other'
        ),
        total AS (SELECT COUNT(*)::DOUBLE AS n
                  FROM (SELECT DISTINCT user_id, session_id FROM sc)),
        nc AS (SELECT cat, COUNT(*)::DOUBLE AS n_c FROM sc GROUP BY cat),
        cc AS (
            SELECT a.cat AS cat_a, b.cat AS cat_b, COUNT(*)::DOUBLE AS n_ab
            FROM sc a JOIN sc b
              ON a.user_id = b.user_id AND a.session_id = b.session_id AND a.cat < b.cat
            GROUP BY 1, 2
        )
        SELECT cc.cat_a, cc.cat_b, cc.n_ab, na.n_c AS n_a, nb.n_c AS n_b, total.n AS n_sessions,
               LN(cc.n_ab * total.n / (na.n_c * nb.n_c)) AS pmi,
               LN(cc.n_ab * total.n / (na.n_c * nb.n_c)) / -LN(cc.n_ab / total.n) AS npmi,
               cc.n_ab / na.n_c AS p_b_given_a,
               cc.n_ab / nb.n_c AS p_a_given_b
        FROM cc JOIN nc na ON cc.cat_a = na.cat JOIN nc nb ON cc.cat_b = nb.cat
        CROSS JOIN total
    """).df()


def directed(t, value):
    """Long table src -> dst with a score (symmetric NPMI or conditional probability)."""
    if value == "npmi":
        a = t.rename(columns={"cat_a": "src", "cat_b": "dst"})[["src", "dst", "n_ab", "npmi"]].rename(columns={"npmi": "v"})
        b = t.rename(columns={"cat_b": "src", "cat_a": "dst"})[["src", "dst", "n_ab", "npmi"]].rename(columns={"npmi": "v"})
    else:
        a = t.rename(columns={"cat_a": "src", "cat_b": "dst", "p_b_given_a": "v"})[["src", "dst", "n_ab", "v"]]
        b = t.rename(columns={"cat_b": "src", "cat_a": "dst", "p_a_given_b": "v"})[["src", "dst", "n_ab", "v"]]
    return pd.concat([a, b], ignore_index=True)


def top_lists(long, min_support, k):
    d = long[long["n_ab"] >= min_support].sort_values(["src", "v"], ascending=[True, False])
    return {s: list(g["dst"].head(k)) for s, g in d.groupby("src")}


def stability(tr, ot, name):
    m = tr.merge(ot, on=["cat_a", "cat_b"], suffixes=("_tr", "_ot"))
    m = m[(m["n_ab_tr"] >= MIN_TRAIN) & (m["n_ab_ot"] >= MIN_OTHER)]
    res = {"later period": name, "category pairs compared": len(m)}
    if len(m) >= 3:
        res["spearman NPMI"] = m["npmi_tr"].corr(m["npmi_ot"], method="spearman")
        res["spearman P(b|a)"] = m["p_b_given_a_tr"].corr(m["p_b_given_a_ot"], method="spearman")
    for value, label in (("npmi", "NPMI"), ("cond", "P(target|source)")):
        a = top_lists(directed(tr, value), MIN_TRAIN, 3)
        b = top_lists(directed(ot, value), MIN_OTHER, 3)
        common = [s for s in a if s in b and len(a[s]) > 0 and len(b[s]) > 0]
        if common:
            res[f"top-1 target in later top-3 ({label})"] = np.mean([a[s][0] in b[s] for s in common])
            res[f"mean top-3 overlap ({label})"] = np.mean([len(set(a[s]) & set(b[s])) / 3 for s in common])
            res[f"source categories ({label})"] = len(common)
    return res


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    con = duckdb.connect()
    T = {p: relations(con, p) for p in PERIODS}
    for p in PERIODS:
        print(f"{p}: {T[p]['n_sessions'].iloc[0]:,.0f} sessions with >= 1 non-'Other' item | "
              f"{len(T[p])} category pairs observed")

    # ---- wide table with all periods ----
    W = T["train"].add_suffix("_train").rename(columns={"cat_a_train": "cat_a", "cat_b_train": "cat_b"})
    for p in ("val", "test"):
        o = T[p][["cat_a", "cat_b", "n_ab", "npmi", "p_b_given_a", "p_a_given_b"]].add_suffix(f"_{p}")
        o = o.rename(columns={f"cat_a_{p}": "cat_a", f"cat_b_{p}": "cat_b"})
        W = W.merge(o, on=["cat_a", "cat_b"], how="left")
    os.makedirs("reports", exist_ok=True)
    W.sort_values("npmi_train", ascending=False).to_csv("reports/category_relations.csv", index=False)

    tr = T["train"]
    top = tr[tr["n_ab"] >= 200].sort_values("npmi", ascending=False).head(15)
    print("\nstrongest category relations in the TRAIN period (NPMI, at least 200 sessions):")
    print(top[["cat_a", "cat_b", "n_ab", "npmi", "p_b_given_a", "p_a_given_b"]].round(3).to_string(index=False))

    # ---- are the relations stable over time? ----
    S = pd.DataFrame([stability(tr, T[p], p) for p in ("val", "test")])
    print("\nstability of category relations (train period vs later period):")
    print(S.round(3).T.to_string(header=False))
    pd.DataFrame(S).to_csv("reports/category_relation_stability.csv", index=False)

    # ---- for the biggest categories: best partners per category ----
    sizes = pd.concat([tr[["cat_a", "n_a"]].rename(columns={"cat_a": "c", "n_a": "n"}),
                       tr[["cat_b", "n_b"]].rename(columns={"cat_b": "c", "n_b": "n"})]).groupby("c")["n"].max()
    big = list(sizes.sort_values(ascending=False).index[:8])
    lt = top_lists(directed(tr, "npmi"), MIN_TRAIN, 3)
    lo = top_lists(directed(T["test"], "npmi"), MIN_OTHER, 3)
    print("\ntop-3 related categories by NPMI, train period vs test period:")
    for c in big:
        print(f"  {c}\n     train: {lt.get(c)}\n     test : {lo.get(c)}")

    # ---- does content similarity of categories explain behaviour? ----
    ids = np.load(f"{OUT}/emb/dataset_ids.npy", allow_pickle=True)
    E = np.asarray(np.load(f"{OUT}/emb/dataset_emb.npy", mmap_mode="r"), dtype=np.float32)
    cat = con.execute(f"SELECT parent_asin, cat FROM '{OUT}/items_split.parquet'").df() \
        .set_index("parent_asin")["cat"].reindex(ids)
    cents = {c: E[(cat == c).to_numpy()].mean(0) for c in cat.dropna().unique() if c != "Other"}
    cents = {c: v / np.linalg.norm(v) for c, v in cents.items()}
    tr = tr.copy()
    tr["centroid_cos"] = [float(cents[a] @ cents[b]) if a in cents and b in cents else np.nan
                          for a, b in zip(tr["cat_a"], tr["cat_b"])]
    ok = tr[tr["n_ab"] >= MIN_TRAIN].dropna(subset=["centroid_cos"])
    if len(ok) >= 3:
        print(f"\nSpearman between category text similarity and train NPMI: "
              f"{ok['centroid_cos'].corr(ok['npmi'], method='spearman'):.3f} ({len(ok)} category pairs)")
        cols = ["cat_a", "cat_b", "n_ab", "npmi", "centroid_cos"]
        print("related by behaviour but different in text (high NPMI, low text similarity):")
        print(ok.sort_values("npmi", ascending=False).head(25).sort_values("centroid_cos").head(6)[cols].round(3).to_string(index=False))
        print("very similar in text (possible overlapping category definitions):")
        print(ok.sort_values("centroid_cos", ascending=False).head(6)[cols].round(3).to_string(index=False))

    # ---- figures ----
    cats = list(sizes.sort_values(ascending=False).index[:TOP_CATS])
    M = pd.DataFrame(np.nan, index=cats, columns=cats)
    for _, r in T["train"].iterrows():
        if r["cat_a"] in cats and r["cat_b"] in cats and r["n_ab"] >= MIN_TRAIN:
            M.loc[r["cat_a"], r["cat_b"]] = M.loc[r["cat_b"], r["cat_a"]] = r["npmi"]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(M.to_numpy(dtype=float), cmap="viridis")
    ax.set_xticks(range(len(cats)), cats, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cats)), cats, fontsize=7)
    fig.colorbar(im, label="NPMI of category co-occurrence (train period)")
    fig.tight_layout()
    fig.savefig("reports/category_relation_heatmap.png", dpi=150)
    plt.close(fig)

    m = T["train"].merge(T["test"], on=["cat_a", "cat_b"], suffixes=("_tr", "_te"))
    m = m[(m["n_ab_tr"] >= MIN_TRAIN) & (m["n_ab_te"] >= MIN_OTHER)]
    if len(m) >= 3:
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.scatter(m["npmi_tr"], m["npmi_te"], s=14, alpha=.6)
        ax.set_xlabel("NPMI in train period")
        ax.set_ylabel("NPMI in test period")
        rho = m["npmi_tr"].corr(m["npmi_te"], method="spearman")
        ax.set_title(f"Category relations over time (Spearman {rho:.2f}, {len(m)} pairs)", fontsize=9)
        fig.tight_layout()
        fig.savefig("reports/category_relation_stability.png", dpi=150)
        plt.close(fig)
    print("\nsaved: reports/category_relations.csv, category_relation_stability.csv, two PNG figures")


if __name__ == "__main__":
    main()