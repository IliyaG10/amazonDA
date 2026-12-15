import os
if os.path.isdir("/media/ghaedi/Data/amazonDA"):
    os.chdir("/media/ghaedi/Data/amazonDA")      # the folder that contains parquet/

import re
import numpy as np
import pandas as pd
import duckdb
from sklearn.metrics import average_precision_score, precision_recall_curve

RUN = "neural"                # "neural" -> neural_ensemble, "boosting" -> hybrid_HGB
CONFIG = {"neural": {"file": "reports/test_predictions_neural.parquet", "model": "neural_ensemble", "tag": "_neural"},
          "boosting": {"file": "reports/test_predictions.parquet", "model": "hybrid_HGB", "tag": ""}}
PRED_FILE, MODEL, TAG = CONFIG[RUN]["file"], CONFIG[RUN]["model"], CONFIG[RUN]["tag"]
MIN_GROUP = 150               # smallest group reported in the tables
ACCESSORY = re.compile(
    r"\b(case|cover|charger|charging|cable|adapter|adaptor|protector|stand|mount|holder|"
    r"battery|batteries|bag|strap|kit|replacement|stylus|sleeve|dock|remote|cord|hub|"
    r"skin|film|lens|tripod|cleaner|pouch)\b")
STOP = set("the and for with from this that your you are new set pack of in to a an "
           "by on at is it as or be black white pro plus inch".split())


def tokens(t):
    return {w for w in re.findall(r"[a-z0-9]+", str(t).lower()) if len(w) >= 3 and w not in STOP}


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    con = duckdb.connect()
    P = con.execute(f"SELECT * FROM '{PRED_FILE}'").df()
    P["label"] = P["label"].astype(int)
    P["score"] = P[MODEL]

    # ---- item side information ----
    items = con.execute(f"""
        SELECT f.parent_asin, f.log_reviews, f.log_price, s.pop_bucket, m.title
        FROM 'parquet/item_features.parquet' f
        JOIN 'parquet/items_split.parquet' s USING (parent_asin)
        LEFT JOIN (SELECT DISTINCT ON (parent_asin) parent_asin, title
                   FROM 'parquet/meta_clean.parquet') m USING (parent_asin)
        WHERE f.parent_asin IN (SELECT item_a FROM '{PRED_FILE}'
                                UNION SELECT item_b FROM '{PRED_FILE}')
    """).df().set_index("parent_asin")
    A, B = items.reindex(P["item_a"]), items.reindex(P["item_b"])
    P["title_a"], P["title_b"] = A["title"].to_numpy(), B["title"].to_numpy()
    P["min_bucket"] = np.minimum(A["pop_bucket"].to_numpy(), B["pop_bucket"].to_numpy())
    P["max_bucket"] = np.maximum(A["pop_bucket"].to_numpy(), B["pop_bucket"].to_numpy())
    P["price_gap"] = np.abs(A["log_price"].to_numpy() - B["log_price"].to_numpy())

    ids = np.load("parquet/emb/dataset_ids.npy", allow_pickle=True)
    emb = np.load("parquet/emb/dataset_emb.npy", mmap_mode="r")
    row = pd.Series(np.arange(len(ids)), index=ids)
    ia, ib = row.reindex(P["item_a"]).to_numpy().astype(int), row.reindex(P["item_b"]).to_numpy().astype(int)
    E = np.asarray(emb, dtype=np.float32)
    P["cosine"] = (E[ia] * E[ib]).sum(axis=1)

    ta = [tokens(t) for t in P["title_a"]]
    tb = [tokens(t) for t in P["title_b"]]
    P["title_overlap"] = [jaccard(x, y) for x, y in zip(ta, tb)]
    P["accessory"] = [bool(ACCESSORY.search(str(a).lower()) or ACCESSORY.search(str(b).lower()))
                      for a, b in zip(P["title_a"], P["title_b"])]

    # ---- operating point (descriptive only; chosen on the test set, not a result) ----
    p, r, t = precision_recall_curve(P["label"], P["score"])
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    thr = t[int(np.argmax(f1))]
    P["pred"] = (P["score"] >= thr).astype(int)
    P["type"] = np.select([(P["pred"] == 1) & (P["label"] == 1), (P["pred"] == 1) & (P["label"] == 0),
                           (P["pred"] == 0) & (P["label"] == 1)], ["TP", "FP", "FN"], "TN")
    print(f"model: {MODEL} | threshold {thr:.3f} (F1-optimal on test, for description only)")
    print(P["type"].value_counts().to_string())

    # ---- 1. error rates by group ----
    groups = {
        "cold pair": P["cold"], "not cold": ~P["cold"],
        "seen in train": P["seen_in_train"], "unseen in train": ~P["seen_in_train"],
        "accessory-like titles": P["accessory"], "no accessory words": ~P["accessory"],
        "title overlap >= 0.2": P["title_overlap"] >= 0.2, "title overlap < 0.2": P["title_overlap"] < 0.2,
        "cosine >= 0.5": P["cosine"] >= 0.5, "cosine < 0.3": P["cosine"] < 0.3,
        "both items popular (min bucket >= 3)": P["min_bucket"] >= 3,
        "an item is rare (min bucket <= 1)": P["min_bucket"] <= 1,
        "large price gap (top 20%)": P["price_gap"] >= P["price_gap"].quantile(0.8),
    }
    rows = []
    for name, m in groups.items():
        m = np.asarray(m, dtype=bool)
        d = P[m]
        if len(d) < MIN_GROUP or d["label"].nunique() < 2:
            continue
        rows.append({"group": name, "pairs": len(d), "positive_share": d["label"].mean(),
                     "pr_auc": average_precision_score(d["label"], d["score"]),
                     "false_positive_rate": ((d["type"] == "FP").sum() / max((d["label"] == 0).sum(), 1)),
                     "false_negative_rate": ((d["type"] == "FN").sum() / max((d["label"] == 1).sum(), 1))})
    G = pd.DataFrame(rows)
    G.to_csv(f"reports/error_groups{TAG}.csv", index=False)
    print("\nerror rates by group:")
    print(G.round(3).to_string(index=False))

    # ---- 2. failure patterns (heuristic rules, first match wins) ----
    # `lift` compares the share of a pattern among the errors with its share among ALL
    # pairs of the same label: lift > 1 means the pattern is over-represented in the errors.
    gap = P["price_gap"] >= P["price_gap"].quantile(0.8)
    neg = (P["label"] == 0).to_numpy()
    P["pattern"] = np.where(
        neg,
        np.select([P["cosine"] >= 0.5, P["accessory"], gap],
                  ["very similar texts (same product type)", "accessory-type pair",
                   "large price gap"], "other"),
        np.select([P["cold"], P["min_bucket"] <= 1, P["cosine"] < 0.3, gap],
                  ["cold item (never seen in training)", "an item is rare (few reviews)",
                   "texts look unrelated (cosine < 0.3)", "large price gap"], "other"))
    rows = []
    for kind, label, etype in (("false positive", 0, "FP"), ("false negative", 1, "FN")):
        base = P[P["label"] == label]["pattern"].value_counts(normalize=True)
        err = P[P["type"] == etype]["pattern"].value_counts()
        for pname, n in err.items():
            rows.append({"kind": kind, "pattern": pname, "errors": int(n),
                         "share_of_errors": n / err.sum(),
                         "share_of_all_same_label": base.get(pname, np.nan),
                         "lift": (n / err.sum()) / base.get(pname, np.nan)})
    S = pd.DataFrame(rows).sort_values(["kind", "errors"], ascending=[True, False])
    S.to_csv(f"reports/error_patterns{TAG}.csv", index=False)
    print("\nfailure patterns (lift > 1: over-represented among the errors):")
    print(S.round(3).to_string(index=False))

    # ---- 3. worst category pairs ----
    P["cat_pair"] = np.where(P["cat_a"] < P["cat_b"], P["cat_a"] + " | " + P["cat_b"], P["cat_b"] + " | " + P["cat_a"])
    rows = []
    for cp, d in P.groupby("cat_pair"):
        if len(d) < MIN_GROUP or d["label"].nunique() < 2:
            continue
        tp, fpn, fnn = (d["type"] == "TP").sum(), (d["type"] == "FP").sum(), (d["type"] == "FN").sum()
        rows.append({"category_pair": cp, "pairs": len(d), "pr_auc": average_precision_score(d["label"], d["score"]),
                     "f1": 2 * tp / max(2 * tp + fpn + fnn, 1), "fp": int(fpn), "fn": int(fnn)})
    C = pd.DataFrame(rows).sort_values("pr_auc")
    C.to_csv(f"reports/error_by_category_pair{TAG}.csv", index=False)
    print("\nweakest category pairs (by PR-AUC):")
    print(C.head(10).round(3).to_string(index=False))
    print("strongest category pairs:")
    print(C.tail(10).round(3).to_string(index=False))

    # ---- 4. concrete examples for the report ----
    cols = ["score", "cat_a", "title_a", "cat_b", "title_b", "cold"]
    top_fp = P[P["label"] == 0].sort_values("score", ascending=False).head(25)[cols]
    top_fn = P[P["label"] == 1].sort_values("score").head(25)[cols]
    top_fp.to_csv(f"reports/top_false_positives{TAG}.csv", index=False)
    top_fn.to_csv(f"reports/top_false_negatives{TAG}.csv", index=False)
    show = lambda d: d.assign(title_a=d["title_a"].astype(str).str[:45],
                              title_b=d["title_b"].astype(str).str[:45]).round(3)
    print("\nmost confident false positives (negatives the model scores highest):")
    print(show(top_fp.head(12)).to_string(index=False))
    print("\nmost confident false negatives (positives the model scores lowest):")
    print(show(top_fn.head(12)).to_string(index=False))

    # ---- 5. pseudo-label errors from the semi-supervised runs ----
    path = "reports/pseudo_label_diag_final.csv"
    if RUN == "boosting" and os.path.exists(path):
        D = pd.read_csv(path)
        Q = (D.groupby(["method", "fraction", "round"])[["n_pos", "n_neg", "correct_share_pos", "correct_share_neg"]]
             .mean().round(3))
        Q.to_csv("reports/pseudo_label_summary.csv")
        print("\npseudo-label correctness on hidden-label pairs (mean over repeats):")
        print(Q.to_string())


if __name__ == "__main__":
    main()