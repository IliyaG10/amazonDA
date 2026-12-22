"""Validation queries, retrieval comparisons and per-query ranking metrics."""
import os

import json
import time
import numpy as np
import pandas as pd
import joblib

from . import suggest as sg

# ------------------------------------------------------------------------------------------
# Better retrieval and cleaner lists for the CROSS-CATEGORY suggestions.
# Everything is TUNED ON VALIDATION queries (graph = sessions before the validation period); the test set is
# used once at the end, to report the chosen setup against the previous one.
#   1. retrieval: a 4th source (nearest items in graph-embedding space) and larger budgets
#   2. similarity cap: candidates almost identical to the query (text cosine >= cap) are dropped, because they
#      belong in the 'similar items' list; the cap is the most aggressive value that costs at most 0.01 HR@10
#   3. minimum score: lists stop when the confidence is low; the highest threshold that still leaves 5 or more
#      suggestions for at least 60% of the queries
# Settings are saved to reports/suggestion_settings.json; `python -m amazon_recs.models.suggest --improved` uses them.
# ------------------------------------------------------------------------------------------
SEED = 42
N_Q = 3000
CONFIGS = {
    "previous (graph 150, content 150, popular 40 x 3)":
        dict(n_graph=150, n_content=150, n_emb=0, n_pop=40, n_neigh=100),
    "+ graph-embedding source (150)":
        dict(n_graph=150, n_content=150, n_emb=150, n_pop=40, n_neigh=100),
    "larger budgets (250 / 250 / 250, popular 60 x 3)":
        dict(n_graph=250, n_content=250, n_emb=250, n_pop=60, n_neigh=150),
}
CAPS = [0.95, 0.90, 0.85, 0.80]
THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]
MAX_COST = 0.01
MIN_SHARE_WITH_5 = 0.60
K = 10


def queries_and_relevant(env, split, rng, *, graph=None, limit=N_Q):
    S = env.S
    if graph is not None:
        from amazon_recs.workflow.evaluation import history_keys
        seen = history_keys(env, graph, split)
    else:
        seen = sg.period_keys(env, ["train"] if split == "val" else ["train", "val"])
    pos = S.ds[(S.ds["role"] == split) & (S.ds["label"] == 1)]
    a, b = S.rows(pos["item_a"]), S.rows(pos["item_b"])
    new = ~np.isin(S.key(a, b), seen)
    rel = {}
    for x, y in zip(np.r_[a[new], b[new]], np.r_[b[new], a[new]]):
        rel.setdefault(int(x), set()).add(int(y))
    Q = np.array(sorted(rel), dtype=np.int64)
    if len(Q) > limit:
        Q = rng.choice(Q, limit, replace=False)
    return Q, rel, seen


def filtered(env, q, r, sc, cap):
    c, s = r["cands"], sc
    if cap is not None and len(c):
        keep = (env.S.E[c] @ env.S.E[q]) < cap
        c, s = c[keep], s[keep]
    return c, s


def per_query(env, Q, R, S_, rel, rng, cap=None):
    rows = []
    for q, r, (sc, _) in zip(Q, R, S_):
        c, s = filtered(env, q, r, sc, cap)
        relset = rel[int(q)]
        mask = np.isin(c, list(relset))
        d = {"any": float(mask.any()), "cands": len(c)}
        d.update(sg.rank_metrics(s, mask, len(relset), rng) if len(c) else
                 {f"{k}@{K_}": 0.0 for K_ in sg.KS for k in ("HR", "Recall", "NDCG")} | {"MRR": 0.0})
        rows.append(d)
    return pd.DataFrame(rows)


def threshold_table(env, Q, R, S_, rel, cap):
    out = []
    for thr in THRESHOLDS:
        shown = hits = five = qhit = 0
        for q, r, (sc, _) in zip(Q, R, S_):
            c, s = filtered(env, q, r, sc, cap)
            order = np.argsort(-s)[:K]
            order = order[s[order] >= thr]
            h = int(np.isin(c[order], list(rel[int(q)])).sum()) if len(order) else 0
            shown += len(order)
            hits += h
            five += len(order) >= 5
            qhit += h > 0
        out.append({"min_score": thr, "share_of_queries_with_5_or_more": five / len(Q),
                    "mean_suggestions_shown": shown / len(Q), "precision_of_shown": hits / max(shown, 1),
                    "queries_with_a_hit": qhit / len(Q)})
    return pd.DataFrame(out)


def summary(M):
    return {"any_partner_among_candidates": M["any"].mean(), "mean_candidates": M["cands"].mean(),
            "HR@10": M["HR@10"].mean(), "Recall@10": M["Recall@10"].mean(),
            "NDCG@10": M["NDCG@10"].mean(), "MRR": M["MRR"].mean()}


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    rng = np.random.default_rng(SEED)
    env = sg.Env()
    model = joblib.load(sg.MODEL_PATH)
    os.makedirs("reports", exist_ok=True)

    # ------------------------- 1. tuning on VALIDATION -------------------------
    Qv, relv, seenv = queries_and_relevant(env, "val", rng)
    print(f"\nVALIDATION: {len(Qv):,} query items with new validation relations")
    sug = sg.Suggester(env, env.snapshot("val"), model)
    rows, cache = [], {}
    for name, cfg in CONFIGS.items():
        sug.cfg = {**sg.default_cfg(), **cfg}
        t0 = time.time()
        R = sug.retrieve(Qv, exclude=seenv)
        S_ = sug.rank(R)
        rows.append({"retrieval setup": name, **summary(per_query(env, Qv, R, S_, relv, rng)),
                     "seconds": time.time() - t0})
        cache[name] = (R, S_)
        print(f"  done: {name} ({time.time() - t0:.0f}s)")
    V = pd.DataFrame(rows)
    print("\nRETRIEVAL SETUPS on validation")
    print(V.round(3).to_string(index=False))
    best = V.sort_values("HR@10").iloc[-1]["retrieval setup"]
    best_cfg = {**sg.default_cfg(), **CONFIGS[best]}
    print(f"-> chosen on validation: {best}")
    R, S_ = cache[best]

    base_hr = summary(per_query(env, Qv, R, S_, relv, rng))["HR@10"]
    caprows, chosen_cap = [], None
    for cap in CAPS:
        M = per_query(env, Qv, R, S_, relv, rng, cap)
        caprows.append({"similarity cap": cap, "HR@10": M["HR@10"].mean(), "cost vs no cap": M["HR@10"].mean() - base_hr,
                        "mean_candidates": M["cands"].mean()})
        if M["HR@10"].mean() >= base_hr - MAX_COST:
            chosen_cap = cap                       # the list is ordered from mild to aggressive
    C = pd.DataFrame(caprows)
    print("\nSIMILARITY CAP on validation (candidates with text cosine >= cap are dropped)")
    print(C.round(4).to_string(index=False))
    print(f"-> chosen cap: {chosen_cap} (most aggressive value costing at most {MAX_COST} HR@10)")

    T = threshold_table(env, Qv, R, S_, relv, chosen_cap)
    print("\nMINIMUM SCORE on validation (top-10 list, with the cap applied)")
    print(T.round(3).to_string(index=False))
    ok = T[T["share_of_queries_with_5_or_more"] >= MIN_SHARE_WITH_5]
    chosen_thr = float(ok["min_score"].max()) if len(ok) else 0.0
    print(f"-> chosen minimum score: {chosen_thr}")
    V.to_csv("reports/suggestion_tuning_retrieval.csv", index=False)
    C.to_csv("reports/suggestion_tuning_cap.csv", index=False)
    T.to_csv("reports/suggestion_tuning_threshold.csv", index=False)
    settings = {"cfg": best_cfg, "text_cap": chosen_cap, "min_score": chosen_thr}
    json.dump(settings, open(sg.SETTINGS_PATH, "w"), indent=2)
    del cache, sug

    # ------------------------- 2. the test set, once -------------------------
    Qt, relt, seent = queries_and_relevant(env, "test", rng)
    print(f"\nTEST: {len(Qt):,} query items with new test relations")
    sug = sg.Suggester(env, env.snapshot("test"), model)
    out, rets = [], {}
    for label, cfg, cap in (("previous setup", {**sg.default_cfg(), **CONFIGS[list(CONFIGS)[0]]}, None),
                            ("improved retrieval", best_cfg, None),
                            ("improved retrieval + similarity cap", best_cfg, chosen_cap)):
        key = json.dumps(cfg, sort_keys=True)
        if key not in rets:
            sug.cfg = cfg
            R_ = sug.retrieve(Qt, exclude=seent)
            rets[key] = (R_, sug.rank(R_))
        R_, S2 = rets[key]
        out.append({"setup": label, **summary(per_query(env, Qt, R_, S2, relt, rng, cap))})
    Tt = pd.DataFrame(out)
    print("\nTEST RESULTS (settings chosen on validation)")
    print(Tt.round(3).to_string(index=False))
    Tt.to_csv("reports/suggestion_improved_test.csv", index=False)
    R_, S2 = rets[json.dumps(best_cfg, sort_keys=True)]
    thr_t = threshold_table(env, Qt, R_, S2, relt, chosen_cap)
    print("\nMINIMUM SCORE on test (cap applied)")
    print(thr_t.round(3).to_string(index=False))
    thr_t.to_csv("reports/suggestion_threshold_test.csv", index=False)

    # ------------------------- 3. example lists with the final settings -------------------------
    sug.cfg, sug.text_cap, sug.min_score = best_cfg, chosen_cap, chosen_thr
    rows = []
    for i in rng.choice(len(Qt), min(8, len(Qt)), replace=False):
        q = int(Qt[i])
        d = sug.suggest(env.S.ids[q], 10)
        print(d[["rank", "score", "category", "title", "found_by"]].assign(
            hit=[int(x) in relt[q] for x in env.S.row_of.reindex(d["asin"]).to_numpy()]).to_string(index=False))
        rows.append(d.assign(query=env.titles[q]))
    if rows:
        pd.concat(rows).to_csv("reports/suggestion_examples_improved.csv", index=False)


if __name__ == "__main__":
    main()
