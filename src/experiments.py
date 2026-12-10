"""Extra studies for the final report: sensitivity, ablations, k for the k-NN, and test slices.

  python src/experiments.py              everything below (about 70 minutes, almost all of it the k sweep)
  python src/experiments.py --only knn   one study: lr | hgb | ablation | knn | slices

Every choice was already made on val (2024) by model.py. These studies only describe how much each choice
matters; nothing here changes the saved models. Train = 2021-11..2023, scored on val unless stated.
  lr        logistic regression: val/train PR-AUC over a wide C range, with and without class weights
  hgb       gradient boosting: leaves x trees at learning rate 0.03, plus other learning rates
  ablation  drop one feature group at a time (chosen LR and HGB settings); clustering rates in place of k-NN
  knn       the text k-NN alone for k = 1..50 (same pool and voting rule as text_features.py)
  slices    TEST, frozen saved models: recall within the overall top-5% budget, per subgroup (no tuning)
Writes reports/experiments/{lr_sweep,hgb_sweep,ablation,knn_k,test_slices}.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import (CVSS_METRICS, KNN_COLS, PROCESSED, REPORTS, build_X, bundle_X, fit_hgb, fit_logreg,
                   load, load_bundle, recall_at)
from text_features import fit_vectorizer, load_splits, normalize

OUT = REPORTS / "experiments"
CHOSEN_C, CHOSEN_HGB = 0.003, {"max_leaf_nodes": 7, "max_iter": 100}


def scores_row(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    return {"val_pr_auc": average_precision_score(y, p),
            **{f"val_R@{b:.0%}": recall_at(y, p, b) for b in (0.01, 0.05, 0.10)}}


def lr_sweep(d, X) -> pd.DataFrame:
    rows = []
    for weight in (None, "balanced"):
        for C in np.logspace(-4, 1, 11):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight=weight))
            m.fit(X["train"], d["train"].y)
            rows.append({"C": C, "class_weight": weight or "none",
                         "train_pr_auc": average_precision_score(d["train"].y, m.predict_proba(X["train"])[:, 1]),
                         **scores_row(d["val"].y, m.predict_proba(X["val"])[:, 1])})
    return pd.DataFrame(rows)


def hgb_sweep(d, X) -> pd.DataFrame:
    settings = [(lr, leaves, trees) for leaves in (3, 7, 15, 31, 63) for trees in (50, 100, 200, 400)
                for lr in (0.03,)]
    settings += [(lr, 7, trees) for lr in (0.01, 0.1) for trees in (100, 300)]
    rows = []
    for lr, leaves, trees in settings:
        m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=trees,
                                           min_samples_leaf=20, l2_regularization=1.0,
                                           early_stopping=False, random_state=0)
        m.fit(X["train"], d["train"].y)
        rows.append({"learning_rate": lr, "leaves": leaves, "trees": trees,
                     "train_pr_auc": average_precision_score(d["train"].y, m.predict_proba(X["train"])[:, 1]),
                     **scores_row(d["val"].y, m.predict_proba(X["val"])[:, 1])})
    return pd.DataFrame(rows)


def groups(cols) -> dict[str, list[str]]:
    """Feature groups, by column-name prefix (same names model.features() makes)."""
    cvss = [c for c in cols if c in ("cvss_score", "cvss_missing") or any(c.startswith(m + "_") for m in CVSS_METRICS)]
    return {
        "text k-NN (5 columns)": list(KNN_COLS),
        "says_exploited":        ["says_exploited"],
        "CNA one-hot (32)":      [c for c in cols if c.startswith("source_")],
        "CWE one-hot (27)":      [c for c in cols if c.startswith("cwe_")],
        "CVSS (score, flag, 8 metrics)": cvss,
        "desc_words":            ["desc_words"],
    }


def ablation(d, X) -> pd.DataFrame:
    cl = pd.read_parquet(PROCESSED / "clusters.parquet")[["cve_id", "kmeans_rate", "gmm_rate", "dbscan_rate"]]
    rates = {n: df[["cve_id"]].merge(cl, on="cve_id", how="left", validate="one_to_one")
                 .drop(columns="cve_id").set_index(df.index) for n, df in d.items()}
    g = groups(X["train"].columns)
    variants = {"all features (reported model)": X}
    for name, cols in g.items():
        variants[f"without {name}"] = {n: x.drop(columns=cols) for n, x in X.items()}
    only = KNN_COLS + ["says_exploited"]
    variants["only text k-NN + says_exploited"] = {n: x[only] for n, x in X.items()}
    variants["cluster rates instead of k-NN"] = {n: x.drop(columns=KNN_COLS).join(rates[n]) for n, x in X.items()}
    variants["k-NN + cluster rates"] = {n: x.join(rates[n]) for n, x in X.items()}

    rows = []
    for name, Xs in variants.items():
        for fam, fit in (("logreg", lambda x: fit_logreg(x, d["train"].y, CHOSEN_C)),
                         ("hgb", lambda x: fit_hgb(x, d["train"].y, **CHOSEN_HGB))):
            m = fit(Xs["train"])
            rows.append({"variant": name, "model": fam, "n_features": Xs["train"].shape[1],
                         **scores_row(d["val"].y, m.predict_proba(Xs["val"])[:, 1])})
    return pd.DataFrame(rows)


def knn_k(ks=(1, 3, 5, 10, 20, 50), chunk: int = 256) -> pd.DataFrame:
    """Val k-NN score for several k in one pass (same pool, time cutoff, tie rule and vote as text_features)."""
    splits = load_splits()
    vec = fit_vectorizer(normalize(splits["train"].description))
    pool = pd.concat([df.assign(split=name) for name, df in splits.items()], ignore_index=True)
    X = vec.transform(normalize(pool.description))
    t = pool.published.to_numpy()
    day = t.astype("datetime64[D]")
    kev = pd.to_datetime(pool.kev_date).to_numpy().astype("datetime64[D]")
    cutoff = np.searchsorted(t, t, side="left")
    val_rows = np.flatnonzero(pool.split.to_numpy() == "val")
    score = {k: np.zeros(len(val_rows)) for k in ks}
    for s in range(0, len(val_rows), chunk):
        rows = val_rows[s:s + chunk]
        width = cutoff[rows].max()
        sim = (X[rows] @ X[:width].T).toarray()
        sim[np.arange(width)[None, :] >= cutoff[rows, None]] = -1.0
        known = kev[None, :width] < day[rows, None]
        part = -np.sort(np.partition(-sim, max(ks) - 1, axis=1)[:, :max(ks)], axis=1)  # top sims, high to low
        for k in ks:
            kth = part[:, k - 1:k]
            w = np.where((sim >= kth) & (sim > 0), sim, 0.0)
            score[k][s:s + len(rows)] = (w * known).sum(1) / np.maximum(w.sum(1), 1e-9)
    y = pool.y.to_numpy()[val_rows]
    return pd.DataFrame([{"k": k, **scores_row(y, score[k])} for k in ks])


def slices(d) -> pd.DataFrame:
    """TEST: which exploited CVEs the frozen models catch within the overall top 5%, by subgroup."""
    bundle = load_bundle()
    df = d["test"].reset_index(drop=True)
    Xs = bundle_X(df, bundle)
    top_cnas = bundle["vocab"]["source"]
    budget = int(round(0.05 * len(df)))
    caught = {}
    for fam, m in bundle["models"].items():
        p = m.predict_proba(Xs)[:, 1]
        order = np.lexsort((np.random.default_rng(0).random(len(p)), -p))
        flag = np.zeros(len(p), dtype=bool)
        flag[order[:budget]] = True
        caught[fam] = flag
    subgroup = {
        "all of 2025":                       np.ones(len(df), dtype=bool),
        "CNA gave a CVSS score":             df.cvss_score.notna().to_numpy(),
        "no CVSS at publication":            df.cvss_score.isna().to_numpy(),
        "CNA in train's top 30":             df.source.isin(top_cnas).to_numpy(),
        "CNA outside train's top 30":        ~df.source.isin(top_cnas).to_numpy(),
        "description says exploited":        Xs.says_exploited.to_numpy() == 1,
        "description does not say so":       Xs.says_exploited.to_numpy() == 0,
        "has a KEV look-alike (k-NN > 0)":   df.knn_score.to_numpy() > 0,
        "no KEV look-alike (k-NN = 0)":      df.knn_score.to_numpy() == 0,
    }
    q = pd.to_datetime(df.published).dt.quarter.to_numpy()
    for i in range(1, 5):
        subgroup[f"published in 2025 Q{i}"] = q == i
    y = df.y.to_numpy() == 1
    rows = []
    for name, mask in subgroup.items():
        pos = (y & mask).sum()
        rows.append({"slice": name, "cves": int(mask.sum()), "exploited": int(pos),
                     "rate": (y & mask).sum() / max(mask.sum(), 1),
                     **{f"{fam}_caught@5%": (caught[fam] & y & mask).sum() for fam in caught},
                     **{f"{fam}_recall@5%": (caught[fam] & y & mask).sum() / pos if pos else np.nan
                        for fam in caught}})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["lr", "hgb", "ablation", "knn", "slices"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    X = build_X(d)
    jobs = {"lr": ("lr_sweep", lambda: lr_sweep(d, X)), "hgb": ("hgb_sweep", lambda: hgb_sweep(d, X)),
            "ablation": ("ablation", lambda: ablation(d, X)), "knn": ("knn_k", knn_k),
            "slices": ("test_slices", lambda: slices(d))}
    for key, (name, job) in jobs.items():
        if args.only and key != args.only:
            continue
        start = time.time()
        table = job()
        table.round(4).to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n== {name}  ({time.time() - start:.0f} s) -> {OUT / (name + '.csv')}")
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
