"""Extra studies for the final report: sensitivity, ablations, k for the k-NN, test slices, and the checks
added after the midterm feedback (label timing, field timing, calibration).

  python src/experiments.py              everything below (about 75 minutes, almost all of it the k sweep)
  python src/experiments.py --only knn   one study: lr | hgb | ablation | knn | slices | labels | fields | calib

Every choice was already made on val (2024) by model.py. These studies only describe how much each choice
matters; nothing here changes the saved models. Train = 2021-11..2023, scored on val unless stated.
  lr        logistic regression: val/train PR-AUC over a wide C range, with and without class weights
  hgb       gradient boosting: leaves x trees at learning rate 0.03, plus other learning rates
  ablation  drop one feature group at a time (chosen LR and HGB settings); clustering rates in place of k-NN
  knn       the text k-NN alone for k = 1..50 (same pool and voting rule as text_features.py)
  slices    TEST, frozen saved models: recall within the overall top-5% budget, per subgroup (no tuning)
  labels    VAL: refit the final grids with training labels as they were known on 2024-01-01
  fields    VAL+TEST, frozen models: blank CNA CVSS/CWE values that the change history shows came late
  calib     class weights vs probability scale (val); frozen models recalibrated on val, judged on test
Writes reports/experiments/{lr_sweep,hgb_sweep,ablation,knn_k,test_slices,label_timing,field_timing,calibration}.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import (C_GRID, CVSS_METRICS, HGB_GRID, KNN_COLS, PROCESSED, REPORTS, build_X, bundle_X, cna_prior,
                   fit_hgb, fit_logreg, load, load_bundle, recall_at)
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
    text = KNN_COLS + ["says_exploited", "desc_words"]
    variants["only text (k-NN, says_exploited, desc_words)"] = {n: x[text] for n, x in X.items()}
    variants["only structured fields (CVSS, CNA, CWE)"] = {n: x.drop(columns=text) for n, x in X.items()}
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
    scores = {fam: m.predict_proba(Xs)[:, 1] for fam, m in bundle["models"].items()}
    scores["ruleA"] = (df.cvss_score.fillna(-1).to_numpy() >= 9).astype(float)   # baselines, same budget
    scores["knn"] = df.knn_score.to_numpy()
    caught = {}
    for fam, p in scores.items():
        order = np.lexsort((np.random.default_rng(0).random(len(p)), -p))
        flag = np.zeros(len(p), dtype=bool)
        flag[order[:budget]] = True
        caught[fam] = flag
    train_cnas, train_vendors = set(d["train"].source.dropna()), set(d["train"].vendor.dropna())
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
        "CNA never seen in train":           ~df.source.isin(train_cnas).to_numpy(),
        "vendor seen in train":              df.vendor.isin(train_vendors).to_numpy(),
        "vendor never seen in train":        (df.vendor.notna() & ~df.vendor.isin(train_vendors)).to_numpy(),
        "no vendor at publication":          df.vendor.isna().to_numpy(),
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


def label_timing(d, X) -> pd.DataFrame:
    """VAL: refit the final grids with training labels as they were known when the 2024 decisions were made.

    y needs 365 days of KEV history, so a CVE published in late 2023 is only labeled during 2024. Selecting on
    2024 with final labels uses outcomes nobody had on 2024-01-01. (Test is not affected: the saved models train
    on CVEs published by 2023-12-31, whose windows all close by 2024-12-30, before the first 2025 CVE.)
    """
    tr = d["train"]
    cut = pd.Timestamp("2024-01-01")
    kev = pd.to_datetime(tr.kev_date)
    assert (kev[tr.y == 1] < pd.Timestamp("2025-01-01")).all(), "a training label resolved during the test year"
    known = tr.y.where(kev < cut, 0)                                    # listed by the cutoff (and within 365 d)
    closed = (pd.to_datetime(tr.published).dt.normalize() + pd.Timedelta(days=365) <= cut).to_numpy()
    variants = {"final labels (reported)": (np.ones(len(tr), dtype=bool), tr.y),
                "labels as known on 2024-01-01": (np.ones(len(tr), dtype=bool), known),
                "only CVEs whose 365 days ended by 2024-01-01": (closed, tr.y)}
    rows = []
    for name, (mask, y) in variants.items():
        Xtr, ytr = X["train"][mask], y[mask]
        info = {"variant": name, "train_cves": int(mask.sum()), "train_exploited": int(ytr.sum()),
                "exploited_labeled_after_cutoff": int(((y == 1) & (kev >= cut))[mask].sum())}
        rows.append({**info, "model": "cna_prior",
                     **scores_row(d["val"].y, cna_prior(tr[mask].assign(y=ytr), d["val"]))})
        for C in C_GRID:
            rows.append({**info, "model": f"logreg C={C}",
                         **scores_row(d["val"].y, fit_logreg(Xtr, ytr, C).predict_proba(X["val"])[:, 1])})
        for g in HGB_GRID:
            m = fit_hgb(Xtr, ytr, **g)
            rows.append({**info, "model": f"hgb leaves={g['max_leaf_nodes']} trees={g['max_iter']}",
                         **scores_row(d["val"].y, m.predict_proba(X["val"])[:, 1])})
    return pd.DataFrame(rows)


def field_timing(d) -> pd.DataFrame:
    """VAL+TEST, frozen models: score the audited CVEs with only the CNA values they had at publication.

    leakage_check.py marks a CNA CVSS or CWE value as late when the change history shows the CNA adding it more
    than a day after publication. Every exploited CVE is in that audit but most others are not, so blanking late
    values makes exploited CVEs look less complete than their neighbors: a pessimistic check.
    """
    from leakage_check import paired_change
    a = pd.read_csv(REPORTS / "leakage_audit.csv")
    late_cvss, late_cwe = set(a.cve_id[a.late_cvss]), set(a.cve_id[a.late_cwe])
    bundle = load_bundle()
    rows = []
    for split in ("val", "test"):
        now = d[split]
        then = now.copy()
        m_cvss, m_cwe = then.cve_id.isin(late_cvss), then.cve_id.isin(late_cwe)
        then.loc[m_cvss, ["cvss_score"] + CVSS_METRICS] = np.nan
        then.loc[m_cwe, "cwe"] = np.nan
        y = now.y.to_numpy()
        changed = (m_cvss | m_cwe).to_numpy()
        for fam, m in bundle["models"].items():
            before = m.predict_proba(bundle_X(now, bundle))[:, 1]
            after = m.predict_proba(bundle_X(then, bundle))[:, 1]
            lo, hi = paired_change(y, before, after)
            rows.append({"split": split, "model": bundle["names"][fam],
                         "late_cvss_blanked": int(m_cvss.sum()), "late_cwe_blanked": int(m_cwe.sum()),
                         "exploited_changed": int((changed & (y == 1)).sum()),
                         "pr_auc_today": average_precision_score(y, before),
                         "pr_auc_first_fields": average_precision_score(y, after),
                         "change_lo": lo, "change_hi": hi,
                         "R@5%_today": recall_at(y, before, 0.05), "R@5%_first_fields": recall_at(y, after, 0.05)})
    return pd.DataFrame(rows)


def calib_row(split: str, scores: str, y, p) -> dict:
    """Expected (sum of probabilities) vs observed exploited CVEs: all, riskiest tenth, other nine tenths."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")
    top, rest = order[: len(p) // 10], order[len(p) // 10:]
    return {"split": split, "scores": scores, "brier": brier_score_loss(y, p), "pr_auc": average_precision_score(y, p),
            "mean_p": p.mean(), "base_rate": y.mean(),
            "expected_all": p.sum(), "observed_all": int(y.sum()),
            "expected_top10%": p[top].sum(), "observed_top10%": int(y[top].sum()),
            "expected_rest": p[rest].sum(), "observed_rest": int(y[rest].sum())}


def calibration(d, X) -> pd.DataFrame:
    """(1) VAL: what balanced class weights do to the probability scale. (2) TEST: the frozen models' scores,
    raw and after Platt / isotonic maps fitted on VAL only (no test label is used to fit anything)."""
    rows = []
    for weight in (None, "balanced"):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=CHOSEN_C, max_iter=5000, class_weight=weight))
        m.fit(X["train"], d["train"].y)
        rows.append(calib_row("val", f"logreg C={CHOSEN_C}, class_weight={weight or 'none'}",
                              d["val"].y, m.predict_proba(X["val"])[:, 1]))
    rows.append(calib_row("test", "constant: train base rate", d["test"].y,
                          np.full(len(d["test"]), d["train"].y.mean())))
    bundle = load_bundle()

    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))[:, None]

    for fam, m in bundle["models"].items():
        pv = m.predict_proba(bundle_X(d["val"], bundle))[:, 1]
        pt = m.predict_proba(bundle_X(d["test"], bundle))[:, 1]
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(pv), d["val"].y)
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(pv, d["val"].y)
        name = bundle["names"][fam]
        for how, p in (("raw", pt), ("Platt, fit on val", platt.predict_proba(logit(pt))[:, 1]),
                       ("isotonic, fit on val", iso.predict(pt))):
            rows.append(calib_row("test", f"{name}: {how}", d["test"].y, p))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["lr", "hgb", "ablation", "knn", "slices", "labels", "fields", "calib"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    X = build_X(d)
    jobs = {"lr": ("lr_sweep", lambda: lr_sweep(d, X)), "hgb": ("hgb_sweep", lambda: hgb_sweep(d, X)),
            "ablation": ("ablation", lambda: ablation(d, X)), "knn": ("knn_k", knn_k),
            "slices": ("test_slices", lambda: slices(d)),
            "labels": ("label_timing", lambda: label_timing(d, X)), "fields": ("field_timing", lambda: field_timing(d)),
            "calib": ("calibration", lambda: calibration(d, X))}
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
