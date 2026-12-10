"""Train exploitation models on 2021-11..2023, choose on 2024 (val), check once on 2025 (test).

  python src/model.py                    fit every candidate, print the val table, save the chosen models
  python src/model.py --test             ONE-TIME held-out check on 2025 (refuses to rerun without --again)
  python src/model.py --cve CVE-2024-…   score CVEs: probability, rank vs 2024, reasons, nearest neighbors
                                         (add --html to also save reports/cves/<CVE>.html)

Inputs: data.nosync/processed/{train,val,test}.parquet (label.py) + text_knn.parquet (text_features.py).
Outputs: reports/val_results.csv, reports/figures/val_{recall,pr}_curve.png, data.nosync/models/model.joblib,
         data.nosync/processed/val_scores.parquet; with --test, reports/test_results.csv + three test figures.
"""
import argparse

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_dataset import PROCESSED, ROOT, at_publication
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from label import SPLITS

BUDGETS = (0.01, 0.05, 0.10)
MODELS = ROOT / "data.nosync" / "models"
REPORTS = ROOT / "reports"
C_GRID = (0.001, 0.003, 0.01, 0.1, 1.0)
HGB_GRID = [  # (leaves per tree, number of trees); learning rate 0.03 and >= 20 CVEs per leaf throughout
    {"max_leaf_nodes": 7, "max_iter": 100},
    {"max_leaf_nodes": 7, "max_iter": 300},
    {"max_leaf_nodes": 31, "max_iter": 100},
    {"max_leaf_nodes": 31, "max_iter": 300},
]
CVSS_METRICS = ["cvss_attack_vector", "cvss_attack_complexity", "cvss_privileges_required",
                "cvss_user_interaction", "cvss_scope", "cvss_confidentiality",
                "cvss_integrity", "cvss_availability"]
KNN_COLS = ["knn_score", "knn_any_yes", "knn_top_sim", "knn_yes_sim", "n_neighbors"]
TOP_N = {"cwe": 25, "source": 30}
EXPLOITED = (r"exploited in the wild|actively exploited|being exploited|has been exploited"
             r"|may have been exploited|under active exploitation|aware of (?:a )?reports?"
             r"|limited,? targeted attack")

def knn_features() -> pd.DataFrame:
    """Text k-NN columns per CVE, from text_knn.parquet (made by text_features.py)."""
    knn = pd.read_parquet(PROCESSED / "text_knn.parquet")
    sims = knn.neighbor_sims.map(np.asarray)
    votes = knn.neighbor_votes.map(np.asarray)
    return pd.DataFrame({
        "cve_id":       knn.cve_id,
        "knn_score":    knn.knn_score,
        "knn_any_yes":  (knn.knn_score > 0).astype(int),
        "knn_top_sim":  sims.map(lambda s: s[0] if len(s) else 0.0),
        "knn_yes_sim":  [s[v].max() if v.any() else 0.0 for s, v in zip(sims, votes)],
        "n_neighbors":  knn.n_neighbors,
    })


def load() -> dict[str, pd.DataFrame]:
    """{split: table}: what the CNA filed at publication + the text k-NN columns + the label."""
    knn = knn_features()
    out = {}
    for name in SPLITS:
        df = at_publication(pd.read_parquet(PROCESSED / f"{name}.parquet"))
        merged = df.merge(knn, on="cve_id", how="left", validate="one_to_one")
        assert len(merged) == len(df), f"{name}: join changed the row count"
        assert merged.knn_score.notna().all(), f"{name}: CVEs missing from text_knn.parquet (rerun the text step)"
        out[name] = merged
    return out

def fit_vocab(train: pd.DataFrame) -> dict[str, list[str]]:
    """The most common CWEs and CNAs in TRAIN only; everything else becomes "other"."""
    return {col: train[col].value_counts().index[:n].tolist() for col, n in TOP_N.items()}


def features(df: pd.DataFrame, vocab: dict[str, list[str]]) -> pd.DataFrame:
    """Model inputs, built from an allow-list. Same columns, same order, for every split."""
    X = pd.DataFrame(index=df.index)

    # CVSS as the CNA filed it: the score, a missing flag, and the 8 metrics one-hot
    X["cvss_score"] = df.cvss_score.fillna(-1)
    X["cvss_missing"] = df.cvss_score.isna().astype(int)
    for col in CVSS_METRICS:
        X = X.join(pd.get_dummies(df[col].fillna("MISSING"), prefix=col, dtype=int))

    # CWE and CNA: top-N from train, rest "other", none "missing"
    for col, keep in vocab.items():
        grouped = df[col].fillna("missing")
        grouped = grouped.where(grouped.isin(keep + ["missing"]), "other")
        grouped = pd.Categorical(grouped, categories=keep + ["other", "missing"])
        X = X.join(pd.get_dummies(pd.Series(grouped, index=df.index), prefix=col, dtype=int))

    # Description: length, and whether the vendor already says it's being exploited
    X["desc_words"] = np.log1p(df.description.str.split().str.len())
    X["says_exploited"] = df.description.str.contains(EXPLOITED, case=False).astype(int)

    # Text k-NN (step 1)
    X[KNN_COLS] = df[KNN_COLS]
    return X


def build_X(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Feature tables for every split, with exactly train's columns."""
    vocab = fit_vocab(data["train"])
    X = {name: features(df, vocab) for name, df in data.items()}
    cols = X["train"].columns
    return {name: x.reindex(columns=cols, fill_value=0) for name, x in X.items()}

def recall_at(y: np.ndarray, score: np.ndarray, frac: float, seed: int = 0) -> float:
    """Share of exploited CVEs caught if you patch only the top `frac` by score (ties broken at random)."""
    tiebreak = np.random.default_rng(seed).random(len(score))
    order = np.lexsort((tiebreak, -score))          # sort by score high→low, then by the random key
    top = order[: int(round(frac * len(score)))]
    return y[top].sum() / y.sum()


def evaluate(name: str, y, score) -> dict:
    """One row of the results table."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    row = {"model": name, "pr_auc": average_precision_score(y, score)}
    for frac in BUDGETS:
        row[f"R@{frac:.0%}"] = recall_at(y, score, frac)
    return row


def cna_prior(train: pd.DataFrame, df: pd.DataFrame, alpha: float = 20.0) -> pd.Series:
    """Each CNA's exploitation rate in train, pulled toward the overall rate when the CNA is small."""
    base = train.y.mean()
    counts = train.groupby("source").y.agg(["sum", "count"])
    rate = (counts["sum"] + alpha * base) / (counts["count"] + alpha)
    return df.source.map(rate).fillna(base)


def baselines(data: dict[str, pd.DataFrame], split: str = "val") -> dict[str, pd.Series]:
    """Scores from simple rules: what the models have to beat."""
    df = data[split]
    cvss = df.cvss_score.fillna(-1)                 # no CNA score → bottom of the list
    return {
        "random":             pd.Series(np.random.default_rng(0).random(len(df)), index=df.index),
        "rule_A (CVSS >= 9)": (cvss >= 9).astype(float),
        "rule_B (CVSS rank)": cvss,
        "cna_prior":          cna_prior(data["train"], df),
        "knn_score":          df.knn_score,
    }


def fit_logreg(X: pd.DataFrame, y: pd.Series, C: float):
    """Standardize every column, then L2-regularized logistic regression."""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    return model.fit(X, y)


def fit_hgb(X: pd.DataFrame, y: pd.Series, max_leaf_nodes: int, max_iter: int):
    """Gradient-boosted trees: each new small tree fixes the mistakes of the ones before it."""
    model = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_leaf_nodes=max_leaf_nodes,
        max_iter=max_iter,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,      # its built-in check uses a random split; we tune on val (2024) instead
        random_state=0,
    )
    return model.fit(X, y)


def top_weights(model, columns, n: int = 8) -> pd.Series:
    """The largest coefficients (per standard deviation of each feature)."""
    w = pd.Series(model[-1].coef_[0], index=columns)
    return w.reindex(w.abs().sort_values(ascending=False).index)[:n]


# ---------------------------------------------------------------- choose on val (2024)

def select(data: dict[str, pd.DataFrame], X: dict[str, pd.DataFrame]):
    """Fit every candidate on train, score it on val. Returns the table, the val scores, and the best model per family."""
    y_tr, y_val = data["train"].y, data["val"].y
    candidates = [(f"logreg C={C}", lambda C=C: fit_logreg(X["train"], y_tr, C)) for C in C_GRID]
    candidates += [(f"hgb leaves={p['max_leaf_nodes']} trees={p['max_iter']}",
                    lambda p=p: fit_hgb(X["train"], y_tr, **p)) for p in HGB_GRID]

    scores = baselines(data)                          # name → val score, for every row of the table
    rows = [evaluate(name, y_val, score) for name, score in scores.items()]
    best = {}                                         # model family → (row, fitted model)
    for name, fit in candidates:
        model = fit()
        p_tr, p_val = model.predict_proba(X["train"])[:, 1], model.predict_proba(X["val"])[:, 1]
        row = evaluate(name, y_val, p_val)
        row["train_pr_auc"] = average_precision_score(y_tr, p_tr)
        rows.append(row)
        scores[name] = pd.Series(p_val, index=data["val"].index)
        family = name.split()[0]
        if family not in best or row["pr_auc"] > best[family][0]["pr_auc"]:
            best[family] = (row, model)
    return pd.DataFrame(rows).set_index("model"), scores, best


def plot_recall_curve(y: pd.Series, scores: dict[str, pd.Series], names: list[str], title: str, path) -> None:
    """Share of exploited CVEs caught vs. share of CVEs patched, for a few of the scorers."""
    budgets = np.linspace(0.005, 0.20, 40)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name in names:
        s = np.asarray(scores[name], dtype=float)
        ax.plot(budgets * 100, [recall_at(np.asarray(y), s, b) for b in budgets], label=name)
    ax.set(xlabel="CVEs patched (% of the year, ranked by score)", ylabel="exploited CVEs caught (recall)",
           title=title, ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pr_curve(y: pd.Series, scores: dict[str, pd.Series], names: list[str], title: str, path) -> None:
    """Precision vs. recall. Drawn as steps, because PR-AUC (average precision) is the area under the steps.

    scikit-learn adds a (recall 0, precision 1) end point that no threshold reaches; the first real
    threshold's precision is carried to recall 0 instead, which is what the steps of PR-AUC do. Log
    precision axis: at a 0.4% base rate most of the differences would be squeezed flat on a linear one.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name in names:
        p, r, _ = precision_recall_curve(y, np.asarray(scores[name], dtype=float))
        ap = average_precision_score(y, scores[name])
        p[-1] = p[-2]
        ax.plot(r, p, drawstyle="steps-post", lw=1.2, label=f"{name} (PR-AUC {ap:.3f})")
    ax.axhline(np.mean(y), ls=":", c="gray", label=f"base rate ({np.mean(y):.4f})")
    ax.set(xlabel="recall (share of exploited CVEs caught)", ylabel="precision (share flagged that are exploited)",
           title=title, xlim=(0, 1), ylim=(0.002, 1), yscale="log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save(data, X, table, scores, best) -> str:
    """Write the val table, val scores, the recall figure, and the chosen models."""
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(REPORTS / "val_results.csv")

    chosen = max(best, key=lambda fam: best[fam][0]["pr_auc"])          # stopping rule: best val PR-AUC
    lr_name, hgb_name = best["logreg"][0]["model"], best["hgb"][0]["model"]
    pd.DataFrame({
        "cve_id": data["val"].cve_id,
        "y": data["val"].y,
        "p_logreg": scores[lr_name],
        "p_hgb": scores[hgb_name],
    }).to_parquet(PROCESSED / "val_scores.parquet", index=False)

    joblib.dump({
        "chosen": chosen,
        "models": {fam: model for fam, (_, model) in best.items()},
        "names": {fam: row["model"] for fam, (row, _) in best.items()},
        "vocab": fit_vocab(data["train"]),
        "columns": X["train"].columns.tolist(),
        "trained_on": "train (published 2021-11-03 .. 2023)",
    }, MODELS / "model.joblib")

    plot_recall_curve(data["val"].y, scores,
                      ["random", "rule_A (CVSS >= 9)", "cna_prior", "knn_score", lr_name, hgb_name],
                      "Val (2024): who catches the exploited CVEs first?",
                      REPORTS / "figures" / "val_recall_curve.png")
    plot_pr_curve(data["val"].y, scores, ["rule_A (CVSS >= 9)", "cna_prior", "knn_score", lr_name, hgb_name],
                  "Val (2024): precision-recall", REPORTS / "figures" / "val_pr_curve.png")
    return chosen


def load_bundle() -> dict:
    path = MODELS / "model.joblib"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python src/model.py` first")
    return joblib.load(path)


def bundle_X(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Encode any CVE table exactly like train was encoded (train's vocab, train's columns)."""
    return features(df, bundle["vocab"]).reindex(columns=bundle["columns"], fill_value=0)


# ---------------------------------------------------------------- check once on test (2025)

def bootstrap_ci(y, score, n_boot: int = 1000, seed: int = 0) -> dict:
    """95% intervals for PR-AUC and recall@5%, resampling CVEs with replacement."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)
    pr, r5 = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        pr.append(average_precision_score(y[i], score[i]))
        r5.append(recall_at(y[i], score[i], 0.05))
    lo, hi = np.percentile(pr, [2.5, 97.5])
    lo5, hi5 = np.percentile(r5, [2.5, 97.5])
    return {"pr_auc_lo": lo, "pr_auc_hi": hi, "R@5%_lo": lo5, "R@5%_hi": hi5}


def plot_calibration(y, p, title: str, path, bins: int = 10) -> None:
    """Predicted vs. observed exploitation rate, CVEs grouped into equal-size bins by predicted probability."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df.p.rank(method="first"), bins, labels=False)
    g = df.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"))
    g = g * 100                                         # percent
    top = max(g.predicted.max(), g.observed.max()) * 1.1
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, top], [0, top], ls="--", c="gray", lw=1, label="perfect calibration")
    ax.plot(g.predicted, g.observed, "o-", label=f"chosen model, {bins} bins")
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="predicted exploitation rate (%)",
           ylabel="observed exploitation rate (%)", title=title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def test_report(data: dict[str, pd.DataFrame], split: str = "test") -> pd.DataFrame:
    """Score the saved (train-only) models and the baselines on `split`, with bootstrap intervals."""
    bundle = load_bundle()
    df = data[split]
    X_s = bundle_X(df, bundle)
    scores = baselines(data, split)
    for fam, model in bundle["models"].items():
        scores[bundle["names"][fam]] = pd.Series(model.predict_proba(X_s)[:, 1], index=df.index)

    rows = []
    for name, s in scores.items():
        row = evaluate(name, df.y, s)
        if name != "random":
            row.update(bootstrap_ci(df.y, s))
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model")
    table["brier"] = np.nan
    for fam in bundle["models"]:
        name = bundle["names"][fam]
        table.loc[name, "brier"] = np.mean((scores[name] - df.y) ** 2)

    chosen = bundle["names"][bundle["chosen"]]
    plot_recall_curve(df.y, scores,
                      ["random", "rule_A (CVSS >= 9)", "cna_prior", "knn_score",
                       bundle["names"]["logreg"], bundle["names"]["hgb"]],
                      f"{split.capitalize()}: who catches the exploited CVEs first?",
                      REPORTS / "figures" / f"{split}_recall_curve.png")
    plot_pr_curve(df.y, scores, ["rule_A (CVSS >= 9)", "cna_prior", "knn_score",
                                 bundle["names"]["logreg"], bundle["names"]["hgb"]],
                  f"{split.capitalize()}: precision-recall", REPORTS / "figures" / f"{split}_pr_curve.png")
    plot_calibration(df.y, scores[chosen], f"{split.capitalize()}: calibration of {chosen}",
                     REPORTS / "figures" / f"{split}_calibration.png")
    return table


# ---------------------------------------------------------------- score individual CVEs

FEATURE_MEANING = {
    "says_exploited": "description says it's being exploited",
    "knn_score":      "share of similar earlier CVEs already in KEV",
    "knn_any_yes":    "at least one similar earlier CVE in KEV",
    "knn_yes_sim":    "similarity of the closest KEV look-alike",
    "knn_top_sim":    "similarity of the closest look-alike",
    "n_neighbors":    "look-alikes that voted",
    "desc_words":     "description length (words)",
    "cvss_score":     "CNA's CVSS score (-1 = none)",
    "cvss_missing":   "CNA gave no CVSS",
}


def feature_text(col: str, value: float) -> tuple[str, str]:
    """Plain-English name and display value for one model column."""
    if col == "desc_words":
        return FEATURE_MEANING[col], f"{np.expm1(value):.0f}"
    if col in FEATURE_MEANING:
        return FEATURE_MEANING[col], f"{value:.3g}"
    for prefix in CVSS_METRICS + list(TOP_N):                # one-hot columns: "<prefix>_<category>"
        if col.startswith(prefix + "_"):
            return f"{prefix.removeprefix('cvss_').replace('_', ' ')} = {col[len(prefix) + 1:]}", \
                   "yes" if value else "no"
    return "", f"{value:.3g}"


def explain_cves(data: dict[str, pd.DataFrame], cve_ids: list[str], n_reasons: int = 4,
                 html: bool = False) -> None:
    """Probability from the chosen model, rank against 2024, logistic-regression reasons, then the k-NN neighbors."""
    from rich import box
    from rich.console import Console, Group
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table
    from text_features import load_neighbors, neighbor_table, save_html

    console = Console(highlight=False)
    bundle = load_bundle()
    chosen_model = bundle["models"][bundle["chosen"]]
    lr = bundle["models"]["logreg"]
    scaler, logit = lr[0], lr[-1]
    val_p = np.sort(pd.read_parquet(PROCESSED / "val_scores.parquet")[f"p_{bundle['chosen']}"].to_numpy())
    base = data["val"].y.mean()
    every = pd.concat(data.values()).set_index("cve_id")
    cve_ids = [c.upper() for c in cve_ids]
    neighbors = load_neighbors(cve_ids)

    for cve_id in cve_ids:
        if cve_id not in every.index:
            console.print(f"[yellow]{cve_id}[/]: not in train/val/test "
                          "(published outside 2021-11-03..2025, or not labelable yet)\n")
            continue
        row = every.loc[[cve_id]]
        split = row.split.iloc[0]
        x = bundle_X(row.reset_index(), bundle)
        p = chosen_model.predict_proba(x)[0, 1]
        n_higher = len(val_p) - np.searchsorted(val_p, p, side="right")   # 2024 CVEs that scored higher
        top = 100 * (n_higher + 1) / len(val_p)
        label = "[dim]hidden (test)[/]" if split == "test" else ("[bold red]1 (in KEV)[/]" if row.y.iloc[0] else "0")

        # each feature's push on the log-odds = weight × (value − train mean) / train std
        contrib = pd.Series(logit.coef_[0] * scaler.transform(x)[0], index=x.columns)
        contrib = contrib[contrib.abs() > 1e-9].sort_values(key=abs, ascending=False)[:n_reasons]

        # score block
        color = "red" if top <= 1 else "yellow" if top <= 5 else "cyan" if top <= 10 else "green"
        budget = next((f"inside the top-{b:.0%} review budget" for b in BUDGETS if top <= 100 * b),
                      "outside the 10% budget")
        bar = "█" * round(30 * p) + "[dim]" + "·" * (30 - round(30 * p)) + "[/]"
        summary = Table.grid(padding=(0, 2))
        summary.add_column(style="bold", no_wrap=True)
        summary.add_column()
        summary.add_row("P(exploited within 365 d)", f"[bold {color}]{p:6.2%}[/]  {bar}")
        summary.add_row("rank vs 2024 (val)", f"[{color}]top {top:.2g}%[/]: {n_higher:,} of {len(val_p):,} "
                                              f"scored higher, {budget}")
        summary.add_row("vs base rate", f"{p / base:,.0f}× the 2024 rate of {base:.2%}")
        summary.add_row("model", bundle["names"][bundle["chosen"]])

        # reasons block
        why = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False, header_style="bold")
        why.add_column("", no_wrap=True)
        why.add_column("feature", no_wrap=True)
        why.add_column("meaning", style="dim")
        why.add_column("value", justify="right", no_wrap=True)
        why.add_column("log-odds", justify="right", no_wrap=True)
        why.add_column("odds", justify="right", no_wrap=True)
        for feat, c in contrib.items():
            meaning, value = feature_text(feat, x[feat].iloc[0])
            tone = "red" if c > 0 else "green"
            why.add_row(f"[{tone}]{'▲' if c > 0 else '▼'}[/]", feat, meaning, value,
                        f"[{tone}]{c:+.2f}[/]", f"×{np.exp(c):,.0f}" if c > np.log(10) else f"×{np.exp(c):.2g}")

        parts = [summary, "", "[bold]Why[/] [dim](biggest pushes in the logistic regression)[/]", why]
        if cve_id in neighbors:
            q = neighbors[cve_id]["knn"]
            parts += ["", f"[bold]Nearest earlier CVEs[/] [dim](knn_score {q.knn_score:.3f}; "
                          "a YES vote = already in KEV when this CVE was published)[/]",
                      neighbor_table(neighbors[cve_id]["neighbors"])]
        title = (f"[bold]{cve_id}[/]  \\[{split}]  published {row.published.iloc[0]:%Y-%m-%d}  y {label}")
        panel = Panel(Group(f"[dim]{escape(row.description.iloc[0])}[/]", "", *parts),
                      title=title, title_align="left", border_style=color)
        console.print(panel)
        if html:
            console.print(f"[dim]saved {save_html(panel, cve_id).relative_to(ROOT)}[/]", soft_wrap=True)
        console.print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true", help="one-time held-out evaluation on 2025")
    parser.add_argument("--again", action="store_true", help="allow --test to run even if test results exist")
    parser.add_argument("--cve", nargs="+", metavar="CVE_ID", help="score and explain these CVEs")
    parser.add_argument("--html", action="store_true", help="with --cve: also save reports/cves/<CVE>.html")
    args = parser.parse_args()

    data = load()
    if args.cve:
        explain_cves(data, args.cve, html=args.html)
        return

    if args.test:
        out = REPORTS / "test_results.csv"
        if out.exists() and not args.again:
            raise SystemExit(f"{out} already exists: the test year is checked once. Use --again only on purpose.")
        table = test_report(data, "test")
        table.round(4).to_csv(out)
        y = data["test"].y
        print(f"test: {len(y):,} CVEs, {int(y.sum())} exploited ({y.mean():.2%})   models trained on train only")
        print(table.round(3).to_string())
        print(f"\nsaved: {out}, {REPORTS / 'figures'}/test_recall_curve.png, test_pr_curve.png, test_calibration.png")
        return

    X = build_X(data)
    table, scores, best = select(data, X)
    chosen = save(data, X, table, scores, best)
    y_val = data["val"].y
    print(f"val: {len(y_val):,} CVEs, {int(y_val.sum())} exploited ({y_val.mean():.2%})")
    print(table.round(3).to_string())
    print(f"\nchosen: {best[chosen][0]['model']} (val PR-AUC {best[chosen][0]['pr_auc']:.3f})")
    print(f"largest weights, {best['logreg'][0]['model']}:")
    print(top_weights(best["logreg"][1], X["train"].columns).round(2).to_string())
    print(f"\nsaved: {REPORTS / 'val_results.csv'}, {REPORTS / 'figures'}/val_recall_curve.png, val_pr_curve.png, "
          f"{PROCESSED / 'val_scores.parquet'}, {MODELS / 'model.joblib'}")


if __name__ == "__main__":
    main()
