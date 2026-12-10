"""Were the features really public at publication? Checks them against NVD's change history.

    python src/leakage_check.py --fetch     # download the change histories (about 100 minutes, resumable)
    python src/leakage_check.py             # analyze them (about 20 minutes: the k-NN is rebuilt twice)

NVD feeds hold each record's CURRENT text. A vendor can add "may have been exploited" after exploitation is
found, or a CNA can add its CVSS score late; either would leak the label. NVD's history API says what changed
and when, so the first published version can be rebuilt.

Cohort: every CVE flagged by says_exploited, every exploited CVE, and a random control group of other CVEs
(CONTROL per split). Nothing is tuned here: the main check scores the saved models, and the secondary
check refits only the settings model.py already chose.

Writes reports/leakage_audit.csv (one row per cohort CVE), leakage_frozen.csv (main), leakage_refit.csv.
"""
import argparse
import json
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

from build_dataset import ROOT
from model import (EXPLOITED, KNN_COLS, REPORTS, build_X, bundle_X, evaluate, fit_hgb, fit_logreg, load,
                   load_bundle, recall_at)

API = "https://services.nvd.nist.gov/rest/json/cvehistory/2.0?cveId="
CACHE = ROOT / "data.nosync" / "raw" / "cvehistory.jsonl"      # one line per CVE
CONTROL = 100                                                  # control CVEs per split
PAUSE = 6.2                                                    # seconds; NVD allows 5 requests per 30 s
SEED = 374


def cohort(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """cve_id, split, group (flagged / exploited / control), in the order they are fetched."""
    parts = []
    for name, df in data.items():
        flagged = df.description.str.contains(EXPLOITED, case=False)
        rest = df[~flagged & (df.y == 0)]
        control = rest.sample(CONTROL, random_state=SEED)
        for group, ids in (("flagged", df[flagged]), ("exploited", df[~flagged & (df.y == 1)]), ("control", control)):
            parts.append(pd.DataFrame({"cve_id": ids.cve_id, "split": name, "group": group}))
    out = pd.concat(parts, ignore_index=True)
    order = {"flagged": 0, "exploited": 1, "control": 2}
    return out.sort_values("group", key=lambda g: g.map(order), kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- download

def read_cache() -> dict[str, list[dict]]:
    if not CACHE.exists():
        return {}
    with CACHE.open() as f:
        return {r["cve_id"]: r["changes"] for r in map(json.loads, f)}


def fetch_one(cve_id: str, tries: int = 6) -> list[dict]:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(API + cve_id, timeout=60) as r:
                body = json.load(r)
            assert body["totalResults"] == len(body["cveChanges"]), f"{cve_id}: history is paged"
            return [c["change"] for c in body["cveChanges"]]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as e:
            print(f"  {cve_id}: {e}; retry {attempt + 1}", flush=True)
            time.sleep(PAUSE * (attempt + 2))
    raise SystemExit(f"{cve_id}: gave up after {tries} tries. Rerun --fetch to resume.")


def fetch(ids: list[str]) -> None:
    done = read_cache()
    todo = [i for i in ids if i not in done]
    print(f"{len(done)} histories on disk, {len(todo)} to fetch (about {len(todo) * PAUSE / 60:.0f} min)", flush=True)
    with CACHE.open("a") as f:
        for n, cve_id in enumerate(todo, 1):
            f.write(json.dumps({"cve_id": cve_id, "changes": fetch_one(cve_id)}) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
            time.sleep(PAUSE)


# ---------------------------------------------------------------- what the record said at publication

def details(changes: list[dict], kind: str):
    """(event, detail) pairs for one kind of field, oldest first."""
    for e in sorted(changes, key=lambda e: e["created"]):
        for d in e.get("details", []):
            if d["type"].startswith(kind):
                yield e, d


def first_description(changes: list[dict], current: str) -> str:
    """The earliest description on record; the current one if it never changed."""
    for _, d in details(changes, "Description"):
        return d["newValue"] if d["action"] == "Added" else d["oldValue"]
    return current


def wording_added(changes: list[dict]) -> pd.Timestamp:
    """When the description first said "exploited" in an edit (NaT if no edit did)."""
    for e, d in details(changes, "Description"):
        if pd.Series([d.get("newValue", "")]).str.contains(EXPLOITED, case=False).iloc[0]:
            return pd.Timestamp(e["created"])
    return pd.NaT


def late_cna_value(changes: list[dict], kind: str, source: str, published: pd.Timestamp) -> bool:
    """True if the CNA's own `kind` value first shows up in an edit more than a day after publication.

    An edit that removes and re-adds the field is a correction, not a first value.
    """
    for e, d in details(changes, kind):
        if e.get("sourceIdentifier") != source:
            continue
        redo = any(x["type"].startswith(kind) and x["action"] == "Removed" for x in e["details"])
        late = pd.Timestamp(e["created"]) > published + pd.Timedelta(days=1)
        return bool(d["action"] == "Added" and not redo and late)
    return False


def audit(data: dict[str, pd.DataFrame], who: pd.DataFrame, history: dict[str, list[dict]]) -> pd.DataFrame:
    """One row per cohort CVE: first vs current text, and whether CNA values came late."""
    every = pd.concat(data.values()).set_index("cve_id")
    rows = []
    for r in who.itertuples():
        me, ch = every.loc[r.cve_id], history[r.cve_id]
        first = first_description(ch, me.description)
        rows.append({
            "cve_id": r.cve_id, "split": r.split, "group": r.group, "y": int(me.y),
            "published": me.published, "kev_date": pd.to_datetime(me.kev_date),
            "first_description": first, "edited": first != me.description,
            "wording_added": wording_added(ch),
            "has_cvss": pd.notna(me.cvss_score), "has_cwe": pd.notna(me.cwe),
            "late_cvss": pd.notna(me.cvss_score) and late_cna_value(ch, "CVSS V3", me.source, me.published),
            "late_cwe": pd.notna(me.cwe) and late_cna_value(ch, "CWE", me.source, me.published),
        })
    out = pd.DataFrame(rows)
    out["says_now"] = every.loc[out.cve_id, "description"].str.contains(EXPLOITED, case=False).to_numpy()
    out["says_first"] = out.first_description.str.contains(EXPLOITED, case=False)
    # how different the first text is, in the model's own TF-IDF space (1 = same words)
    from text_features import fit_vectorizer, normalize
    vec = fit_vectorizer(normalize(data["train"].description))
    now = every.loc[out.cve_id, "description"].reset_index(drop=True)
    out["cosine"] = np.asarray(vec.transform(normalize(out.first_description))
                               .multiply(vec.transform(normalize(now))).sum(1)).ravel()
    out["rewritten"] = out.cosine < 0.8
    return out


def report(a: pd.DataFrame) -> None:
    print("\n=== says_exploited wording: in the first published description? ===")
    f = a[a.says_now | a.says_first].assign(
        kind=lambda d: np.select([d.says_now & d.says_first, d.says_now], ["from the start", "added later"], "removed later"))
    print(f.groupby(["kind", "split", "y"]).size().unstack(fill_value=0).to_string())
    late = f[f.kind == "added later"]
    if len(late):
        lag = (late.wording_added - late.published).dt.days
        vs = np.select([late.kev_date.isna(), late.wording_added.dt.normalize() > late.kev_date],
                       ["never in KEV", "after the KEV listing"], "on or before the KEV listing")
        print(late.assign(days_after_publication=lag, when=vs)
              [["cve_id", "split", "y", "days_after_publication", "when"]].to_string(index=False))
    print("\n=== records changed after publication (descriptions, late CNA values) ===")
    g = a.groupby(a.y.map({1: "exploited", 0: "not exploited"}) + " / " + a.group)
    print(pd.DataFrame({
        "n": g.size(),
        "description edited": g.edited.mean(),
        "rewritten (TF-IDF cosine < 0.8)": g.rewritten.mean(),
        "CNA CVSS added late": g.late_cvss.sum() / g.has_cvss.sum(),
        "CNA CWE added late": g.late_cwe.sum() / g.has_cwe.sum(),
    }).round(3).to_string())


# ---------------------------------------------------------------- does it matter? refit with the first text

def restored_knn(data: dict[str, pd.DataFrame], first: pd.Series) -> pd.DataFrame:
    """The k-NN columns of model.knn_features(), recomputed with the first descriptions."""
    from text_features import fit_vectorizer, knn_score, normalize
    pool = pd.concat([df[["cve_id", "split", "published", "description", "kev_date"]] for df in data.values()],
                     ignore_index=True)
    pool["description"] = pool.cve_id.map(first).fillna(pool.description)
    text = normalize(pool.description)
    X = fit_vectorizer(text[pool.split == "train"]).transform(text)
    kev = pd.to_datetime(pool.kev_date).to_numpy().astype("datetime64[D]")
    day = pool.published.to_numpy().astype("datetime64[D]")
    score, used, rows, sims = knn_score(X, pool.published.to_numpy(), kev, 10)
    votes = [kev[r] < day[i] for i, r in enumerate(rows)]
    return pd.DataFrame({
        "cve_id": pool.cve_id, "knn_score": score, "knn_any_yes": (score > 0).astype(int),
        "knn_top_sim": [round(s[0], 4) if len(s) else 0.0 for s in sims],
        "knn_yes_sim": [round(s[v].max(), 4) if v.any() else 0.0 for s, v in zip(sims, votes)],
        "n_neighbors": used,
    })


def paired_change(y: np.ndarray, before: np.ndarray, after: np.ndarray, n_boot: int = 500) -> tuple[float, float]:
    """95% bootstrap interval for PR-AUC(after) - PR-AUC(before), resampling the same CVEs for both."""
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        d.append(average_precision_score(y[i], after[i]) - average_precision_score(y[i], before[i]))
    return tuple(np.percentile(d, [2.5, 97.5]))


def with_first_text(data: dict[str, pd.DataFrame], first: pd.Series, knn: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Each split with the first descriptions of the cohort CVEs and the k-NN columns recomputed from them."""
    return {n: df.drop(columns=KNN_COLS).assign(description=df.cve_id.map(first).fillna(df.description))
            .merge(knn, on="cve_id", how="left", validate="one_to_one") for n, df in data.items()}


def frozen(data: dict[str, pd.DataFrame], restored: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """MAIN CHECK: the saved models, unchanged, score every CVE as first published instead of as filed today.

    Every exploited CVE gets its first text, so a label-driven edit can't help it. Most non-exploited CVEs keep
    today's text (their histories weren't downloaded); the control group shows they are rarely rewritten.
    """
    bundle = load_bundle()
    rows = []
    for split in ("val", "test"):
        now, then = data[split], restored[split]
        y = now.y.to_numpy()
        scores = {bundle["names"][f]: (m.predict_proba(bundle_X(now, bundle))[:, 1],
                                       m.predict_proba(bundle_X(then, bundle))[:, 1]) for f, m in bundle["models"].items()}
        scores["knn_score"] = (now.knn_score.to_numpy(), then.knn_score.to_numpy())
        for name, (before, after) in scores.items():
            lo, hi = paired_change(y, before, after)
            rows.append({"split": split, "model": name,
                         "pr_auc_today": average_precision_score(y, before), "pr_auc_first": average_precision_score(y, after),
                         "change_lo": lo, "change_hi": hi,
                         "R@5%_today": recall_at(y, before, 0.05), "R@5%_first": recall_at(y, after, 0.05)})
    return pd.DataFrame(rows)


def sensitivity(data: dict[str, pd.DataFrame], a: pd.DataFrame) -> pd.DataFrame:
    """SECONDARY: refit the two chosen settings on four versions of the features. No setting is chosen here.

    Caveat: training on first text for the cohort but today's text for everyone else is lopsided. Some edits
    are mass clean-ups (Microsoft deleted "This CVE ID is unique from ..." from every description), so in
    training, exploited CVEs look old-fashioned next to their siblings. Read frozen() first.
    """
    first = a.set_index("cve_id").first_description
    said = a.set_index("cve_id").says_first.astype(int)

    def says(df, x):                                # says_exploited as the first description had it
        return df.cve_id.map(said).fillna(x.says_exploited).astype(int).to_numpy()

    X = build_X(data)
    flag = {n: x.assign(says_exploited=says(data[n], x)) for n, x in X.items()}
    drop = {n: x.drop(columns="says_exploited") for n, x in X.items()}
    text_data = with_first_text(data, first, restored_knn(data, first))
    text = build_X(text_data)

    versions = {"current text (reported)": X, "first wording in says_exploited": flag,
                "first text everywhere (k-NN too)": text, "says_exploited dropped": drop}
    knn_scores = {"current text (reported)": data, "first text everywhere (k-NN too)": text_data}
    y = {n: df.y for n, df in data.items()}
    rows, scores = [], {}
    for version, x in versions.items():
        fitted = {"logreg C=0.003": fit_logreg(x["train"], y["train"], 0.003),
                  "hgb leaves=7 trees=100": fit_hgb(x["train"], y["train"], max_leaf_nodes=7, max_iter=100)}
        for split in ("val", "test"):
            s = {m: model.predict_proba(x[split])[:, 1] for m, model in fitted.items()}
            if version in knn_scores:
                s["knn_score"] = knn_scores[version][split].knn_score.to_numpy()
            for m, p in s.items():
                scores[split, version, m] = p
                rows.append({"split": split, "version": version, **evaluate(m, y[split], p)})
    table = pd.DataFrame(rows)
    base = "current text (reported)"
    ci = {(sp, v, m): paired_change(y[sp].to_numpy(), scores[sp, base, m], p)
          for (sp, v, m), p in scores.items() if v != base}
    table["change_lo"] = [ci.get((r.split, r.version, r.model), (np.nan,) * 2)[0] for r in table.itertuples()]
    table["change_hi"] = [ci.get((r.split, r.version, r.model), (np.nan,) * 2)[1] for r in table.itertuples()]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fetch", action="store_true", help="download missing change histories, then stop")
    args = parser.parse_args()
    data = load()
    who = cohort(data)
    if args.fetch:
        fetch(who.cve_id.tolist())
        return
    history = read_cache()
    missing = [i for i in who.cve_id if i not in history]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(who)} histories missing: run with --fetch first")
    a = audit(data, who, history)
    report(a)
    first = a.set_index("cve_id").first_description
    main_check = frozen(data, with_first_text(data, first, restored_knn(data, first)))
    print("\n=== MAIN: saved models scoring the first published text (PR-AUC change: paired bootstrap 95%) ===")
    print(main_check.round(3).to_string(index=False))
    table = sensitivity(data, a)
    print("\n=== secondary: models refit at the already-chosen settings (PR-AUC change: paired bootstrap 95%) ===")
    print(table.round(3).to_string(index=False))
    a.drop(columns="first_description").to_csv(REPORTS / "leakage_audit.csv", index=False)
    main_check.round(4).to_csv(REPORTS / "leakage_frozen.csv", index=False)
    table.round(4).to_csv(REPORTS / "leakage_refit.csv", index=False)
    print(f"\nsaved reports/leakage_audit.csv, leakage_frozen.csv, leakage_refit.csv")


if __name__ == "__main__":
    main()
