# VulnTriagePredictor

Predict whether a newly published CVE will be **exploited in the wild** (added to CISA's
[Known Exploited Vulnerabilities](https://www.cisa.gov/known-exploited-vulnerabilities-catalog) catalog
within 365 days), aiming to use only information public **when the CVE is published**, and rank
vulnerabilities better than CVSS severity does. NVD feeds hold only the current text of each record, so
NVD-added CVSS, CWE and vendor values are removed, and descriptions were checked against NVD's change
history (see [Did edited descriptions inflate the results?](#did-edited-descriptions-inflate-the-results)).

Built as the CSC 374/674 (Machine Learning) course project: a supervised learning problem with a
1-in-250 positive rate, strict time-based evaluation, and a text-similarity feature learned from past
exploits.

## Results

Every model is trained on CVEs published 2021-11-03 – 2023 and tuned on 2024 (val). The final models were
evaluated on 2025 (test) after all choices were fixed. Test exposure, for the record: one early k-NN
test PR-AUC (0.057) was printed by accident during development, and later choices were made on val. After
the final run, test was analyzed further only to describe the results, and the leakage check below scored
it again with the frozen models and settings; nothing was changed because of either.

**Test (2025): 41,312 CVEs, 164 exploited within a year**

| Ranking method | PR-AUC (95% CI) | Exploited caught in top 1% | top 5% | top 10% |
|---|---|---|---|---|
| Random | 0.004 | 1.8% | 7.3% | 11.6% |
| Rule A: patch if CVSS ≥ 9 | 0.012 (0.008–0.017) | 8.5% | 31.7% | 34.8% |
| Rule B: rank by CVSS | 0.017 (0.012–0.025) | 10.4% | 32.9% | 40.9% |
| CNA prior (who filed it) | 0.022 (0.014–0.039) | 9.1% | 32.9% | 45.7% |
| Text k-NN alone | 0.071 (0.040–0.116) | 20.7% | 37.8% | 40.2% |
| Logistic regression | **0.140** (0.098–0.196) | 29.9% | **54.9%** | **72.0%** |
| **Gradient boosting (chosen on val)** | **0.138** (0.093–0.198) | 29.9% | 54.3% | 68.9% |

- **Severity is not risk.** Patching the top 5% by the model catches 54% of the CVEs that were exploited;
  the same effort spent on CVSS ≥ 9 catches 32%, and random order 7%. CVSS helps; it is just a much
  weaker signal. On PR-AUC the models are ~12× Rule A.
- **Combining signals beats any single one.** Both models roughly double text k-NN alone on PR-AUC
  (95% bootstrap gap: logistic regression +0.042 to +0.103, boosting +0.039 to +0.100). k-NN is sharp for the ~3% of CVEs that resemble an already-exploited
  one, then scores everything else 0; the models also use the CNA, CVSS vector, CWE and wording.
- **Boosting and logistic regression are statistically tied** (test gap −0.021 to +0.020). Boosting was
  chosen by the pre-set rule (best val PR-AUC); the linear model is not measurably worse and is easier to explain.
- **Probabilities are only partly calibrated.** The riskiest tenth is close (104 exploited predicted, 113
  observed), but the second-riskiest tenth is about 2× too high (23 vs 11), and the nine lower tenths
  together are too high (83 vs 51). Val shows the same pattern. Boosting's Brier score is 0.0037, against
  0.0040 for always predicting the base rate. Use the scores as a ranking.

| | |
|---|---|
| ![Test recall curve](reports/figures/test_recall_curve.png) | ![Test precision-recall](reports/figures/test_pr_curve.png) |
| ![Test calibration](reports/figures/test_calibration.png) | |

### Did edited descriptions inflate the results?

NVD records get edited after publication, and a vendor could add "may have been exploited" once exploitation
is found. `src/leakage_check.py` downloads NVD's change history for every exploited CVE, every CVE whose
description says it is being exploited, and 300 random others (973 CVEs), rebuilds each one's **first
published description**, and rescores the saved models with it. Nothing was refit or retuned.

| Test (2025), saved models | PR-AUC, text as of 2026 | PR-AUC, first published text | change, 95% CI | caught in top 5% |
|---|---|---|---|---|
| Logistic regression | 0.140 | 0.137 | −0.013 to +0.005 | 54.9% → 52.4% |
| Gradient boosting | 0.138 | 0.137 | −0.012 to +0.010 | 54.3% → 52.4% |
| Text k-NN alone | 0.071 | 0.073 | −0.007 to +0.013 | 37.8% → 38.4% |

- **The "being exploited" wording was almost always there from day one:** 141 of the 148 CVEs that have it
  today had it at publication. Of the 7 that gained it later, the 2 exploited ones gained it within a day,
  before their KEV listing. None gained it after CISA listed them.
- **Exploited CVEs are rewritten more often** (about 10% substantially rewritten vs 3% of random CVEs; TF-IDF
  cosine below 0.8), sometimes after exploitation was public. Scoring their original text instead costs 3–4
  of the 164 exploited test CVEs at the 5% budget, and no measurable PR-AUC.
- **Secondary check, refitting** at the chosen settings on first-published text: logistic regression is
  unchanged (test 0.137), but boosting falls to 0.107 (change −0.063 to −0.006). That refit is lopsided:
  only the 973 checked CVEs get their first text back, while Microsoft's bulk removal of "This CVE ID is
  unique from …" stays on every other Microsoft CVE, so exploited CVEs look unlike their siblings in training.
  It is a stress test, not a corrected score, but it suggests logistic regression is the more robust of the two.
- Removing `says_exploited` entirely costs real signal (test: logistic regression 0.098, boosting 0.116), so
  the feature carries real signal, and the check above finds no sign that it leaks.

Tables: [`reports/leakage_frozen.csv`](reports/leakage_frozen.csv) (above),
[`reports/leakage_refit.csv`](reports/leakage_refit.csv), and per-CVE
[`reports/leakage_audit.csv`](reports/leakage_audit.csv).

Val (2024) numbers, used for every modeling decision, are in [`reports/val_results.csv`](reports/val_results.csv)
and [`reports/figures/val_recall_curve.png`](reports/figures/val_recall_curve.png) /
[`val_pr_curve.png`](reports/figures/val_pr_curve.png). Val PR-AUC: Rule A
0.009, k-NN 0.104, logistic regression 0.157, boosting 0.169.

## Machine learning approach

| Stage | What | Why |
|---|---|---|
| Label | `y = 1` if the CVE entered CISA KEV within 365 days of NVD publication | KEV is the public record of exploitation in the wild |
| Splits | train 2021-11-03 – 2023 · val 2024 · test 2025 | random splits leak the future; KEV started 2021-11-03 |
| Text feature | TF-IDF (fit on train) → 10 most similar **earlier** CVEs → share already in KEV that day | "this reads like things attackers already used" |
| Tabular features | the CNA's own CVSS v3 vector + score + missing flag, top-25 CWE, top-30 CNA, description length, "being exploited" phrase in the description | NVD-added CVSS/CWE/vendor values are removed; vocabularies learned from train. Descriptions and CNA values are the current text, checked against NVD history (see Results) |
| Models | L2 logistic regression (standardized, C ∈ {0.001 … 1}); `HistGradientBoostingClassifier` (7 or 31 leaves × 100 or 300 trees, lr 0.03). Final grids only; see below | a linear, explainable model vs. trees that learn feature interactions |
| Selection | highest val PR-AUC; stopping rule: must beat Rule A | PR-AUC and recall@k, since accuracy is meaningless at a 0.4% base rate |
| Test | final models scored after choices were fixed; bootstrap 95% CIs, calibration plot; refuses to rerun | an estimate on a later year not used for tuning |

**Search on val was wider than the final grids.** Before settling on them, about 15 logistic-regression
settings (with and without class weights) and 17 boosting settings (also varying learning rate and leaf
size) were scored on val, along with k-NN variants. The "being exploited" phrase was added after seeing that
it was informative on val as well as train. Val scores are therefore optimistic.

What the sweeps showed: logistic regression is best with a strong penalty (C = 0.003),
and boosting with small trees (7 leaves, 100 trees). Bigger models fit 2021–2023 better (boosting's
train PR-AUC reaches 0.64) and 2024 worse: overfitting, with only 273 exploited CVEs to learn from.
Class weights (`class_weight="balanced"`) lowered val PR-AUC and were dropped.

Largest logistic-regression weights (per standard deviation): Microsoft as CNA (+), k-NN score (+),
closest neighbor's similarity (−; possibly near-identical batch siblings, not tested), "being exploited"
wording (+), Chrome as CNA (+), no privileges required (+), no integrity impact (−).

## Quick reference

| Task | Command |
|---|---|
| Train, compare on val, save the chosen model | `python3 src/model.py` |
| One-time held-out evaluation on 2025 | `python3 src/model.py --test` |
| Score and explain specific CVEs | `python3 src/model.py --cve CVE-2024-44309` |
| Same, also saved as `reports/cves/<CVE>.html` | `python3 src/model.py --cve CVE-2024-44309 --html` |
| Compare the text k-NN with k-means / GMM / DBSCAN clusters | `python3 src/clusters.py` |
| Check features against NVD's change history | `python3 src/leakage_check.py --fetch`, then `python3 src/leakage_check.py` |
| Sensitivity, ablations, k for the k-NN, test subgroups (val-only tuning; ~70 min, mostly the k sweep) | `python3 src/experiments.py` (or `--only lr\|hgb\|ablation\|knn\|slices`) |
| Run the whole pipeline from the raw files on disk | `python3 src/pipeline.py` |
| Download fresh data first, then run everything | `python3 src/pipeline.py --from ingest` |
| Re-run only the labels and the text feature | `python3 src/pipeline.py --from label` |
| Pin the KEV snapshot used for labels | `python3 src/pipeline.py --kev data.nosync/raw/kev/kev_2026-11-15.json` |
| Look up specific CVEs in NVD | `python3 src/build_dataset.py --show CVE-2021-44228 CVE-2024-3400` |
| See why a CVE got its text score | `python3 src/text_features.py --explain CVE-2024-3400` |
| See a script's options | `python3 src/<script>.py --help` |

## Project layout

```
src/
  ingest.py          download dated snapshots of KEV + NVD
  build_dataset.py   flatten NVD records into one row per CVE (or --show a few)
  label.py           join KEV, build the 365-day label and the train / val / test splits (DuckDB SQL)
  text_features.py   description text -> TF-IDF -> k-NN "exploited look-alikes" score (or --explain)
  pipeline.py        run the steps above in order
  model.py           features, baselines, logistic regression + gradient boosting, --test, --cve
  clusters.py        unsupervised comparison: k-means, Gaussian mixture, DBSCAN vs the text k-NN
  leakage_check.py   rebuild first-published descriptions from NVD history; rescore and refit with them
  experiments.py     sensitivity sweeps, feature ablations, k sweep, test subgroups -> reports/experiments/
reports/             val/test result tables and figures (committed)
data.nosync/         all data (gitignored; ".nosync" keeps it out of iCloud)
  raw/kev/           kev_<download date>.json
  raw/nvd/           nvdcve-2.0-<CVE year>_<download date>.json.gz
  raw/cvehistory.jsonl  NVD change history for the leakage-check cohort (973 CVEs)
  processed/         nvd.parquet, labeled.parquet, train/val/test.parquet, text_knn.parquet, val_scores.parquet,
                     clusters.parquet
  models/            model.joblib (fitted models + the encoding they expect)
```

## Setup

Requires Python 3.10+.

```bash
python3 -m pip install -r requirements.txt
```

Tested with Python 3.13, numpy 2.4, pandas 2.3, scikit-learn 1.8, DuckDB 2.0. The DuckDB command-line tool
(`brew install duckdb`) is optional and only used for exploring the outputs.

To reproduce everything from scratch: `python3 src/pipeline.py --from ingest`, then `python3 src/model.py`,
then `python3 src/model.py --test --again` (`--again` because the results file is already in the repo). A newer download gives a newer KEV/NVD snapshot, so split counts and
results will differ from the tables here (2026-11-13 KEV snapshot).

## Pipeline

```
ingest ──▶ raw/       build ──▶ nvd.parquet     label ──▶ train/val/test.parquet    text ──▶ text_knn.parquet    model ──▶ model.joblib, reports/
(download)            (flatten NVD)             (KEV join, y, splits)               (description similarity)     (train, select, test)
```

`python3 src/pipeline.py` runs `build → label → text` by default, using whatever raw files are already
downloaded; `src/model.py` is run on its own afterwards. Every step saves its output as files, so `--from` / `--to` can start or stop anywhere, and the
pipeline checks that a step's input files exist before running it. About 5 minutes end to end, almost all
of it the text step. Each script also runs on its own.

### 1. Download the raw data: `ingest.py`

```bash
python3 src/ingest.py
```

Downloads the KEV catalog and NVD's 2.0 yearly feeds for 2002 through the current year (~260 MB per
snapshot) into `data.nosync/raw/`. NVD groups CVEs by **ID year**, and the `2002` feed also holds
CVE-1999 to CVE-2001. Old IDs are sometimes published years later, so every year is downloaded.

| Option | Effect |
|---|---|
| `--years 2023 2024` | only download these NVD years (useful for testing) |
| `--force` | re-download files that already exist for today's date |

- **Snapshots:** each file is named with its download date, so every run on a new day is a separate
  snapshot. Later steps read the newest one.
- **Safe to re-run:** files that already exist are skipped.
- **Check downloads:** a dropped connection can leave a truncated file that still gets saved. Test them:

```bash
for f in data.nosync/raw/nvd/*.gz; do gzip -t "$f" && echo "OK  $f" || echo "BAD $f"; done
```

### 2. Build the flat NVD table: `build_dataset.py`

```bash
python3 src/build_dataset.py
```

Reads the newest snapshot of each year's feed, skips `Rejected` CVEs, and writes one row per CVE
(about 406,000) to `data.nosync/processed/nvd.parquet`. Takes about 30 seconds.

| Columns | Meaning |
|---|---|
| `cve_id`, `source`, `published`, `description` | identifier, the CNA (organization) that filed it, NVD publication time, English description |
| `cvss_source`, `cvss_score` | CVSS v3 base score and who filed it: `cna`, `nvd`, or `none` |
| `cvss_attack_vector`, `cvss_attack_complexity`, `cvss_privileges_required`, `cvss_user_interaction`, `cvss_scope`, `cvss_confidentiality`, `cvss_integrity`, `cvss_availability` | the 8 CVSS v3 vector parts |
| `cwe_source`, `cwe` | first CWE weakness ID (e.g. `CWE-79`) and who filed it |
| `vendor_source`, `vendor`, `product` | affected product: the CNA's own values, else NVD's CPE string |
| `leak_status`, `leak_ssvc_exploitation`, `leak_exploit_ref`, `leak_cisa_kev` | added **after** publication: NVD's analysis status, CISA's SSVC exploitation value, "Exploit" reference tags, CISA KEV fields. Analysis only, **never features** |

Each value is taken from the CNA first (filed at publication) and falls back to NVD (added later). The
`*_source` columns record which, because NVD-added values leak the label (see [Method rules](#method-rules)).
`build_dataset.at_publication(df)` returns a copy with NVD-added CVSS / CWE / vendor blanked and the
`leak_` columns dropped. Use that view for anything a model sees.

**Look up specific CVEs** without running the full build (nothing is written):

```bash
python3 src/build_dataset.py --show CVE-2021-44228
```

```
cve_id                    CVE-2021-44228
source                    security@apache.org
published                 2021-12-10T10:15:09.143
description               Apache Log4j2 2.0-beta9 through 2.15.0 (excluding security releases 2.12.2, ...
cvss_source               nvd
cvss_score                10.0
...
leak_cisa_kev             True
```

IDs are case-insensitive, each year's file is loaded only once, and unknown IDs print `not found`.

### 3. Labels and splits: `label.py`

```bash
python3 src/label.py                                                 # newest KEV snapshot
python3 src/label.py --kev data.nosync/raw/kev/kev_2026-11-15.json   # pin one snapshot
```

Runs in DuckDB: reads one KEV snapshot, LEFT JOINs it onto `nvd.parquet`, and adds:

| Column | Meaning |
|---|---|
| `kev_date`, `in_kev` | the day CISA added the CVE to KEV, and whether it ever was |
| `days_to_kev` | days from NVD publication to the KEV listing; negative when CISA listed it first |
| `y` | **the label**: 1 if `days_to_kev <= 365` (negative counts as 1), else 0 |
| `labelable` | the 365-day window has fully passed by the KEV snapshot date, so `y` is final |
| `split` | `train`, `val`, `test`, or empty, by publication date (below) |

The snapshot date is the KEV file's own `dateReleased`, not today's date, so the same file always
gives the same labels. Writes `labeled.parquet` (every row, for exploration only) and one file per
split (labelable rows only), then prints a check table.

| Split | Published | CVEs | Exploited | Rate |
|---|---|---|---|---|
| train | 2021-11-03 – 2023-12-31 | 57,184 | 273 | 0.48% |
| val | 2024 | 39,953 | 149 | 0.37% |
| test | 2025-01-01 – 2025-11-13 | 41,312 | 164 | 0.40% |

Numbers are for the 2026-11-13 KEV snapshot. Test stops one year before the snapshot because later
CVEs haven't had their full year yet.

### 4. Text feature: `text_features.py`

```bash
python3 src/text_features.py           # k = 10 neighbors
python3 src/text_features.py --k 25
```

Asks: **were CVEs described like this one already exploited?**

1. **Clean** each description: lowercase, and replace URLs, CVE IDs and version numbers with the
   placeholder words `url`, `cveid`, `ver`, so "Struts 2.5.33" and "Struts 6.3.0.2" look alike.
2. **TF-IDF**, fit on **train descriptions only**: words and word pairs weighted by how rare they are.
3. **Find the 10 most similar earlier CVEs** (cosine similarity) among every CVE published before it,
   across all three splits. Ties at 10th place are all kept.
4. **Vote:** a neighbor counts as exploited only if it was **already in KEV on the day this CVE was
   published**. The score is the similarity-weighted share of yes votes, from 0 to 1.

Writes `text_knn.parquet`:

| Column | Meaning |
|---|---|
| `cve_id`, `split` | which CVE |
| `knn_score` | similarity-weighted share of its nearest earlier CVEs already in KEV |
| `n_neighbors` | how many neighbors voted (usually 10; more with ties, fewer for the very first CVEs) |
| `neighbors`, `neighbor_sims`, `neighbor_votes` | who they were, how similar, and whether each voted yes |

**Results on val (2024):** PR-AUC **0.104**, against 0.012 for ranking by the CNA's CVSS score and 0.004
for random. About 97% of CVEs score exactly 0 (no exploited look-alike). The ~3% above 0 are exploited
about 20× more often, and the matches are mostly product families and vendor wording templates rather
than identical bugs. Test scores are written but never printed.

Experiment flags (both lowered val PR-AUC, so both are off by default): `--min-sim 0.15` ignores weak
neighbors, and `--exclude-same-day` requires neighbors from an earlier day.

**See why a CVE got its score** (reads the saved files, about a second; test labels are hidden):

```bash
python3 src/text_features.py --explain CVE-2024-3400
```

```
╭─ CVE-2024-3400  [val] ───────────────────────────────────────────────────────────────────────────────╮
│ knn_score 0.000   neighbors 10   published 2024-04-12   y 1                                          │
│ A command injection as a result of arbitrary file creation vulnerability in the GlobalProtect        │
│ feature of Palo Alto Networks PAN-OS software for specific PAN-OS versions and distinct feature      │
│ configurations may enable an unauthenticated attacker to execute arbitrary code with root privileges │
│ on the firewall.                                                                                     │
│                                                                                                      │
│ Cloud NGFW, Panorama appliances, and Prisma Access are not impacted by this vulnerability.           │
│                                                                                                      │
│   sim   vote   neighbor        published    in KEV   description                                     │
│ ──────────────────────────────────────────────────────────────────────────────────────────────────── │
│ 0.429   -      CVE-2022-0024   2022-05-11            A vulnerability exists in Palo Alto Networks P… │
│ 0.414   -      CVE-2023-6795   2023-12-13            An OS command injection vulnerability in Palo … │
│ 0.406   -      CVE-2021-3056   2021-11-10            A memory corruption vulnerability in Palo Alto… │
│ 0.405   -      CVE-2024-0009   2024-02-14            An improper verification vulnerability in the … │
│ 0.392   -      CVE-2022-0023   2022-04-13            An improper handling of exceptional conditions… │
│ 0.383   -      CVE-2023-6792   2023-12-13            An OS command injection vulnerability in the X… │
│ 0.364   -      CVE-2021-3061   2021-11-10            An OS command injection vulnerability in the P… │
│ 0.360   -      CVE-2023-6794   2023-12-13            An arbitrary file upload vulnerability in Palo… │
│ 0.359   -      CVE-2021-3059   2021-11-10            An OS command injection vulnerability in the P… │
│ 0.354   -      CVE-2023-0007   2023-05-10            A cross-site scripting (XSS) vulnerability in … │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────╯
```

### 5. Models: `model.py`

```bash
python3 src/model.py            # about 15 s
```

1. **Load** each split through `at_publication()` and join the k-NN columns on `cve_id`
   (`knn_score`, `knn_any_yes`, `knn_top_sim`, `knn_yes_sim`, `n_neighbors`).
2. **Encode** an allow-list of 98 features (see [Machine learning approach](#machine-learning-approach)).
   The CWE/CNA vocabularies come from train; every split is reindexed to train's columns. The
   `*_source` columns are never used: they record whether NVD analyzed the CVE, which leaks the label.
3. **Baselines** on val: random, Rule A, Rule B, CNA prior (smoothed train rate per CNA), k-NN alone.
4. **Fit** the final grid (5 logistic regressions, 4 boosting settings) on train; score each on val (PR-AUC and
   recall@1/5/10%, ties broken at random with a fixed seed) and report train PR-AUC to show overfitting.
5. **Save** the best model of each family: `reports/val_results.csv`, `reports/figures/val_recall_curve.png`
   and `val_pr_curve.png`,
   `data.nosync/processed/val_scores.parquet`, `data.nosync/models/model.joblib`.

```bash
python3 src/model.py --test     # once; about 40 s
```

Scores the **saved** train-only models and the baselines on 2025 (nothing is refit), with bootstrap 95%
intervals (1,000 resamples) for PR-AUC and recall@5%, the Brier score, a recall curve, and a calibration
plot. Writes `reports/test_results.csv`, `reports/figures/test_recall_curve.png`, `test_pr_curve.png` and
`test_calibration.png`, and refuses to run again unless given `--again`.

```bash
python3 src/model.py --cve CVE-2024-44309
```

```
╭─ CVE-2024-44309  [val]  published 2024-11-20  y 1 (in KEV) ──────────────────────────────────────────╮
│ A cookie management issue was addressed with improved state management. This issue is fixed in       │
│ Safari 18.1.1, iOS 17.7.2 and iPadOS 17.7.2, iOS 18.1.1 and iPadOS 18.1.1, macOS Sequoia 15.1.1,     │
│ visionOS 2.1.1. Processing maliciously crafted web content may lead to a cross site scripting        │
│ attack. Apple is aware of a report that this issue may have been actively exploited on Intel-based   │
│ Mac systems.                                                                                         │
│                                                                                                      │
│ P(exploited within 365 d)  82.07%  █████████████████████████·····                                    │
│ rank vs 2024 (val)         top 0.0025%: 0 of 39,953 scored higher, inside the top-1% review budget   │
│ vs base rate               220× the 2024 rate of 0.37%                                               │
│ model                      hgb leaves=7 trees=100                                                    │
│                                                                                                      │
│ Why (biggest pushes in the logistic regression)                                                      │
│     feature          meaning                                        value   log-odds   odds          │
│ ───────────────────────────────────────────────────────────────────────────────────────────          │
│ ▲   knn_score        share of similar earlier CVEs already in KEV   0.792      +4.94   ×140          │
│ ▲   says_exploited   description says it's being exploited              1      +3.81    ×45          │
│ ▲   knn_yes_sim      similarity of the closest KEV look-alike       0.794      +0.94   ×2.6          │
│ ▲   knn_any_yes      at least one similar earlier CVE in KEV            1      +0.49   ×1.6          │
│                                                                                                      │
│ Nearest earlier CVEs (knn_score 0.792; a YES vote = already in KEV when this CVE was published)      │
│   sim   vote   neighbor         published    in KEV       description                                │
│ ──────────────────────────────────────────────────────────────────────────────────────────────────── │
│ 0.850   -      CVE-2024-44308   2024-11-20   2024-11-21   The issue was addressed with improved che… │
│ 0.794   YES    CVE-2023-28205   2023-04-10   2023-04-10   A use after free issue was addressed with… │
│ 0.731   YES    CVE-2023-32373   2023-06-23   2023-05-22   A use-after-free issue was addressed with… │
│ 0.717   YES    CVE-2022-22620   2022-03-18   2022-02-11   A use after free issue was addressed with… │
│ 0.712   YES    CVE-2023-23529   2023-02-27   2023-02-14   A type confusion issue was addressed with… │
│ 0.712   YES    CVE-2023-32439   2023-06-23   2023-06-23   A type confusion issue was addressed with… │
│ 0.697   YES    CVE-2023-32435   2023-06-23   2023-06-23   A memory corruption issue was addressed w… │
│ 0.683   YES    CVE-2022-42856   2022-12-15   2022-12-14   A type confusion issue was addressed with… │
│ 0.656   YES    CVE-2022-32893   2022-08-24   2022-08-18   An out-of-bounds write issue was addresse… │
│ 0.650   -      CVE-2024-40785   2024-07-29                This issue was addressed with improved ch… │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────╯
```

The probability comes from the chosen model; the rank compares it with every 2024 (val) CVE, and the
border color follows the review budgets (red = top 1%, yellow = top 5%, cyan = top 10%). The "why" rows are
each feature's weight × standardized value in the logistic regression (log-odds; "odds" is e^log-odds).
The neighbor table is the same one `text_features.py --explain` prints (here, 8 earlier Apple Safari/iOS
bugs already in KEV). Works for CVEs in the three splits; test labels are hidden. Output uses `rich`.
Add `--html` (to `--cve` or `--explain`) to also save each panel, colors kept, as
`reports/cves/<CVE>.html`.

### 6. Unsupervised comparison: `clusters.py`

```bash
python3 src/clusters.py            # k-means and GMM with k = 100, DBSCAN eps 0.05 (cosine), min_samples 5
python3 src/clusters.py --sweep    # also silhouette / BIC over k and the k-distance plot for eps
```

Would grouping descriptions into clusters work as well as the k-NN look-alikes? Same space for every
method: train-only TF-IDF -> TruncatedSVD to 100 dimensions (fit on train) -> unit-length rows. Each
clustering is fit on train and val/test CVEs are assigned to it. A CVE's score is the share of **earlier**
members of its cluster already in KEV that day (smoothed toward the overall rate), the same voting rule
as the k-NN. Test is not scored.

| Val (2024) | PR-AUC | Recall @ 1% | @ 5% | @ 10% |
|---|---|---|---|---|
| text k-NN (10 nearest earlier CVEs) | **0.104** | 30.9% | 51.0% | 54.4% |
| DBSCAN | 0.020 | 15.4% | 29.5% | 34.2% |
| Gaussian mixture | 0.017 | 11.4% | 28.9% | 45.0% |
| k-means | 0.017 | 9.4% | 28.2% | 43.6% |

Clusters are too coarse: a cluster of hundreds of CVEs averages one exploited product family together with
its unexploited neighbors, while the k-NN keeps the 10 closest. Clusters do catch more at large budgets
(k-means passes k-NN at about 17–18% of CVEs reviewed), because k-NN gives ~97% of CVEs exactly 0. Figures:
`reports/figures/clusters_vs_knn.png`, `clusters_pca.png`, `clusters_sweep.png`. A full run with `--sweep` took about 2 minutes on 12-09 (one earlier run took 72 minutes; the cause was not found).

## Exploring the outputs

Parquet files are binary. Read them with pandas (`pd.read_parquet(path)`) or the DuckDB CLI. From the
repo root, run `duckdb`:

```sql
CREATE VIEW knn AS SELECT * FROM 'data.nosync/processed/text_knn.parquet';
CREATE VIEW val AS SELECT * FROM 'data.nosync/processed/val.parquet';

-- highest-scoring val CVEs
SELECT v.cve_id, round(k.knn_score, 3) AS score, v.y, left(v.description, 70) AS descr
FROM knn k JOIN val v USING (cve_id) ORDER BY k.knn_score DESC LIMIT 20;

-- one CVE's neighbors as rows
SELECT unnest(neighbors) AS neighbor, unnest(neighbor_sims) AS sim, unnest(neighbor_votes) AS vote
FROM knn WHERE cve_id = 'CVE-2024-3400';
```

Paths are relative to the folder `duckdb` was started in. Don't browse `test.parquet`; looking through
test rows is a soft form of tuning on them.

## Data sources

| Source | Role | Link |
|---|---|---|
| NVD (CVE 2.0 yearly feeds) | features | <https://nvd.nist.gov/vuln/data-feeds> |
| CISA KEV | label (exploited, and when) | <https://www.cisa.gov/known-exploited-vulnerabilities-catalog> |

## Method rules

- **Only use what was known at publication.** NVD records are edited afterwards: reference tags, CISA's
  SSVC assessment and the `cisa*` fields are added later (`leak_` columns). Descriptions and CNA-filed
  values can be edited too; the models use today's text, and `leakage_check.py` measures what that changes.
- **NVD-added values leak the label too.** NVD analyzes exploited CVEs first, so whether an NVD value
  exists at all gives the answer away. On val, all 149 exploited CVEs have status "Analyzed", and CVEs
  with no CVSS score had 1 exploited in 5,816. Use `at_publication()`, and never use `leak_status`.
- **Split by time, not at random.** The window starts at KEV's launch (2021-11-03), because earlier
  exploits were backfilled into KEV late.
- **A CVE is only labeled once its full 365-day window has passed** before the KEV snapshot date.
- **Fit on train only.** The TF-IDF vocabulary, and anything else learned from data, comes from train.
- **No future information in features.** Text neighbors must be published earlier, and they vote using
  KEV listings that already existed that day, never the final label.
- **Test is for the final check.** `model.py --test` refuses to run a second time without `--again`. Features,
  C, tree size and the chosen model were fixed on val first. [Results](#results) lists every known test exposure.

## Roadmap

- [x] Download dated KEV + NVD snapshots (2002 onward)
- [x] Flatten NVD into one row per CVE, with CVSS, CWE and vendor/product fields and who filed each
- [x] `--show` lookup for individual CVEs
- [x] Join KEV and build the 365-day label (SQL, DuckDB)
- [x] Time-based train / validation / test splits
- [x] Text-similarity feature (TF-IDF k-NN) with `--explain`
- [x] One-command pipeline
- [x] CVSS / CNA / k-NN baselines, then logistic regression and gradient boosting
- [x] One-time test evaluation with bootstrap intervals and a calibration plot
- [x] Per-CVE scores with reasons and neighbors (`model.py --cve`)
- [x] Unsupervised comparison: k-means, Gaussian mixture, DBSCAN vs the text k-NN
- [x] Leakage check against NVD's change history (first-published descriptions)
- [ ] Map probabilities to action tiers (THRIVE framework)
- [ ] Score brand-new CVEs (TF-IDF + neighbor search for a single record)
- [ ] Compare against EPSS
- [ ] Refit each year on all labeled data

## Limitations

- **Edited records.** Descriptions are the late-2026 text. The leakage check shows this barely changes the
  saved models' test scores, but it covers 973 CVEs, not every record, so it is a strong check, not proof.
  CNAs also add values late: 11.8% of exploited CVEs with a CNA CWE got it more than a day after publication,
  vs 5.7% of random CVEs (CVSS: 3.2% vs 3.7%). The late CWEs are used as if known at publication; their
  effect on the scores was not measured.
- **KEV is a partial label.** It lists exploitation that CISA knows about and that affects products it
  tracks; quiet exploitation, and niche or open-source software, look "safe".
- **Drift.** In 2024, 49% of exploited CVEs had an already-exploited look-alike; in 2025, 37%. And 37% of
  2025's exploited CVEs came from CNAs outside train's top 30 (vs 30% of all 2025 CVEs), which the model
  can only see as "other". This may be part of why k-NN alone fell from 0.104 (val) to 0.071 (test).
- **Label timing.** The models train on `y` for late-2023 CVEs, some of which were only listed in KEV during
  2024. k-NN avoids this (its votes use KEV as of the query's day); the supervised models don't. The effect
  was not measured.
- **Val is optimistic:** it chose the features, C, tree size and the model, over more settings than the final
  grids show. Use the test numbers.
- Small positive counts (149 val, 164 test) make differences under ~0.02 PR-AUC indistinguishable from noise.

Known gaps: CVSS v4 scores are ignored (CVEs scored only in v4 count as missing), downloads aren't
checked against NVD's published checksums, and there are no tests yet.

## License

MIT
