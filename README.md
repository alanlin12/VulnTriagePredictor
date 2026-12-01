# VulnTriagePredictor

Predict whether a newly published CVE will be **exploited in the wild** (added to CISA's
[Known Exploited Vulnerabilities](https://www.cisa.gov/known-exploited-vulnerabilities-catalog) catalog
within 365 days) using only information that is public **when the CVE is published**, and rank
vulnerabilities better than CVSS severity does.

> **Status:** the data pipeline is done: download → flat NVD table → KEV labels and time-based splits →
> a text-similarity feature. The classifier (logistic regression, then gradient boosting) is next.

## Quick reference

| Task | Command |
|---|---|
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
data.nosync/         all data (gitignored; ".nosync" keeps it out of iCloud)
  raw/kev/           kev_<download date>.json
  raw/nvd/           nvdcve-2.0-<CVE year>_<download date>.json.gz
  processed/         nvd.parquet, labeled.parquet, train/val/test.parquet, text_knn.parquet
```

## Setup

Requires Python 3.10+.

```bash
python3 -m pip install pandas pyarrow duckdb scikit-learn scipy numpy
```

Tested with Python 3.13, pandas 2.3, DuckDB 2.0, scikit-learn 1.8. The DuckDB command-line tool
(`brew install duckdb`) is optional and only used for exploring the outputs.

## Pipeline

```
ingest ──▶ raw/            build ──▶ nvd.parquet        label ──▶ train/val/test.parquet       text ──▶ text_knn.parquet
(download)                 (flatten NVD)                (KEV join, y, splits)                  (description similarity)
```

`python3 src/pipeline.py` runs `build → label → text` by default, using whatever raw files are already
downloaded. Every step saves its output as files, so `--from` / `--to` can start or stop anywhere, and the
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
CVE-2024-3400  [val]  published 2024-04-12  knn_score 0.000  neighbors 10  y 1
    sim  vote  neighbor          published   in KEV      description
  0.429  -     CVE-2022-0024     2022-05-11              A vulnerability exists in Palo Alto Networks PAN-OS ...
  0.414  -     CVE-2023-6795     2023-12-13              An OS command injection vulnerability in Palo Alto ...
```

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
  SSVC assessment and the `cisa*` fields are added later (`leak_` columns).
- **NVD-added values leak the label too.** NVD analyzes exploited CVEs first, so whether an NVD value
  exists at all gives the answer away. On val, all 149 exploited CVEs have status "Analyzed", and CVEs
  with no CVSS score had 1 exploited in 5,816. Use `at_publication()`, and never use `leak_status`.
- **Split by time, not at random.** The window starts at KEV's launch (2021-11-03), because earlier
  exploits were backfilled into KEV late.
- **A CVE is only labeled once its full 365-day window has passed** before the KEV snapshot date.
- **Fit on train only.** The TF-IDF vocabulary, and anything else learned from data, comes from train.
- **No future information in features.** Text neighbors must be published earlier, and they vote using
  KEV listings that already existed that day, never the final label.
- **Test is used once, at the end.** No script prints test metrics.

## Roadmap

- [x] Download dated KEV + NVD snapshots (2002 onward)
- [x] Flatten NVD into one row per CVE, with CVSS, CWE and vendor/product fields and who filed each
- [x] `--show` lookup for individual CVEs
- [x] Join KEV and build the 365-day label (SQL, DuckDB)
- [x] Time-based train / validation / test splits
- [x] Text-similarity feature (TF-IDF k-NN) with `--explain`
- [x] One-command pipeline
- [ ] CVSS baselines, then logistic regression and gradient boosting
- [ ] Calibrate probabilities and map them to action tiers
- [ ] Compare against EPSS
- [ ] Command-line triage tool

Known gaps: CVSS v4 scores are ignored (CVEs scored only in v4 count as missing), downloads aren't
checked against NVD's published checksums, and there are no tests yet.

## License

MIT
