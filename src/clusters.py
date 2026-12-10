"""Cluster CVE descriptions (k-means, Gaussian mixture, DBSCAN) and compare them with the text k-NN score.

    python src/clusters.py                      # fit, score, compare on val, save clusters.parquet + figures
    python src/clusters.py --sweep              # also sweep k / eps: silhouette, BIC, k-distance plot
    python src/clusters.py --k 100 --eps 0.05 --min-samples 5

Space: the train-only TF-IDF from text_features.py -> TruncatedSVD to 100 dims (fit on train) -> rows
L2-normalized, so every method sees cosine geometry. PCA to 2 dims of that space is used only for pictures.

k-NN vs clustering, compared fairly. Both turn "CVEs like this one" into a score the same way:
    knn_score      the 10 most similar EARLIER CVEs vote              (text_features.py)
    <method>_rate  every EARLIER CVE in the same cluster votes        (this file)
A vote is "yes" only if that CVE was already in KEV the day the query CVE was published, and the rate is
smoothed toward the overall rate known that day, so a cluster with 3 members can't score 1.0.
Leakage rules are the same as text_features.py: TF-IDF, SVD and every clustering are fit on TRAIN text
only (val/test are only assigned), no y is read, and test metrics are never printed.

Writes processed/clusters.parquet (labels, rates and PCA coordinates per CVE) and reports/figures/clusters_*.png.
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import average_precision_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize as l2_normalize

from build_dataset import PROCESSED, ROOT
from text_features import SPLIT_NAMES, fit_vectorizer, normalize

FIGURES = ROOT / "reports" / "figures"
SEED = 374
METHODS = ("knn", "kmeans", "gmm", "dbscan")


# ---------------------------------------------------------------- data + embedding

def load_pool() -> pd.DataFrame:
    """Train, val, test in time order (same pool as text_features.py), with the k-NN score joined on."""
    cols = ["cve_id", "published", "description", "source", "y", "kev_date"]
    pool = pd.concat([pd.read_parquet(PROCESSED / f"{name}.parquet", columns=cols).assign(split=name)
                      for name in SPLIT_NAMES], ignore_index=True)
    knn = pd.read_parquet(PROCESSED / "text_knn.parquet", columns=["cve_id", "knn_score"])
    pool = pool.merge(knn, on="cve_id", how="left", validate="one_to_one")
    assert pool.knn_score.notna().all(), "CVEs missing from text_knn.parquet: rerun the text step"
    assert pool.published.is_monotonic_increasing, "pool must be in time order"
    return pool


def embed(pool: pd.DataFrame, dims: int = 100) -> np.ndarray:
    """TF-IDF (train vocabulary) -> TruncatedSVD (fit on train) -> unit-length rows."""
    is_train = (pool.split == "train").to_numpy()
    text = normalize(pool.description)
    vec = fit_vectorizer(text[is_train])
    X = vec.transform(text)
    svd = TruncatedSVD(dims, random_state=SEED).fit(X[is_train])
    print(f"TF-IDF {X.shape[1]:,} terms -> SVD {dims} dims, keeps {svd.explained_variance_ratio_.sum():.1%} of train variance")
    return l2_normalize(svd.transform(X)).astype(np.float32)


# ---------------------------------------------------------------- clusterings (fit on train, assign the rest)

def fit_kmeans(Z: np.ndarray, is_train: np.ndarray, k: int) -> np.ndarray:
    km = MiniBatchKMeans(k, random_state=SEED, n_init=3, batch_size=4096).fit(Z[is_train])
    return km.predict(Z)


def fit_gmm(Z: np.ndarray, is_train: np.ndarray, k: int) -> tuple[np.ndarray, GaussianMixture]:
    """Diagonal-covariance mixture; returns the soft assignments P(component | CVE) for every row."""
    gmm = GaussianMixture(k, covariance_type="diag", random_state=SEED, max_iter=200).fit(Z[is_train])
    return gmm.predict_proba(Z), gmm


def fit_dbscan(Z: np.ndarray, is_train: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """DBSCAN on train. Other rows join the cluster of their nearest core CVE if it is within eps, else noise (-1).

    That is the usual way to apply DBSCAN to new points: only core points define a cluster's territory.
    """
    train = np.flatnonzero(is_train)
    db = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine", n_jobs=-1).fit(Z[train])
    labels = np.full(len(Z), -1)
    labels[train] = db.labels_
    core = train[db.core_sample_indices_]
    rest = np.flatnonzero(~is_train)
    if len(core):
        dist, nearest = NearestNeighbors(n_neighbors=1, metric="cosine", n_jobs=-1).fit(Z[core]).kneighbors(Z[rest])
        labels[rest] = np.where(dist[:, 0] <= eps, labels[core[nearest[:, 0]]], -1)
    return labels


# ---------------------------------------------------------------- time-aware cluster rates

def earlier_known(members: np.ndarray, queries: np.ndarray, time: np.ndarray, day: np.ndarray,
                  kev: np.ndarray, chunk: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """For each query row: how many `members` were published before it, and how many of those were in KEV before its day.

    Rows are time-sorted, so "published before" is a binary search. Only members ever listed in KEV can vote
    yes, and there are few of them, so the yes count is a small (queries x listed members) comparison.
    """
    earlier = np.searchsorted(time[members], time[queries], side="left")
    listed = members[~np.isnat(kev[members])]
    known = np.zeros(len(queries), dtype=int)
    for s in range(0, len(queries), chunk):
        q = queries[s:s + chunk]
        known[s:s + chunk] = ((time[listed][None, :] < time[q][:, None]) &
                              (kev[listed][None, :] < day[q][:, None])).sum(1)
    return earlier, known


def hard_rate(labels: np.ndarray, time, day, kev, base: np.ndarray, alpha: float) -> np.ndarray:
    """Each row's score = smoothed share of earlier CVEs in its own cluster already in KEV that day.

    DBSCAN's noise (-1) is treated as one more group, so noise CVEs get the noise group's rate.
    """
    rate = np.empty(len(labels))
    for c in np.unique(labels):
        rows = np.flatnonzero(labels == c)
        earlier, known = earlier_known(rows, rows, time, day, kev)
        rate[rows] = (known + alpha * base[rows]) / (earlier + alpha)
    return rate


def soft_rate(resp: np.ndarray, time, day, kev, base: np.ndarray, alpha: float) -> np.ndarray:
    """GMM version: score = sum over components of P(component | CVE) * that component's rate that day.

    Membership for counting the earlier CVEs is each CVE's most likely component.
    """
    hard = resp.argmax(1)
    everyone = np.arange(len(resp))
    score = np.zeros(len(resp))
    for c in range(resp.shape[1]):
        members = np.flatnonzero(hard == c)
        if len(members) == 0:
            continue
        earlier, known = earlier_known(members, everyone, time, day, kev)
        score += resp[:, c] * (known + alpha * base) / (earlier + alpha)
    return score


# ---------------------------------------------------------------- evaluation

def recall_at(y: np.ndarray, score: np.ndarray, frac: float) -> float:
    """Share of exploited CVEs in the top `frac` of the ranking; ties broken at random (cluster rates tie a lot)."""
    order = np.lexsort((np.random.default_rng(SEED).random(len(y)), -score))
    return y[order[:int(np.ceil(frac * len(y)))]].sum() / y.sum()


def compare(pool: pd.DataFrame) -> pd.DataFrame:
    """PR-AUC and recall@k for every method on train and val. Test stays blind."""
    rows = []
    for split in ("train", "val"):
        df = pool[pool.split == split]
        y = df.y.to_numpy()
        for m in METHODS:
            s = df[f"{m}_rate" if m != "knn" else "knn_score"].to_numpy()
            rows.append({"split": split, "method": m, "PR-AUC": average_precision_score(y, s),
                         **{f"R@{p}%": recall_at(y, s, p / 100) for p in (1, 5, 10)}})
    rows += [{"split": s, "method": "random", "PR-AUC": pool[pool.split == s].y.mean(),
              "R@1%": .01, "R@5%": .05, "R@10%": .10} for s in ("train", "val")]
    return pd.DataFrame(rows).sort_values(["split", "PR-AUC"], ascending=[True, False])


def silhouettes(Z, is_train, labels: dict[str, np.ndarray], n: int = 10_000) -> dict[str, float]:
    """Silhouette (cosine) on a fixed train sample. DBSCAN is scored on its clustered points only (noise has no cluster)."""
    sample = np.random.default_rng(SEED).choice(np.flatnonzero(is_train), n, replace=False)
    out = {}
    for name, lab in labels.items():
        keep = sample[lab[sample] >= 0]
        out[name] = silhouette_score(Z[keep], lab[keep], metric="cosine") if len(np.unique(lab[keep])) > 1 else np.nan
    return out


def describe(pool: pd.DataFrame, labels: np.ndarray, name: str, top: int = 8) -> None:
    """Biggest train clusters: size, exploitation rate, most common CNA, and how batchy they are."""
    tr = pool[pool.split == "train"].assign(c=labels[(pool.split == "train").to_numpy()])
    tr = tr.assign(day=tr.published.dt.floor("D"))
    g = tr[tr.c >= 0].groupby("c")
    table = pd.DataFrame({
        "n": g.size(),
        "exploited": g.y.sum(),
        "rate": g.y.mean().round(4),
        "top CNA": g.source.agg(lambda s: s.value_counts().index[0][:28]),
        "CNA share": g.source.agg(lambda s: s.value_counts(normalize=True).iloc[0]).round(2),
        "same day+CNA": g.apply(lambda x: x.duplicated(["day", "source"], keep=False).mean(), include_groups=False).round(2),
    }).sort_values("n", ascending=False)
    print(f"\n{name}: {len(table)} clusters"
          + (f", noise {(tr.c < 0).mean():.1%} of train ({tr[tr.c < 0].y.sum()} of {tr.y.sum()} exploited)" if (tr.c < 0).any() else ""))
    print(f"  median cluster: top CNA files {table['CNA share'].median():.0%}, "
          f"{table['same day+CNA'].median():.0%} share a (day, CNA) with another member")
    print(table.head(top).to_string())


# ---------------------------------------------------------------- figures

def plot_pca(pool: pd.DataFrame, labels: dict[str, np.ndarray], path) -> None:
    """2-D PCA of the embedding: k-means clusters (left) and DBSCAN clustered vs noise (right); exploited CVEs marked."""
    is_train = (pool.split == "train").to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.choice(np.flatnonzero(is_train), 15_000, replace=False)
    pos = np.flatnonzero(is_train & (pool.y.to_numpy() == 1))
    xy = pool[["pca1", "pca2"]].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharex=True, sharey=True)
    km = labels["kmeans"]
    biggest = pd.Series(km[is_train]).value_counts().index[:8]
    src = pool.source.str.split("@").str[-1]                    # CNA by domain: mitre.org, github.com, ...
    ax = axes[0]
    ax.scatter(*xy[idx].T, s=3, c="lightgrey", lw=0, label="other clusters")
    for i, c in enumerate(biggest):
        m = idx[km[idx] == c]
        ax.scatter(*xy[m].T, s=4, lw=0, color=plt.cm.tab10(i),
                   label=f"#{c} ({src[is_train & (km == c)].mode()[0]})")
    ax.set_title("(a) k-means clusters (8 largest), train")
    db = labels["dbscan"]
    ax2 = axes[1]
    ax2.scatter(*xy[idx][db[idx] >= 0].T, s=3, lw=0, c="tab:blue", alpha=.5, label="in a DBSCAN cluster")
    ax2.scatter(*xy[idx][db[idx] < 0].T, s=3, lw=0, c="tab:orange", alpha=.5, label="DBSCAN noise")
    ax2.set_title("(b) DBSCAN: clustered vs noise, train")
    for a in axes:
        a.scatter(*xy[pos].T, s=14, marker="x", c="black", lw=.8, label="exploited (y=1)")
        a.set_xlabel("PC 1"); a.set_ylabel("PC 2")
        a.legend(fontsize=7, markerscale=3, loc="upper right")
    fig.suptitle("CVE descriptions: TF-IDF -> SVD-100 -> PCA (2 components)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_compare(pool: pd.DataFrame, path) -> None:
    """Val precision-recall curves and recall within a patching budget, k-NN vs each clustering."""
    from sklearn.metrics import precision_recall_curve
    df = pool[pool.split == "val"]
    y = df.y.to_numpy()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    budgets = np.linspace(0.001, 0.2, 80)
    for m in METHODS:
        s = df[f"{m}_rate" if m != "knn" else "knn_score"].to_numpy()
        p, r, _ = precision_recall_curve(y, s)
        # steps, not straight lines: k-NN's ~97% tied zeros would otherwise draw a ramp no threshold reaches.
        # scikit-learn's added (recall 0, precision 1) end point is replaced by the first real precision.
        p[-1] = p[-2]
        a.plot(r, p, drawstyle="steps-post", label=f"{m} (AP {average_precision_score(y, s):.3f})")
        b.plot(100 * budgets, [100 * recall_at(y, s, f) for f in budgets], label=m)
    a.axhline(y.mean(), ls=":", c="grey", label=f"random ({y.mean():.3f})")
    b.plot(100 * budgets, 100 * budgets, ls=":", c="grey", label="random")
    a.set(xlabel="recall", ylabel="precision", title="(a) Precision-recall, 2024 val", ylim=(0, .5))
    b.set(xlabel="patching budget: top % of CVEs reviewed", ylabel="% of exploited CVEs caught",
          title="(b) Recall within a budget, 2024 val")
    a.legend(fontsize=8); b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sweep(Z: np.ndarray, is_train: np.ndarray, path, min_samples: int) -> None:
    """Choosing k and eps without labels: silhouette and BIC over k, and the k-distance plot for eps."""
    rng = np.random.default_rng(SEED)
    sample = rng.choice(np.flatnonzero(is_train), 10_000, replace=False)
    ks = [10, 20, 50, 100, 150, 200]
    km_sil, gm_sil, gm_bic = [], [], []
    for k in ks:
        t0 = time.time()
        km = fit_kmeans(Z, is_train, k)
        resp, gmm = fit_gmm(Z, is_train, k)
        km_sil.append(silhouette_score(Z[sample], km[sample], metric="cosine"))
        gm_sil.append(silhouette_score(Z[sample], resp[sample].argmax(1), metric="cosine"))
        gm_bic.append(gmm.bic(Z[is_train]))
        print(f"  k={k:>3}  silhouette k-means {km_sil[-1]:.3f}  GMM {gm_sil[-1]:.3f}  "
              f"GMM BIC {gm_bic[-1]:,.0f}  ({time.time() - t0:.0f}s)")
    # k-distance plot: distance to the min_samples-th neighbor, sorted. DBSCAN's eps goes near the bend.
    d, _ = NearestNeighbors(n_neighbors=min_samples, metric="cosine", n_jobs=-1).fit(Z[sample]).kneighbors(Z[sample])
    kdist = np.sort(d[:, -1])
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.2))
    a.plot(ks, km_sil, "o-", label="k-means"); a.plot(ks, gm_sil, "s-", label="GMM (hard)")
    a.set(xlabel="k", ylabel="silhouette (cosine)", title="(a) Silhouette vs k"); a.legend()
    b.plot(ks, gm_bic, "s-", c="tab:orange"); b.set(xlabel="k", ylabel="BIC (lower is better)", title="(b) GMM BIC vs k")
    c.plot(kdist); c.set(xlabel=f"train CVEs (sample), sorted", ylabel=f"cosine distance to {min_samples}th neighbor",
                         title="(c) k-distance plot for DBSCAN eps")
    for e in (0.05, 0.1, 0.2):
        c.axhline(e, ls=":", c="grey"); c.text(0, e, f" eps={e}", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def run(k: int = 100, eps: float = 0.05, min_samples: int = 5, alpha: float = 20.0, do_sweep: bool = False) -> pd.DataFrame:
    t0 = time.time()
    pool = load_pool()
    is_train = (pool.split == "train").to_numpy()
    Z = embed(pool)
    FIGURES.mkdir(parents=True, exist_ok=True)
    if do_sweep:
        print("\n=== sweep (train only) ===")
        sweep(Z, is_train, FIGURES / "clusters_sweep.png", min_samples)

    print(f"\n=== fit on train: k-means k={k}, GMM k={k}, DBSCAN eps={eps} min_samples={min_samples} ===")
    labels = {"kmeans": fit_kmeans(Z, is_train, k)}
    resp, _ = fit_gmm(Z, is_train, k)
    labels["gmm"] = resp.argmax(1)
    labels["dbscan"] = fit_dbscan(Z, is_train, eps, min_samples)
    print(f"GMM: median top posterior {np.median(resp.max(1)):.2f} (1.00 = assignments are effectively hard)")
    for name, s in silhouettes(Z, is_train, labels).items():
        print(f"silhouette {name:<7} {s:.3f}")

    # Time-aware rates, same voting rule as the k-NN.
    time_ = pool.published.to_numpy()
    day = time_.astype("datetime64[D]")
    kev = pd.to_datetime(pool.kev_date).to_numpy().astype("datetime64[D]")
    e_all, k_all = earlier_known(np.arange(len(pool)), np.arange(len(pool)), time_, day, kev)
    base = (k_all + 1) / (e_all + 250)                       # overall rate known that day, lightly smoothed
    pool["kmeans_rate"] = hard_rate(labels["kmeans"], time_, day, kev, base, alpha)
    pool["gmm_rate"] = soft_rate(resp, time_, day, kev, base, alpha)
    pool["dbscan_rate"] = hard_rate(labels["dbscan"], time_, day, kev, base, alpha)
    for name, lab in labels.items():
        pool[name] = lab

    pca = PCA(2, random_state=SEED).fit(Z[is_train])
    pool[["pca1", "pca2"]] = pca.transform(Z)
    print(f"PCA: 2 components keep {pca.explained_variance_ratio_.sum():.1%} of the SVD-100 variance")

    for name in ("kmeans", "dbscan"):
        describe(pool, labels[name], name)

    table = compare(pool)
    print("\n=== k-NN vs clustering (test stays blind) ===")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    plot_pca(pool, labels, FIGURES / "clusters_pca.png")
    plot_compare(pool, FIGURES / "clusters_vs_knn.png")
    out = pool[["cve_id", "split", "kmeans", "gmm", "dbscan", "kmeans_rate", "gmm_rate", "dbscan_rate", "pca1", "pca2"]]
    out.to_parquet(PROCESSED / "clusters.parquet", index=False)
    print(f"\nsaved {PROCESSED / 'clusters.parquet'} and figures in {FIGURES}  ({time.time() - t0:.0f}s)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=100, help="clusters for k-means and GMM")
    parser.add_argument("--eps", type=float, default=0.05, help="DBSCAN neighborhood radius (cosine distance)")
    parser.add_argument("--min-samples", type=int, default=5, help="DBSCAN points needed to be a core point")
    parser.add_argument("--alpha", type=float, default=20.0, help="smoothing: pseudo-members at the overall rate")
    parser.add_argument("--sweep", action="store_true", help="also sweep k and plot silhouette / BIC / k-distance")
    args = parser.parse_args()
    run(args.k, args.eps, args.min_samples, args.alpha, args.sweep)


if __name__ == "__main__":
    main()
