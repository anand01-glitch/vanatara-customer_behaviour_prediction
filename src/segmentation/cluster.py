"""Customer segmentation: K-Means (k via elbow + silhouette) and GMM/DBSCAN comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

SEG_FEATURES = [
    "recency_days",
    "frequency",
    "monetary_total",
    "avg_basket_size",
    "gap_mean",
    "discount_sensitivity",
]
_LOG_FEATURES = ["frequency", "monetary_total", "avg_basket_size", "gap_mean"]


def _prep(features: pd.DataFrame, scaler: StandardScaler | None = None):
    X = features[SEG_FEATURES].copy()
    for c in _LOG_FEATURES:
        X[c] = np.log1p(X[c].clip(lower=0))
    if scaler is None:
        scaler = StandardScaler().fit(X)
    return scaler.transform(X), scaler


def _safe_scores(X, labels):
    mask = labels != -1
    if len(set(labels[mask])) < 2:
        return {"silhouette": float("nan"), "davies_bouldin": float("nan")}
    sample = min(len(X), 4000)
    return {
        "silhouette": float(
            silhouette_score(
                X[mask], labels[mask], sample_size=min(sample, mask.sum()), random_state=0
            )
        ),
        "davies_bouldin": float(davies_bouldin_score(X[mask], labels[mask])),
    }


def name_segments(profile: pd.DataFrame) -> dict[int, str]:
    """Business-readable labels from cluster means relative to the overall median customer."""
    med = profile[["recency_days", "frequency", "monetary_total"]].median()
    names: dict[int, str] = {}
    for seg, row in profile.iterrows():
        recent = row["recency_days"] <= med["recency_days"]
        freq = row["frequency"] >= med["frequency"]
        value = row["monetary_total"] >= med["monetary_total"]
        if recent and freq and value:
            label = "Champions (active, frequent, high-value)"
        elif not recent and value:
            label = "Lapsed high-value"
        elif recent and freq and not value:
            label = "Active low-value regulars"
        elif recent and not freq:
            label = "New or occasional buyers"
        elif not recent and freq:
            label = "Drifting regulars"
        else:
            label = "Dormant low-value"
        names[int(seg)] = label
    # disambiguate identical labels using basket size, then a counter
    basket_med = profile["avg_basket_size"].median()
    counts: dict[str, int] = {}
    for label in names.values():
        counts[label] = counts.get(label, 0) + 1
    for seg in sorted(names):
        if counts[names[seg]] > 1:
            big = profile.loc[seg, "avg_basket_size"] >= basket_med
            names[seg] = f"{names[seg]} - {'bulk-basket' if big else 'small-basket'}"
    seen: dict[str, int] = {}
    for seg in sorted(names):
        seen[names[seg]] = seen.get(names[seg], 0) + 1
        if seen[names[seg]] > 1:
            names[seg] = f"{names[seg]} #{seen[names[seg]]}"
    return names


def run_segmentation(features: pd.DataFrame, cfg: dict) -> dict:
    """Fit K-Means (k chosen by silhouette) plus a GMM/DBSCAN comparison."""
    seed = cfg["seed"]
    X, scaler = _prep(features)
    k_lo, k_hi = cfg["segmentation"]["k_range"]
    sweep = []
    for k in range(k_lo, k_hi + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        sweep.append({"k": k, "inertia": float(km.inertia_), **_safe_scores(X, km.labels_)})
    sweep_df = pd.DataFrame(sweep)
    best_k = int(sweep_df.loc[sweep_df["silhouette"].idxmax(), "k"])
    km = KMeans(n_clusters=best_k, n_init=10, random_state=seed).fit(X)
    labels = km.labels_

    g_lo, g_hi = cfg["segmentation"]["gmm_components_range"]
    gmm_fits = [
        (n, GaussianMixture(n, random_state=seed, n_init=2).fit(X)) for n in range(g_lo, g_hi + 1)
    ]
    n_best, gmm = min(gmm_fits, key=lambda t: t[1].bic(X))
    gmm_labels = gmm.predict(X)
    db = DBSCAN(
        eps=cfg["segmentation"]["dbscan_eps"], min_samples=cfg["segmentation"]["dbscan_min_samples"]
    ).fit(X)

    comparison = pd.DataFrame(
        [
            {"algorithm": "kmeans", "n_clusters": best_k, **_safe_scores(X, labels)},
            {"algorithm": "gmm", "n_clusters": n_best, **_safe_scores(X, gmm_labels)},
            {
                "algorithm": "dbscan",
                "n_clusters": int(len(set(db.labels_) - {-1})),
                "noise_fraction": float((db.labels_ == -1).mean()),
                **_safe_scores(X, db.labels_),
            },
        ]
    )

    seg_df = features.assign(segment_id=labels)
    profile = seg_df.groupby("segment_id")[SEG_FEATURES + ["engagement_score"]].mean()
    profile["customers"] = seg_df.groupby("segment_id").size()
    names = name_segments(profile)
    profile["segment_label"] = profile.index.map(names)
    return {
        "kmeans": km,
        "scaler": scaler,
        "labels": labels,
        "k_sweep": sweep_df,
        "comparison": comparison,
        "profile": profile,
        "names": names,
        "best_k": best_k,
        "X": X,
    }


def assign_segments(
    features: pd.DataFrame, km: KMeans, scaler: StandardScaler, names: dict
) -> pd.DataFrame:
    """Assign new customers to existing segments."""
    X, _ = _prep(features, scaler)
    ids = km.predict(X)
    return pd.DataFrame(
        {"segment_id": ids, "segment_label": [names[int(i)] for i in ids]}, index=features.index
    )
