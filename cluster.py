"""
cluster.py - Customer Segmentation Analysis, part 2 of 2
=========================================================

Runs the full rfm.py pipeline, then clusters every customer who made a
purchase with K-Means on transformed RFM features, names the segments,
compares them with classic quintile RFM scoring and exports everything the
notebook and the HTML app need.

Usage
-----
    python cluster.py data/online_retail_II.csv.gz            # writes to ./outputs
    python cluster.py data/online_retail_II.csv.gz --out results

Gives the same tables as the notebook (the notebook's last cell checks this).
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import rfm as rfm_module

RANDOM_STATE = 42
N_INIT = 10
K_RANGE = range(2, 11)
CHOSEN_K = 4          # decided from the elbow + silhouette results (see README)
FEATURES = ["Recency_days", "Frequency_log1p", "Monetary_signed_log1p"]

SEGMENT_ORDER = ["Champions", "Potential Loyalists", "Lost", "Net Returners"]
RULE_ORDER = ["Champions", "Loyal", "Potential Loyalists", "At Risk", "Lost"]


# ----------------------------------------------------------------------------
# Transform + scale
# ----------------------------------------------------------------------------
def signed_log1p(x):
    """sign(x) * log(1 + |x|): behaves like log1p for positives, keeps negatives negative."""
    return np.sign(x) * np.log1p(np.abs(x))


def make_features(rfm):
    """Recency stays in days; Frequency -> log1p; Monetary -> signed log1p."""
    return pd.DataFrame({
        "Recency_days": rfm["Recency"].astype(float),
        "Frequency_log1p": np.log1p(rfm["Frequency"].astype(float)),
        "Monetary_signed_log1p": signed_log1p(rfm["Monetary"].astype(float)),
    }, index=rfm.index)


def scale(features):
    scaler = StandardScaler()
    X = scaler.fit_transform(features[FEATURES])
    return X, scaler


# ----------------------------------------------------------------------------
# Choosing k
# ----------------------------------------------------------------------------
def evaluate_k(X, k_range=K_RANGE):
    """Inertia (elbow) and silhouette for each k, using every clustered customer."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT).fit(X)
        sizes = np.bincount(km.labels_)
        rows.append({"k": k, "inertia": round(km.inertia_, 2),
                     "silhouette": round(silhouette_score(X, km.labels_), 4),
                     "smallest_cluster": int(sizes.min()), "largest_cluster": int(sizes.max())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Fit + name
# ----------------------------------------------------------------------------
def fit_kmeans(X, k=CHOSEN_K):
    return KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT).fit(X)


def name_segments(rfm, labels):
    """Give each cluster a business name from its median R, F and M.

    Net Returners       -> the cluster whose median Monetary is <= 0
    Champions           -> highest median Frequency
    Lost                -> highest median Recency (longest since last purchase)
    Potential Loyalists -> the remaining cluster
    """
    prof = rfm.assign(cluster=labels).groupby("cluster")[["Recency", "Frequency", "Monetary"]].median()
    names, left = {}, list(prof.index)
    net = prof.loc[left, "Monetary"].idxmin()
    if prof.loc[net, "Monetary"] <= 0:
        names[net] = "Net Returners"; left.remove(net)
    champ = prof.loc[left, "Frequency"].idxmax(); names[champ] = "Champions"; left.remove(champ)
    lost = prof.loc[left, "Recency"].idxmax(); names[lost] = "Lost"; left.remove(lost)
    for c in left:
        names[c] = "Potential Loyalists"
    return names


def segment_profile(seg):
    total = seg["Monetary"].sum()
    g = seg.groupby("segment")
    p = pd.DataFrame({
        "customers": g.size(),
        "customer_share_pct": (100 * g.size() / len(seg)).round(2),
        "net_revenue": g["Monetary"].sum().round(2),
        "revenue_share_pct": (100 * g["Monetary"].sum() / total).round(2),
        "gross_purchase_value": g["GrossPurchaseValue"].sum().round(2),
        "avg_recency": g["Recency"].mean().round(1),
        "median_recency": g["Recency"].median(),
        "avg_frequency": g["Frequency"].mean().round(2),
        "median_frequency": g["Frequency"].median(),
        "avg_monetary": g["Monetary"].mean().round(2),
        "median_monetary": g["Monetary"].median().round(2),
        "cluster": g["cluster"].first(),
    }).reindex(SEGMENT_ORDER)
    return p.reset_index()


# ----------------------------------------------------------------------------
# Rule-based RFM (quintiles) for comparison
# ----------------------------------------------------------------------------
def quintile_score(values, higher_is_better=True):
    """Score 1-5 by quintile. rank(method='first') breaks ties (many F = 1) by CustomerID order."""
    ranks = values.rank(method="first", ascending=higher_is_better)
    return pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)


def rule_based_segments(rfm):
    s = pd.DataFrame(index=rfm.index)
    s["R_score"] = quintile_score(rfm["Recency"], higher_is_better=False)   # recent = 5
    s["F_score"] = quintile_score(rfm["Frequency"])
    s["M_score"] = quintile_score(rfm["Monetary"])
    s["RFM_score"] = s["R_score"].astype(str) + s["F_score"].astype(str) + s["M_score"].astype(str)
    fm = s["F_score"] + s["M_score"]                     # 2..10
    recent = s["R_score"] >= 3
    s["rule_segment"] = np.select(
        [(s["R_score"] >= 4) & (fm >= 8),
         recent & (fm >= 6),
         recent,
         ~recent & (fm >= 6)],
        ["Champions", "Loyal", "Potential Loyalists", "At Risk"], default="Lost")
    return s


# ----------------------------------------------------------------------------
# Whole run
# ----------------------------------------------------------------------------
def run_clustering(r):
    rfm = r["rfm"]
    feats = make_features(rfm)
    X, scaler = scale(feats)
    k_table = evaluate_k(X)
    km = fit_kmeans(X)
    names = name_segments(rfm, km.labels_)

    seg = rfm.copy()
    seg["cluster"] = km.labels_
    seg["segment"] = seg["cluster"].map(names)
    seg = seg.join(rule_based_segments(rfm))
    seg = seg.join(feats)

    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    pcs = pca.transform(X)
    seg["PC1"], seg["PC2"] = pcs[:, 0], pcs[:, 1]

    profile = segment_profile(seg)
    crosstab = pd.crosstab(seg["segment"], seg["rule_segment"]).reindex(
        index=SEGMENT_ORDER, columns=RULE_ORDER, fill_value=0)

    params = {
        "k": int(CHOSEN_K), "random_state": RANDOM_STATE, "n_init": N_INIT,
        "sklearn_version": sklearn.__version__,
        "snapshot_date": str(rfm_module.SNAPSHOT_DATE.date()),
        "features": FEATURES,
        "transforms": {"Recency_days": "x (days)", "Frequency_log1p": "log(1 + x)",
                       "Monetary_signed_log1p": "sign(x) * log(1 + |x|)"},
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "centroids_scaled": km.cluster_centers_.tolist(),
        "cluster_to_segment": {int(c): n for c, n in names.items()},
        "pca_components": pca.components_.tolist(),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "inertia": float(km.inertia_),
        "silhouette": float(k_table.loc[k_table["k"] == CHOSEN_K, "silhouette"].iloc[0]),
    }
    return {"segments": seg, "profile": profile, "k_table": k_table, "crosstab": crosstab,
            "params": params, "model": km, "scaler": scaler, "pca": pca}


def customer_table(r, c):
    """One row per CustomerID (clustered AND not clustered)."""
    seg = c["segments"]
    clustered = seg[["Country", "Recency", "Frequency", "Monetary", "GrossPurchaseValue",
                     "LastPurchase", "cluster", "segment", "R_score", "F_score", "M_score",
                     "RFM_score", "rule_segment"]].copy()
    clustered["status"] = "Clustered"
    npc = r["no_purchase"][["Country", "Monetary", "status"]].copy()
    npc["GrossPurchaseValue"] = 0.0
    npc["segment"] = npc["status"]
    out = pd.concat([clustered, npc]).sort_index()
    out["cluster"] = out["cluster"].astype("Int64")
    for col in ["Recency", "Frequency", "R_score", "F_score", "M_score"]:
        out[col] = out[col].astype("Int64")
    out["LastPurchase"] = pd.to_datetime(out["LastPurchase"]).dt.strftime("%Y-%m-%d %H:%M")
    out.index.name = "CustomerID"
    return out.reset_index()


def write_outputs(r, c, out):
    rfm_module.write_tables(r, out)
    customer_table(r, c).to_csv(os.path.join(out, "customer_segments.csv"), index=False)
    c["profile"].to_csv(os.path.join(out, "segment_profile.csv"), index=False)
    c["k_table"].to_csv(os.path.join(out, "k_selection.csv"), index=False)
    c["crosstab"].to_csv(os.path.join(out, "cluster_vs_rule_based.csv"))
    with open(os.path.join(out, "model_params.json"), "w") as f:
        json.dump(c["params"], f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="path to online_retail_II.csv or .csv.gz")
    ap.add_argument("--out", default="outputs", help="folder for the output tables")
    args = ap.parse_args()

    r = rfm_module.run_pipeline(args.csv)
    rfm_module.print_summary(r)
    c = run_clustering(r)
    print("\nK SELECTION"); print(c["k_table"].to_string(index=False))
    print(f"\nChosen k = {CHOSEN_K}")
    print("\nSEGMENTS"); print(c["profile"].to_string(index=False))
    agree = (c["segments"]["segment"] == c["segments"]["rule_segment"]).sum()
    print(f"\nSame name in K-Means and quintile scoring: {agree} of {len(c['segments'])}")
    write_outputs(r, c, args.out)
    print(f"\nAll tables written to {args.out}/")


if __name__ == "__main__":
    main()
