"""
build_app.py - packs the model outputs into one offline HTML file.

    python app/build_app.py            # run from the project folder, after cluster.py

Reads outputs/*.csv + outputs/model_params.json, embeds every clustered
customer, the scaler and the centroids, subsets the bundled fonts to WOFF2 and
writes Customer_Segmentation_App.html, a single file that works offline.
The page works out each customer's segment itself from R, F and M; Python's
labels are embedded only so the page can show how many agree.
"""

import base64
import io
import json
import os

import numpy as np
import pandas as pd
from fontTools import subset
from fontTools.ttLib import TTFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
SEGMENTS = ["Champions", "Potential Loyalists", "Lost", "Net Returners"]
RULES = ["Champions", "Loyal", "Potential Loyalists", "At Risk", "Lost"]
FONTS = [("Bitter", 600, "Bitter-SemiBold.ttf"), ("Bitter", 700, "Bitter-Bold.ttf"),
         ("DM Sans", 400, "DMSans-Regular.ttf"), ("DM Sans", 500, "DMSans-Medium.ttf"),
         ("DM Sans", 600, "DMSans-SemiBold.ttf"), ("DM Sans", 700, "DMSans-Bold.ttf")]
UNICODES = list(range(0x20, 0x7F)) + list(range(0xA0, 0x100)) + [
    0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2026, 0x2212, 0x00D7,
    0x2264, 0x2265, 0x2248, 0x2191, 0x2193, 0x2192, 0x00B7, 0x2009, 0x202F]


def font_css():
    rules = []
    for family, weight, fname in FONTS:
        font = TTFont(os.path.join(ROOT, "assets", "fonts", fname))
        opts = subset.Options(); opts.flavor = "woff2"; opts.layout_features = ["kern", "liga", "tnum", "lnum"]
        sub = subset.Subsetter(opts); sub.populate(unicodes=UNICODES); sub.subset(font)
        buf = io.BytesIO(); font.flavor = "woff2"; font.recalcTimestamp = False; font.save(buf)
        b64 = base64.b64encode(buf.getvalue()).decode()
        rules.append(f"@font-face{{font-family:'{family}';font-weight:{weight};font-style:normal;"
                     f"font-display:swap;src:url(data:font/woff2;base64,{b64}) format('woff2')}}")
    return "\n".join(rules)


def box(s):
    q1, med, q3 = np.percentile(s, [25, 50, 75])
    iqr = q3 - q1
    lo = s[s >= q1 - 1.5 * iqr].min(); hi = s[s <= q3 + 1.5 * iqr].max()
    return [round(float(v), 2) for v in (s.min(), lo, q1, med, q3, hi, s.max(), s.mean())]


def build_data():
    cs = pd.read_csv(os.path.join(OUT, "customer_segments.csv"), dtype={"CustomerID": str})
    params = json.load(open(os.path.join(OUT, "model_params.json")))
    prof = pd.read_csv(os.path.join(OUT, "segment_profile.csv"))
    monthly = pd.read_csv(os.path.join(OUT, "monthly_revenue.csv"))
    k_table = pd.read_csv(os.path.join(OUT, "k_selection.csv"))
    recon = pd.read_csv(os.path.join(OUT, "reconciliation.csv"))
    cross = pd.read_csv(os.path.join(OUT, "cluster_vs_rule_based.csv"), index_col=0)
    countries = pd.read_csv(os.path.join(OUT, "country_revenue.csv"))

    cl = cs[cs["status"] == "Clustered"].copy()
    nc = cs[cs["status"] != "Clustered"].copy()
    country_list = sorted(cs["Country"].dropna().unique())
    cidx = {c: i for i, c in enumerate(country_list)}
    seg_of_cluster = {int(k): v for k, v in params["cluster_to_segment"].items()}

    data = {
        "model": {"mean": params["scaler_mean"], "scale": params["scaler_scale"],
                  "centroids": params["centroids_scaled"],
                  "segmentOfCluster": [seg_of_cluster[i] for i in range(params["k"])],
                  "k": params["k"], "randomState": params["random_state"], "nInit": params["n_init"],
                  "silhouette": params["silhouette"], "inertia": round(params["inertia"], 2),
                  "snapshot": params["snapshot_date"], "sklearn": params["sklearn_version"]},
        "countries": country_list,
        "cust": {  # columnar, one entry per clustered customer
            "id": cl["CustomerID"].astype(int).tolist(),
            "r": cl["Recency"].astype(int).tolist(),
            "f": cl["Frequency"].astype(int).tolist(),
            "m": cl["Monetary"].round(2).tolist(),
            "g": cl["GrossPurchaseValue"].round(2).tolist(),
            "c": cl["Country"].map(cidx).tolist(),
            "d": cl["LastPurchase"].str[:10].str.replace("-", "").astype(int).tolist(),
            "rs": cl["rule_segment"].map(RULES.index).tolist(),
            "sc": cl["RFM_score"].astype(int).tolist(),
        },
        # Python's cluster number per customer, same order, used only for the match count
        "pyClusters": "".join(str(int(v)) for v in cl["cluster"]),
        "none": {"id": nc["CustomerID"].astype(int).tolist(), "m": nc["Monetary"].round(2).tolist(),
                 "status": nc["status"].tolist(), "c": nc["Country"].map(cidx).tolist()},
        "profile": prof[["segment", "customers", "customer_share_pct", "net_revenue", "revenue_share_pct",
                         "gross_purchase_value", "avg_recency", "median_recency", "avg_frequency",
                         "median_frequency", "avg_monetary", "median_monetary"]].to_dict("records"),
        "box": {s: {"Recency": box(cl.loc[cl["segment"] == s, "Recency"]),
                    "Frequency": box(cl.loc[cl["segment"] == s, "Frequency"]),
                    "Monetary": box(cl.loc[cl["segment"] == s, "Monetary"])} for s in SEGMENTS},
        "monthly": monthly[["Month", "gross_sales", "returns_and_adjustments", "net_revenue",
                            "invoices", "partial_month"]].values.tolist(),
        "k": k_table[["k", "inertia", "silhouette", "smallest_cluster"]].values.tolist(),
        "recon": recon.drop(columns=["blank_description"]).values.tolist(),
        "cross": {"rows": cross.index.tolist(), "cols": cross.columns.tolist(), "v": cross.values.tolist()},
        "topCountries": countries[["Country", "net_revenue", "share_of_net_pct", "customers"]].head(10).values.tolist(),
        "facts": {
            "rawRows": int(recon.loc[recon["category"] == "TOTAL", "rows"].iloc[0]),
            "dupRows": int(recon.loc[recon["category"].str.startswith("1 "), "rows"].iloc[0]),
            "noIdRows": int(recon.loc[recon["category"] == "TOTAL", "without_CustomerID"].iloc[0]),
            "netRevenueAll": float(recon.loc[recon["category"] == "TOTAL", "net_TotalPrice"].iloc[0]),
            "clustered": int(len(cl)), "notClustered": int(len(nc)), "withId": int(len(cs)),
            "clusteredNet": round(float(cl["Monetary"].sum()), 2),
        },
    }
    return data


def main():
    data = build_data()
    tpl = open(os.path.join(ROOT, "app", "template.html"), encoding="utf-8").read()
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = tpl.replace("/*__FONTS__*/", font_css()).replace("/*__DATA__*/null", payload)
    dest = os.path.join(ROOT, "Customer_Segmentation_App.html")
    with open(dest, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {dest} ({os.path.getsize(dest) / 1024:.0f} KB, {data['facts']['clustered']:,} customers embedded)")


if __name__ == "__main__":
    main()
