"""
charts.py - plotting helpers for the Customer Segmentation notebook.

Kept separate so the notebook reads as analysis. Every function takes the
tables produced by rfm.py / cluster.py, saves a PNG into charts/ and returns
the figure so the notebook can show it inline.

Style: white background, dark navy text, Bitter for titles and DM Sans for
labels. The four segment colours were picked so they stay easy to tell apart
for colour-blind readers too.
"""

import glob
import os

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))

PAPER = "#ffffff"
INK = "#1b2a3a"
MUTED = "#5b6875"
HAIR = "#d5dbe0"
GRID = "#edf0f2"
SERIES = "#2f4858"      # single-series colour (slate ink)
RETURNS = "#a06c88"     # returns & adjustments (dusty plum)
OTHER = "#b4bdc6"       # "Other" / non-product (cool grey)

SEGMENT_COLORS = {
    "Champions": "#0a8a76",            # jade
    "Potential Loyalists": "#e0a00c",  # saffron
    "Lost": "#7056c4",                 # indigo
    "Net Returners": "#cf3f2e",        # brick
}
SEGMENT_ORDER = list(SEGMENT_COLORS)
SOURCE = "Source: Online Retail II (UCI Machine Learning Repository), 1 Dec 2009 to 9 Dec 2011"


def setup(font_dir=os.path.join(HERE, "assets", "fonts")):
    """Register the bundled fonts (if present) and set a quiet light theme."""
    for path in glob.glob(os.path.join(font_dir, "*.ttf")):
        font_manager.fontManager.addfont(path)
    have = {f.name for f in font_manager.fontManager.ttflist}
    sans = "DM Sans" if "DM Sans" in have else "DejaVu Sans"
    matplotlib.rcParams.update({
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
        "font.family": sans, "font.size": 10,
        "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": HAIR,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": 600,
        "axes.titlecolor": INK, "axes.titlepad": 10,
        "legend.frameon": False, "legend.fontsize": 9,
        "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.25,
    })


def _serif():
    have = {f.name for f in font_manager.fontManager.ttflist}
    return "Bitter" if "Bitter" in have else "DejaVu Serif"


def _headline(fig, title, subtitle=None, source=True, top=0.9):
    fig.text(0.012, 0.985, title, fontsize=17, fontfamily=_serif(), fontweight=600,
             color=INK, va="top", ha="left")
    if subtitle:
        fig.text(0.012, 0.925, subtitle, fontsize=10, color=MUTED, va="top", ha="left")
    if source:
        fig.text(0.012, -0.015, SOURCE, fontsize=7.5, color=MUTED, ha="left", va="top")
    fig.subplots_adjust(top=top)


def _money(x, _=None):
    a = abs(x)
    sign = "-" if x < 0 else ""
    if a >= 1e6:
        return f"{sign}£{a / 1e6:.1f}M"
    if a >= 1e3:
        return f"{sign}£{a / 1e3:.0f}k"
    return f"{sign}£{a:.0f}"


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path)
    return path


# ----------------------------------------------------------------------------
# EDA
# ----------------------------------------------------------------------------
def monthly_revenue(monthly, out_dir):
    m = monthly.copy()
    x = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(12, 5.6))
    partial = m["partial_month"].values
    for i, row in m.iterrows():
        hatch = "////" if row["partial_month"] else None
        ax.bar(i, row["gross_sales"], width=0.72, color=SERIES, alpha=0.45 if row["partial_month"] else 1,
               hatch=hatch, edgecolor=PAPER, linewidth=0)
        ax.bar(i, row["returns_and_adjustments"], width=0.72, color=RETURNS,
               alpha=0.45 if row["partial_month"] else 1, hatch=hatch, edgecolor=PAPER, linewidth=0)
    ax.plot(x, m["net_revenue"], color=INK, lw=2, marker="o", ms=4.5,
            markerfacecolor=PAPER, markeredgewidth=1.6, zorder=5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_money))
    labels = [pd.Period(p).strftime("%b") + ("\n" + pd.Period(p).strftime("%Y") if pd.Period(p).month in (1, 12) and (i == 0 or pd.Period(p).month == 1) else "")
              for i, p in enumerate(m["Month"])]
    ax.set_xticks(x, labels)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.7, len(m) - 0.3)
    peak = m["net_revenue"].idxmax()
    ax.annotate(f"Peak: {pd.Period(m.loc[peak, 'Month']).strftime('%b %Y')}\nnet {_money(m.loc[peak, 'net_revenue'])}",
                (peak, m.loc[peak, "gross_sales"]), xytext=(-70, 8), textcoords="offset points",
                fontsize=9, color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    labels[-1] = labels[-1] + "*" if partial[-1] else labels[-1]
    ax.set_xticks(x, labels)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(color=SERIES, label="Gross sales"),
                       Patch(color=RETURNS, label="Returns & adjustments"),
                       Line2D([], [], color=INK, marker="o", markerfacecolor=PAPER, label="Net revenue"),
                       Patch(facecolor=OTHER, hatch="////", edgecolor=PAPER, label="* Partial month (1-9 Dec 2011)")],
              loc="upper left", ncols=4, bbox_to_anchor=(0, 1.04))
    _headline(fig, "Every November the shop nearly doubles",
              f"Monthly sales from all {int(m['rows'].sum()):,} unique rows, including returns and rows without a CustomerID",
              top=0.84)
    return _save(fig, out_dir, "01_monthly_revenue.png"), fig


def country_revenue(countries, out_dir):
    top = countries.head(10)
    rest = countries.iloc[10:]
    rows = list(zip(top["Country"], top["net_revenue"], top["share_of_net_pct"]))
    rows.append((f"Other ({len(rest)} countries)", rest["net_revenue"].sum(), rest["share_of_net_pct"].sum()))
    fig, ax = plt.subplots(figsize=(11, 6))
    y = np.arange(len(rows))[::-1]
    for yi, (name, val, share) in zip(y, rows):
        is_other = name.startswith("Other")
        ax.barh(yi, val, height=0.62, color=OTHER if is_other else SERIES)
        ax.text(val + countries["net_revenue"].max() * 0.01, yi, f"{_money(val)}  ({share:.1f}%)",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelsize=10, labelcolor=INK)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_money))
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, countries["net_revenue"].max() * 1.18)
    fig.subplots_adjust(left=0.17)
    _headline(fig, f"{top.iloc[0]['Country']} brings in {top.iloc[0]['share_of_net_pct']:.0f}% of net revenue",
              f"Net revenue by country: top 10 of {len(countries)} shown, the other {len(rest)} grouped. Full table: country_revenue.csv",
              top=0.86)
    return _save(fig, out_dir, "02_country_revenue.png"), fig


def top_products(products, out_dir):
    prod = products[products["is_product"]].head(10)
    nonp = products[~products["is_product"]]
    rows = [(f"{d.title()}  ({c})", v, False) for c, d, v in zip(prod["StockCode"], prod["Description"], prod["net_revenue"])]
    rows.append((f"Non-product codes ({len(nonp)} codes: postage, fees, adjustments...)", nonp["net_revenue"].sum(), True))
    fig, ax = plt.subplots(figsize=(11, 6.2))
    y = np.arange(len(rows))[::-1]
    span = max(v for _, v, _ in rows)
    for yi, (name, val, np_bar) in zip(y, rows):
        ax.barh(yi, val, height=0.62, color=OTHER if np_bar else SERIES, hatch="////" if np_bar else None,
                edgecolor=PAPER if not np_bar else "#8a96a3", linewidth=0)
        offset = span * 0.01
        ax.text(val + offset if val >= 0 else offset, yi, _money(val), va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelsize=9.5, labelcolor=INK)
    ax.axvline(0, color=INK, lw=0.8)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_money))
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(0, nonp["net_revenue"].sum()) * 1.6, span * 1.15)
    fig.subplots_adjust(left=0.36)
    _headline(fig, "A three-tier cake stand is the best seller",
              f"Top 10 of {len(products) - len(nonp):,} products by net revenue. Non-product codes get one bar and are not ranked",
              top=0.86)
    return _save(fig, out_dir, "03_top_products.png"), fig


def order_values(invoices, out_dir):
    v = invoices["order_value"]
    pos = v[v > 0]
    zero, neg = int((v == 0).sum()), int((v < 0).sum())
    fig, ax = plt.subplots(figsize=(11, 5.4))
    bins = np.logspace(np.log10(pos.min()), np.log10(pos.max()), 70)
    with_id = invoices.loc[v > 0, "has_customer_id"]
    ax.hist([pos[with_id], pos[~with_id]], bins=bins, stacked=True, color=[SERIES, OTHER],
            label=[f"With CustomerID ({int(with_id.sum()):,})", f"No CustomerID ({int((~with_id).sum()):,})"],
            edgecolor=PAPER, linewidth=0.6)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x:g}" if x < 1 else _money(x)))
    med = pos.median()
    ax.axvline(med, color=INK, lw=1.4)
    ax.text(med * 1.6, ax.get_ylim()[1] * 0.55, f"median\n£{med:,.0f}", fontsize=9.5, color=INK, fontweight=600)
    ax.set_xlabel("Order value per invoice (log scale)")
    ax.set_ylabel("Invoices")
    ax.legend(loc="upper right")
    ax.text(0.01, 0.97, f"{len(v):,} purchase invoices\n{len(pos):,} drawn here\n"
                        f"{zero:,} worth exactly £0 and {neg} below £0\n(no place on a log axis; counted, not dropped)",
            transform=ax.transAxes, va="top", fontsize=8.5, color=MUTED)
    _headline(fig, "Most orders are worth £100 to £1,000",
              "One value per purchase invoice (not a cancellation, positive quantities), with or without a CustomerID",
              top=0.85)
    return _save(fig, out_dir, "04_order_value_distribution.png"), fig


# ----------------------------------------------------------------------------
# Modelling
# ----------------------------------------------------------------------------
def feature_transforms(seg, X_scaled, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    raw = [("Recency (days)", seg["Recency"]), ("Frequency (invoices)", seg["Frequency"]),
           ("Monetary (£, net)", seg["Monetary"])]
    after = ["Recency, scaled", "log1p(Frequency), scaled", "signed log1p(Monetary), scaled"]
    for j, (lab, s) in enumerate(raw):
        ax = axes[0, j]
        ax.hist(s, bins=60, color=OTHER, edgecolor=PAPER, linewidth=0.4)
        ax.set_title(lab)
        ax.text(0.97, 0.9, f"skew {s.skew():.1f}", transform=ax.transAxes, ha="right", fontsize=9, color=MUTED)
        if j == 2:
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(_money))
        ax = axes[1, j]
        col = X_scaled[:, j]
        ax.hist(col, bins=60, color=SERIES, edgecolor=PAPER, linewidth=0.4)
        ax.set_title(after[j])
        ax.text(0.97, 0.9, f"skew {pd.Series(col).skew():.1f}", transform=ax.transAxes, ha="right", fontsize=9, color=MUTED)
    n_le0 = int((seg["Monetary"] <= 0).sum())
    axes[1, 2].annotate(f"{n_le0} customers with net\nMonetary of £0 or less\n(negatives kept, not dropped)",
                        xy=(X_scaled[:, 2].min(), 2), xytext=(4, 60),
                        textcoords="offset points", fontsize=8.5, color=MUTED,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    axes[0, 0].set_ylabel("Customers"); axes[1, 0].set_ylabel("Customers")
    fig.text(0.012, 0.865, "BEFORE", fontsize=8, color=MUTED, fontweight=700)
    fig.text(0.012, 0.445, "AFTER", fontsize=8, color=MUTED, fontweight=700)
    fig.subplots_adjust(hspace=0.45, wspace=0.22)
    _headline(fig, "Taming the long tails before clustering",
              "Raw RFM values (top) and the transformed, standardised features K-Means sees (bottom), all 5,878 customers",
              top=0.84)
    return _save(fig, out_dir, "05_feature_transforms.png"), fig


def k_selection(k_table, chosen, runner_up, out_dir):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    kt = k_table.set_index("k")
    for ax, col, title in [(a1, "inertia", "Elbow: inertia (lower is tighter)"),
                           (a2, "silhouette", "Silhouette (higher is better separated)")]:
        ax.plot(k_table["k"], k_table[col], color=SERIES, lw=2, marker="o", ms=6,
                markerfacecolor=PAPER, markeredgewidth=1.6)
        c, ru = kt.loc[chosen, col], kt.loc[runner_up, col]
        ax.scatter([chosen], [c], s=150, color=SEGMENT_COLORS["Champions"], zorder=5, edgecolor=PAPER, linewidth=2)
        ax.scatter([runner_up], [ru], s=150, facecolor=PAPER, edgecolor=MUTED, linewidth=1.6, zorder=5)
        lo, hi = k_table[col].min(), k_table[col].max()
        ax.set_ylim(lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.12)
        arrow = dict(arrowstyle="-", color=MUTED, lw=0.8)
        if col == "inertia":
            ax.annotate(f"k = {chosen} (chosen)", (chosen, c), xytext=(12, 10), textcoords="offset points",
                        fontsize=9, color=INK, fontweight=600)
            ax.annotate(f"k = {runner_up} (runner-up)", (runner_up, ru), xytext=(12, -4), textcoords="offset points",
                        fontsize=9, color=MUTED)
        else:   # labels sit in the empty lower-left area, joined by leader lines
            ax.annotate(f"k = {chosen} (chosen)\nsilhouette {c:.3f}", (chosen, c), xytext=(4.7, c - (hi - lo) * 0.05),
                        textcoords="data", fontsize=9, color=INK, fontweight=600, va="center", arrowprops=arrow)
            ax.annotate(f"k = {runner_up} (runner-up)\nsilhouette {ru:.3f}", (runner_up, ru),
                        xytext=(2.15, lo + (hi - lo) * 0.45), textcoords="data", fontsize=9, color=MUTED,
                        va="center", arrowprops=arrow)
        ax.set_title(title)
        ax.set_xticks(k_table["k"])
        ax.set_xlabel("Number of clusters k")
    _headline(fig, "Four clusters: best silhouette, right at the elbow",
              "K-Means (random_state=42, n_init=10) fitted on all 5,878 clustered customers for each k from 2 to 10",
              top=0.8)
    return _save(fig, out_dir, "06_k_selection.png"), fig


def _segment_legend(ax, seg, **kw):
    from matplotlib.lines import Line2D
    counts = seg["segment"].value_counts()
    handles = [Line2D([], [], marker="o", ls="", color=SEGMENT_COLORS[s], ms=8,
                      label=f"{s} ({counts.get(s, 0):,})") for s in SEGMENT_ORDER]
    ax.legend(handles=handles, **kw)


def pca_scatter(seg, explained, out_dir):
    fig, ax = plt.subplots(figsize=(11, 6.8))
    for s in SEGMENT_ORDER:
        d = seg[seg["segment"] == s]
        ax.scatter(d["PC1"], d["PC2"], s=11, color=SEGMENT_COLORS[s], alpha=0.7,
                   edgecolor=PAPER, linewidth=0.3)
    for s in SEGMENT_ORDER:
        d = seg[seg["segment"] == s]
        cx, cy = d["PC1"].median(), d["PC2"].median()
        ax.text(cx, cy, s, fontsize=10.5, fontweight=700, color=INK, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.35", fc=PAPER, ec=SEGMENT_COLORS[s], lw=1.4))
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.0f}% of variance)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.0f}% of variance)")
    _segment_legend(ax, seg, loc="lower right")
    _headline(fig, "Four groups, seen from above",
              f"Every clustered customer projected onto two principal components ({sum(explained) * 100:.0f}% of the variance)",
              top=0.86)
    return _save(fig, out_dir, "07_pca_scatter.png"), fig


def rfm_3d(seg, out_dir):
    fig = plt.figure(figsize=(11, 7.6))
    ax = fig.add_axes([-0.06, -0.06, 1.0, 0.98], projection="3d")
    ax.set_facecolor(PAPER)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.set_pane_color((0.975, 0.98, 0.985, 1))
        pane._axinfo["grid"]["color"] = GRID
    for s in SEGMENT_ORDER:
        d = seg[seg["segment"] == s]
        ax.scatter(d["Recency"], d["Frequency_log1p"], d["Monetary_signed_log1p"], s=7,
                   color=SEGMENT_COLORS[s], alpha=0.65, depthshade=False)
    ax.set_xlabel("Recency (days)", labelpad=8)
    ax.set_ylabel("log1p(Frequency)", labelpad=8)
    ax.set_zlabel("signed log1p(Monetary)", labelpad=8)
    ax.view_init(elev=18, azim=-58)
    _segment_legend(ax, seg, loc="upper left", bbox_to_anchor=(0.02, 0.9))
    ax.set_box_aspect((1.25, 1, 0.85), zoom=1.05)
    _headline(fig, "The same customers in RFM space",
              "Recency in days, Frequency and Monetary on their log scales; colour = K-Means segment",
              top=0.9)
    return _save(fig, out_dir, "08_rfm_3d.png"), fig


def segment_boxplots(seg, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4))
    specs = [("Recency", "Recency (days since last purchase)", "linear"),
             ("Frequency", "Frequency (purchase invoices, log)", "log"),
             ("Monetary", "Monetary (net £, symmetric log)", "symlog")]
    for ax, (col, title, scale) in zip(axes, specs):
        data = [seg.loc[seg["segment"] == s, col] for s in SEGMENT_ORDER]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=True,
                        medianprops=dict(color=INK, lw=1.6),
                        flierprops=dict(marker="o", ms=2.5, alpha=0.35, markeredgewidth=0),
                        whiskerprops=dict(color=MUTED, lw=1), capprops=dict(color=MUTED, lw=1))
        for patch, fl, s in zip(bp["boxes"], bp["fliers"], SEGMENT_ORDER):
            patch.set_facecolor(SEGMENT_COLORS[s] + "33"); patch.set_edgecolor(SEGMENT_COLORS[s]); patch.set_linewidth(1.6)
            fl.set_markerfacecolor(SEGMENT_COLORS[s])
        ax.set_xticks(range(1, 5), [s.replace(" ", "\n") for s in SEGMENT_ORDER])
        ax.tick_params(axis="x", length=0, labelcolor=INK)
        ax.grid(axis="x", visible=False)
        if scale == "log":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        elif scale == "symlog":
            ax.set_yscale("symlog", linthresh=100)
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(_money))
            ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(title, fontsize=10)
    fig.subplots_adjust(wspace=0.3)
    _headline(fig, "What separates the segments",
              "Distribution of R, F and M per K-Means segment. Dots are customers beyond the whiskers (kept in the model)",
              top=0.82)
    return _save(fig, out_dir, "09_segment_boxplots.png"), fig


def size_and_revenue(profile, out_dir):
    p = profile.set_index("segment").reindex(SEGMENT_ORDER)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    y = np.arange(len(p))[::-1]
    for ax, col, lab, fmt in [(a1, "customers", "Customers", lambda r: f"{int(r['customers']):,}  ({r['customer_share_pct']:.1f}%)"),
                              (a2, "revenue_share_pct", "Share of net revenue (%)", lambda r: f"{r['revenue_share_pct']:.1f}%  ({_money(r['net_revenue'])})")]:
        vals = p[col].values
        ax.barh(y, vals, height=0.6, color=[SEGMENT_COLORS[s] for s in p.index])
        span = max(vals)
        for yi, (_, r) in zip(y, p.iterrows()):
            v = r[col]
            ax.text(max(v, 0) + span * 0.02, yi, fmt(r), va="center", fontsize=9, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(lab)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(min(0, vals.min()) - span * 0.02, span * 1.45)
    a1.set_yticks(y, p.index)
    a1.tick_params(axis="y", length=0, labelsize=10, labelcolor=INK)
    ch = p.loc["Champions"]
    _headline(fig, f"{ch['customer_share_pct']:.0f}% of customers bring in {ch['revenue_share_pct']:.0f}% of net revenue",
              "Size of each K-Means segment and its share of total net revenue (returns already subtracted)",
              top=0.8)
    return _save(fig, out_dir, "10_segment_size_revenue.png"), fig


def cluster_vs_rule(crosstab, out_dir):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("slate", ["#f3f5f7", "#9fb1bd", SERIES])
    fig, ax = plt.subplots(figsize=(10.5, 5))
    vals = crosstab.values
    ax.imshow(vals, cmap=cmap, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, f"{v:,}" if v else "-", ha="center", va="center", fontsize=10,
                    color=PAPER if v > vals.max() * 0.55 else INK, fontweight=600 if v else 400)
    ax.set_xticks(range(vals.shape[1]), crosstab.columns)
    ax.set_yticks(range(vals.shape[0]), crosstab.index)
    ax.tick_params(length=0, labelcolor=INK)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Rule-based segment (quintile R, F, M scores)")
    ax.set_ylabel("K-Means segment")
    ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
    same = sum(int(crosstab.loc[n, n]) for n in crosstab.index if n in crosstab.columns)
    _headline(fig, "Where clustering and quintile scoring agree",
              f"Customers in each pairing. Same name for {same:,} of {int(vals.sum()):,} customers "
              f"({100 * same / vals.sum():.0f}%)", top=0.78)
    return _save(fig, out_dir, "11_cluster_vs_rule_based.png"), fig
