"""
rfm.py - Customer Segmentation Analysis, part 1 of 2
=====================================================

Loads the Online Retail II CSV, cleans it without throwing information away,
builds a row-by-row reconciliation, produces the EDA tables and the
Recency / Frequency / Monetary (RFM) table for every customer.

Usage
-----
    python rfm.py data/online_retail_II.csv.gz            # writes to ./outputs
    python rfm.py data/online_retail_II.csv.gz --out results

Only one rule deletes rows: exact duplicates (a second copy of a row that is
already in the data). Everything else is *flagged* and used somewhere.
"""

import argparse
import os

import numpy as np
import pandas as pd

RAW_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity",
               "InvoiceDate", "Price", "Customer ID", "Country"]
SNAPSHOT_DATE = pd.Timestamp("2011-12-10")   # day after the last invoice
PARTIAL_MONTH = "2011-12"                   # data stops on 9 Dec 2011

# Non-product StockCodes are *found* in two passes (see find_non_product_codes):
#   pass 1: codes that do not start with five digits, minus merchandise families
#   pass 2: five-digit codes whose usual description is a service, not an item
MERCHANDISE_FAMILIES = ("DCGS", "SP")       # dotcom gift-shop items, e.g. DCGS0058 "MISO PRETTY GUM"
SERVICE_DESCRIPTION_PATTERN = r"GIFT VOUCHER|^NEXT DAY CARRIAGE$|ADJUSTMENT$"


# ----------------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------------
def load_raw(path):
    """Read every row as-is. Text columns stay text so nothing is mangled."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cannot find the data file: {path}")
    df = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str,
                                  "Description": str, "Country": str,
                                  "Customer ID": "float64"})
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected file layout, missing columns: {missing}")
    return df


def standardise_columns(df):
    """Step 1: rename Customer ID, parse dates, store the ID as clean text."""
    df = df.rename(columns={"Customer ID": "CustomerID"}).copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="%Y-%m-%d %H:%M:%S")
    # 13085.0 -> "13085" ; blank stays missing (<NA>)
    df["CustomerID"] = df["CustomerID"].astype("Int64").astype("string")
    return df


def normalise_text(df):
    """Step 2: trim spaces, collapse double spaces, upper-case codes and names.

    Returns the cleaned frame plus how many rows each change touched.
    """
    df = df.copy()
    old_code, old_desc = df["StockCode"].copy(), df["Description"].copy()
    df["StockCode"] = df["StockCode"].str.strip().str.upper()
    df["Description"] = (df["Description"].str.strip()
                         .str.replace(r"\s+", " ", regex=True)
                         .str.upper()
                         .replace("", np.nan))
    touched = {
        "StockCode changed": int((old_code != df["StockCode"]).sum()),
        "Description changed": int((old_desc.fillna("") != df["Description"].fillna("")).sum()),
        "raw StockCode spellings": int(old_code.nunique()),
        "StockCodes after": int(df["StockCode"].nunique()),
    }
    return df, touched


def mark_duplicates(df):
    """Step 3 helper: True for every row that repeats an earlier row exactly."""
    return df.duplicated(keep="first")


# ----------------------------------------------------------------------------
# 2. Flags
# ----------------------------------------------------------------------------
def most_frequent_description(df):
    """Most frequent non-blank Description per StockCode (ties -> alphabetical)."""
    counts = (df.dropna(subset=["Description"])
                .groupby(["StockCode", "Description"]).size()
                .reset_index(name="n")
                .sort_values(["StockCode", "n", "Description"],
                             ascending=[True, False, True]))
    return counts.drop_duplicates("StockCode").set_index("StockCode")["Description"]


def find_non_product_codes(df):
    """Scan the data for StockCodes that are not merchandise.

    Pass 1: a normal product code starts with five digits (85123A, 22423).
            Anything else is a service/fee/adjustment code unless it belongs
            to a merchandise family (DCGS..., SP...).
    Pass 2: a few five-digit codes are also services; they are found by their
            most frequent description (gift voucher, next-day carriage,
            pure adjustment code).
    Returns a table: StockCode, Description, reason.
    """
    names = most_frequent_description(df)
    codes = pd.Series(df["StockCode"].unique())
    starts_digits = codes.str.match(r"^\d{5}")
    family = codes.str.startswith(MERCHANDISE_FAMILIES)
    pass1 = codes[~starts_digits & ~family]
    five_digit = codes[starts_digits]
    desc5 = names.reindex(five_digit).fillna("")
    pass2 = five_digit[desc5.str.contains(SERVICE_DESCRIPTION_PATTERN).values]

    found = pd.DataFrame({"StockCode": pd.concat([pass1, pass2]).sort_values().values})
    found["Description"] = names.reindex(found["StockCode"]).fillna("(no description recorded)").values
    found["found_by"] = np.where(found["StockCode"].isin(pass1), "pass 1: not a 5-digit code",
                                 "pass 2: 5-digit code with service description")

    def reason(row):
        c, d = row["StockCode"], row["Description"]
        if c in ("POST", "DOT", "C2", "C3") or "CARRIAGE" in d or "POSTAGE" in d:
            return "postage / carriage"
        if c.startswith("GIFT") or "VOUCHER" in d:
            return "gift voucher"
        if c in ("AMAZONFEE", "BANK CHARGES", "CRUK"):
            return "fee / commission"
        if c.startswith("TEST"):
            return "test item"
        if c == "D":
            return "discount"
        if c == "S":
            return "samples"
        return "manual entry / adjustment"
    found["reason"] = found.apply(reason, axis=1)
    return found


def add_total_and_flags(df, non_product_codes):
    """Steps 4-5: TotalPrice plus one boolean column per flag. Nothing dropped."""
    df = df.copy()
    df["TotalPrice"] = df["Quantity"] * df["Price"]
    df["is_cancellation"] = df["Invoice"].str.startswith("C")
    df["is_negative_qty"] = df["Quantity"] < 0
    df["is_zero_or_neg_price"] = df["Price"] <= 0
    df["is_blank_description"] = df["Description"].isna()
    df["is_missing_id"] = df["CustomerID"].isna()
    df["is_non_product"] = df["StockCode"].isin(set(non_product_codes))
    # a purchase line: not a cancellation, positive quantity, positive price
    df["is_purchase"] = (~df["is_cancellation"]) & (df["Quantity"] > 0) & (df["Price"] > 0)
    return df


FLAG_COLUMNS = {
    "is_cancellation": "Cancellation invoice (starts with C)",
    "is_negative_qty": "Negative Quantity",
    "is_zero_or_neg_price": "Price zero or negative",
    "is_blank_description": "Blank Description",
    "is_missing_id": "Missing CustomerID",
    "is_non_product": "Non-product StockCode",
}


def flag_counts(df):
    rows = [{"flag": label, "rows_touched": int(df[col].sum()),
             "net_TotalPrice": round(float(df.loc[df[col], "TotalPrice"].sum()), 2)}
            for col, label in FLAG_COLUMNS.items()]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 3. Reconciliation: every raw row lands in exactly one category
# ----------------------------------------------------------------------------
RECON_ORDER = [
    ("1 Duplicate copy", "Removed (the first copy is kept)"),
    ("2 Non-product StockCode", "EDA: own bar, kept out of product ranking; RFM: in Monetary"),
    ("3 Cancellation line (C invoice)", "EDA: returns; RFM: reduces Monetary"),
    ("4 Negative qty, not a cancellation", "EDA: stock write-offs (value 0); RFM: in Monetary"),
    ("5 Zero or negative price", "EDA: counted (value 0); RFM: in Monetary (adds 0)"),
    ("6 Purchase line, no CustomerID", "EDA only (sales, countries, products, order values)"),
    ("7 Purchase line, with CustomerID", "EDA + RFM (Recency, Frequency, Monetary)"),
]


def assign_category(df, is_dup):
    """Priority order: first matching rule wins, so categories never overlap."""
    conditions = [
        is_dup.values,
        df["is_non_product"].values,
        df["is_cancellation"].values,
        df["is_negative_qty"].values,
        df["is_zero_or_neg_price"].values,
        df["is_missing_id"].values,
    ]
    names = [c for c, _ in RECON_ORDER]
    return np.select(conditions, names[:6], default=names[6])


def reconciliation_table(df_all, raw_rows):
    """df_all = every raw row (normalised) with a 'category' column."""
    g = df_all.groupby("category")
    t = pd.DataFrame({
        "rows": g.size(),
        "with_CustomerID": g["CustomerID"].count(),
        "without_CustomerID": g["CustomerID"].apply(lambda s: s.isna().sum()),
        "blank_description": g["Description"].apply(lambda s: s.isna().sum()),
        "net_TotalPrice": g["TotalPrice"].sum().round(2),
    }).reindex([c for c, _ in RECON_ORDER]).fillna(0)
    t["where_used"] = [u for _, u in RECON_ORDER]
    t = t.reset_index().rename(columns={"index": "category"})
    # rows add up over ALL categories; money adds up over kept rows only,
    # because a removed duplicate's value would otherwise be counted twice
    total = pd.DataFrame([{"category": "TOTAL", "rows": t["rows"].sum(),
                           "with_CustomerID": t["with_CustomerID"].sum(),
                           "without_CustomerID": t["without_CustomerID"].sum(),
                           "blank_description": t["blank_description"].sum(),
                           "net_TotalPrice": round(t["net_TotalPrice"].iloc[1:].sum(), 2),
                           "where_used": "rows = all raw rows; net value = kept rows (categories 2-7)"}])
    t = pd.concat([t, total], ignore_index=True)
    for c in ["rows", "with_CustomerID", "without_CustomerID", "blank_description"]:
        t[c] = t[c].astype(int)
    assert t["rows"].iloc[-1] == raw_rows, "Reconciliation does not add up to the raw row count"
    return t


# ----------------------------------------------------------------------------
# 4. Full cleaning run with a row-count log
# ----------------------------------------------------------------------------
def clean(path):
    """Run steps 1-6. Returns (unique rows, every raw row with category, log, extras)."""
    log = []
    raw = load_raw(path)
    raw_rows = len(raw)
    log.append(("1", "Load every row of the CSV", raw_rows, raw_rows))

    df = standardise_columns(raw)
    log.append(("1", "Rename Customer ID, parse InvoiceDate, ID float -> text",
                int(df["CustomerID"].notna().sum()), len(df)))

    df, touched = normalise_text(df)
    log.append(("2", "Trim + upper-case StockCode", touched["StockCode changed"], len(df)))
    log.append(("2", "Trim + collapse spaces + upper-case Description", touched["Description changed"], len(df)))

    is_dup = mark_duplicates(df)
    log.append(("3", "Remove exact duplicate rows (keep first copy)", int(is_dup.sum()), int((~is_dup).sum())))

    non_product = find_non_product_codes(df[~is_dup])
    df = add_total_and_flags(df, non_product["StockCode"])
    unique = df[~is_dup].copy()
    log.append(("4", "Add TotalPrice = Quantity x Price (negatives kept)",
                int((unique["TotalPrice"] < 0).sum()), len(unique)))
    for col, label in FLAG_COLUMNS.items():
        log.append(("5", f"Flag: {label}", int(unique[col].sum()), len(unique)))

    df["category"] = assign_category(df, is_dup)
    recon = reconciliation_table(df, raw_rows)
    log.append(("6", "Reconciliation categories cover every raw row", int(recon["rows"].iloc[-1]), len(unique)))

    log = pd.DataFrame(log, columns=["step", "rule", "rows_touched", "rows_after"])
    extras = {"raw_rows": raw_rows, "touched": touched, "non_product": non_product}
    return unique, df, log, recon, extras


# ----------------------------------------------------------------------------
# 5. EDA tables (every unique row, with or without CustomerID)
# ----------------------------------------------------------------------------
def monthly_revenue(df):
    m = df.assign(Month=df["InvoiceDate"].dt.to_period("M").astype(str))
    g = m.groupby("Month")
    out = pd.DataFrame({
        "gross_sales": g["TotalPrice"].apply(lambda s: s[s > 0].sum()),
        "returns_and_adjustments": g["TotalPrice"].apply(lambda s: s[s < 0].sum()),
        "net_revenue": g["TotalPrice"].sum(),
        "rows": g.size(),
        "invoices": g["Invoice"].nunique(),
    }).round(2).reset_index()
    out["partial_month"] = out["Month"].eq(PARTIAL_MONTH)
    return out


def country_revenue(df):
    g = df.groupby("Country")
    out = pd.DataFrame({
        "net_revenue": g["TotalPrice"].sum(),
        "gross_sales": g["TotalPrice"].apply(lambda s: s[s > 0].sum()),
        "returns_and_adjustments": g["TotalPrice"].apply(lambda s: s[s < 0].sum()),
        "rows": g.size(),
        "invoices": g["Invoice"].nunique(),
        "customers": g["CustomerID"].nunique(),
    }).round(2).sort_values("net_revenue", ascending=False).reset_index()
    out["share_of_net_pct"] = (100 * out["net_revenue"] / out["net_revenue"].sum()).round(3)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def product_revenue(df, raw_codes, non_product):
    """Every StockCode. Products ranked by net revenue; non-product codes unranked."""
    names = most_frequent_description(df)
    g = df.groupby("StockCode")
    out = pd.DataFrame({
        "net_revenue": g["TotalPrice"].sum(),
        "gross_sales": g["TotalPrice"].apply(lambda s: s[s > 0].sum()),
        "returns_and_adjustments": g["TotalPrice"].apply(lambda s: s[s < 0].sum()),
        "net_quantity": g["Quantity"].sum(),
        "rows": g.size(),
        "invoices": g["Invoice"].nunique(),
    }).round(2)
    out["Description"] = names.reindex(out.index).fillna("(no description recorded)")
    reasons = non_product.set_index("StockCode")["reason"]
    out["is_product"] = ~out.index.isin(reasons.index)
    out["non_product_reason"] = reasons.reindex(out.index).fillna("")
    out["raw_spellings"] = raw_codes.reindex(out.index)
    out = out.reset_index()
    prod = out[out["is_product"]].sort_values(["net_revenue", "StockCode"], ascending=[False, True])
    nonp = out[~out["is_product"]].sort_values(["net_revenue", "StockCode"], ascending=[False, True])
    prod.insert(0, "product_rank", range(1, len(prod) + 1))
    nonp.insert(0, "product_rank", pd.NA)
    out = pd.concat([prod, nonp], ignore_index=True)
    return out[["product_rank", "StockCode", "Description", "is_product", "non_product_reason",
                "net_revenue", "gross_sales", "returns_and_adjustments", "net_quantity",
                "rows", "invoices", "raw_spellings"]]


def raw_code_spellings(path):
    """Which raw spellings (e.g. '85123a', '85123A') ended up in each clean code."""
    codes = pd.read_csv(path, usecols=["StockCode"], dtype=str)["StockCode"]
    m = pd.DataFrame({"raw": codes.unique()})
    m["clean"] = m["raw"].str.strip().str.upper()
    return m.groupby("clean")["raw"].apply(lambda s: " | ".join(sorted(s)))


def invoice_values(df):
    """One value per purchase invoice: invoice not starting with C, lines with Quantity > 0."""
    p = df[~df["is_cancellation"] & (df["Quantity"] > 0)]
    v = p.groupby("Invoice").agg(order_value=("TotalPrice", "sum"),
                                 has_customer_id=("CustomerID", lambda s: s.notna().any()),
                                 InvoiceDate=("InvoiceDate", "min"),
                                 Country=("Country", "first"))
    return v.reset_index()


# ----------------------------------------------------------------------------
# 6. RFM (rows with a CustomerID only)
# ----------------------------------------------------------------------------
def build_rfm(df, snapshot=SNAPSHOT_DATE):
    """Recency, Frequency, Monetary and gross purchase value per CustomerID.

    Recency   = calendar days from snapshot to the last purchase date
    Frequency = distinct purchase invoices
    Monetary  = sum of TotalPrice over ALL the customer's rows (net of returns)
    Customers with no purchase row are returned separately, not clustered.
    """
    cust = df[df["CustomerID"].notna()]
    purch = cust[cust["is_purchase"]]

    last_purchase = purch.groupby("CustomerID")["InvoiceDate"].max()
    rfm = pd.DataFrame({
        "Recency": (snapshot - last_purchase.dt.normalize()).dt.days,
        "Frequency": purch.groupby("CustomerID")["Invoice"].nunique(),
        "Monetary": cust.groupby("CustomerID")["TotalPrice"].sum().reindex(last_purchase.index),
        "GrossPurchaseValue": purch.groupby("CustomerID")["TotalPrice"].sum(),
        "LastPurchase": last_purchase,
        "Country": purch.sort_values("InvoiceDate").groupby("CustomerID")["Country"].last(),
    })
    rfm["Monetary"] = rfm["Monetary"].round(2)
    rfm["GrossPurchaseValue"] = rfm["GrossPurchaseValue"].round(2)
    rfm.index.name = "CustomerID"

    no_purchase_ids = sorted(set(cust["CustomerID"]) - set(rfm.index))
    np_rows = cust[cust["CustomerID"].isin(no_purchase_ids)]
    no_purchase = pd.DataFrame({
        "Monetary": np_rows.groupby("CustomerID")["TotalPrice"].sum().round(2),
        "rows": np_rows.groupby("CustomerID").size(),
        "cancellation_rows": np_rows.groupby("CustomerID")["is_cancellation"].sum(),
        "Country": np_rows.groupby("CustomerID")["Country"].last(),
    })
    no_purchase.index.name = "CustomerID"
    # most have only cancellation lines; a few have only zero-price lines
    no_purchase["status"] = np.where(no_purchase["cancellation_rows"] > 0,
                                     "No purchase (returns only)",
                                     "No purchase (zero-price lines only)")
    return rfm.sort_index(), no_purchase.sort_index()


def run_pipeline(path):
    """Everything rfm.py does, returned as a dict (cluster.py imports this)."""
    unique, every_row, log, recon, extras = clean(path)
    rfm, no_purchase = build_rfm(unique)
    return {
        "unique": unique, "log": log, "recon": recon,
        "flags": flag_counts(unique), "non_product": extras["non_product"],
        "touched": extras["touched"], "raw_rows": extras["raw_rows"],
        "monthly": monthly_revenue(unique), "countries": country_revenue(unique),
        "products": product_revenue(unique, raw_code_spellings(path), extras["non_product"]),
        "invoices": invoice_values(unique), "rfm": rfm, "no_purchase": no_purchase,
    }


def write_tables(r, out):
    """Save every table rfm.py produces into the folder `out`."""
    os.makedirs(out, exist_ok=True)
    r["log"].to_csv(os.path.join(out, "cleaning_log.csv"), index=False)
    r["recon"].to_csv(os.path.join(out, "reconciliation.csv"), index=False)
    r["flags"].to_csv(os.path.join(out, "flag_counts.csv"), index=False)
    r["non_product"].to_csv(os.path.join(out, "non_product_codes.csv"), index=False)
    r["monthly"].to_csv(os.path.join(out, "monthly_revenue.csv"), index=False)
    r["countries"].to_csv(os.path.join(out, "country_revenue.csv"), index=False)
    r["products"].to_csv(os.path.join(out, "product_revenue.csv"), index=False)
    r["invoices"].to_csv(os.path.join(out, "invoice_values.csv"), index=False)
    r["rfm"].to_csv(os.path.join(out, "rfm_table.csv"))
    r["no_purchase"].to_csv(os.path.join(out, "no_purchase_customers.csv"))


def print_summary(r):
    pd.set_option("display.width", 160)
    print("\nCLEANING LOG"); print(r["log"].to_string(index=False))
    print("\nRECONCILIATION"); print(r["recon"].drop(columns="where_used").to_string(index=False))
    print(f"\nNon-product codes found: {len(r['non_product'])}")
    print(f"Countries: {len(r['countries'])} | StockCodes: {len(r['products'])} "
          f"({int(r['products']['is_product'].sum())} products)")
    status = r["no_purchase"]["status"].value_counts()
    print(f"Customers with an ID: {len(r['rfm']) + len(r['no_purchase'])} | "
          f"with a purchase (RFM): {len(r['rfm'])} | not clustered: {len(r['no_purchase'])} "
          f"({', '.join(f'{v} {k}' for k, v in status.items())})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="path to online_retail_II.csv or .csv.gz")
    ap.add_argument("--out", default="outputs", help="folder for the output tables")
    args = ap.parse_args()
    r = run_pipeline(args.csv)
    print_summary(r)
    write_tables(r, args.out)
    print(f"\nTables written to {args.out}/")


if __name__ == "__main__":
    main()
