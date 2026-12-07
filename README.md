# Customer Segmentation Analysis

RFM analysis and K-Means clustering on the Online Retail II dataset (1,067,371 invoice lines, December 2009 to December 2011).

Tejal Patil, B.Tech Artificial Intelligence & Data Science

![Segment size and revenue share](charts/10_segment_size_revenue.png)

The data comes from a UK online gift wholesaler whose customers are mostly small shops. I grouped its customers by Recency, Frequency and Monetary value so that each group can get a different marketing approach. I tried not to throw any data away: the only rows I deleted are 34,335 exact duplicates, and a reconciliation table shows where every other row goes.

## Results

- 5,878 customers were clustered into 4 segments with K-Means (k = 4, silhouette 0.412). Another 64 customer IDs had no purchase in the period, so they are listed separately.
- Champions are 28.3% of customers (1,665) but bring in 81.9% of net revenue. The top 1% of customers (59) bring in 31.1% on their own.
- Because Monetary is net of returns, a small group of 45 "Net Returners" showed up. They bought £321,701 of goods but are worth -£31,575 after returns.
- Classic quintile RFM scoring gives the same segment name as K-Means for 3,641 of 5,878 customers (62%).

| Segment | Customers | % of customers | % of net revenue | Median recency (days) | Median orders | Median net spend |
|---|---:|---:|---:|---:|---:|---:|
| Champions | 1,665 | 28.3% | 81.9% | 25 | 11 | £3,833.87 |
| Potential Loyalists | 2,354 | 40.0% | 12.1% | 62 | 3 | £690.28 |
| Lost | 1,814 | 30.9% | 6.2% | 438 | 1 | £327.80 |
| Net Returners | 45 | 0.8% | -0.2% | 429 | 1 | £0.00 |

## Files

- `Customer_Segmentation_Analysis.ipynb`: the full analysis with outputs
- `rfm.py`: loading, cleaning, flags, reconciliation, EDA tables and the RFM table
- `cluster.py`: transforms, choosing k, K-Means, segment names, quintile RFM and all exports
- `charts.py`: plotting functions used by the notebook
- `Customer_Segmentation_App.html`: interactive app in a single HTML file
- `marketing_strategy.md`: one marketing action per segment
- `outputs/`: all result tables. The main ones are `customer_segments.csv` (one row per CustomerID, 5,942 rows), `product_revenue.csv` (all 5,131 StockCodes) and `country_revenue.csv` (all 43 countries). `model_params.json` has the scaler and centroids.
- `charts/`: the 11 charts as PNG
- `app/`: the script and template that build the HTML app from `outputs/`
- `tests/`: a browser test that checks the app against the Python model
- `assets/fonts/`: Bitter and DM Sans (SIL Open Font License), used in the charts and the app
- `data/online_retail_II.csv.gz`: the dataset, gzip-compressed (15 MB). pandas reads it directly, so there is nothing to unzip.

## How to run

```bash
pip install -r requirements.txt
python rfm.py data/online_retail_II.csv.gz        # cleaning and RFM tables
python cluster.py data/online_retail_II.csv.gz    # everything, including customer_segments.csv
jupyter nbconvert --to notebook --execute Customer_Segmentation_Analysis.ipynb
python app/build_app.py                         # rebuild the HTML app
python -m playwright install chromium
python tests/test_app.py data/online_retail_II.csv.gz
```

The notebook's last cell runs `cluster.py` and compares its 15 output files with the ones the notebook wrote. They are identical.

## Data

1,067,371 rows and 8 columns: Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country. Some things to know about it:

- 243,007 rows have no Customer ID. The IDs are stored as floats (`13085.0`).
- 19,494 rows are cancellations (invoice number starts with C) and 22,950 rows have a negative quantity.
- 6,202 rows have a price of 0 and 5 have a negative price.
- 34,335 rows are exact copies of an earlier row.
- 4,382 rows have no description.
- StockCodes and descriptions have stray spaces and mixed case (`85123a` and `85123A`).
- December 2011 stops on the 9th.

## Cleaning

| Step | Rule | Rows touched | Rows after |
|---|---|---:|---:|
| 1 | Load every row of the CSV | 1,067,371 | 1,067,371 |
| 1 | Rename Customer ID, parse InvoiceDate, ID float -> text | 824,364 | 1,067,371 |
| 2 | Trim + upper-case StockCode | 3,472 | 1,067,371 |
| 2 | Trim + collapse spaces + upper-case Description | 253,542 | 1,067,371 |
| 3 | Remove exact duplicate rows (keep first copy) | 34,335 | 1,033,036 |
| 4 | Add TotalPrice = Quantity x Price (negatives kept) | 19,108 | 1,033,036 |
| 5 | Flag: Cancellation invoice (starts with C) | 19,104 | 1,033,036 |
| 5 | Flag: Negative Quantity | 22,496 | 1,033,036 |
| 5 | Flag: Price zero or negative | 6,019 | 1,033,036 |
| 5 | Flag: Blank Description | 4,275 | 1,033,036 |
| 5 | Flag: Missing CustomerID | 235,151 | 1,033,036 |
| 5 | Flag: Non-product StockCode | 5,906 | 1,033,036 |
| 6 | Reconciliation categories cover every raw row | 1,067,371 | 1,033,036 |

Trimming and upper-casing the StockCodes merges 5,305 raw spellings into 5,131 codes. `product_revenue.csv` keeps the raw spellings in a `raw_spellings` column.

Some StockCodes are not products. I found them in two passes over the data. First, codes that don't start with five digits, except the `DCGS...` and `SP1002` codes, which turned out to be real products. Second, five-digit codes whose usual description is a service. That gave 29 codes, including `POST`, `DOT`, `C2`, `M`, `D`, `BANK CHARGES`, `AMAZONFEE`, `CRUK`, the gift vouchers, `22016` (a £100 gift voucher), `23444` (next day carriage) and `23595` (only used for adjustments). The full list is in `outputs/non_product_codes.csv`.

### Where every row goes

Each raw row is put in one category. The rules are checked from top to bottom and the first one that matches wins.

| Category | Rows | With ID | No ID | Net value (£) | Used for |
|---|---:|---:|---:|---:|---|
| Duplicate copy | 34,335 | 26,479 | 7,856 | 431,716.87 | Removed (the first copy is kept) |
| Non-product StockCode | 5,906 | 3,740 | 2,166 | -70,633.62 | EDA: own bar, kept out of product ranking; RFM: in Monetary |
| Cancellation line (C invoice) | 17,913 | 17,585 | 328 | -716,410.97 | EDA: returns; RFM: reduces Monetary |
| Negative qty, not a cancellation | 3,390 | 0 | 3,390 | 0.00 | EDA: stock write-offs (value 0); RFM: in Monetary |
| Zero or negative price | 2,567 | 60 | 2,507 | 0.00 | EDA: counted (value 0); RFM: in Monetary (adds 0) |
| Purchase line, no CustomerID | 226,760 | 0 | 226,760 | 2,575,195.57 | EDA only (sales, countries, products, order values) |
| Purchase line, with CustomerID | 776,500 | 776,500 | 0 | 17,067,382.72 | EDA + RFM (Recency, Frequency, Monetary) |
| Total | 1,067,371 | 824,364 | 243,007 | 18,855,533.70 | rows = all raw rows; net value = kept rows (categories 2-7) |

The row counts add up to 1,067,371. The value column only adds up the kept rows, because a removed duplicate would otherwise be counted twice.

## Exploratory analysis

The EDA uses all 1,033,036 unique rows, including returns and rows without a Customer ID.

![Monthly revenue](charts/01_monthly_revenue.png)

Net revenue over the two years is £18,855,533.70 (£20,476,634 gross sales and -£1,621,100 returns and adjustments). Sales go up every autumn and peak in November (£1,416,697 net in 2010, £1,456,146 in 2011). December 2011 only covers the 1st to the 9th, so it is shaded as a partial month. Most of its returns come from one order of 80,995 paper birds that was cancelled the same morning.

![Countries](charts/02_country_revenue.png)

| Rank | Country | Net revenue | Share | Customers |
|---:|---|---:|---:|---:|
| 1 | United Kingdom | £15,986,060.34 | 84.8% | 5,410 |
| 2 | EIRE | £609,953.78 | 3.2% | 5 |
| 3 | Netherlands | £548,330.70 | 2.9% | 23 |
| 4 | Germany | £411,959.16 | 2.2% | 107 |
| 5 | France | £321,733.39 | 1.7% | 95 |

All 43 countries are in `outputs/country_revenue.csv`.

![Products](charts/03_top_products.png)

| Rank | StockCode | Description | Net revenue |
|---:|---|---|---:|
| 1 | 22423 | REGENCY CAKESTAND 3 TIER | £314,045.02 |
| 2 | 85123A | WHITE HANGING HEART T-LIGHT HOLDER | £251,781.63 |
| 3 | 85099B | JUMBO BAG RED RETROSPOT | £180,512.16 |
| 4 | 47566 | PARTY BUNTING | £147,079.73 |
| 5 | 84879 | ASSORTED COLOUR BIRD ORNAMENT | £128,550.42 |

The non-product codes add up to -£70,633.62 net. Postage brings money in, but Amazon fees, bad-debt write-offs and manual refunds take out more. They have their own bar in the chart and are not part of the product ranking.

![Order values](charts/04_order_value_distribution.png)

There are 41,943 purchase invoices (36,975 with a Customer ID and 4,968 without). The median order is £302. 1,861 invoices are worth exactly £0 (stock movements at price 0) and 5 are negative (bad-debt adjustments). These can't go on a log axis, so the chart lists them in a note.

## RFM

Only rows with a Customer ID are used here.

| Feature | How it is calculated |
|---|---|
| Recency | days from 10 Dec 2011 (the day after the last invoice) to the customer's last purchase |
| Frequency | number of different purchase invoices (not a C invoice, quantity and price above 0) |
| Monetary | sum of TotalPrice over all of the customer's rows, so returns lower it |
| GrossPurchaseValue | purchases only, for reference |

5,942 customers have an ID and 5,878 of them bought something in the period. The other 64 are not clustered: 61 only have returns and 3 only have £0 lines. They are still in `customer_segments.csv` with the reason.

## Modelling

![Transforms](charts/05_feature_transforms.png)

Frequency gets `log1p`. Monetary gets a signed log, `sign(x) * log(1 + |x|)`, because some net values are negative. Recency stays in days. Then all three go through `StandardScaler`.

I ran K-Means for k = 2 to 10 on all 5,878 customers:

| k | Inertia | Silhouette | Smallest cluster |
|---:|---:|---:|---:|
| 2.0 | 9,464.6 | 0.4113 | 2,769 |
| 3.0 | 6,369.3 | 0.3992 | 1,653 |
| 4.0 | 5,194.3 | 0.4124 | 45 |
| 5.0 | 4,113.4 | 0.3713 | 45 |
| 6.0 | 3,394.0 | 0.3680 | 42 |
| 7.0 | 2,910.2 | 0.3484 | 41 |
| 8.0 | 2,563.0 | 0.3414 | 41 |
| 9.0 | 2,335.8 | 0.3220 | 41 |
| 10.0 | 2,156.9 | 0.3239 | 18 |

![Choosing k](charts/06_k_selection.png)

I picked k = 4. It has the highest silhouette (0.4124) and it is where the elbow bends: inertia drops 33% from k = 2 to 3 and 18% from 3 to 4, then less after that. The runner-up is k = 2 (0.4113), but two groups only separate active from inactive customers, which isn't enough to plan different campaigns. K-Means uses `random_state=42` and `n_init=10`.

The segment names come from each cluster's medians. The cluster with median Monetary of £0 or less is Net Returners, the highest median Frequency is Champions, the highest median Recency is Lost, and the remaining one is Potential Loyalists.

![PCA](charts/07_pca_scatter.png)
![3D view](charts/08_rfm_3d.png)
![Boxplots](charts/09_segment_boxplots.png)

I didn't remove or cap large customers. The 12 customers above £100k (the largest is 18102 at £570,380.61) end up at the edge of the Champions cluster rather than in a cluster of their own. The small cluster that did form is the Net Returners (45 customers, -0.19% of net revenue).

## K-Means compared with quintile RFM

For comparison I scored R, F and M from 1 to 5 by quintile and named segments with fixed rules. Champions: R >= 4 and F+M >= 8. Loyal: R >= 3 and F+M >= 6. Potential Loyalists: other customers with R >= 3. At Risk: R <= 2 and F+M >= 6. Lost: everyone else.

| K-Means / rule-based | Champions | Loyal | Potential Loyalists | At Risk | Lost |
|---|---:|---:|---:|---:|---:|
| Champions | 1,198 | 357 | 0 | 110 | 0 |
| Potential Loyalists | 120 | 845 | 995 | 205 | 189 |
| Lost | 0 | 0 | 0 | 366 | 1,448 |
| Net Returners | 0 | 0 | 12 | 2 | 31 |

![Comparison](charts/11_cluster_vs_rule_based.png)

The two methods agree on Lost (every K-Means Lost customer is Lost or At Risk by the rules) and mostly on Champions (93% are Champions or Loyal by the rules). Potential Loyalists are spread across all five rule-based groups, because quintile cut-offs fall at fixed percentages while K-Means follows the shape of the data. The rules have an At Risk group that four clusters don't give you. On the other hand, quintiles can't find the Net Returners: an M score of 1 looks the same at -£10,000 as at £50.

## Marketing actions

| Segment | Action |
|---|---|
| Champions | Early preview of the Christmas range in August, with volume pricing and a named contact for the top 59 accounts |
| Potential Loyalists | Reorder reminder 30 days after each order, with free delivery over £300 |
| Lost | One win-back email with a single discount, then stop emailing them |
| Net Returners | Leave them out of promotions and look at why they return so much |
| No purchase (64) | Not targeted |

More detail is in [`marketing_strategy.md`](marketing_strategy.md).

## App

`Customer_Segmentation_App.html` is a single file with the data and fonts built in, so it works offline in any browser. It has:

- a scatter plot of all 5,878 customers that you can filter by segment
- a summary of each segment with box plots and a marketing action
- a search box: enter a CustomerID to see its segment and its R, F and M values. If the customer wasn't clustered, it says why.
- a calculator: enter R, F and M, and it applies the same transforms, scaler and centroids as the Python model
- the monthly sales chart, the k selection charts and the reconciliation table

The page works out every customer's segment itself instead of reading Python's labels, so I wrote `tests/test_app.py` to compare the two in a headless browser:

| Check | Result |
|---|---|
| Embedded customers whose in-browser segment equals Python's | 5,878 of 5,878 |
| Same count reported by the page itself | 5,878 of 5,878 |
| Calculator `predict()` vs `KMeans.predict()` (1272 inputs: grid, random, edge cases) | 1272 of 1272 |
| Calculator form fields typed in, shown segment vs Python | 40 of 40 |
| Not-clustered IDs that show the right reason | 64 of 64 |
| Unknown ID 99999 | `not found` |
| Invalid input "abc" | `invalid` |
| JavaScript errors on the page | 0 |

## Choices I made

1. Flag rows instead of deleting them. Only exact duplicates (34,335) are deleted. Cancellations, negative quantities, zero or negative prices, blank descriptions, missing Customer IDs and non-product codes each get a flag column and are used in the EDA, in Monetary or in the reconciliation.
2. Remove duplicates after cleaning the text. I checked that trimming and upper-casing doesn't create new duplicates (it's 34,335 either way).
3. Trim spaces and upper-case StockCodes and descriptions, which merges 5,305 spellings into 5,131 codes.
4. Find the non-product codes by scanning the data instead of using a fixed list. I checked `DCGS...` and `SP1002` by hand and kept them as products.
5. A purchase is a line that isn't on a C invoice and has quantity and price above 0. Lines for postage or manual entries count too, so 26 customers whose only purchases are those lines are still clustered.
6. Monetary is net: everything the customer paid minus everything they returned. Gross purchase value is kept next to it.
7. Use a signed log on Monetary so negative values stay negative, log1p on Frequency, and leave Recency in days. Then StandardScaler.
8. The snapshot date is 10 Dec 2011, the day after the last invoice, and Recency counts calendar days (so the minimum is 1).
9. December 2011 is marked as a partial month instead of being dropped.
10. Large customers are not removed or capped.
11. Customers with no purchase in the period are not clustered but stay in `customer_segments.csv` with the reason (61 returns only, 3 only £0 lines).
12. Rows without a Customer ID are in all of the EDA but can't be part of RFM.
13. The order value chart uses a log axis. Invoices worth £0 or less are counted in a note instead.
14. k = 4 with a fixed random_state (42) and n_init = 10, so every run gives the same result.
15. Quintile ties are broken with `rank(method="first")` in CustomerID order, so the rule-based scores are the same every run.
16. Each StockCode is named by its most common description (alphabetical order breaks ties).

## Limitations

- There is no cost data, so this is revenue, not profit.
- RFM doesn't look at what people buy. Product categories could split the segments further.
- It is one snapshot. Scoring customers again every month would show them moving between segments.

## Data source

Daqing Chen, Online Retail II, UCI Machine Learning Repository (2019), https://archive.ics.uci.edu/dataset/502/online+retail+ii. The dataset is licensed under CC BY 4.0 and is included in `data/` in compressed form.
