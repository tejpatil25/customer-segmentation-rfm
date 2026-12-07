# Marketing strategy by segment

These actions are based on the K-Means segments in `outputs/customer_segments.csv` (snapshot date 10 Dec 2011, 5,878 customers). All money figures are net of returns.

The business is a UK online gift wholesaler. Most of its customers are small shops that restock regularly, sales peak from September to November, and a typical order is about £300.

| Segment | Customers | Share of net revenue | Median days since last order | Median orders | Median net spend |
|---|---:|---:|---:|---:|---:|
| Champions | 1,665 | 81.9% | 25 | 11 | £3,833.87 |
| Potential Loyalists | 2,354 | 12.1% | 62 | 3 | £690.28 |
| Lost | 1,814 | 6.2% | 438 | 1 | £327.80 |
| Net Returners | 45 | -0.2% | 429 | 1 | £0.00 |
| No purchase (not clustered) | 64 | - | - | 0 | - |

## Champions

These customers ordered recently, about 11 times each, with a median net spend of £3,834. They are 28% of customers but 82% of net revenue, and the top 59 alone bring in 31%.

Action: in August, before the busy season, invite them to preview the new Christmas range with volume pricing and the option to pre-order. The top 59 accounts get a named contact person.

Losing even a few of these customers would cost more than any other segment can make up, and pre-orders help with stock planning for the busiest months. To measure it: how many Champions pre-order, how many are still Champions at the next scoring, and revenue per Champion compared with the year before.

## Potential Loyalists

They ordered in the last few months (median 62 days ago) but only about 3 times, with a median of £690. This is the biggest segment, 40% of customers.

Action: send an automatic reorder reminder 30 days after each order, listing what they bought last time, with free delivery on orders over £300.

What separates them from Champions is mostly how often they order, not how recently, so a small reminder at the right time is cheap and can build the habit. To measure it: how many reach a 4th and then a 6th order within six months, and how many move into Champions at the next scoring.

## Lost

Their last order was more than a year ago (median 438 days), usually their only order, with a median of £328.

Action: send one email showing what's new in the categories they bought before, with a single discount code. Anyone who doesn't respond within 60 days is taken off the regular mailing list.

Most of them were one-off buyers, so one good attempt is worth it but repeated emails are not. To measure it: how many order again within 60 days, and whether that revenue covers the cost of the discount.

## Net Returners

45 customers returned as much as they bought, or more. Together they bought £321,701 of goods but are worth -£31,575 after returns. Customer 12346 is the extreme case: 74,215 storage jars ordered and returned the same day.

Action: leave them out of all promotions. Customer service looks at why they return so much (damaged goods, wrong items, ordering too much), and large new orders from them need approval first.

A discount would probably lead to more returns, not more revenue. Their returns may also point to a product or delivery problem that is worth fixing. To measure it: the return rate on their next orders, and how many get back to a positive net value.

## No purchase (64 customer IDs)

61 of these only appear on cancellation invoices (they bought before December 2009 and returned during the period). 3 only appear on £0 lines. They are not targeted. Customer service can check whether the accounts are still active.

## Scoring new customers

The scaler and centroids are saved in `outputs/model_params.json`, so new customers can be scored without retraining: transform the R, F and M values, scale them and pick the nearest centroid. The HTML app does exactly this. A good routine is to score customers every month and retrain once a year, before the August Champions campaign.
