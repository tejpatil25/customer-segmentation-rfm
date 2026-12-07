# App test report

Run against `Customer_Segmentation_App.html` in headless Chromium. Python side: the KMeans model fitted by `cluster.py` on `online_retail_II.csv.gz`.

| Check | Result |
|---|---|
| Embedded customers whose in-browser segment equals Python's | **5,878 of 5,878** |
| Same count reported by the page itself | 5,878 of 5,878 |
| Calculator `predict()` vs `KMeans.predict()` (1272 inputs: grid, random, edge cases) | **1272 of 1272** |
| Calculator form fields typed in, shown segment vs Python | 40 of 40 |
| Not-clustered IDs that show the right reason | 64 of 64 |
| Unknown ID 99999 | `not found` |
| Invalid input "abc" | `invalid` |
| JavaScript errors on the page | 0 |

Lookup spot checks (ID, app, Python):

- 14533: Champions / Champions
- 18102: Champions / Champions
- 12492: Potential Loyalists / Potential Loyalists
- 12946: Lost / Lost
- 12346: Net Returners / Net Returners
- 13085.0: Champions / Champions
