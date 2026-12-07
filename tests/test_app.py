"""
test_app.py - checks Customer_Segmentation_App.html against the Python model.

    python tests/test_app.py data/online_retail_II.csv.gz

Needs: pip install playwright && python -m playwright install chromium

1. Every embedded customer: the segment the app computes in the browser from
   R, F and M must equal the segment in outputs/customer_segments.csv.
2. Calculator: a grid + random + edge-case set of (R, F, M) inputs. The app's
   predict() must give the same cluster as Python's fitted KMeans.predict().
   A subset is also typed into the real form fields and the shown segment read back.
3. Lookup: example IDs, every not-clustered ID, an unknown ID and bad input.
Writes tests/app_test_report.md and tests/calculator_cases.csv.
"""

import os
import sys

import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cluster  # noqa: E402
import rfm  # noqa: E402

APP = "file://" + os.path.join(ROOT, "Customer_Segmentation_App.html")


def calculator_inputs():
    grid = [(r, f, m) for r in (1, 15, 45, 90, 180, 365, 540, 739)
            for f in (1, 2, 3, 5, 8, 15, 40, 150, 398)
            for m in (-10954, -2000, -100, 0, 25, 150, 400, 900, 2500, 8000, 40000, 570381)]
    rng = np.random.default_rng(7)
    rand = [(int(rng.integers(1, 740)), int(np.round(np.exp(rng.uniform(0, np.log(398))))),
             float(np.round(np.sign(v) * np.expm1(abs(v)), 2)))
            for v in rng.uniform(-9.3, 13.25, 400)]
    edge = [(0, 1, 0), (1, 1, 0.01), (1, 1, -0.01), (739, 398, 570380.61), (2000, 1, 50),
            (5, 1000, 1e6), (300, 1, -25111.09), (60, 4, 1200)]
    return pd.DataFrame(grid + rand + edge, columns=["Recency", "Frequency", "Monetary"])


def main(csv):
    r = rfm.run_pipeline(csv)
    c = cluster.run_clustering(r)
    km, scaler = c["model"], c["scaler"]
    names = c["params"]["cluster_to_segment"]
    seg_csv = pd.read_csv(os.path.join(ROOT, "outputs", "customer_segments.csv"), dtype={"CustomerID": str})
    clustered = seg_csv[seg_csv["status"] == "Clustered"].set_index("CustomerID")["segment"]
    not_clustered = seg_csv[seg_csv["status"] != "Clustered"].set_index("CustomerID")["status"]

    cases = calculator_inputs()
    py_cluster = km.predict(scaler.transform(cluster.make_features(cases)[cluster.FEATURES]))
    cases["python_cluster"] = py_cluster
    cases["python_segment"] = [names[int(k)] for k in py_cluster]

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(APP)
        page.wait_for_function("window.APP_READY === true", timeout=30000)

        # 1. every embedded customer
        app_labels = pd.Series(dict((str(i), s) for i, s in page.evaluate("segmentApp.labelAll()")))
        both = clustered.to_frame("python").join(app_labels.rename("app"), how="outer")
        label_match = int((both["python"] == both["app"]).sum())
        in_page_count = page.evaluate("segmentApp.matched")

        # 2a. calculator function
        js = page.evaluate("cases => cases.map(([r,f,m]) => segmentApp.predict(r,f,m).cluster)",
                           cases[["Recency", "Frequency", "Monetary"]].values.tolist())
        cases["app_cluster"] = js
        cases["app_segment"] = [names[int(k)] for k in js]
        cases["match"] = cases["python_cluster"] == cases["app_cluster"]

        # 2b. the real form: type values, read the shown segment
        ui_rows = []
        for _, row in cases.sample(40, random_state=3).iterrows():
            page.fill("#inR", str(int(row.Recency))); page.fill("#inF", str(int(row.Frequency)))
            page.fill("#inM", str(row.Monetary))
            shown = page.inner_text("#calcSeg").strip()
            ui_rows.append(shown == row.python_segment)

        # 3. lookup
        look = []
        for cid in ["14533", "18102", "12492", "12946", "12346", "13085.0"]:
            res = page.evaluate("id => segmentApp.lookup(id)", cid)
            look.append((cid, res.get("segment", res["status"]), clustered.get(cid.replace(".0", ""), "?")))
        np_ok = sum(page.evaluate("id => segmentApp.lookup(id)", cid).get("reason") == st
                    for cid, st in not_clustered.items())
        unknown = page.evaluate("segmentApp.lookup('99999')")["status"]
        bad = page.evaluate("segmentApp.lookup('abc')")["status"]
        browser.close()

    n_cases = len(cases)
    calc_match = int(cases["match"].sum())
    report = f"""# App test report

Run against `Customer_Segmentation_App.html` in headless Chromium. Python side: the KMeans model fitted by `cluster.py` on `{os.path.basename(csv)}`.

| Check | Result |
|---|---|
| Embedded customers whose in-browser segment equals Python's | **{label_match:,} of {len(clustered):,}** |
| Same count reported by the page itself | {in_page_count:,} of {len(clustered):,} |
| Calculator `predict()` vs `KMeans.predict()` ({n_cases} inputs: grid, random, edge cases) | **{calc_match} of {n_cases}** |
| Calculator form fields typed in, shown segment vs Python | {sum(ui_rows)} of {len(ui_rows)} |
| Not-clustered IDs that show the right reason | {np_ok} of {len(not_clustered)} |
| Unknown ID 99999 | `{unknown}` |
| Invalid input "abc" | `{bad}` |
| JavaScript errors on the page | {len(errors)} |

Lookup spot checks (ID, app, Python):

""" + "\n".join(f"- {a}: {b} / {c_}" for a, b, c_ in look) + "\n"
    with open(os.path.join(ROOT, "tests", "app_test_report.md"), "w") as f:
        f.write(report)
    cases.to_csv(os.path.join(ROOT, "tests", "calculator_cases.csv"), index=False)
    print(report)
    ok = (label_match == len(clustered) and calc_match == n_cases and all(ui_rows)
          and np_ok == len(not_clustered) and unknown == "not found" and bad == "invalid" and not errors)
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "online_retail_II.csv.gz"))
