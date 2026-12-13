"""Plain-text derivatives for referees. Both reductions verify the input JSON."""

import csv, json, math
from pathlib import Path

r = json.loads(Path("results.json").read_text())
with open("fields.csv", "w", newline="") as fp:
    w = csv.writer(fp)
    w.writerow(
        (
            "index",
            "gaia_dr3",
            "allwise",
            "eligible",
            "passes_color_snr",
            "warning",
            "w1_w3",
            "snr3",
            "snr4",
            "b_deg",
            "nominal_pc",
            "cmd_residual",
            "mahalanobis",
            "knn20",
            "iforest",
            "motion_discrepancy",
            "cat_distance_arcsec",
            "w3_offset_arcsec",
            "w4_offset_arcsec",
            "radio_entries",
            "ps1_neighbors_2_6",
            "visits",
            "baseline_yr",
            "W1_drift_mag_yr",
            "W2_drift_mag_yr",
            "T0_p025",
            "T0_p50",
            "T0_p975",
            "gamma0_p025",
            "gamma0_p50",
            "gamma0_p975",
            "T1_p025",
            "T1_p50",
            "T1_p975",
            "gamma1_p025",
            "gamma1_p50",
            "gamma1_p975",
            "chi_star",
            "chi_beta0",
            "chi_beta1",
        )
    )
    for i, t in r["targets"].items():
        s = r["features"][2][i]
        x = t["context"]
        u = t["neo"]
        a, b = t["sed"]
        f = t["field"]
        w.writerow(
            [
                i,
                t["id"],
                x[0],
                t["clean"],
                t["red"],
                int(i) in r["summary"]["flags"],
                *x[1:6],
                *s[0],
                s[2],
                s[4],
                *(math.hypot(*p) for p in t["images"][1:]),
                len(f[1]),
                f[0][0] if f[0] else "",
                u[1],
                u[2],
                u[3][1],
                u[4][1],
                *a[1],
                *a[2],
                *b[1],
                *b[2],
                a[4],
                a[0],
                b[0],
            ]
        )
with open("visits.csv", "w", newline="") as fp:
    w = csv.writer(fp)
    w.writerow(["index", "gaia_dr3", "median_mjd", "median_W1", "median_W2"])
    for i, t in r["targets"].items():
        for row in t["neo"][-1]:
            w.writerow([i, t["id"], *row])
