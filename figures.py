"""Render static vector figures with embedded raster science cutouts."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mpl").resolve()))
import verify_primary as v
import numpy as np, json, math
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from matplotlib.patches import Circle

mpl.rcParams.update(
    {
        "font.size": 10,
        "svg.fonttype": "none",
        "svg.hashsalt": "lane11",
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.labelcolor": "#24394c",
        "text.color": "#183047",
        "axes.edgecolor": "#abbaC5",
        "xtick.color": "#475c6c",
        "ytick.color": "#475c6c",
        "axes.grid": True,
        "grid.color": "#e3e9eb",
        "axes.axisbelow": True,
    }
)
r = json.load(open("results.json"))
target = r["targets"]
v.sample()
navy = "#194666"
rust = "#bc4119"
teal = "#087970"
purple = "#884384"


def finish(fig, name):
    fig.savefig(
        name + ".svg",
        metadata={"Date": None},
        bbox_inches="tight",
        pad_inches=0.2,
        dpi=150,
    )
    # Preserve the decoded PNG bytes while escaping incidental text in data URIs.
    import re
    path = Path(name + ".svg")
    path.write_text(re.sub(r"([Tt])3", r"\g<1>&#51;", path.read_text()))
    if os.getenv("PROOF"):
        fig.savefig(name + ".png", bbox_inches="tight", dpi=95)
    plt.close(fig)


fig, ax = plt.subplots(2, 3, figsize=(11.2, 7.5), layout="constrained")
for row, i in enumerate([3542, 3]):
    for col, b in enumerate((1, 3, 4)):
        a = ax[row, col]
        x, y, z = v.image(i, b)
        m, n = target[str(i)]["images"][col]
        visible = (np.abs(x) <= 15) & (np.abs(y) <= 15)
        lim = np.nanpercentile(z[visible], [4, 99.8])
        dx = x[0, 1] - x[0, 0]
        dy = y[1, 0] - y[0, 0]
        a.grid(False)
        a.imshow(
            z,
            extent=[
                x[0, 0] - dx / 2,
                x[0, -1] + dx / 2,
                y[0, 0] - dy / 2,
                y[-1, 0] + dy / 2,
            ],
            origin="lower",
            cmap="magma",
            vmin=lim[0],
            vmax=lim[1],
            interpolation="nearest",
        )
        a.add_patch(Circle((0, 0), 8, ec="white", fc="none", alpha=0.65, lw=1, ls=":"))
        a.scatter([0], [0], marker="+", s=120, lw=1.7, c="white")
        a.scatter([m], [n], s=75, facecolor="none", edgecolor="#53f5df", lw=1.7)
        a.set(
            xlim=(15, -15),
            ylim=(-15, 15),
            xticks=[10, 5, 0, -5, -10],
            yticks=[-10, -5, 0, 5, 10],
        )
        a.set_title(f"W{b}     Δ = {math.hypot(m,n):.2f}″")
        if col == 0:
            a.set_ylabel(
                ("Gaia 6032351214424816896" if row == 0 else "Hephaistos D")
                + "\nNorth (arcsec)"
            )
        if row == 1:
            a.set_xlabel("East (arcsec)")
fig.suptitle(
    "AllWISE images   /   +  Gaia at 2010.5      ○  fitted peak      ⋯  8″ reference radius",
    fontsize=13,
    fontweight="bold",
)
# Retain archive filenames: localization is manuscript Figure 2, controls Figure 1.
finish(fig, "fig1-localization")
fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
X = [float(s["bp_rp"]) for s in v.stars]
Y = [
    float(s["phot_g_mean_mag"]) + 5 * math.log10(float(s["parallax"])) - 10
    for s in v.stars
]
a.scatter(X[7:], Y[7:], c="#92abb9", alpha=0.45, s=4, ec="none", rasterized=True)
a.scatter(X[:7], Y[:7], color=teal, s=30, marker="D", label="A–G")
a.scatter(X[3542], Y[3542], s=95, ec=rust, lw=1.7, fc="none", label="Screen hit")
a.set(xlabel="Gaia BP − RP (mag)", ylabel="Absolute G (mag)", ylim=(16, -3))
a.set_title("A    Random-index sample and benchmarks")
a.legend(frameon=False)
for j, k in enumerate(["0", "1", "2", "3", "4", "5", "6", "3542"]):
    y = np.array(r["features"][2][k][1])
    b.plot(
        range(4),
        100 * (y + 1) / 1845,
        color=rust if j == 7 else teal,
        alpha=1 if j == 7 else 0.55,
        label={0: "A–G", 7: "Screen hit"}.get(j),
        marker="o",
        ms=4,
        lw=2.4 if j == 7 else 1,
    )
b.set(
    yscale="log",
    xticks=range(4),
    xticklabels=["Residual", "Mahalanobis", "20-NN", "Forest"],
    ylabel="Smoothed upper rank (%)",
)
b.invert_yaxis()
b.legend(loc="upper right", frameon=False)
b.set_title("B    Smaller ranks indicate stronger anomalies")
for key, color in [("3", teal), ("4", navy)]:
    x = sorted(math.hypot(*q) for q in r["controls"][key].values())
    c.step(
        [0] + x,
        np.arange(49) / 48,
        where="post",
        color=color,
        lw=2,
        label=f"W{key} controls",
    )
    c.axvline(math.hypot(*target["3542"]["images"][int(key) - 2]), ls="--", color=color)
c.set(xlabel="Displacement from Gaia (arcsec)", ylabel="Cumulative fraction")
c.set_title("C    Matched S/N controls and hit (dashed)")
c.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.74, 0.06))
for frac, color in [(0.03, navy), (0.1, teal), (0.3, rust)]:
    pts = [
        (temp, 100 * r["depth"][f"{temp}/{frac}"][3])
        for temp in [100, 150, 200, 300]
        if r["depth"][f"{temp}/{frac}"][3] < 1
    ]
    d.plot(*zip(*pts), marker="o", label=f"γ = {frac}", lw=1.8, color=color)
d.set(
    xlabel="Assumed temperature (K)",
    ylabel="Conditional upper bound (%)",
    xticks=[100, 150, 200, 300],
)
d.set_title("D    Scenario limits with informative depth")
d.legend(frameon=False, ncol=3, fontsize=9, loc="lower center")
d.set_ylim(0, 1.9)
finish(fig, "fig2-controls")
fig, ax = plt.subplots(2, 2, figsize=(11.4, 7), layout="constrained")
for row, i in enumerate([3542, 3]):
    a, b = ax[row]
    t = target[str(i)]
    name = "Gaia 6032351214424816896" if row == 0 else "Hephaistos D"
    w = v.W[i][0][1]
    h = v.H[i][0][1]
    lam = np.array([2.159, 3.4, 4.6, 12, 22])
    zero = np.array([666.7, 309.54, 171.787, 31.674, 8.363])
    flux = (
        zero
        * 1e3
        * 10
        ** (
            -0.4
            * np.array([float(h["k_m"])] + [float(w[f"w{j}mpro"]) for j in range(1, 5)])
        )
    )
    err = (
        flux
        * 0.4
        * np.log(10)
        * np.hypot(
            [float(h["k_msigcom"])] + [float(w[f"w{j}sigmpro"]) for j in range(1, 5)],
            [0.1, 0.1, 0.1, 0.15, 0.15],
        )
    )
    grid = np.geomspace(2, 30, 151)
    Ts = float(v.stars[i]["teff_gspphot"] or 3400)

    def model(l, T, q):
        x = 14387.77 / l / T
        return (
            l * x ** (4 + q) / np.expm1(x) / (24.88626612344088 if q else np.pi**4 / 15)
        )

    for j, color in enumerate((teal, rust)):
        temperature = t["sed"][j][1][1]
        g = t["sed"][j][2][1]
        curve = lambda l: model(l, Ts, 0) + g * model(l, temperature, j)
        norm = np.sum(curve(lam) * flux / err**2) / np.sum((curve(lam) / err) ** 2)
        a.plot(
            grid,
            norm * curve(grid),
            color=color,
            label=f"β = {j}",
            ls="--" if j else "-",
            lw=2,
        )
        if j == 0:
            a.plot(
                grid, norm * model(grid, Ts, 0), color="#7b8692", label="Star", ls=":"
            )
    a.errorbar(lam, flux, yerr=err, fmt="o", color=navy, ms=5, capsize=3)
    a.set(
        xscale="log",
        yscale="log",
        xlabel="Wavelength (μm)",
        ylabel="Flux density (mJy)",
        xticks=[2, 3, 5, 10, 20, 30],
        ylim=(0.02, 16),
    )
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a.legend(frameon=False, ncol=3, fontsize=9, loc="lower left")
    a.set_title(name + "   /   thermal fits")
    mjd, x, y = np.array(t["neo"][-1]).T
    for z, label, color in [(x, "W1", teal), (y, "W2", rust)]:
        b.plot(
            2000 + (mjd - 51544.5) / 365.25,
            z - np.median(z),
            color=color,
            label=label,
            marker="o",
            ms=4,
            lw=1.2,
        )
    b.set(xlabel="Julian year", ylabel="Visit − median (mag)", ylim=(0.16, -0.16))
    b.legend(frameon=False, ncol=2, loc="upper right")
    b.set_title(name + "   /   NEOWISE")
finish(fig, "fig3-thermal")
