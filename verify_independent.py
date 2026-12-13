"""Second reduction. No import from the primary, fetcher or figure generator."""

import os

for n in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[n] = "1"
import math as m, statistics as st, random, csv, gzip, collections, struct, hashlib, json, base64, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import brentq
from scipy.stats import binom
from sklearn.ensemble import IsolationForest


def unpack(path):
    return gzip.open("raw/" + path + ".gz", "rb").read()


def table(t):
    return list(csv.DictReader(unpack(str(t) + ".csv").decode().splitlines()))


def value(r, k):
    return float(r[k]) if r[k] else m.nan


def position(i, year=2016):
    s = S[i]
    a, d = map(float, [s["ra"], s["dec"]])
    x = (year - 2016) / 3600000
    return a + x * float(s["pmra"]) / m.cos(m.radians(d)), d + x * float(s["pmdec"])


def delta(i, x, y, year=2016):
    a, d = position(i, year)
    return (float(x) - a) * 3600 * m.cos(m.radians(d)), (float(y) - d) * 3600


def index(t, year):
    data = collections.defaultdict(list)
    for row in table(t):
        i = int(row["sid"])
        if t == "un" and "1" not in [row["primary_1"], row["primary_2"]]:
            continue
        x, y = ("ra_pm", "dec_pm") if t == "cat" else ("ra", "dec")
        if not row[x] or not row[y]:
            continue
        radius = m.hypot(*delta(i, row[x], row[y], year))
        row["dist"] = radius
        data[i].append(row)
    return {i: sorted(rr, key=lambda r: r["dist"]) for i, rr in data.items()}


def valid(i, r):
    if (
        r["nb"] != "1"
        or r["na"] != "0"
        or r["ext_flg"] != "0"
        or set(r["cc_flags"]) != {"0"}
    ):
        return False
    if not (r["dist"] <= 1.5 and value(S[i], "ruwe") < 1.4):
        return False
    return all(value(r, "w%dsnr" % k) >= 10 for k in (1, 2))


def signal(r):
    return all(
        [
            value(r, "w4snr") >= 3,
            value(r, "w3snr") >= 5,
            value(r, "w3mpro") <= value(r, "w1mpro") - 1,
        ]
    )


def negative():
    total = 0
    for i in range(7):
        ref = wise[i][0]
        assert valid(i, ref) and signal(ref)
        for field, fake in {
            "cc_flags": "d000",
            "nb": "3",
            "na": "1",
            "w4snr": "1",
            "dist": 1.501,
            "w1mpro": ref["w3mpro"],
            "w3snr": "0",
        }.items():
            trial = {**ref, field: fake}
            if valid(i, trial) and signal(trial):
                raise ArithmeticError((i, field))
            total += 1
    for j, i in enumerate(audit):
        r = wise[audit[j - 1]][0]
        if m.hypot(*delta(i, r["ra"], r["dec"], 2010.5)) <= 12:
            raise ArithmeticError("crossed IDs")
        total += 1
    return total


def nullcheck():
    gen = random.Random(56011)
    txt = "sid,ura,udec\n"
    xy = []
    for i in range(len(S)):
        a, d = position(i, 2010.5)
        theta = gen.random() * 2 * m.pi
        rho = 60 * (1 + gen.random())
        x = (a + rho * m.cos(theta) / 3600 / m.cos(m.radians(d))) % 360
        y = d + rho * m.sin(theta) / 3600
        xy.append((x, y))
        assert abs(m.hypot(*delta(i, x, y, 2010.5)) - rho) < 1e-7
    for r in table("null"):
        a, d = xy[int(r["sid"])]
        assert (
            3600
            * m.hypot((float(r["ra"]) - a) * m.cos(m.radians(d)), float(r["dec"]) - d)
            < 12.02
        )


def upper(k, n, alpha=0.025):
    if n == k:
        return 1.0
    return brentq(lambda p: binom.cdf(k, n, p) - alpha, 0, 1, xtol=1e-14)


def rates():
    groups = collections.defaultdict(set)
    for i, s in enumerate(S[7:], 7):
        c = float(s["bp_rp"])
        pc = 1000 / float(s["parallax"])
        ab = float(s["phot_g_mean_mag"]) - 5 * m.log10(pc / 10)
        for l in [
            "all",
            str(int(pc // 100) * 100),
            ("low", "high")[abs(float(s["b"])) > 20],
            (
                "evolved"
                if ab < 3.5 and c >= 0.7
                else (
                    "FGK"
                    if 3.5 <= ab and 0.5 <= c < 1.8
                    else "M" if ab >= 6 and c >= 1.8 else "other"
                )
            ),
        ]:
            groups[l].add(i)
    v = {}
    for l, G in groups.items():
        n, k, h, j, r, a, b = map(
            len, [G, G & OK, G & RED, G & BG, G & RBG, G & OK & BG, G & OK & RBG]
        )
        mask = upper(a, k)
        v[l] = [
            n,
            k,
            h,
            j,
            r,
            a,
            b,
            upper(h, k, 0.05),
            mask,
            min(1, upper(h, k) / (1 - mask)),
        ]
        v[l].append([[1 - upper(k - q, k), upper(q, k)] for q in (h, a, b)])
    return [sorted(RED), v]


def depths():
    res = {}
    for temperature in [100, 150, 200, 300]:
        for frac in [0.03, 0.1, 0.3]:
            take = set()
            for i in OK:
                if not S[i]["teff_gspphot"]:
                    continue
                temp = float(S[i]["teff_gspphot"])
                r = wise[i][0]

                def ratio(lam, T):
                    return 1 / (lam**3 * T**4 * m.expm1(14387.77 / (lam * T)))

                W1 = 309.54 * 10 ** (-value(r, "w1mpro") / 2.5)
                den = ratio(3.4, temp) + frac * ratio(3.4, temperature)

                def bound(b, lam, zp):
                    sn = value(r, f"w{b}snr")
                    sigma = (
                        zp
                        * 10 ** (-value(r, f"w{b}mpro") / 2.5)
                        / (sn if sn >= 2 else 1.0)
                    )
                    return W1 * frac * ratio(lam, temperature) / den - 2 * sigma, sigma

                x, e = bound(3, 12, 31.674)
                y, f = bound(4, 22, 8.363)
                if x >= 5 * e and x / 31.674 >= W1 / 309.54 * 10**0.4 and y >= 3 * f:
                    take.add(i)
            n, h, l = map(len, [take, take & RED, take & BG])
            res[f"{temperature}/{frac}"] = [
                n,
                h,
                l,
                min(1, upper(h, n) / (0.954 * (1 - upper(l, n)))) if n > l else 1,
            ]
    return res


def anomalies():
    indexes = []
    cmd = []
    F = []
    mot = {}
    for i in sorted(set(wise) & set(mass) & set(cat) & set(un)):
        w, h, c, u = [t[i][0] for t in (wise, mass, cat, un)]
        if max(x["dist"] for x in [w, h, c, u]) > 1.5:
            continue
        s = S[i]
        q = 0
        for key in ("pmra", "pmdec"):
            q += (value(c, key) - value(s, key) / 1000) ** 2 / (
                value(c, "sig" + key) ** 2 + (value(s, key + "_error") / 1000) ** 2
            )
        if m.isfinite(q):
            mot[i] = m.sqrt(q)
        if not (
            value(w, "w3snr") >= 5 and value(u, "flux_1") > 0 and value(u, "flux_2") > 0
        ):
            continue
        diff = lambda t, p, q: value(t, p) - value(t, q)
        row = [
            diff(h, "j_m", "k_m"),
            value(h, "k_m") - value(w, "w1mpro"),
            diff(w, "w1mpro", "w2mpro"),
            diff(w, "w1mpro", "w3mpro"),
            diff(c, "w1mpro_pm", "w2mpro_pm"),
            0.028 + 2.5 * m.log10(float(u["flux_2"]) / float(u["flux_1"])),
        ]
        if not all(map(m.isfinite, row)):
            continue
        indexes.append(i)
        F.append(row)
        cmd.append(
            (
                value(s, "bp_rp"),
                (value(s, "phot_g_mean_mag") - 5 * m.log10(100 / value(s, "parallax")))
                / 4,
            )
        )
    assert indexes[:7] == list(range(7))
    tree = cKDTree(cmd[7:])
    _, nn = tree.query(cmd, 41)
    R = np.array(
        [
            f - np.median(np.array(F)[7:][n[int(i >= 7) : int(i >= 7) + 40]], axis=0)
            for i, (n, f) in enumerate(zip(nn, F))
        ]
    )
    Z = R - np.median(R[7:], axis=0)
    Z /= np.maximum(np.median(np.abs(Z[7:]), axis=0) * 1.4826, 0.01)
    robust = Z[7:].clip(-4, 4)
    robust -= robust.mean(axis=0)
    M = robust.T @ robust / (len(robust) - 1) + 0.05 * np.eye(6)
    mah = np.linalg.norm(np.linalg.solve(np.linalg.cholesky(M), Z.T), axis=0)
    dd = cKDTree(Z[7:]).query(Z, 21)[0]
    kn = [d[19 + (j >= 7)] for j, d in enumerate(dd)]
    # Refit deterministic partitions and evaluate the leaf depth formula independently.
    forest = IsolationForest(
        max_samples=256, n_estimators=128, n_jobs=1, random_state=560
    ).fit(Z[7:])

    def correction(n):
        return (
            0
            if n <= 1
            else 1 if n == 2 else 2 * (m.log(n - 1) + np.euler_gamma - (n - 1) / n)
        )

    length = np.zeros(len(Z))
    for est in forest.estimators_:
        t = est.tree_
        node = np.zeros(len(Z), int)
        A = Z.astype("f")
        while True:
            ii = np.where(t.children_left[node] >= 0)[0]
            if not len(ii):
                break
            j = node[ii]
            length[ii] += 1
            node[ii] = np.where(
                A[ii, t.feature[j]] <= t.threshold[j],
                t.children_left[j],
                t.children_right[j],
            )
        length += np.array([correction(n) for n in t.n_node_samples])[node]
    anomaly = 2 ** (-length / 128 / correction(256))
    V = np.column_stack((R[:, 3], mah, kn, anomaly))
    out = {}
    for i in audit:
        x = V[indexes.index(i)]
        out[str(i)] = [
            list(x),
            [sum(float(y) >= float(z) for y in v) for z, v in zip(x, V[7:].T)],
            mot[i],
            sum(v >= mot[i] for j, v in mot.items() if j >= 7),
            cat[i][0]["dist"],
            len(cat[i]) - 1,
            len(un[i]) - 1,
        ]
    return [len(V) - 7, sum(i >= 7 for i in mot), out]


def fit(i, b):
    r = wise[i][0]
    h = mass[i][0]
    star = float(S[i]["teff_gspphot"] or 3400)
    obs = [(float(h["k_m"]), float(h["k_msigcom"]))] + [
        (float(r[f"w{j}mpro"]), float(r[f"w{j}sigmpro"])) for j in [1, 2, 3, 4]
    ]
    flux = np.array(
        [
            1e3 * z / 10 ** (0.4 * x)
            for z, (x, e) in zip([666.7, 309.54, 171.787, 31.674, 8.363], obs)
        ]
    )
    weights = (
        1
        / (flux * 0.4 * m.log(10)) ** 2
        / np.array(
            [e * e + (0.10 if j < 3 else 0.15) ** 2 for j, (_, e) in enumerate(obs)]
        )
    )

    def shape(T, power):
        return np.array(
            [
                (14387.77 / T) ** (4 + power)
                / l ** (3 + power)
                / m.expm1(14387.77 / l / T)
                / (24.88626612344088 if power else 6.493939402266829)
                for l in (2.159, 3.4, 4.6, 12, 22, 25.5)
            ]
        )

    temps = [60 * (800 / 60) ** (n / 80) for n in range(81)]
    gs = 10 ** (np.arange(151) / 30 - 5)
    starvec = shape(star, 0)
    c = flux**2 @ weights
    z = weights * flux
    plain = c - (starvec[:5] @ z) ** 2 / (starvec[:5] ** 2 @ weights)
    rec = []
    for temp in temps:
        A = starvec + np.outer(gs, shape(temp, b))
        prec = A[:, :5] ** 2 @ weights
        rhs = A[:, :5] @ z
        stat = c - rhs**2 / prec
        rec.extend(
            zip(
                stat,
                [temp] * len(gs),
                gs,
                rhs / prec * A[:, 5],
                np.exp(-stat / 2) / np.sqrt(prec),
            )
        )

    def quant(j):
        values = sorted((r[j], r[4]) for r in rec)
        accum = np.cumsum([weight for x, weight in values])
        return [
            values[np.searchsorted(accum, p * accum[-1])][0]
            for p in (0.025, 0.5, 0.975)
        ]

    return [min(x[0] for x in rec), quant(1), quant(2), quant(3), plain]


def timeseries(i):
    arr = []
    for r in nne[i]:
        t = float(r["mjd"])
        if (
            r["moon_masked"] != "00"
            or int(r["qual_frame"]) < 1
            or r["cc_flags"] != "0000"
        ):
            continue
        if not all(value(r, f"w{j}snr") >= 5 for j in [1, 2]):
            continue
        if m.hypot(*delta(i, r["ra"], r["dec"], 2016 + (t - 57388.5) / 365.25)) <= 1.5:
            arr.append([t, float(r["w1mpro"]), float(r["w2mpro"])])
    arr = np.array(sorted(arr))
    vis = [
        v
        for v in np.split(arr, 1 + np.flatnonzero(np.diff(arr[:, 0]) > 30))
        if len(v) > 3
    ]
    med = [[st.median(col) for col in zip(*v)] for v in vis]
    t, x, y = np.array(med).T
    t = (t - t.mean()) / 365.25

    def line(v):
        v = v - v.mean()
        a = v @ t / (t @ t)
        return [st.stdev(v), a, m.sqrt(sum((v - a * t) ** 2) / (len(t) - 2) / (t @ t))]

    col = x - y
    lum = x + y
    return [
        sum(map(len, vis)),
        len(vis),
        max(t) - min(t),
        line(x),
        line(y),
        line(col),
        st.correlation(col, lum),
        med,
    ]


def pixel(i, b):
    f = unpack(f"im{i}w{b}.fits")
    k = {}
    p = 0
    while True:
        line = f[p : p + 80].decode()
        p += 80
        if line[:8].strip() == "END":
            break
        if "=" in line[:9]:
            try:
                k[line[:8].strip()] = float(line[10:].split("/")[0])
            except ValueError:
                pass
    ny, nx = int(k["NAXIS2"]), int(k["NAXIS1"])
    image = np.reshape(
        struct.unpack_from(">" + str(nx * ny) + "f", f, 2880 * m.ceil(p / 2880)),
        (ny, nx),
    )
    ra, dc = map(m.radians, position(i, 2010.5))
    r0, d0 = map(m.radians, [k["CRVAL1"], k["CRVAL2"]])
    vector = [m.cos(dc) * m.cos(ra), m.cos(dc) * m.sin(ra), m.sin(dc)]
    east = np.array([-m.sin(r0), m.cos(r0), 0])
    north = np.array([-m.sin(d0) * m.cos(r0), -m.sin(d0) * m.sin(r0), m.cos(d0)])
    cx = k["CRPIX1"] + m.degrees(east @ vector) / k["CDELT1"]
    cy = k["CRPIX2"] + m.degrees(north @ vector) / k["CDELT2"]
    xx, yy = np.meshgrid(
        (np.arange(1, nx + 1) - cx) * k["CDELT1"] * 3600,
        (np.arange(1, ny + 1) - cy) * k["CDELT2"] * 3600,
    )
    use = (np.hypot(xx, yy) <= 15) & np.isfinite(image)
    x, y, z = xx[use], yy[use], image[use]
    base = np.column_stack([x, y, np.ones_like(x)])
    resid = z - base @ np.linalg.lstsq(base, z, rcond=None)[0]
    limit = 8 if b == 1 else 32
    grid = np.array(
        [
            (j / 4, l / 4)
            for j in range(-limit, limit + 1)
            for l in range(-limit, limit + 1)
            if j * j + l * l <= limit**2
        ]
    )
    U, V = grid.T
    w = 2.355 / {1: 6.1, 3: 6.5, 4: 12}[b]
    models = np.exp(-0.5 * w * w * ((U[:, None] - x) ** 2 + (V[:, None] - y) ** 2))
    V0 = base.T @ models.T
    denom = np.sum(models**2, axis=1) - (V0 * np.linalg.solve(base.T @ base, V0)).sum(
        axis=0
    )
    return list(grid[np.argmax((models @ resid) / np.sqrt(denom))])


def environment(i):
    points = []
    path = "field" + str(i)
    if Path("raw/" + path + ".csv.gz").exists():
        points = [
            delta(i, r["raMean"], r["decMean"])
            for r in table(path)
            if int(r["nDetections"]) > 2
        ]
    radio = [delta(i, x, y) for x, y in refs]
    radio = [v for v in radio if m.hypot(*v) < 135]
    opt = [v for v in points if m.hypot(*v) < 135]
    rnd = []
    for j in range(256):
        t, r = struct.unpack(
            ">II", hashlib.sha256(("%d.%d" % (i, j)).encode()).digest()[:8]
        )
        angle = t * 2 * m.pi / 4294967296
        radius = 60 * (1 + r / 4294967296)
        rnd.append((radius * m.cos(angle), radius * m.sin(angle)))

    def match(neighbors, inner, outer):
        return sum(any(inner < m.dist(p, q) <= outer for q in neighbors) for p in rnd)

    ps = sorted(m.hypot(*p) for p in opt if 2 < m.hypot(*p) <= 12)
    z = "ztf" + str(i)
    vari = {}
    data = collections.defaultdict(list)
    if Path("raw/" + z + ".csv.gz").exists():
        for r in table(z):
            if not int(r["catflags"]) and float(r["magerr"]) < 0.1:
                data[r["filtercode"]].append(float(r["mag"]))
        for key, L in data.items():
            if len(L) > 9:
                center = st.median(L)
                vari[key] = [len(L), center, st.median(abs(v - center) for v in L)]
    return [
        [sum(x <= 6 for x in ps), match(opt, 2, 6), ps] if points else None,
        sorted(m.hypot(*p) for p in radio if m.hypot(*p) <= 12),
        match(radio, -1, 12),
        vari,
    ]


def controls():
    out = {}
    for b in [3, 4]:
        take = []
        for i in OK.difference(audit):
            if not any(r["primary_1"] == r["primary_2"] == "1" for r in un.get(i, [])):
                continue
            sn = value(wise[i][0], f"w{b}snr")
            if abs(sn - (6 if b == 3 else 4)) <= 1:
                take.append(i)
        use = sorted(
            take, key=lambda j: hashlib.sha256(S[j]["source_id"].encode()).hexdigest()
        )[:48]
        out[str(b)] = {str(i): pixel(i, b) for i in use}
    return out


def compare(a, b, key=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (key, a.keys(), b.keys())
        for k in a:
            compare(a[k], b[k], key + "/" + str(k))
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), (key, len(a), len(b))
        for j, x in enumerate(a):
            compare(x, b[j], key + "/" + str(j))
    elif isinstance(a, (float, np.floating)):
        assert m.isclose(a, b, abs_tol=1e-8, rel_tol=1e-8), (key, a, b)
    else:
        assert a == b, (key, a, b)


def context(i):
    r = wise[i][0]
    s = S[i]
    secondary = [
        [t["dist"], float(t["w1mpro_pm"]) - float(t["w2mpro_pm"])]
        for t in cat[i][1:]
        if t["w1mpro_pm"] and t["w2mpro_pm"]
    ]
    optic = []
    if Path("raw/field%d.csv.gz" % i).is_file():
        for x in table(f"field{i}"):
            v = delta(i, x["raMean"], x["decMean"])
            if 2 < m.hypot(*v) <= 6 and int(x["nDetections"]) > 2:
                optic.append(
                    [x["objID"], *v, float(x["iMeanPSFMag"]), float(x["zMeanPSFMag"])]
                )
    ancillary = {}
    for k in ["ned", "sim"]:
        if Path("raw/%s%d.csv.gz" % (k, i)).exists():
            ancillary[k] = sorted(list(q.values()) for q in table(f"{k}{i}"))
    if i > 6 and Path("raw/simaux.csv.gz").is_file():
        ancillary["sim"] = sorted(
            list(t.values())
            for t in table("simaux")
            if m.hypot(*delta(i, t["ra"], t["dec"])) <= 18.01
        )
    if Path("raw/sm%d.csv.gz" % i).is_file():
        ancillary["sm"] = sorted(
            [v["object_id"], float(v["r_cntr"]), int(v["ngood"])]
            for v in table(f"sm{i}")
            if int(v["ngood"]) > 2 and float(v["r_cntr"]) <= 12
        )
    return [
        r["designation"],
        float(r["w1mpro"]) - float(r["w3mpro"]),
        float(r["w3snr"]),
        float(r["w4snr"]),
        float(s["b"]),
        1000 / float(s["parallax"]),
        secondary,
        sorted(optic),
        ancillary,
    ]


def aggregate(o):
    bad = []
    rf = op = 0
    for i in audit:
        r = o["targets"][str(i)]
        p, a, b, _ = r["field"]
        rf += b
        if p:
            op += p[1]
        if (
            a
            or (p and p[0] > 0)
            or max(m.dist((0, 0), v) for v in r["images"][1:]) >= 3
        ):
            bad.append(i)
    assert set(bad) & set(range(7)) == {0, 1, 2, 6}
    assert min(
        float(q["classprob_dsc_combmod_star"]) for q in table("aps")
    ) > 0.99 and len(table("aps")) == len(audit)
    assert sum(len(table(t)) for t in ["gal", "qso", "iras", "akari"]) == 0
    bright = len(
        [
            i
            for i in OK
            if value(wise[i][0], "w3snr") >= 5 and value(wise[i][0], "w4snr") >= 3
        ]
    )
    return {
        "flags": bad,
        "radio_null": rf,
        "opt_null": op,
        "both": bright,
        "var": table("var"),
        "totals": [
            len(table(t))
            for t in [
                "tmass",
                "wise",
                "cat",
                "un",
                "null",
                "low",
                "plane",
                "mid",
                "high",
            ]
        ],
    }


def run():
    global S, wise, cat, un, mass, OK, BG, RED, RBG, nne, refs, audit
    audit = list(range(7)) + [163, 670, 2537, 2960, 3542, 4179]
    ids = [
        3496509309189181184,
        4843191593270342656,
        4649396037451459712,
        2660349163149053824,
        3190232820489766656,
        2956570141274256512,
        2644370304260053376,
    ]
    S = sorted(table("bench"), key=lambda s: ids.index(int(s["source_id"]))) + sorted(
        table("sky"), key=lambda s: s["source_id"]
    )
    assert len(set(s["source_id"] for s in S)) == 4347
    for r in S[7:]:
        assert (
            value(r, "parallax") > max(10 * value(r, "parallax_error"), 10 / 3)
            and 8 <= value(r, "phot_g_mean_mag") <= 18
        )
    nullcheck()
    wise = index("wise", 2010.5)
    cat = index("cat", 2015.405)
    un = index("un", 2014.5)
    mass = index("tmass", 2000)
    OK = {i for i in wise if i > 6 and valid(i, wise[i][0])}
    RED = {i for i in OK if signal(wise[i][0])}
    BG = {int(x["sid"]) for x in table("null")}
    RBG = {int(x["sid"]) for x in table("null") if signal(x)}
    nne = collections.defaultdict(list)
    for r in table("neo"):
        nne[int(r["sid"])].append(r)
    refs = []
    for k in ["first", "nvss"]:
        xml = ET.fromstring(unpack(k + ".xml"))
        stream = xml.find(".//{*}STREAM")
        refs.extend(struct.iter_unpack(">dd", base64.b64decode(stream.text)))
    for name in ["mid", "high", "plane", "low"]:
        refs.extend((r["ra"], r["dec"]) for r in table(name))
    out = dict(
        rates=rates(),
        negative=negative(),
        features=anomalies(),
        depth=depths(),
        rows=sum(map(len, nne.values())),
        targets={},
        controls=controls(),
    )
    for i in audit:
        out["targets"][str(i)] = dict(
            context=context(i),
            id=S[i]["source_id"],
            sed=[fit(i, 0), fit(i, 1)],
            neo=timeseries(i),
            field=environment(i),
            images=[pixel(i, j) for j in (1, 3, 4)],
            clean=valid(i, wise[i][0]),
            red=signal(wise[i][0]),
        )
    out["summary"] = aggregate(out)
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions enabled")
    for row in open("SHA256SUMS.txt"):
        dig, path = row.strip().split("  ")
        with open(path, "rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == dig
    calculated = run()
    compare(calculated, json.load(open("results.json")))
    print(
        "PASS independent | raw recomputation incl. forest traversal, fits, controls and maps | 62 adverse cases rejected"
    )
