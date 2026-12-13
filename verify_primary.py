"""Independent execution starts at raw payloads. No network or query helpers."""

import csv, gzip, hashlib, json, math, base64, sys, os
from pathlib import Path
from collections import defaultdict, Counter

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from scipy.stats import beta, linregress
from scipy.spatial.distance import cdist
from sklearn.ensemble import IsolationForest

P = Path("raw")
bench = "3496509309189181184 4843191593270342656 4649396037451459712 2660349163149053824 3190232820489766656 2956570141274256512 2644370304260053376".split()
focus = [*range(7), 163, 670, 2537, 2960, 3542, 4179]


def read(t):
    with gzip.open(P / (t + ".csv.gz"), "rt") as f:
        return list(csv.DictReader(f))


def num(r, k):
    return float(r.get(k) or "nan")


def sky(s, y):
    d = num(s, "dec")
    return (
        num(s, "ra") + (y - 2016) * num(s, "pmra") / 3.6e6 / math.cos(math.radians(d)),
        d + (y - 2016) * num(s, "pmdec") / 3.6e6,
    )


def sep(a, d, x, y):
    return 3600 * math.hypot((x - a) * math.cos(math.radians(d)), y - d)


def near(t, year):
    out = defaultdict(list)
    for r in read(t):
        i = int(r["sid"])
        if t == "un" and r["primary_1"] != "1" and r["primary_2"] != "1":
            continue
        xy = ("ra_pm", "dec_pm") if t == "cat" else ("ra", "dec")
        dist = sep(*sky(stars[i], year), *(num(r, k) for k in xy))
        if math.isfinite(dist):
            out[i].append((dist, r))
    for l in out.values():
        l.sort(key=lambda x: x[0])
    return out


def clean(s, w, r):
    return (
        r <= 1.5
        and num(s, "ruwe") < 1.4
        and w["cc_flags"] == "0000"
        and w["ext_flg"] == "0"
        and w["nb"] == "1"
        and w["na"] == "0"
        and num(w, "w1snr") >= 10
        and num(w, "w2snr") >= 10
    )


def red(w):
    return (
        num(w, "w3snr") >= 5
        and num(w, "w4snr") >= 3
        and num(w, "w1mpro") - num(w, "w3mpro") >= 1
    )


def sample():
    global stars, W, H, C, U
    data = {s["source_id"]: s for s in read("bench") + read("sky")}
    stars = [data[x] for x in bench + sorted(set(data) - set(bench))]
    assert len(stars) == 4347 and not set(data) & {
        "6808071240643214976",
        "1781593361125428224",
    }
    W, H, C, U = [
        near(*x)
        for x in [("wise", 2010.5), ("tmass", 2000), ("cat", 2015.405), ("un", 2014.5)]
    ]


def selected(i):
    return bool(W[i]) and clean(stars[i], W[i][0][1], W[i][0][0])


def labels(s):
    p = num(s, "parallax")
    c = num(s, "bp_rp")
    m = num(s, "phot_g_mean_mag") + 5 * math.log10(p) - 10
    return [
        "all",
        str(int(10 / p) * 100),
        "high" if abs(num(s, "b")) > 20 else "low",
        (
            "evolved"
            if c >= 0.7 and m < 3.5
            else (
                "M"
                if c >= 1.8 and m >= 6
                else "FGK" if 0.5 <= c < 1.8 and m >= 3.5 else "other"
            )
        ),
    ]


def rates():
    z = defaultdict(lambda: np.zeros(7, int))
    hit = []
    bg = defaultdict(list)
    for r in read("null"):
        bg[int(r["sid"])].append(r)
    for i in range(7, len(stars)):
        ok = selected(i)
        det = ok and red(W[i][0][1])
        if det:
            hit.append(i)
        v = [
            1,
            ok,
            det,
            bool(bg[i]),
            any(red(a) for a in bg[i]),
            ok and bool(bg[i]),
            ok and any(red(a) for a in bg[i]),
        ]
        for key in labels(stars[i]):
            z[key] += v
    out = {}
    for k, v in z.items():
        n, m, h, j, r, l, b = map(int, v)
        if not m:
            continue
        upper = beta.ppf(0.95, h + 1, m - h)
        masked = beta.ppf(0.975, l + 1, m - l)
        out[k] = [
            n,
            m,
            h,
            j,
            r,
            l,
            b,
            upper,
            masked,
            min(1, beta.ppf(0.975, h + 1, m - h) / (1 - masked)),
        ]
        out[k].append(
            [
                [
                    beta.ppf(0.025, a, m + 1 - a) if a else 0.0,
                    beta.ppf(0.975, a + 1, m - a),
                ]
                for a in (h, l, b)
            ]
        )
    return hit, out


def features():
    ids = []
    X = []
    cmd = []
    pm = {}
    for i, s in enumerate(stars):
        if any(not t[i] or t[i][0][0] > 1.5 for t in (W, H, C, U)):
            continue
        w, h, c, u = [t[i][0][1] for t in (W, H, C, U)]
        v = math.hypot(
            *[
                (1000 * num(c, "pm" + k) - num(s, "pm" + k))
                / math.hypot(1000 * num(c, "sigpm" + k), num(s, "pm" + k + "_error"))
                for k in ("ra", "dec")
            ]
        )
        if math.isfinite(v):
            pm[i] = v
        if not num(w, "w3snr") >= 5 or min(num(u, "flux_1"), num(u, "flux_2")) <= 0:
            continue
        a, b, d = [num(w, "w" + str(k) + "mpro") for k in [1, 2, 3]]
        x = [
            num(h, "j_m") - num(h, "k_m"),
            num(h, "k_m") - a,
            a - b,
            a - d,
            num(c, "w1mpro_pm") - num(c, "w2mpro_pm"),
            -2.5 * math.log10(num(u, "flux_1") / num(u, "flux_2")) + 0.028,
        ]
        if not np.isfinite(x).all():
            continue
        ids.append(i)
        X.append(x)
        cmd.append(
            [
                num(s, "bp_rp"),
                (num(s, "phot_g_mean_mag") + 5 * math.log10(num(s, "parallax")) - 10)
                / 4,
            ]
        )
    X = np.array(X)
    cmd = np.array(cmd)
    ids = np.array(ids)
    tr = ids >= 7
    D = cdist(cmd, cmd[tr])
    D[D == 0] = np.inf
    R = X - np.median(X[tr][np.argsort(D, axis=1)[:, :40]], axis=1)
    mu = np.median(R[tr], axis=0)
    Z = (R - mu) / np.maximum(0.01, 1.4826 * np.median(abs(R[tr] - mu), axis=0))
    cov = np.cov(np.clip(Z[tr], -4, 4).T) + 0.05 * np.eye(6)
    maha = np.sqrt(((Z @ np.linalg.inv(cov)) * Z).sum(axis=1))
    knn = cdist(Z, Z[tr])
    knn[knn == 0] = np.inf
    knn = np.sort(knn, axis=1)[:, 19]
    forest = IsolationForest(
        n_estimators=128, random_state=560, max_samples=256, n_jobs=1
    ).fit(Z[tr])
    iso = -forest.score_samples(Z)
    scores = np.c_[R[:, 3], maha, knn, iso]
    result = {}
    for i in focus:
        j = list(ids).index(i)
        result[i] = [
            scores[j].tolist(),
            (np.sum(scores[tr] >= scores[j], axis=0)).tolist(),
            pm[i],
            sum(x >= pm[i] for k, x in pm.items() if k >= 7),
            C[i][0][0],
            len(C[i]) - 1,
            len(U[i]) - 1,
        ]
    return [int(tr.sum()), sum(k >= 7 for k in pm), result]


def sed(i, beta0):
    s = stars[i]
    w = W[i][0][1]
    h = H[i][0][1]
    T = float(s["teff_gspphot"] or 3400)
    wave = np.array([2.159, 3.4, 4.6, 12, 22, 25.5])
    f = (
        np.array([666.7, 309.54, 171.787, 31.674, 8.363])
        * 1000
        * 10
        ** (
            -0.4
            * np.array([num(h, "k_m")] + [num(w, "w%dmpro" % j) for j in range(1, 5)])
        )
    )
    err = (
        f
        * math.log(10)
        / 2.5
        * np.hypot(
            [num(h, "k_msigcom")] + [num(w, "w%dsigmpro" % j) for j in range(1, 5)],
            [0.1, 0.1, 0.1, 0.15, 0.15],
        )
    )

    def planck(t, b):
        x = 14387.77 / wave / t
        return (
            wave
            * x ** (4 + b)
            / np.expm1(x)
            / [math.pi**4 / 15, 24 * 1.03692775514337][b]
        )

    t = np.geomspace(60, 800, 81)
    g = np.geomspace(1e-5, 1, 151)
    model = planck(T, 0) + planck(t[:, None, None], beta0) * g[None, :, None]
    a = model[:, :, :5] / err
    norm = np.sum(a * (f / err), axis=-1) / np.sum(a * a, axis=-1)
    chi = np.sum(((a * norm[:, :, None]) - f / err) ** 2, axis=-1)
    p = np.exp(-0.5 * (chi - chi.min())) / np.linalg.norm(a, axis=2)

    def ci(x):
        z = np.broadcast_to(x, chi.shape).flatten()
        j = np.argsort(z)
        c = np.cumsum(p.ravel()[j])
        return z[j[np.searchsorted(c, c[-1] * np.array([0.025, 0.5, 0.975]))]].tolist()

    stellar = planck(T, 0)[:5] / err
    return [
        chi.min(),
        ci(t[:, None]),
        ci(g),
        ci(norm * model[:, :, 5]),
        np.sum((f / err - stellar * (stellar @ (f / err)) / (stellar @ stellar)) ** 2),
    ]


def epochs(i):
    bins = []
    for r in sorted(
        [r for r in neo if int(r["sid"]) == i], key=lambda r: num(r, "mjd")
    ):
        t = num(r, "mjd")
        if (
            r["cc_flags"] != "0000"
            or r["moon_masked"] != "00"
            or num(r, "qual_frame") <= 0
            or not (num(r, "w1snr") >= 5 and num(r, "w2snr") >= 5)
        ):
            continue
        if (
            sep(
                *sky(stars[i], 2000 + (t - 51544.5) / 365.25),
                num(r, "ra"),
                num(r, "dec"),
            )
            > 1.5
        ):
            continue
        if not bins or t - bins[-1][-1][0] > 30:
            bins.append([])
        bins[-1].append((t, num(r, "w1mpro"), num(r, "w2mpro")))
    v = np.array([np.median(l, axis=0) for l in bins if len(l) >= 4])
    t, a, b = v.T

    def trend(m):
        z = linregress(t / 365.25, m)
        return [np.std(m, ddof=1), z.slope, z.stderr]

    return [
        sum(len(l) for l in bins if len(l) >= 4),
        len(v),
        np.ptp(t) / 365.25,
        trend(a),
        trend(b),
        trend(a - b),
        np.corrcoef((a + b) / 2, a - b)[0, 1],
        v.tolist(),
    ]


def image(i, b):
    raw = gzip.decompress((P / f"im{i}w{b}.fits.gz").read_bytes())
    hdr = {}
    for n in range(0, len(raw), 80):
        row = raw[n : n + 80].decode()
        if row.startswith("END "):
            break
        if row[8] == "=":
            hdr[row[:8].strip()] = row[10:].split("/")[0].strip()
    dim = (int(hdr["NAXIS2"]), int(hdr["NAXIS1"]))
    data = (
        np.frombuffer(
            raw, dtype=">f4", count=math.prod(dim), offset=(n // 2880 + 1) * 2880
        )
        .astype(float)
        .reshape(dim)
    )
    assert (
        "SIN" in hdr["CTYPE1"] and float(hdr["CROTA2"]) == 0 and hdr["BITPIX"] == "-32"
    )
    a, d = np.radians(sky(stars[i], 2010.5))
    a0, d0 = np.radians([float(hdr[k]) for k in ("CRVAL1", "CRVAL2")])
    u, v = np.degrees(
        [
            np.cos(d) * np.sin(a - a0),
            np.sin(d) * np.cos(d0) - np.cos(d) * np.sin(d0) * np.cos(a - a0),
        ]
    )
    y, x = np.indices(dim)
    x = 3600 * ((x + 1 - float(hdr["CRPIX1"])) * float(hdr["CDELT1"]) - u)
    y = 3600 * ((y + 1 - float(hdr["CRPIX2"])) * float(hdr["CDELT2"]) - v)
    return x, y, data


def displacement(i, b):
    x, y, z = image(i, b)
    take = (x * x + y * y <= 15**2) & np.isfinite(z)
    x, y, z = x[take], y[take], z[take]
    bg = np.stack([np.ones_like(x), x, y], axis=1)
    Q = np.linalg.qr(bg)[0]
    z = z - Q @ (Q.T @ z)
    r = 2 if b == 1 else 8
    a, d = np.mgrid[-r : r + 0.01 : 0.25, -r : r + 0.01 : 0.25].reshape(2, -1)
    m = a * a + d * d <= r * r
    a = a[m]
    d = d[m]
    psf = np.exp(
        -((x[:, None] - a) ** 2 + (y[:, None] - d) ** 2)
        / (2 * ({1: 6.1, 3: 6.5, 4: 12}[b] / 2.355) ** 2)
    )
    psf -= Q @ (Q.T @ psf)
    j = np.argmax(z @ psf / np.linalg.norm(psf, axis=0))
    return [a[j], d[j]]


def comparison(i):
    a, d = sky(stars[i], 2016)
    ps = P / f"field{i}.csv.gz"
    opt = (
        [
            (num(r, "raMean"), num(r, "decMean"))
            for r in read("field" + str(i))
            if int(r["nDetections"]) >= 3
        ]
        if ps.exists()
        else []
    )

    def toxy(L):
        return np.array(
            [[(x - a) * 3600 * math.cos(math.radians(d)), (y - d) * 3600] for x, y in L]
        ).reshape(-1, 2)

    def rand(j):
        h = hashlib.sha256(f"{i}.{j}".encode()).hexdigest()
        return int(h[:8], 16) / 2**32 * math.tau, 60 + 60 * int(h[8:16], 16) / 2**32

    offsets = np.array(
        [[0.0, 0.0]]
        + [[r * math.cos(t), r * math.sin(t)] for t, r in map(rand, range(256))]
    )
    o = cdist(offsets, toxy(opt))
    q = cdist(offsets, toxy(rad))
    counts = ((o > 2) & (o <= 6)).sum(axis=1)
    z = P / f"ztf{i}.csv.gz"
    light = {}
    if z.exists():
        for filt in ["zg", "zr", "zi"]:
            vals = [
                num(r, "mag")
                for r in read(f"ztf{i}")
                if r["catflags"] == "0"
                and r["filtercode"] == filt
                and num(r, "magerr") < 0.1
            ]
            if len(vals) >= 10:
                light[filt] = [
                    len(vals),
                    np.median(vals),
                    np.median(abs(np.array(vals) - np.median(vals))),
                ]
    return [
        (
            [
                int(counts[0]),
                int((counts[1:] > 0).sum()),
                sorted(o[0][(o[0] > 2) & (o[0] <= 12)]),
            ]
            if opt
            else None
        ),
        sorted(q[0][q[0] <= 12]),
        int((q[1:] <= 12).any(axis=1).sum()),
        light,
    ]


def depth():
    occupied = {int(r["sid"]) for r in read("null")}
    out = {}
    for T in (100, 150, 200, 300):
        for g in (0.03, 0.1, 0.3):
            n = l = h = 0
            for i, s in enumerate(stars):
                if i < 7 or not selected(i) or not s["teff_gspphot"]:
                    continue
                w = W[i][0][1]

                def B(t, y):
                    return y * (14387.77 / y / t) ** 4 / math.expm1(14387.77 / y / t)

                def F(j):
                    return [0, 309.54, 171.787, 31.674, 8.363][j] * 10 ** (
                        -0.4 * num(w, f"w{j}mpro")
                    )

                def noise(j):
                    sn = num(w, f"w{j}snr")
                    return F(j) / sn if sn >= 2 else F(j)

                scale = F(1) / (B(num(s, "teff_gspphot"), 3.4) + g * B(T, 3.4))
                if scale * g * B(T, 12) >= max(
                    5 * noise(3), F(1) * 31.674 / 309.54 * 10**0.4
                ) + 2 * noise(3) and scale * g * B(T, 22) >= 5 * noise(4):
                    n += 1
                    l += i in occupied
                    h += int(red(w))
            out[f"{T}/{g}"] = [
                n,
                h,
                l,
                (
                    min(
                        1,
                        beta.ppf(0.975, h + 1, n - h)
                        / (1 - beta.ppf(0.975, l + 1, n - l))
                        / 0.954,
                    )
                    if n > l and n > h
                    else 1
                ),
            ]
    return out


def tests():
    tests = 0
    for i in range(7):
        d, w = W[i][0]
        s = stars[i]
        assert selected(i) and red(w)
        for k, v in [
            ("w3snr", "4.9"),
            ("w4snr", "2.9"),
            ("w3mpro", w["w1mpro"]),
            ("cc_flags", "00D0"),
            ("nb", "2"),
            ("ext_flg", "1"),
        ]:
            fake = dict(w, **{k: v})
            assert not (clean(s, fake, d) and red(fake))
            tests += 1
        assert not clean(s, w, d + 2)
        tests += 1
    # Physically wrong pairings retain true colors, flags and flux errors.
    for j, i in enumerate(focus):
        q = focus[(j + 1) % len(focus)]
        r = W[q][0][1]
        assert sep(*sky(stars[i], 2010.5), num(r, "ra"), num(r, "dec")) > 12
        tests += 1
    return tests


def contextual(i):
    c = C[i][0][1]
    w = W[i][0][1]
    s = stars[i]
    companion = [
        [r, num(a, "w1mpro_pm") - num(a, "w2mpro_pm")]
        for r, a in C[i][1:]
        if a["w1mpro_pm"] and a["w2mpro_pm"]
    ]
    ps = []
    if (P / f"field{i}.csv.gz").exists():
        for row in read("field" + str(i)):
            dx = (
                (num(row, "raMean") - num(s, "ra"))
                * 3600
                * math.cos(math.radians(num(s, "dec")))
            )
            dy = (num(row, "decMean") - num(s, "dec")) * 3600
            if int(row["nDetections"]) >= 3 and 2 < math.hypot(dx, dy) <= 6:
                ps.append(
                    [
                        row["objID"],
                        dx,
                        dy,
                        num(row, "iMeanPSFMag"),
                        num(row, "zMeanPSFMag"),
                    ]
                )
    info = {}
    for name in ("sim", "ned"):
        if (P / f"{name}{i}.csv.gz").exists():
            info[name] = sorted([list(r.values()) for r in read(name + str(i))])
    if i >= 7 and (P / "simaux.csv.gz").exists():
        info["sim"] = sorted(
            list(z.values())
            for z in read("simaux")
            if sep(*sky(s, 2016), num(z, "ra"), num(z, "dec")) <= 18.01
        )
    if (P / f"sm{i}.csv.gz").exists():
        info["sm"] = sorted(
            [z["object_id"], num(z, "r_cntr"), int(z["ngood"])]
            for z in read("sm" + str(i))
            if num(z, "r_cntr") <= 12 and int(z["ngood"]) >= 3
        )
    return [
        w["designation"],
        num(w, "w1mpro") - num(w, "w3mpro"),
        num(w, "w3snr"),
        num(w, "w4snr"),
        num(s, "b"),
        1000 / num(s, "parallax"),
        companion,
        sorted(ps),
        info,
    ]


def summary(out):
    target = out["targets"]
    l = [t["field"] for t in target.values()]
    assert all(t["clean"] and t["red"] for t in [target[i] for i in range(7)])
    assert len(read("aps")) == 13 and all(
        num(s, "classprob_dsc_combmod_star") > 0.99 for s in read("aps")
    )
    assert not any(read(k) for k in ["qso", "gal", "akari", "iras"])
    flagged = [
        i
        for i, t in target.items()
        if t["field"][1]
        or (t["field"][0] and t["field"][0][0])
        or any(math.hypot(*v) >= 3 for v in t["images"][1:])
    ]
    assert all(i in flagged for i in (0, 1, 2, 6, 3542))
    assert not set([3, 4]).intersection(flagged)
    return dict(
        flags=flagged,
        radio_null=sum(x[2] for x in l),
        opt_null=sum(x[0][1] for x in l if x[0]),
        both=sum(
            selected(i)
            and num(W[i][0][1], "w3snr") >= 5
            and num(W[i][0][1], "w4snr") >= 3
            for i in range(7, len(stars))
        ),
        var=read("var"),
        totals=[
            len(read(t))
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
    )


def main():
    global neo, rad
    sample()
    neo = read("neo")
    rad = [
        (num(r, "ra"), num(r, "dec"))
        for k in ["low", "plane", "mid", "high"]
        for r in read(k)
    ]
    for t in ("nvss", "first"):
        buf = (
            gzip.decompress((P / (t + ".xml.gz")).read_bytes())
            .split(b'<STREAM encoding="base64">')[1]
            .split(b"</STREAM>")[0]
        )
        rad.extend(np.frombuffer(base64.b64decode(buf), dtype=">f8").reshape(-1, 2))
    out = dict(
        rates=rates(),
        features=features(),
        depth=depth(),
        negative=tests(),
        rows=len(neo),
        targets={},
    )
    for i in focus:
        out["targets"][i] = dict(
            context=contextual(i),
            id=stars[i]["source_id"],
            sed=[sed(i, b) for b in [0, 1]],
            neo=epochs(i),
            images=[displacement(i, b) for b in [1, 3, 4]],
            field=comparison(i),
            clean=selected(i),
            red=red(W[i][0][1]),
        )
    out["summary"] = summary(out)
    out["controls"] = {}
    for b in (3, 4):
        options = [
            i
            for i in range(7, len(stars))
            if selected(i)
            and i not in focus
            and abs(num(W[i][0][1], f"w{b}snr") - (6 if b == 3 else 4)) <= 1
            and any(r["primary_1"] == "1" and r["primary_2"] == "1" for _, r in U[i])
        ]
        pick = sorted(
            options,
            key=lambda i: hashlib.sha256(stars[i]["source_id"].encode()).digest(),
        )[:48]
        out["controls"][b] = {i: displacement(i, b) for i in pick}
    return out


def check():
    for line in Path("SHA256SUMS.txt").read_text().splitlines():
        sha, f = line.split("  ")
        if hashlib.sha256(Path(f).read_bytes()).hexdigest() != sha:
            raise ValueError(f)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions enabled")
    if "--freeze" not in sys.argv:
        check()
    result = json.dumps(main(), sort_keys=True, indent=1, allow_nan=False) + "\n"
    if "--freeze" in sys.argv:
        Path("results.json").write_text(result)
    else:

        def equivalent(a, b):
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(
                    equivalent(v, b[k]) for k, v in a.items()
                )
            if isinstance(a, list):
                return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
            if isinstance(a, float):
                return math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-9)
            return a == b

        assert equivalent(
            json.loads(result), json.loads(Path("results.json").read_text())
        )
        print("PASS primary | complete result match | 62 adverse controls rejected")
