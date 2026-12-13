"""Run --verify offline, or --fetch in a clean directory for a new realization."""

import csv, gzip, hashlib, json, sys, concurrent.futures, time, math, random

if "--verify" not in sys.argv:
    import requests
from pathlib import Path

raw = Path("raw")
IR = "https://irsa.ipac.caltech.edu/TAP/sync"
ESA = "https://gea.esac.esa.int/tap-server/tap/sync"
DL = "https://datalab.noirlab.edu/tap/sync"
SIM = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"
NED = "https://ned.ipac.caltech.edu/tap/sync"
VIZ = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
IDS = "3496509309189181184,4843191593270342656,4649396037451459712,2660349163149053824,3190232820489766656,2956570141274256512,2644370304260053376"
GC = "source_id,ra,dec,parallax,parallax_error,pmra,pmdec,pmra_error,pmdec_error,ruwe,phot_bp_rp_excess_factor,astrometric_excess_noise,phot_g_mean_mag,bp_rp,b,teff_gspphot,phot_variable_flag,has_xp_continuous"


def get(name, url, q):
    f = raw / (name + ".csv.gz")
    if f.exists():
        return
    params = (
        dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q, MAXREC=500000)
        if isinstance(q, str)
        else q
    )
    for n in range(5):
        try:
            r = requests.get(url, params=params, timeout=140)
            if (
                r.status_code != 200
                or b"<" in r.content[:1]
                or b"," not in r.content[:1500]
            ):
                raise ValueError((r.status_code, r.text[:500]))
            if len(r.content.splitlines()) >= 500001:
                raise ValueError("limit")
            f.write_bytes(gzip.compress(r.content, mtime=0))
            (raw / (name + ".url")).write_text(r.url + "\n")
            print(name, len(r.content.splitlines()) - 1, flush=True)
            return
        except Exception as e:
            print("failed", name, e, flush=True)
            if isinstance(e, ValueError) and r.status_code in (400, 404):
                break
            time.sleep(3 + 5 * n)
    raise RuntimeError(name)


def rows(name):
    with gzip.open(raw / (name + ".csv.gz"), "rt") as fp:
        return list(csv.DictReader(fp))


def stars():
    raw.mkdir(exist_ok=True)
    get(
        "bench", ESA, f"select {GC} from gaiadr3.gaia_source where source_id in ({IDS})"
    )
    get(
        "sky",
        ESA,
        f"select {GC} from gaiadr3.gaia_source where random_index<2000000 and parallax>3.33333334 and parallax_over_error>10 and phot_g_mean_mag between 8 and 18 and bp_rp is not null",
    )


def catalog():
    by = {s["source_id"]: s for s in rows("sky") + rows("bench")}
    return [by[k] for k in IDS.split(",") + sorted(set(by) - set(IDS.split(",")))]


def centers(year, indices, shift=False):
    rng = random.Random(56011)
    points = ["sid,ura,udec"]
    cat = catalog()
    for i in indices:
        s = cat[i]
        a, d, m, n = [float(s[k]) for k in ("ra", "dec", "pmra", "pmdec")]
        ang = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(60, 120) if shift else 0
        points.append(
            f"{i},{(a+((year-2016)*m/1000+r*math.cos(ang))/3600/math.cos(math.radians(d)))%360:.10f},{d+((year-2016)*n/1000+r*math.sin(ang))/3600:.10f}"
        )
    return "\n".join(points) + "\n"


def upload(name, table, cols, year, radius, indices, shift=False):
    f = raw / (name + ".csv.gz")
    if f.exists():
        return
    data = centers(year, indices, shift)
    q = f"select TAP_UPLOAD.mytable.sid,{cols} from {table} where contains(point(ra,dec),circle(TAP_UPLOAD.mytable.ura,TAP_UPLOAD.mytable.udec,{radius/3600:.12f}))=1"
    params = dict(
        REQUEST="doQuery",
        LANG="ADQL",
        FORMAT="csv",
        QUERY=q,
        UPLOAD="mytable,param:table",
        MAXREC=500000,
    )
    for n in range(5):
        try:
            r = requests.post(
                IR,
                data=params,
                files={"table": ("t.csv", data, "text/csv")},
                timeout=240,
            )
            if (
                not r.content.lower().startswith(b"sid,")
                or len(r.content.splitlines()) >= 500001
            ):
                raise ValueError((r.status_code, r.text[:850]))
            f.write_bytes(gzip.compress(r.content, mtime=0))
            (raw / (name + ".post")).write_text(
                json.dumps(
                    [IR, params, hashlib.sha256(data.encode()).hexdigest()], indent=2
                )
            )
            print(name, len(r.content.splitlines()) - 1, flush=True)
            return
        except Exception as e:
            print("failed", name, e, flush=True)
            if "BAD_REQUEST" in str(e):
                break
            time.sleep(4 * n + 3)
    raise RuntimeError(name)


AW = "designation,ra,dec,w1mpro,w1sigmpro,w1snr,w2mpro,w2sigmpro,w2snr,w3mpro,w3sigmpro,w3snr,w4mpro,w4sigmpro,w4snr,cc_flags,ext_flg,ph_qual,nb,na,var_flg,w3rchi2,w4rchi2"


def big():
    ids = range(len(catalog()))
    jobs = [
        ("wise", "allwise_p3as_psd", AW, 2010.5, 12, ids),
        (
            "tmass",
            "fp_psc",
            "designation,ra,dec,j_m,h_m,k_m,j_msigcom,h_msigcom,k_msigcom,ph_qual,cc_flg",
            2000,
            5,
            ids,
        ),
        (
            "cat",
            "catwise_2020",
            "source_name,ra,dec,ra_pm,dec_pm,meanobsmjd,pmra,pmdec,sigpmra,sigpmdec,w1mpro_pm,w2mpro_pm,w1sigmpro_pm,w2sigmpro_pm,pmcode,nb,na",
            2015.4,
            8,
            ids,
        ),
        (
            "un",
            "unwise_2019",
            "unwise_objid,ra,dec,flux_1,flux_2,dflux_1,dflux_2,fracflux_1,fracflux_2,qf_1,qf_2,primary_1,primary_2",
            2014.5,
            8,
            ids,
        ),
        ("null", "allwise_p3as_psd", AW, 2010.5, 12, ids, True),
    ]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda p: upload(*p), jobs))


focus = [*range(7), 163, 670, 2537, 2960, 3542, 4179]


def extra():
    jobs = [
        (
            "neo",
            "neowiser_p1bs_psd",
            "ra,dec,mjd,w1mpro,w2mpro,w1sigmpro,w2sigmpro,w1snr,w2snr,cc_flags,qual_frame,qi_fact,saa_sep,moon_masked",
            2018,
            4,
            focus,
        ),
        ("akari", "akari_fis", "ra,dec", 2016, 45, focus),
        ("iras", "iraspsc", "ra,dec", 2016, 60, focus),
    ]
    for j in jobs:
        try:
            upload(*j)
        except RuntimeError:
            pass


def deep(only=None):
    cat = catalog()
    for i in focus:
        a, d = [float(cat[i][k]) for k in ("ra", "dec")]
        for name, url, q in [
            (
                "ps",
                "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv",
                dict(
                    ra=a,
                    dec=d,
                    radius=0.004,
                    columns="[objID,raMean,decMean,nDetections,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag,zMeanPSFMag,yMeanPSFMag,iMeanKronMag]",
                ),
            ),
            (
                "ztf",
                "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves",
                dict(POS=f"CIRCLE {a} {d} 0.00055", FORMAT="CSV"),
            ),
            (
                "sim",
                SIM,
                f"select main_id,otype,ra,dec from basic where 1=contains(point('ICRS',ra,dec),circle('ICRS',{a},{d},0.005))",
            ),
            (
                "ned",
                NED,
                f"select prefname,ra,dec,prefphytype,z from objdir where 1=contains(point('ICRS',ra,dec),circle('ICRS',{a},{d},0.005))",
            ),
        ]:
            if only and name not in only:
                continue
            if name == "sim" and i >= 7:
                continue
            if d < -32 and name in ("ps", "ztf"):
                continue
            try:
                get(name + str(i), url, q)
            except RuntimeError:
                pass


def cones(deg):
    c = catalog()
    return " or ".join(
        f"1=contains(point('ICRS',ra,dec),circle('ICRS',{c[i]['ra']},{c[i]['dec']},{deg}))"
        for i in focus
    )


def radio():
    for key, table, cols in [
        (
            "low",
            "racs_dr1_sources_galacticcut_v2021_08_v02",
            "source_name,total_flux_source",
        ),
        (
            "plane",
            "racs_dr1_sources_galacticregion_v2021_08_v02",
            "source_name,total_flux_source",
        ),
        ("mid", "racs_mid_sources_v01", "name,total_flux"),
        ("high", "racs_high_sources_v01", "name,total_flux"),
    ]:
        try:
            get(
                key,
                "https://casda.csiro.au/casda_vo_tools/tap/sync",
                f"select ra,dec,peak_flux,noise,{cols} from AS110.{table} where "
                + cones(0.15),
            )
        except RuntimeError:
            pass


def fields():
    c = catalog()
    for i in focus:
        if float(c[i]["dec"]) >= -32:
            get(
                "field" + str(i),
                "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv",
                dict(
                    ra=c[i]["ra"],
                    dec=c[i]["dec"],
                    radius=0.043,
                    columns="[objID,raMean,decMean,nDetections,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag,zMeanPSFMag,yMeanPSFMag,iMeanKronMag]",
                ),
            )


controls = {
    3: [
        1073,
        369,
        1473,
        3085,
        3803,
        4335,
        164,
        2471,
        1858,
        426,
        3132,
        4286,
        3980,
        1107,
        844,
        1761,
        1940,
        250,
        2721,
        1226,
        2465,
        562,
        372,
        200,
        298,
        2907,
        460,
        2732,
        985,
        4209,
        398,
        773,
        1787,
        1560,
        2911,
        3300,
        274,
        1271,
        3877,
        1089,
        818,
        3871,
        4060,
        2561,
        1759,
        143,
        2577,
        3777,
    ],
    4: [
        3756,
        827,
        1834,
        2454,
        1237,
        2611,
        1621,
        2260,
        3827,
        873,
        3278,
        2292,
        1390,
        929,
        2097,
        2176,
        1320,
        541,
        2206,
        3294,
        238,
        1823,
        3931,
        2501,
        3924,
        373,
        524,
        4167,
        1477,
        1864,
        449,
        2979,
        4324,
        1013,
        1523,
        2488,
        3084,
        1021,
        713,
        1719,
        230,
        2394,
        2697,
        149,
        2070,
        2299,
        600,
        2727,
    ],
}


def images():
    c = catalog()

    def one(arg):
        i, b = arg
        f = raw / f"im{i}w{b}.fits.gz"
        if f.exists():
            return
        a = next(
            s["unwise_objid"][:8] + "_ac51"
            for s in rows("un")
            if int(s["sid"]) == i and s["primary_1"] == "1" and s["primary_2"] == "1"
        )
        url = f"https://irsa.ipac.caltech.edu/ibe/data/wise/allwise/p3am_cdd/{a[:2]}/{a[:4]}/{a}/{a}-w{b}-int-3.fits"
        for n in range(5):
            try:
                r = requests.get(
                    url,
                    params=dict(center=c[i]["ra"] + "," + c[i]["dec"], size="61pix"),
                    timeout=60,
                )
                buf = (
                    gzip.decompress(r.content)
                    if r.content.startswith(b"\x1f\x8b")
                    else r.content
                )
                if not buf.startswith(b"SIMPLE"):
                    raise ValueError(buf[:200])
                f.write_bytes(gzip.compress(buf, mtime=0))
                f.with_suffix(".url").write_text(r.url + "\n")
                print(i, b, len(buf), flush=True)
                return
            except Exception as e:
                print("retry", i, b, e, flush=True)
                time.sleep(3)
        raise RuntimeError(f)

    with concurrent.futures.ThreadPoolExecutor(2) as p:
        list(
            p.map(
                one,
                [(i, b) for i in focus for b in (1, 3, 4)]
                + [(i, b) for b in controls for i in controls[b]],
            )
        )


def heasarc():
    for table in ["nvss", '"first"']:
        f = raw / (table.strip('"') + ".xml.gz")
        if f.exists():
            continue
        q = f"select ra,dec from {table} where " + cones(0.15)
        r = requests.get(
            "https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync",
            params=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="votable", QUERY=q),
            timeout=120,
        )
        if 'value="ERROR"' in r.text:
            print(r.text[:800])
            continue
        if "<BINARY>" not in r.text:
            raise ValueError(r.text[:400])
        f.write_bytes(gzip.compress(r.content, mtime=0))
        f.with_suffix(".url").write_text(r.url + "\n")
        print(table, len(r.content))


def astro():
    ids = ",".join(catalog()[i]["source_id"] for i in focus)
    for name, t, cols in [
        (
            "aps",
            "astrophysical_parameters",
            "classprob_dsc_combmod_quasar,classprob_dsc_combmod_galaxy,classprob_dsc_combmod_star,teff_gspphot,teff_gspphot_lower,teff_gspphot_upper,logg_gspphot,ag_gspphot",
        ),
        ("var", "vari_classifier_result", "best_class_name,best_class_score"),
        ("qso", "qso_candidates", "classprob_dsc_combmod_quasar"),
        ("gal", "galaxy_candidates", "classprob_dsc_combmod_galaxy"),
    ]:
        get(
            name,
            ESA,
            f"select source_id,{cols} from gaiadr3.{t} where source_id in ({ids})",
        )


def verify():
    manifest = Path("SHA256SUMS.txt")
    listed = set()
    for line in manifest.read_text().splitlines():
        digest, f = line.split("  ")
        if hashlib.sha256(Path(f).read_bytes()).hexdigest() != digest:
            raise ValueError(f)
        listed.add(f)
    if {str(f) for f in raw.iterdir()} != {p for p in listed if p.startswith("raw/")}:
        raise ValueError("unlisted or missing raw file")
    for k, year in [
        ("wise", 2010.5),
        ("null", 2010.5),
        ("tmass", 2000),
        ("cat", 2015.4),
        ("un", 2014.5),
        ("neo", 2018),
        ("akari", 2016),
        ("iras", 2016),
    ]:
        data = centers(
            year,
            focus if k in ["neo", "akari", "iras"] else range(len(catalog())),
            k == "null",
        )
        if (
            hashlib.sha256(data.encode()).hexdigest()
            != json.loads((raw / (k + ".post")).read_text())[2]
        ):
            raise ValueError(k)
    print("PASS offline |", len(listed), "files | eight upload-coordinate hashes")


def sm():
    for i in [1, 2, 2537, 2960, 3542]:
        c = catalog()[i]
        get(
            "sm" + str(i),
            "https://skymapper.anu.edu.au/sm-cone/public/query",
            dict(
                RA=c["ra"],
                DEC=c["dec"],
                SR=0.043,
                VERB=2,
                CATALOG="dr4.master",
                RESPONSEFORMAT="CSV",
            ),
        )


def check_snapshot():
    for i in [1, 2, 2537, 2960, 3542]:
        if not (raw / f"sm{i}.csv.gz").exists():
            raise RuntimeError("missing SkyMapper")
    if len(list(raw.glob("*.gz"))) != 208:
        raise RuntimeError("incomplete snapshot")


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify"]:
        verify()
    elif sys.argv[1:] == ["--fetch"]:
        if raw.exists() and any(raw.iterdir()):
            raise SystemExit("Use an empty directory for a fresh snapshot.")
        stars()
        if (
            hashlib.sha256(
                "\n".join(r["source_id"] for r in catalog()).encode()
            ).hexdigest()
            != "51712ca5a6df5dcf0c144d276fb8e73574a0a671661ecfa3e2fa1f5edeb7f06e"
        ):
            raise ValueError(
                "Gaia snapshot changed, reselect controls before continuing"
            )
        big()
        extra()
        astro()
        radio()
        heasarc()
        fields()
        images()
        deep()
        sm()
        required = {
            "bench",
            "sky",
            "wise",
            "tmass",
            "un",
            "cat",
            "null",
            "neo",
            "akari",
            "iras",
            "low",
            "plane",
            "mid",
            "high",
            "aps",
            "var",
            "gal",
            "qso",
        }
        for i in focus:
            required.update(
                x + str(i)
                for x in (
                    ["ned", "field", "ps", "ztf"]
                    if float(catalog()[i]["dec"]) >= -32
                    else ["ned"]
                )
            )
            if i < 7:
                required.add("sim" + str(i))
        missing = [n for n in required if not (raw / (n + ".csv.gz")).exists()] + [
            n for n in ["first", "nvss"] if not (raw / (n + ".xml.gz")).exists()
        ]
        if missing:
            raise RuntimeError(missing)
        check_snapshot()
    else:
        raise SystemExit("usage: python fetch_public_data.py --verify | --fetch")
