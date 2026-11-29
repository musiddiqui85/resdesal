"""Bloom exposure of six Gulf of Oman desalination sites from satellite chlorophyll.

    PYTHONPATH=src python scripts/bloom_exposure.py            # analysis, from data/bloom_exposure_daily.csv
    python -P -E scripts/bloom_exposure.py --build            # rebuild that file from the raw satellite cache

Two questions are asked: how often the hazards occur, and whether two sites are hit together. The
daily chlorophyll record cannot say how often a plant is shut, because a chlorophyll anomaly is not an outage.
It can say how unusual the 2008-09 bloom was at these sites and how often two sites are anomalous together.

Data. Daily box-mean chlorophyll in a 5 km box 4-9 km off each plant, from the ESA OC-CCI v6 merged product
(1998-2025) and from MODIS-Aqua alone (2003-2025), both at 4 km. The boxes and the download are those of
scripts/p2/satellite_extract.py. Its raw cache (data/p2/satellite/raw, not in git) is read only by --build,
which writes the compact daily file that the analysis uses.

Anomaly. log10 of the box mean over the median for that time of year (all values within +-15 days of the day
of year). The season being scored (July to June) is left out of its own baseline, so a large bloom does not
raise the level it is compared with.

Writes
- results/exposure_seasons.csv: per product, site and season, the valid days and the share of them above
  each threshold.
- results/exposure_ranking.csv: where 2008-09 ranks among the seasons under each choice of product,
  threshold, months and pixel count.
- results/exposure_pairs.csv: per pair of sites, the distance, the correlation of monthly median anomalies
  and how often one site is in an anomalous month when the other is.
"""

from __future__ import annotations

import csv
import datetime as dt
import itertools
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT / "data" / "bloom_exposure_daily.csv"
OUT = ROOT / "results"

# Plant coordinates as in scripts/p2/satellite_extract.py (PLANTS). Al Ghalilah lies inside the Arabian Gulf,
# the other five on the Gulf of Oman.
SITES = {
    "alghalilah": ("Al Ghalilah", 25.9975, 56.0743),
    "khorfakkan": ("Khor Fakkan", 25.3643, 56.3410),
    "fujairah1": ("Fujairah 1", 25.3144, 56.3728),
    "kalba": ("Kalba", 25.0564, 56.3496),
    "sohar": ("Sohar", 24.4573, 56.6511),
    "barka": ("Barka", 23.7073, 57.9845),
}
# Saudi Gulf coast, near the reference plant. Scored as a group of their own, so the
# results for the six sites above do not change. The raw files are downloaded with --build --download.
SAUDI_SITES = {
    "khafji": ("Al Khafji", 28.487, 48.457),
    "rasalkhair": ("Ras Al Khair", 27.5367, 49.1389),
    "jubail": ("Jubail", 26.8966, 49.7769),
    "alkhobar": ("Al Khobar", 26.180, 50.209),
}
ALL_SITES = {**SITES, **SAUDI_SITES}
PRODUCTS = {  # key: (satellite_extract product id, first and last full year)
    "occci": ("occci_v6_4km", (1998, 2025)),
    "modis": ("modis_aqua_4km", (2003, 2025)),
}
HALF_WINDOW = 15  # days either side of the day of year
MIN_BASELINE = 8  # values needed for a baseline
MIN_SEASON_DAYS = 40  # valid days needed to score a site in a season
MIN_SITES = 4  # sites needed to score a season
MIN_MONTH_DAYS = 5  # valid days needed for a monthly median
THRESHOLDS = (0.3, 0.5)  # log10 units: about 2 and 3 times the seasonal median
EVENT_SEASON = 2008  # July 2008 to June 2009


def season_of(day: dt.date) -> int:
    """Start year of the July-June season that holds ``day``."""
    return day.year if day.month >= 7 else day.year - 1


def distance_km(a: str, b: str) -> float:
    (_, la, lo), (_, lb, lob) = ALL_SITES[a], ALL_SITES[b]
    x = (lob - lo) * math.cos(math.radians((la + lb) / 2)) * 111.32
    return math.hypot(x, (lb - la) * 111.32)


# --- Build the daily file from the raw cache ---------------------------------

DOWNLOAD_WORKERS = 5  # parallel requests to the ERDDAP server for the Saudi boxes (satellite_extract allows 1)


def saudi_files(se, download: bool) -> dict:
    """Raw files of the Saudi boxes for the whole record of each product, fetched with satellite_extract.fetch
    (cached under data/p2/satellite/raw; with ``download`` False only the cache is read)."""
    import concurrent.futures as cf
    import threading

    tasks = []
    for pid, years in PRODUCTS.values():
        dates = set(se.dates_between(dt.date(years[0], 1, 1), dt.date(years[1], 12, 31)))
        for site in SAUDI_SITES:
            name, bounds = se.unit_for(pid, site)
            tasks += [(pid, name, bounds, b0, b1) for b0, b1 in se.blocks_for_dates(pid, dates)]
    for server in {se.PRODUCTS[t[0]]["server"] for t in tasks}:
        se._sems[server] = threading.Semaphore(DOWNLOAD_WORKERS)
    files: dict = {}
    with cf.ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futs = {pool.submit(se.fetch, pid, name, bounds, b0, b1, not download): (pid, name)
                for pid, name, bounds, b0, b1 in tasks}
        for fu in cf.as_completed(futs):
            files.setdefault(futs[fu], []).extend(fu.result())
    for v in files.values():
        v.sort()  # files in date order, whatever order they finished in
    return files


def build(download: bool = False) -> None:
    sys.path.insert(0, str(ROOT / "scripts" / "p2"))
    import satellite_extract as se  # needs xarray and the raw cache

    files = {**se.plan_downloads(True), **saudi_files(se, download)}
    rows = []
    for key, (pid, years) in PRODUCTS.items():
        for site in ALL_SITES:
            for day, (mean, n) in sorted(se.daily_box_series([pid], site, files).items()):
                if n >= 1 and mean > 0 and years[0] <= day.year <= years[1]:
                    rows.append({"product": key, "site": site, "date": day.isoformat(),
                                 "chl_mg_m3": f"{mean:.5g}", "n_pixels": n})
    write(DAILY, rows)
    print(f"Wrote {DAILY.relative_to(ROOT)} ({len(rows)} valid site-days)")


# --- Anomalies ---------------------------------------------------------------

def load() -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """{(product, site): arrays of date, log10 chlorophyll, pixel count, day of year and season}."""
    raw: dict[tuple[str, str], list] = {}
    with open(DAILY, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            day = dt.date.fromisoformat(r["date"])
            raw.setdefault((r["product"], r["site"]), []).append(
                (day, math.log10(float(r["chl_mg_m3"])), int(r["n_pixels"])))
    out = {}
    for key, lst in raw.items():
        lst.sort()
        days = [x[0] for x in lst]
        out[key] = {"date": np.array(days), "log": np.array([x[1] for x in lst]),
                    "n": np.array([x[2] for x in lst]),
                    "doy": np.array([d.timetuple().tm_yday for d in days]),
                    "season": np.array([season_of(d) for d in days])}
    return out


def baseline(doy: np.ndarray, log: np.ndarray) -> np.ndarray:
    """Median log10 chlorophyll for each day of year 1-366 from the values within +-HALF_WINDOW days."""
    by = [log[doy == k] for k in range(1, 367)]
    out = np.full(367, np.nan)
    for k in range(1, 367):
        v = np.concatenate([by[(k - 1 + j) % 366] for j in range(-HALF_WINDOW, HALF_WINDOW + 1)])
        if v.size >= MIN_BASELINE:
            out[k] = np.median(v)
    return out


def anomalies(s: dict[str, np.ndarray], min_pixels: int = 1) -> np.ndarray:
    """Anomaly of each day against a baseline that leaves out the day's own season. NaN where there is none."""
    ok = s["n"] >= min_pixels
    out = np.full(s["log"].size, np.nan)
    for season in np.unique(s["season"]):
        here = (s["season"] == season) & ok
        rest = (s["season"] != season) & ok
        if here.any():
            out[here] = s["log"][here] - baseline(s["doy"][rest], s["log"][rest])[s["doy"][here]]
    return out


# --- Seasons -----------------------------------------------------------------

def season_rows(data: dict) -> list[dict]:
    rows = []
    for (product, site), s in sorted(data.items()):
        a = anomalies(s)
        for season in np.unique(s["season"]):
            v = a[(s["season"] == season) & np.isfinite(a)]
            row = {"product": product, "site": site, "season": f"{season}-{(season + 1) % 100:02d}",
                   "valid_days": int(v.size)}
            for t in THRESHOLDS:
                row[f"share_above_{t}"] = round(float((v > t).mean()), 4) if v.size >= MIN_SEASON_DAYS else ""
            rows.append(row)
    return rows


def season_scores(data: dict, product: str, threshold: float, months: tuple[int, ...] | None = None,
                  min_pixels: int = 1, sites: dict = SITES) -> dict[int, tuple[float, float, float, int]]:
    """{season: (mean, lowest, highest share above the threshold over the sites, number of sites)}."""
    per: dict[int, list[float]] = {}
    for site in sites:
        s = data[product, site]
        a = anomalies(s, min_pixels)
        keep = np.isfinite(a)
        if months:
            keep &= np.isin([d.month for d in s["date"]], months)
        for season in np.unique(s["season"]):
            v = a[keep & (s["season"] == season)]
            if v.size >= MIN_SEASON_DAYS:
                per.setdefault(int(season), []).append(float((v > threshold).mean()))
    return {k: (float(np.mean(v)), min(v), max(v), len(v)) for k, v in per.items() if len(v) >= MIN_SITES}


def ranking_rows(data: dict, sites: dict = SITES) -> list[dict]:
    rows = []
    cool = (10, 11, 12, 1, 2, 3)  # October to March, when the Gulf of Oman has valid data
    for product in PRODUCTS:
        for threshold in THRESHOLDS:
            for label, months, min_days in (("all months", None, None), ("October to March", cool, None)):
                for min_pixels in (1, 4):
                    sc = season_scores(data, product, threshold, months, min_pixels, sites)
                    if EVENT_SEASON not in sc:
                        continue
                    order = sorted(sc, key=lambda k: sc[k][0], reverse=True)
                    others = [sc[k][0] for k in order if k != EVENT_SEASON]
                    top_other = next(k for k in order if k != EVENT_SEASON)
                    rows.append({"product": product, "threshold": threshold, "months": label,
                                 "min_pixels": min_pixels, "seasons_scored": len(sc),
                                 "rank_2008_09": order.index(EVENT_SEASON) + 1,
                                 "share_2008_09": round(sc[EVENT_SEASON][0], 4),
                                 "highest_other_season": f"{top_other}-{(top_other + 1) % 100:02d}",
                                 "share_highest_other": round(sc[top_other][0], 4),
                                 "median_other_seasons": round(float(np.median(others)), 4)})
    return rows


# --- Pairs of sites ----------------------------------------------------------

def monthly_medians(data: dict, product: str, sites: dict = SITES) -> dict[str, dict[tuple[int, int], float]]:
    out = {}
    for site in sites:
        s = data[product, site]
        a = anomalies(s)
        groups: dict[tuple[int, int], list[float]] = {}
        for day, v in zip(s["date"], a):
            if np.isfinite(v):
                groups.setdefault((day.year, day.month), []).append(float(v))
        out[site] = {k: float(np.median(v)) for k, v in groups.items() if len(v) >= MIN_MONTH_DAYS}
    return out


def pair_rows(data: dict, sites: dict = SITES) -> list[dict]:
    rows = []
    for product in PRODUCTS:
        mm = monthly_medians(data, product, sites)
        for a, b in itertools.combinations(sites, 2):
            months = sorted(set(mm[a]) & set(mm[b]))
            x, y = np.array([mm[a][k] for k in months]), np.array([mm[b][k] for k in months])
            row = {"product": product, "site_a": a, "site_b": b, "distance_km": round(distance_km(a, b), 1),
                   "months": len(months), "correlation": round(float(np.corrcoef(x, y)[0, 1]), 3)}
            for t in THRESHOLDS:
                na, nb, both = int((x > t).sum()), int((y > t).sum()), int(((x > t) & (y > t)).sum())
                row.update({f"a_months_{t}": na, f"b_months_{t}": nb, f"both_months_{t}": both,
                            f"b_given_a_{t}": round(both / na, 3) if na else "",
                            f"a_given_b_{t}": round(both / nb, 3) if nb else ""})
            rows.append(row)
    return rows


def write(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    if "--build" in sys.argv:
        build("--download" in sys.argv)
        return
    data = load()
    write(OUT / "exposure_seasons.csv", season_rows(data))
    ranking = ranking_rows(data)
    write(OUT / "exposure_ranking.csv", ranking)
    write(OUT / "exposure_pairs.csv", pair_rows(data))
    if all((p, s) in data for p in PRODUCTS for s in SAUDI_SITES):
        saudi = ranking_rows(data, SAUDI_SITES)
        write(OUT / "exposure_ranking_saudi.csv", saudi)
        write(OUT / "exposure_pairs_saudi.csv", pair_rows(data, {**SAUDI_SITES, "alghalilah": SITES["alghalilah"]}))
        for r in saudi:
            print(f"Saudi {r['product']:6s} >{r['threshold']} {r['months']:16s} pixels>={r['min_pixels']}: 2008-09 "
                  f"ranks {r['rank_2008_09']} of {r['seasons_scored']} ({r['share_2008_09']:.3f}), next "
                  f"{r['highest_other_season']} ({r['share_highest_other']:.3f}), median of the others "
                  f"{r['median_other_seasons']:.3f}")
    for r in ranking:
        print(f"{r['product']:6s} >{r['threshold']} {r['months']:16s} pixels>={r['min_pixels']}: 2008-09 ranks "
              f"{r['rank_2008_09']} of {r['seasons_scored']} ({r['share_2008_09']:.3f}), next "
              f"{r['highest_other_season']} ({r['share_highest_other']:.3f}), median of the others "
              f"{r['median_other_seasons']:.3f}")
    print(f"Wrote exposure_seasons.csv, exposure_ranking.csv and exposure_pairs.csv to {OUT}")


if __name__ == "__main__":
    main()
