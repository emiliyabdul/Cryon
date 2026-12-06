"""Download one LiCSAR frame into the LiCSBAS GEOC layout (stdlib only).

    python3 jobs/licsar_download.py 174A_05018_131313 --out /data/teams/team20/licsar
    python3 jobs/licsar_download.py 174A_05018_131313 --out /data/teams/team20/licsar --ceda
    python3 jobs/licsar_download.py 174A_05018_131313 --out /data/teams/team20/licsar --gacos
    python3 jobs/licsar_download.py --speedtest

The first command gets the pairs hosted on JASMIN. Older pairs are archived at CEDA;
the second command gets those (run it again later if CEDA returns errors).

Layout written (same as LiCSBAS01_get_geotiff.py, so LiCSBAS step 02 reads it):
    <out>/<frame>/GEOC/<frame>.geo.{E,N,U,hgt,landmask}.tif, baselines, metadata.txt
    <out>/<frame>/GEOC/<d1>_<d2>/<d1>_<d2>.geo.{unw,cc}.tif

LiCSBAS01 builds a broken CEDA URL for archived interferograms, so this script
follows the links on each interferogram's listing page instead. Rerunning resumes:
a file whose size matches the server's Content-Length is skipped.
"""
import argparse
import concurrent.futures as cf
import os
import re
import sys
import time
import urllib.error
import urllib.request

BASE = "https://gws-access.jasmin.ac.uk/public/nceo_geohazards/LiCSAR_products"
META = ["{f}.geo.E.tif", "{f}.geo.N.tif", "{f}.geo.U.tif", "{f}.geo.hgt.tif",
        "{f}.geo.landmask.tif", "baselines", "metadata.txt"]
EXTS = ("unw", "cc")
TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")


def valid(path):
    """Non-TIFF content under a .tif name (an HTML error or login page) is not valid."""
    if not path.endswith(".tif"):
        return True
    with open(path, "rb") as fh:
        return fh.read(4) in TIFF_MAGIC


def fetch(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 404:
                raise
            time.sleep(2 ** i)
    raise RuntimeError(f"failed after {tries} tries: {url}")


def download(url, dest, tries=5):
    """Download url to dest unless dest already has the server's size. Returns bytes written."""
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                size = int(r.headers.get("Content-Length") or -1)
                if os.path.exists(dest) and os.path.getsize(dest) == size and valid(dest):
                    return 0
                tmp = dest + ".part"
                with open(tmp, "wb") as fh:
                    while chunk := r.read(1 << 20):
                        fh.write(chunk)
                if size >= 0 and os.path.getsize(tmp) != size:
                    raise ConnectionError("short read")
                if not valid(tmp):
                    os.remove(tmp)
                    raise ConnectionError("server returned a non-TIFF page")
                os.replace(tmp, dest)
                return size
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return -1
            time.sleep(2 ** i)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            time.sleep(2 ** i)
    return -2


def ifg_job(frame_url, geoc, pair, ceda):
    """Find the real file links on the pair's listing page, then download unw and cc.

    Older pairs link to the CEDA archive (data.ceda.ac.uk). Those are skipped unless
    ceda is True, so a CEDA outage does not stall the whole download.
    """
    try:
        html = fetch(f"{frame_url}/interferograms/{pair}").decode(errors="replace")
    except Exception:
        return pair, "listing failed"
    if ("ceda.ac.uk" in html) != ceda:
        return pair, "skipped"
    got = 0
    for ext in EXTS:
        name = f"{pair}.geo.{ext}.tif"
        m = re.search(r"""href=['"]([^'"]*/%s)['"]""" % re.escape(name), html)
        url = m.group(1) if m else f"{frame_url}/interferograms/{pair}/{name}"
        os.makedirs(os.path.join(geoc, pair), exist_ok=True)
        n = download(url, os.path.join(geoc, pair, name), tries=2 if ceda else 5)
        if n < 0:
            return pair, f"{ext} missing" if n == -1 else f"{ext} failed"
        got += n
    return pair, got


def gacos_job(frame_url, gdir, date):
    """GACOS slant delay for one epoch (epochs/<date>/<date>.sltd.geo.tif), following the listing's link."""
    name = f"{date}.sltd.geo.tif"
    try:
        html = fetch(f"{frame_url}/epochs/{date}").decode(errors="replace")  # no trailing slash: that page is empty
    except urllib.error.HTTPError:
        return date, "no epoch folder"
    except Exception:
        return date, "listing failed"
    m = re.search(r"""href=['"]([^'"]*%s)['"]""" % re.escape(name), html)
    if not m:
        return date, "no GACOS"
    url = m.group(1) if m.group(1).startswith("http") else f"{frame_url}/epochs/{date}/{name}"
    n = download(url, os.path.join(gdir, name), tries=2 if "ceda.ac.uk" in url else 5)
    return date, n if n >= 0 else ("missing" if n == -1 else "failed")


def get_gacos(frame_url, root, start, end, workers):
    gdir = os.path.join(root, "GACOS")
    os.makedirs(gdir, exist_ok=True)
    html = fetch(f"{frame_url}/epochs/").decode(errors="replace")
    dates = sorted({d for d in re.findall(r"""href=['"](\d{8})/?['"]""", html) if start <= d <= end})
    print(f"GACOS: {len(dates)} epochs {start}-{end} -> {gdir}", flush=True)
    t0, total, bad = time.time(), 0, []
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(gacos_job, frame_url, gdir, d) for d in dates]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            d, res = fut.result()
            if isinstance(res, str):
                bad.append((d, res))
            else:
                total += res
            if i % 25 == 0 or i == len(dates):
                print(f"{i}/{len(dates)} checked, {total / 1e9:.2f} GB new, {len(bad)} without GACOS, "
                      f"{(time.time() - t0) / 60:.0f} min", flush=True)
    with open(os.path.join(root, "download_problems_gacos.txt"), "w") as fh:
        fh.writelines(f"{d}\t{r}\n" for d, r in bad)
    print(f"finished (gacos): {len(dates) - len(bad)}/{len(dates)} epochs; "
          f"the rest are listed in download_problems_gacos.txt (those interferograms stay uncorrected)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frame", nargs="?")
    ap.add_argument("--out", default=os.environ.get("LICSAR_ROOT", "data/raw/licsar"))
    ap.add_argument("--start", default="20170101")
    ap.add_argument("--end", default="20221231")
    ap.add_argument("--workers", type=int, default=32,
                    help="parallel pairs; JASMIN limits each connection to ~0.1-0.3 MB/s")
    ap.add_argument("--ceda", action="store_true",
                    help="download only the pairs archived at CEDA (skipped by default)")
    ap.add_argument("--gacos", action="store_true",
                    help="download only the per-epoch GACOS troposphere files into <out>/<frame>/GACOS/")
    ap.add_argument("--speedtest", action="store_true")
    a = ap.parse_args()
    if a.workers > 64:
        ap.error("at most 64 connections to JASMIN")

    if a.speedtest:
        url = (BASE + ".public/174/174A_05018_131313/interferograms/20191226_20200212/"
               "20191226_20200212.geo.unw.tif")
        t = time.time()
        n = len(fetch(url))
        print(f"{n / 1e6:.1f} MB in {time.time() - t:.1f} s = {n / 1e6 / (time.time() - t):.2f} MB/s")
        return
    if not a.frame:
        ap.error("frame is required")

    frame_url = f"{BASE}/{int(a.frame[:3])}/{a.frame}"
    if a.gacos:
        get_gacos(frame_url, os.path.join(a.out, a.frame), a.start, a.end, a.workers)
        return
    geoc = os.path.join(a.out, a.frame, "GEOC")
    os.makedirs(geoc, exist_ok=True)

    names = [tpl.format(f=a.frame) for tpl in META]
    with cf.ThreadPoolExecutor(len(names)) as ex:  # the server limits speed per connection
        sizes = ex.map(lambda n: download(f"{frame_url}/metadata/{n}", os.path.join(geoc, n)), names)
        for name, n in zip(names, sizes):
            if n < 0:
                print(f"warning: metadata {name} not downloaded", flush=True)

    html = fetch(f"{frame_url}/interferograms/").decode(errors="replace")
    pairs = sorted({p for p in re.findall(r"(\d{8}_\d{8})", html)
                    if p[:8] >= a.start and p[9:] <= a.end})
    print(f"{a.frame}: {len(pairs)} interferograms {a.start}-{a.end} -> {geoc}", flush=True)

    t0, total, bad, skipped = time.time(), 0, [], []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(ifg_job, frame_url, geoc, p, a.ceda) for p in pairs]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            pair, res = fut.result()
            if res == "skipped":
                skipped.append(pair)
            elif isinstance(res, str):
                bad.append((pair, res))
            else:
                total += res
            if i % 10 == 0 or i == len(pairs):
                dt = time.time() - t0
                rate = total / 1e6 / dt if dt else 0
                print(f"{i}/{len(pairs)} checked, {total / 1e9:.2f} GB new, {rate:.2f} MB/s, "
                      f"{len(skipped)} skipped, {len(bad)} problems, {dt / 60:.0f} min", flush=True)

    tag = "ceda" if a.ceda else "jasmin"
    with open(os.path.join(a.out, a.frame, f"download_problems_{tag}.txt"), "w") as fh:
        fh.writelines(f"{p}\t{r}\n" for p, r in bad)
    done = len(pairs) - len(skipped)
    print(f"finished ({tag}): {done - len(bad)}/{done} ok, {len(skipped)} skipped "
          f"({'JASMIN' if a.ceda else 'CEDA'} pairs); problems in download_problems_{tag}.txt", flush=True)
    sys.exit(1 if done and len(bad) > 0.05 * done else 0)


if __name__ == "__main__":
    main()
