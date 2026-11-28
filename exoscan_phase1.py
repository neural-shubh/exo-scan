"""EXO-SCAN phase 1 v2: Kepler DR24 TCEs -> folded global/local views at 3 observing levels (first 1/3, 2/3, all of the
data) + catalogue features. Levels make "re-observation" real: more data -> a sharper view -> a new CNN score.
Resumable (cache2/), parallel, shuffled. REVERSE=1 works from the other end; CACHE_ONLY=1 builds views2.npz from the cache."""
import os, time, tempfile, requests, numpy as np, pandas as pd, lightkurve as lk
from tqdm import tqdm
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor

URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query=" + quote("select * from q1_q17_dr24_tce")
G, L, N_PER_CLASS, LEVELS = 2001, 201, 1500, (1 / 3, 2 / 3, 1.0)

def binned(phase, flux, lo, hi, n):
    ok = (phase >= lo) & (phase < hi)
    if not ok.any(): return np.zeros(n)
    idx = ((phase[ok] - lo) / (hi - lo) * n).astype(int)
    s, c = np.bincount(idx, flux[ok], n), np.bincount(idx, minlength=n)
    v = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    v = np.nan_to_num(v, nan=np.nanmedian(v)) - np.nanmedian(v)       # fill empty bins, centre on 0
    return v / max(abs(v.min()), 1e-8)                                # deepest dip -> -1

def views(lc, P, t0, d):
    """lc: stitched lightkurve LightCurve; P, d in days; t0 in BKJD. Returns g (3, G), l (3, L)."""
    lc = lc.remove_nans()
    mask = lc.create_transit_mask(period=P, transit_time=t0, duration=d * 1.5)
    lc = lc.flatten(window_length=401, mask=mask).remove_outliers(sigma_upper=4, sigma_lower=20)
    f = lc.flux.value
    f = np.asarray(f.filled(np.nan) if hasattr(f, "filled") else f, float)   # real Kepler flux is an astropy Masked array
    t = np.asarray(lc.time.value, float); ok = np.isfinite(f); t, f = t[ok], f[ok]
    ph = (t - t0 + P / 2) % P - P / 2
    cuts = t.min() + np.array(LEVELS) * (t.max() - t.min())
    g = [binned(ph[t <= c], f[t <= c], -P / 2, P / 2, G) for c in cuts]
    l = [binned(ph[t <= c], f[t <= c], -2 * d, 2 * d, L) for c in cuts]
    return np.array(g, np.float32), np.array(l, np.float32)

def retry(fn, tries=4):
    for k in range(tries):
        try: return fn()
        except Exception:
            if k == tries - 1: raise
            time.sleep(3 * 2 ** k)                                     # MAST resets/502s are usually temporary

def fetch(uri, td):
    path = os.path.join(td, os.path.basename(uri))
    for url in ("https://stpubdata.s3.amazonaws.com/kepler/public/" + uri.split("/missions/kepler/")[-1],
                "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + uri):   # AWS public mirror first, MAST as fallback
        with requests.get(url, stream=True, timeout=120) as resp:
            if not resp.ok: continue
            with open(path, "wb") as fh:
                for chunk in resp.iter_content(1 << 20): fh.write(chunk)
        return lk.read(path)
    raise IOError("download failed: " + uri)

if __name__ == "__main__":
    df = pd.read_csv(URL)
    print(df.av_training_set.value_counts(dropna=False))
    df = df[df.av_training_set.isin(["PC", "AFP", "NTP"])].copy()
    df["label"] = (df.av_training_set == "PC").astype(int)             # PC=planet candidate, AFP/NTP=false positive
    df = df.groupby("label").sample(N_PER_CLASS, random_state=0).sample(frac=1, random_state=0)   # shuffled: stoppable any time
    if os.environ.get("REVERSE"): df = df.iloc[::-1]                    # second machine works from the other end
    os.makedirs("cache2", exist_ok=True)
    feat = lambda r: [getattr(r, c, np.nan) for c in ("tce_period", "tce_duration", "tce_depth", "tce_model_snr")]

    def work(r):
        f = f"cache2/{r.kepid}_{r.tce_plnt_num}.npz"
        if os.path.exists(f):
            z = np.load(f); return z["g"], z["l"], r.label, r.kepid, r.tce_plnt_num, z["feat"]
        if os.environ.get("CACHE_ONLY"): return None
        try:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                sr = retry(lambda: lk.search_lightcurve(f"KIC {r.kepid}", mission="Kepler", author="Kepler", cadence="long"))
                lc = lk.LightCurveCollection([retry(lambda u=u: fetch(str(u), td)) for u in sr.table["dataURI"]]).stitch()
                g, l = views(lc, r.tce_period, r.tce_time0bk, r.tce_duration / 24)
            np.savez(f, g=g, l=l, feat=np.array(feat(r), np.float32))
            return g, l, r.label, r.kepid, r.tce_plnt_num, np.array(feat(r), np.float32)
        except Exception as e:
            tqdm.write(f"skip {r.kepid}: {type(e).__name__}: {str(e)[:100]}")

    with ThreadPoolExecutor(6) as pool:
        out = [o for o in tqdm(pool.map(work, df.itertuples()), total=len(df)) if o]
    assert out, "nothing downloaded - see the skip messages above"
    g, l, y, ids, pl, ft = map(np.array, zip(*out))
    np.savez_compressed("views2.npz", g=g, l=l, y=y, kepid=ids, plnt=pl, feat=ft)
    print("saved", len(y), "TCEs, planets:", int(y.sum()), "->", os.path.abspath("views2.npz"))