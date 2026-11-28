import os
import tempfile
import numpy as np
import pandas as pd
import lightkurve as lk
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from exoscan_phase1 import URL, views, retry, fetch

M_HOSTS, INJ = int(os.environ.get("M_HOSTS", 600)), int(os.environ.get("INJ_PER_HOST", 3))   # 600 hosts x 3 injections each

def inject(lc, rng):
    """Multiply a transit into a stitched, normalised light curve. Returns the new LightCurve and (P, depth, duration, t0)."""
    
    t = np.asarray(lc.time.value, float)
    f = lc.flux.value
    f = np.asarray(f.filled(np.nan) if hasattr(f, "filled") else f, float)
    P = float(np.exp(rng.uniform(np.log(1), np.log(100))))
    depth = float(np.exp(rng.uniform(np.log(2e-4), np.log(5e-3))))
    d = 13 / 24 * (P / 365) ** (1 / 3) * rng.uniform(0.5, 1.2)
    t0 = t.min() + rng.uniform(0, P)
    ph = np.abs((t - t0 + P / 2) % P - P / 2); w = 0.1 * d
    shape = np.clip((d / 2 + w / 2 - ph) / w, 0, 1)        

    return lk.LightCurve(time=t, flux=f * (1 - depth * shape)), (P, depth, d, t0)

def work(kepid):
    f = f"cache3/{kepid}.npz"
    if os.path.exists(f):
        z = np.load(f); return z["g"], z["l"], kepid, z["par"]
    if os.environ.get("CACHE_ONLY"): return None
    try:
        rng = np.random.default_rng(int(kepid)); G_, L_, PAR = [], [], []

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            sr = retry(lambda: lk.search_lightcurve(f"KIC {kepid}", mission="Kepler", author="Kepler", cadence="long"))
            lc = lk.LightCurveCollection([retry(lambda u=u: fetch(str(u), td)) for u in sr.table["dataURI"]]).stitch()

            for _ in range(INJ):                                     
                lc2, (P, depth, d, t0) = inject(lc, rng)
                g, l = views(lc2, P, t0, d)
                G_.append(g); L_.append(l); PAR.append([P, depth, d])

        np.savez(f, g=np.array(G_), l=np.array(L_), par=np.array(PAR))
        return np.array(G_), np.array(L_), kepid, np.array(PAR)
    
    except Exception as e:
        tqdm.write(f"skip {kepid}: {type(e).__name__}: {str(e)[:100]}")

if __name__ == "__main__":
    df = pd.read_csv(URL)
    hosts = df[df.av_training_set == "NTP"].kepid.drop_duplicates().sample(M_HOSTS, random_state=1).tolist()

    if os.environ.get("SHARD"): k, n = map(int, os.environ["SHARD"].split("/"))
    hosts = hosts[k::n]
    os.makedirs("cache3", exist_ok=True)

    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 6))) as pool:
        out = [o for o in tqdm(pool.map(work, hosts), total=len(hosts)) if o]
    assert out, "nothing downloaded - see the skip messages above"

    g, l = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])

    kid, par = np.concatenate([[o[2]] * len(o[0]) for o in out]), np.concatenate([o[3] for o in out])

    np.savez_compressed("inject2.npz", g=g, l=l, kepid=kid, P=par[:, 0], depth=par[:, 1], dur=par[:, 2])
    print("saved", len(kid), "injected signals from", len(out), "host stars ->", os.path.abspath("inject2.npz"))