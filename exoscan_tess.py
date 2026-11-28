from concurrent.futures import ProcessPoolExecutor
import json
import os
import tempfile
from urllib.parse import quote

import astropy.units as au
import lightkurve as lk
import numpy as np
import pandas as pd
from tqdm import tqdm

from exoscan_phase1 import fetch, retry, views

TAP_QUERY = "select * from toi"
TOI_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query="
    + quote(TAP_QUERY)
)
CACHE_DIR = "cache_tess"
DEFAULT_PER_CLASS = int(os.environ.get("N_TESS", 150))
DEFAULT_WORKERS = int(os.environ.get("WORKERS", 4))
MAX_SECTORS = 6
BIN_MINUTES = 30
BJD_TO_BTJD_OFFSET = 2457000.0
HOURS_PER_DAY = 24.0
MC_SAMPLES = 20
SCORE_THRESHOLD = 0.5

REQUIRED_COLUMNS = [
    "tid",
    "tfopwg_disp",
    "pl_orbper",
    "pl_tranmid",
    "pl_trandurh",
]
DISPOSITION_MAP = {
    "CP": 1,
    "KP": 1,
    "FP": 0,
    "FA": 0,
}


def build_cache_path(tic_id, orbital_period):
    filename = f"{int(tic_id)}_{orbital_period:.5f}.npz"
    return os.path.join(CACHE_DIR, filename)


def fetch_and_build_views(tic_id, orbital_period, transit_mid, duration_hours):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
        search_result = retry(
            lambda: lk.search_lightcurve(
                f"TIC {int(tic_id)}",
                mission="TESS",
                author="SPOC",
                exptime=120,
            )
        )[:MAX_SECTORS]

        light_curves = [
            retry(lambda uri=uri: fetch(str(uri), temp_dir))
            for uri in search_result.table["dataURI"]
        ]
        stitched_lc = lk.LightCurveCollection(light_curves).stitch()
        binned_lc = stitched_lc.bin(time_bin_size=BIN_MINUTES * au.min)

        btjd_mid = transit_mid - BJD_TO_BTJD_OFFSET
        duration_days = duration_hours / HOURS_PER_DAY
        global_views, local_views = views(
            binned_lc,
            orbital_period,
            btjd_mid,
            duration_days,
        )

    return global_views[2], local_views[2]


def process_toi_row(row):
    tic_id, orbital_period, transit_mid, duration_hours, label = row
    cache_path = build_cache_path(tic_id, orbital_period)

    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        return cached["g"], cached["l"], label

    try:
        global_view, local_view = fetch_and_build_views(
            tic_id,
            orbital_period,
            transit_mid,
            duration_hours,
        )
        np.savez(cache_path, g=global_view, l=local_view)
        return global_view, local_view, label
    except Exception as exc:
        error_detail = str(exc)[:100]
        tqdm.write(f"skip TIC {int(tic_id)}: {type(exc).__name__}: {error_detail}")
        return None


def load_and_sample_tois(per_class_limit):
    dataframe = pd.read_csv(TOI_URL)

    has_required_cols = all(col in dataframe.columns for col in REQUIRED_COLUMNS)
    if not has_required_cols:
        matching_cols = [
            col
            for col in dataframe.columns
            if col.startswith(("pl_", "tfop", "tid"))
        ]
        raise AssertionError(
            f"TOI table columns differ; available: {matching_cols}"
        )

    cleaned = dataframe.dropna(subset=REQUIRED_COLUMNS)
    cleaned = cleaned[cleaned["pl_orbper"] > 0].copy()
    cleaned["label"] = cleaned["tfopwg_disp"].map(DISPOSITION_MAP)
    cleaned = cleaned.dropna(subset=["label"])

    class_counts = cleaned["label"].value_counts().to_dict()
    print(
        class_counts,
        "(1 = confirmed/known planet, 0 = false positive/alarm)",
    )

    min_class_count = int(cleaned["label"].value_counts().min())
    sample_per_class = min(per_class_limit, min_class_count)
    sampled = cleaned.groupby("label").sample(
        sample_per_class,
        random_state=0,
    )

    selected_cols = [
        "tid",
        "pl_orbper",
        "pl_tranmid",
        "pl_trandurh",
        "label",
    ]
    return list(sampled[selected_cols].itertuples(index=False, name=None))


def collect_tess_views(rows, num_workers):
    os.makedirs(CACHE_DIR, exist_ok=True)
    results = []

    with ProcessPoolExecutor(num_workers) as executor:
        for item in tqdm(executor.map(process_toi_row, rows), total=len(rows)):
            if item is not None:
                results.append(item)

    global_arr, local_arr, labels_arr = (np.array(col) for col in zip(*results))
    return global_arr, local_arr, labels_arr.astype(int)


def predict_mc_dropout(weights_path, global_views, local_views, num_samples=MC_SAMPLES):
    import torch
    from exoscan_model import Net

    model = Net()
    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.train()

    to_channel_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32)[:, None]
    g_tensor = to_channel_tensor(global_views)
    l_tensor = to_channel_tensor(local_views)

    with torch.no_grad():
        mc_preds = [
            torch.sigmoid(model(g_tensor, l_tensor))
            for _ in range(num_samples)
        ]
        mean_probs = torch.stack(mc_preds).mean(0).numpy()

    return mean_probs


def compute_evaluation_summary(labels, probs):
    from sklearn.metrics import average_precision_score as ap
    from sklearn.metrics import roc_auc_score

    planet_mask = labels == 1
    false_pos_mask = labels == 0

    recall_val = float((probs[planet_mask] > SCORE_THRESHOLD).mean())
    fpr_val = float((probs[false_pos_mask] > SCORE_THRESHOLD).mean())

    summary = {
        "n": int(len(labels)),
        "planets": int(labels.sum()),
        "PR_AUC": round(float(ap(labels, probs)), 3),
        "ROC_AUC": round(float(roc_auc_score(labels, probs)), 3),
        "baseline_PR_AUC": round(float(labels.mean()), 3),
        "recall_at_0.5": round(recall_val, 3),
        "FPR_at_0.5": round(fpr_val, 3),
    }

    if os.path.exists("oof2.npz"):
        kepler_oof = np.load("oof2.npz")
        kepler_y = kepler_oof["y"]
        kepler_p_all = kepler_oof["p"][:, 2]
        summary["kepler_PR_AUC"] = round(float(ap(kepler_y, kepler_p_all)), 3)
        summary["kepler_ROC_AUC"] = round(
            float(roc_auc_score(kepler_y, kepler_p_all)),
            3,
        )

    return summary


def main():
    rows = load_and_sample_tois(DEFAULT_PER_CLASS)
    global_views, local_views, labels = collect_tess_views(rows, DEFAULT_WORKERS)
    probs = predict_mc_dropout("cnn2.pt", global_views, local_views)
    summary = compute_evaluation_summary(labels, probs)

    with open("tess_results.json", "w") as out_file:
        json.dump(summary, out_file, indent=1)

    print(summary)


if __name__ == "__main__":
    main()