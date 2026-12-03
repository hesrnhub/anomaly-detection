import os
import warnings

# Bungkam warning bawaan PyOD & XGBoost agar log progress terbaca jelas
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

from models import MODELS, score
from generator import (
    duplicate_anomalies,
    add_irrelevant_features,
    flip_labels,
    mask_labels,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "result"
RESULT_DIR.mkdir(exist_ok=True)

SEEDS = [0, 1, 2]


def evaluate_single_run(model_name, supervision, model, X_train, y_train, X_test, y_test, seed):
    y_train_input = y_train.copy()

    if supervision == "semi-supervised":
        rng_mask = np.random.default_rng(seed)
        y_train_input = mask_labels(y_train_input, label_ratio=0.10, rng=rng_mask)

    t0 = time.perf_counter()
    if supervision == "unsupervised":
        model.fit(X_train)
    else:
        model.fit(X_train, y_train_input)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_scores = score(model, model_name, X_test)
    infer_time = time.perf_counter() - t1

    auc_roc = roc_auc_score(y_test, y_scores)
    auc_pr = average_precision_score(y_test, y_scores)
    return auc_roc, auc_pr, train_time, infer_time


def run_single_seed(ds_name: str, X: np.ndarray, y: np.ndarray, seed: int):
    warnings.filterwarnings("ignore")
    seed_csv = RESULT_DIR / f"exp_{ds_name}_seed{seed}.csv"

    # Jika seed ini sudah pernah selesai, langsung muat hasilnya
    if seed_csv.exists():
        print(f"  [SKIP] {ds_name} | Seed {seed} sudah tersimpan.", flush=True)
        return pd.read_csv(seed_csv)

    X_tr_raw, X_te_raw, y_tr_raw, y_te_raw = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    scaler = StandardScaler()
    X_tr_base = scaler.fit_transform(X_tr_raw)
    X_te_base = scaler.transform(X_te_raw)

    tasks = [
        ("clean", 0, X_tr_base, y_tr_raw, X_te_base, y_te_raw, 0.0, ["unsupervised", "semi-supervised", "supervised"])
    ]

    for k in [2, 3, 4, 5, 6]:
        X_tr_d, y_tr_d = duplicate_anomalies(X_tr_base, y_tr_raw, times=k)
        X_te_d, y_te_d = duplicate_anomalies(X_te_base, y_te_raw, times=k)
        tasks.append(("duplicate", k, X_tr_d, y_tr_d, X_te_d, y_te_d, float(k), ["unsupervised", "semi-supervised", "supervised"]))

    for r in [0.01, 0.05, 0.10, 0.25, 0.50]:
        rng_noise = np.random.default_rng(seed)
        X_tr_n, X_te_n = add_irrelevant_features(X_tr_base, X_te_base, ratio=r, rng=rng_noise)
        actual_r = (X_tr_n.shape[1] - X_tr_base.shape[1]) / X_tr_base.shape[1]
        tasks.append(("noise", r, X_tr_n, y_tr_raw, X_te_n, y_te_raw, actual_r, ["unsupervised", "semi-supervised", "supervised"]))

    for err in [0.05, 0.10, 0.25, 0.40, 0.50]:
        rng_flip = np.random.default_rng(seed)
        y_tr_f = flip_labels(y_tr_raw, rate=err, rng=rng_flip)
        tasks.append(("label_flip", err, X_tr_base, y_tr_f, X_te_base, y_te_raw, err, ["semi-supervised", "supervised"]))

    rows = []
    for idx, (scen, lvl_req, X_tr, y_tr, X_te, y_te, lvl_act, allowed) in enumerate(tasks, 1):
        t_scen = time.perf_counter()
        for m_name, (sup, builder) in MODELS.items():
            if sup not in allowed:
                continue
            model = builder(seed)
            auc_roc, auc_pr, t_tr, t_te = evaluate_single_run(
                m_name, sup, model, X_tr, y_tr, X_te, y_te, seed
            )
            rows.append(
                {
                    "dataset": ds_name,
                    "seed": seed,
                    "scenario": scen,
                    "level_requested": lvl_req,
                    "level_actual": round(lvl_act, 4),
                    "algorithm": m_name,
                    "supervision": sup,
                    "auc_roc": auc_roc,
                    "auc_pr": auc_pr,
                    "train_time": t_tr,
                    "infer_time": t_te,
                }
            )
        dur = time.perf_counter() - t_scen
        print(f"  [{ds_name} | Seed {seed}] ({idx}/16) {scen}={lvl_req} selesai ({dur:.1f}s)", flush=True)

    df_seed = pd.DataFrame(rows)
    df_seed.to_csv(seed_csv, index=False)
    print(f"  [SAVED] {ds_name} | Seed {seed} tersimpan.", flush=True)
    return df_seed


def run_dataset(npz_path: Path):
    ds_name = npz_path.stem
    out_csv = RESULT_DIR / f"exp_{ds_name}.csv"

    # Lewati dataset yang file gabungannya sudah ada dari proses sebelumnya
    if out_csv.exists():
        print(f"[SKIP] {ds_name} sudah selesai.", flush=True)
        return pd.read_csv(out_csv)

    print(f"\n[START] Memproses dataset: {ds_name} ...", flush=True)
    t_ds = time.perf_counter()

    data = np.load(npz_path)
    X, y = data["X"], data["y"].astype(int)

    with ProcessPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run_single_seed, ds_name, X, y, s) for s in SEEDS]
        seed_dfs = [f.result() for f in futures]

    df_ds = pd.concat(seed_dfs, ignore_index=True)
    df_ds.to_csv(out_csv, index=False)
    elapsed = time.perf_counter() - t_ds
    print(f"[DONE] {ds_name}: {len(df_ds)} runs tersimpan dalam {elapsed:.1f} detik.", flush=True)
    return df_ds


if __name__ == "__main__":
    npz_files = sorted(DATA_DIR.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"Tidak ada file .npz ditemukan di {DATA_DIR}")

    all_dfs = [run_dataset(p) for p in npz_files]
    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df.to_csv(RESULT_DIR / "full_results.csv", index=False)
    print(f"\n[SELESAI] Total eksperimen: {len(full_df)} runs tersimpan di result/full_results.csv")