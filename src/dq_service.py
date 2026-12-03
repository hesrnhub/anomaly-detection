import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import pairwise_distances


def profile_dataset(X: np.ndarray, y: np.ndarray, labeled_mask: np.ndarray = None) -> dict:
    """
    Memprofilkan kualitas dataset tabular untuk deteksi anomali:
    1. Rasio anomali & kelengkapan label
    2. Indikasi duplikasi anomali (exact & near-duplicate)
    3. Indikasi fitur tidak relevan / berisik (low variance & low mutual information)
    """
    n_samples, n_features = X.shape
    if labeled_mask is None:
        labeled_mask = np.ones(n_samples, dtype=bool)

    labeled_ratio = float(np.mean(labeled_mask))
    y_known = y[labeled_mask]
    X_known = X[labeled_mask]

    anomaly_count = int(np.sum(y_known == 1))
    anomaly_ratio = float(anomaly_count / max(1, len(y_known)))

    # 1. Profiling Duplikasi pada Sampel Anomali (Dimensi Keunikan)
    X_anom = X_known[y_known == 1]
    if len(X_anom) > 1:
        unique_anom = np.unique(np.round(X_anom, decimals=6), axis=0)
        exact_dup_ratio = 1.0 - (len(unique_anom) / len(X_anom))

        dists = pairwise_distances(X_anom)
        np.fill_diagonal(dists, np.inf)
        min_dists = np.min(dists, axis=1)
        scale = np.median(dists[np.isfinite(dists)]) if np.any(np.isfinite(dists)) else 1.0
        near_dup_ratio = float(np.mean(min_dists < 0.05 * max(scale, 1e-8)))
    else:
        exact_dup_ratio = 0.0
        near_dup_ratio = 0.0

    # 2. Profiling Fitur Tidak Relevan / Berisik (Dimensi Relevansi)
    stds = np.std(X, axis=0)
    zero_var_ratio = float(np.mean(stds < 1e-6))

    if len(np.unique(y_known)) > 1 and len(y_known) >= 10:
        mi_scores = mutual_info_classif(X_known, y_known, random_state=42)
        irrelevant_feat_ratio = float(np.mean(mi_scores < 0.05))
    else:
        mi_scores = np.zeros(n_features)
        irrelevant_feat_ratio = zero_var_ratio

    return {
        "n_samples": n_samples,
        "n_features": n_features,
        "labeled_ratio": round(labeled_ratio * 100, 2),
        "anomaly_count": anomaly_count,
        "anomaly_ratio": round(anomaly_ratio * 100, 2),
        "exact_dup_anomaly_pct": round(exact_dup_ratio * 100, 2),
        "near_dup_anomaly_pct": round(near_dup_ratio * 100, 2),
        "irrelevant_feature_pct": round(irrelevant_feat_ratio * 100, 2),
        "mi_scores": mi_scores,
    }


def recommend_algorithms(profile: dict) -> dict:
    """
    Merekomendasikan kelompok algoritma dan tindakan pembersihan data
    berdasarkan hasil profiling dan temuan eksperimen ADBench.
    """
    warnings = []
    actions = []

    labeled_pct = profile["labeled_ratio"]
    dup_pct = max(profile["exact_dup_anomaly_pct"], profile["near_dup_anomaly_pct"])
    irr_pct = profile["irrelevant_feature_pct"]
    anom_pct = profile["anomaly_ratio"]

    if dup_pct >= 15.0:
        warnings.append(
            f"Terdeteksi indikasi duplikasi anomali tinggi ({dup_pct}%). Risiko anomaly masking pada metode unsupervised."
        )
        actions.append(
            "Lakukan deduplikasi pada sampel anomali sebelum pelatihan, atau gunakan model berbasis label."
        )

    if irr_pct >= 20.0:
        warnings.append(
            f"Proporsi fitur tidak relevan/berisik cukup tinggi ({irr_pct}% fitur memiliki Mutual Information < 0.05)."
        )
        actions.append(
            "Lakukan seleksi fitur (Mutual Information / Variance Threshold) sebelum menerapkan detektor berbasis jarak/kepadatan."
        )

    if anom_pct > 35.0:
        warnings.append(
            f"Rasio anomali sangat tinggi ({anom_pct}%), mendekati batas asumsi kelangkaan (40% pada ADBench)."
        )

    if labeled_pct >= 80.0 and profile["anomaly_count"] >= 10:
        tier = "Fully-Supervised"
        recommended = ["RandomForest", "XGBoost"]
        avoid = ["ECOD", "OCSVM"] if (dup_pct >= 15.0 or irr_pct >= 20.0) else []
        rationale = (
            "Dataset memiliki kelengkapan label tinggi. Ensemble tree supervised (RandomForest / XGBoost) "
            "paling stabil terhadap duplikasi anomali maupun fitur berisik karena batas keputusan dipandu langsung oleh label."
        )
    elif labeled_pct > 0.0 and profile["anomaly_count"] >= 3:
        tier = "Semi-Supervised"
        recommended = ["XGBOD"]
        avoid = ["ECOD", "IForest"] if dup_pct >= 15.0 else []
        rationale = (
            "Dataset memiliki label parsial. XGBOD mampu memanfaatkan sedikit label anomali untuk membentuk "
            "representasi skor detektor dasar sehingga jauh lebih tahan dibanding metode unsupervised murni."
        )
    else:
        tier = "Unsupervised"
        recommended = ["IForest"] if irr_pct < 20.0 else ["IForest (setelah seleksi fitur)"]
        avoid = ["OCSVM"] if profile["n_samples"] > 5000 else []
        rationale = (
            "Tidak tersedia label memadai. IForest unggul secara rata-rata pada kondisi unsupervised bersih, "
            "namun wajib didahului deduplikasi dan pembersihan fitur derau agar performa tidak anjlok."
        )

    if not warnings:
        warnings.append("Tidak ditemukan indikasi korupsi kualitas data yang ekstrem.")
        actions.append("Dataset siap digunakan dengan standardisasi fitur standar.")

    return {
        "recommended_tier": tier,
        "recommended_algorithms": recommended,
        "avoid_algorithms": avoid,
        "warnings": warnings,
        "remediation_actions": actions,
        "rationale": rationale,
    }