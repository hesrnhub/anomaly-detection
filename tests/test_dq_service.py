import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dq_service import profile_dataset, recommend_algorithms
from generator import duplicate_anomalies, add_irrelevant_features


def _make_clean_data():
    rng = np.random.default_rng(42)
    X_norm = rng.normal(0.0, 1.0, size=(180, 10))
    X_anom = rng.normal(5.0, 1.0, size=(20, 10))
    X = np.vstack([X_norm, X_anom])
    y = np.array([0] * 180 + [1] * 20)
    return X, y


def test_profile_clean_dataset():
    X, y = _make_clean_data()
    prof = profile_dataset(X, y)
    assert prof["n_samples"] == 200
    assert prof["n_features"] == 10
    assert prof["anomaly_ratio"] == 10.0
    assert prof["exact_dup_anomaly_pct"] == 0.0


def test_detect_duplicated_anomalies():
    X, y = _make_clean_data()
    X_dup, y_dup = duplicate_anomalies(X, y, times=4)
    prof = profile_dataset(X_dup, y_dup)
    rec = recommend_algorithms(prof)
    assert prof["exact_dup_anomaly_pct"] == 75.0
    assert any("duplikasi" in w.lower() for w in rec["warnings"])


def test_detect_irrelevant_features():
    X, y = _make_clean_data()
    rng = np.random.default_rng(42)
    X_noisy, _ = add_irrelevant_features(X, X, ratio=0.50, rng=rng)
    prof = profile_dataset(X_noisy, y)
    rec = recommend_algorithms(prof)
    assert prof["irrelevant_feature_pct"] >= 20.0
    assert any("tidak relevan" in w.lower() for w in rec["warnings"])


def test_recommendation_supervision_tiers():
    X, y = _make_clean_data()

    # 1. Label penuh (100%) -> Fully-Supervised
    rec_sup = recommend_algorithms(profile_dataset(X, y))
    assert rec_sup["recommended_tier"] == "Fully-Supervised"
    assert "XGBoost" in rec_sup["recommended_algorithms"]

    # 2. Label parsial (10%) -> Semi-Supervised
    mask_10 = np.zeros(len(y), dtype=bool)
    mask_10[:18] = True
    mask_10[180:183] = True
    rec_semi = recommend_algorithms(profile_dataset(X, y, labeled_mask=mask_10))
    assert rec_semi["recommended_tier"] == "Semi-Supervised"
    assert "XGBOD" in rec_semi["recommended_algorithms"]

    # 3. Tanpa label (0%) -> Unsupervised
    mask_0 = np.zeros(len(y), dtype=bool)
    rec_unsup = recommend_algorithms(profile_dataset(X, y, labeled_mask=mask_0))
    assert rec_unsup["recommended_tier"] == "Unsupervised"
    assert any("IForest" in a for a in rec_unsup["recommended_algorithms"])