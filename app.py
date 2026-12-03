from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
from src.dq_service import profile_dataset, recommend_algorithms

st.set_page_config(page_title="Layanan Kualitas Data - Deteksi Anomali", layout="wide")
st.title("Layanan Profiling Kualitas Data & Rekomendasi Deteksi Anomali")
st.caption("Kelompok 1 — Mata Kuliah Kualitas Data (Berbasis Benchmark ADBench)")

DATA_DIR = Path(__file__).resolve().parent / "data"
local_files = sorted(DATA_DIR.glob("*.npz"))

source_mode = st.radio(
    "Pilih Sumber Dataset:",
    ["Pilih dari Dataset ADBench Lokal (data/)", "Unggah File Sendiri (.csv / .npz)"],
    horizontal=True,
)

X, y, feat_names = None, None, None

if source_mode == "Pilih dari Dataset ADBench Lokal (data/)":
    if local_files:
        selected_file = st.selectbox("Pilih dataset:", local_files, format_func=lambda p: p.name)
        data = np.load(selected_file)
        X, y = data["X"], data["y"].astype(int)
        feat_names = [f"Fitur_{i}" for i in range(X.shape[1])]
    else:
        st.warning("Folder data/ kosong atau tidak ditemukan.")
else:
    uploaded = st.file_uploader(
        "Unggah dataset berlabel (.csv dengan kolom target 'y'/'label' atau file .npz)",
        type=["csv", "npz"],
    )
    if uploaded is not None:
        if uploaded.name.endswith(".npz"):
            data = np.load(uploaded)
            X, y = data["X"], data["y"].astype(int)
            feat_names = [f"Fitur_{i}" for i in range(X.shape[1])]
        else:
            df = pd.read_csv(uploaded)
            target_col = "y" if "y" in df.columns else ("label" if "label" in df.columns else df.columns[-1])
            y = df[target_col].values.astype(int)
            X = df.drop(columns=[target_col]).values
            feat_names = list(df.drop(columns=[target_col]).columns)

if X is not None and y is not None:
    st.divider()
    sim_partial = st.slider(
        "Simulasi Ketersediaan Label (%) — Geser untuk menguji skenario Supervised, Semi-Supervised, atau Unsupervised",
        min_value=0,
        max_value=100,
        value=100,
        step=5,
    )
    rng = np.random.default_rng(42)
    mask = rng.random(len(y)) < (sim_partial / 100.0)

    prof = profile_dataset(X, y, labeled_mask=mask)
    rec = recommend_algorithms(prof)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Sampel / Fitur", f"{prof['n_samples']} / {prof['n_features']}")
    c2.metric("Rasio Anomali", f"{prof['anomaly_ratio']}%")
    c3.metric("Duplikasi Anomali", f"{prof['exact_dup_anomaly_pct']}%")
    c4.metric("Fitur Tidak Relevan", f"{prof['irrelevant_feature_pct']}%")

    st.subheader(f"Rekomendasi Pendekatan: {rec['recommended_tier']}")
    st.success(f"**Algoritma Direkomendasikan:** {', '.join(rec['recommended_algorithms'])}")
    if rec["avoid_algorithms"]:
        st.error(f"**Hindari Sementara (Rentan Gangguan):** {', '.join(rec['avoid_algorithms'])}")
    st.write(rec["rationale"])

    col_w, col_a = st.columns(2)
    with col_w:
        st.markdown("**Peringatan Kualitas Data:**")
        for w in rec["warnings"]:
            st.warning(w)
    with col_a:
        st.markdown("**Rekomendasi Penanganan Data:**")
        for a in rec["remediation_actions"]:
            st.info(a)

    if sim_partial > 0 and np.any(prof["mi_scores"] > 0):
        st.subheader("Skor Relevansi Fitur (Mutual Information)")
        mi_df = pd.DataFrame({"Fitur": feat_names, "Mutual Information": prof["mi_scores"]}).set_index("Fitur")
        st.bar_chart(mi_df)