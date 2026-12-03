from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

BASE_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = BASE_DIR / "result"

df = pd.read_csv(RESULT_DIR / "full_results.csv")
print(f"Total baris terbaca: {len(df)} | Nilai kosong: {df[['auc_roc', 'auc_pr']].isna().sum().to_dict()}")

# 1. Hitung rata-rata metrik per skenario, level, dan algoritma
summary = df.groupby(
    ["scenario", "level_requested", "algorithm", "supervision"], as_index=False
)[["auc_roc", "auc_pr", "train_time", "infer_time"]].mean()

# 2. Hitung Penurunan Relatif (%) dibanding kondisi clean
clean_df = summary[summary["scenario"] == "clean"][
    ["algorithm", "auc_roc", "auc_pr"]
].rename(columns={"auc_roc": "clean_roc", "auc_pr": "clean_pr"})

merged = summary.merge(clean_df, on="algorithm")
merged["drop_roc_pct"] = ((merged["clean_roc"] - merged["auc_roc"]) / merged["clean_roc"]) * 100
merged["drop_pr_pct"] = ((merged["clean_pr"] - merged["auc_pr"]) / merged["clean_pr"]) * 100
merged.to_csv(RESULT_DIR / "summary_robustness.csv", index=False)

# 3. Buat 6 grafik kurva ketahanan (AUC-ROC & AUC-PR untuk 3 skenario)
for scen, xlabel in [
    ("duplicate", "Faktor Duplikasi Anomali (0 = Clean, 2x - 6x)"),
    ("noise", "Rasio Fitur Berisik (0 = Clean, 0.01 - 0.50)"),
    ("label_flip", "Tingkat Kesalahan Label (0 = Clean, 0.05 - 0.50)"),
]:
    sub = merged[merged["scenario"].isin(["clean", scen])].copy()
    for metric, ylabel in [("auc_roc", "Rata-rata AUC-ROC"), ("auc_pr", "Rata-rata AUC-PR")]:
        plt.figure(figsize=(8, 5))
        for algo, grp in sub.groupby("algorithm"):
            grp = grp.sort_values("level_requested")
            plt.plot(grp["level_requested"], grp[metric], marker="o", linewidth=2, label=algo)
        plt.title(f"Kurva Ketahanan {ylabel} — Skenario {scen}")
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / f"plot_{scen}_{metric}.png", dpi=200)
        plt.close()

# 4. Uji Statistik Friedman & Wilcoxon antar-algoritma pada level gangguan tertinggi
extreme_cases = [
    ("duplicate", 6, ["IForest", "OCSVM", "ECOD", "XGBOD", "RandomForest", "XGBoost"]),
    ("noise", 0.5, ["IForest", "OCSVM", "ECOD", "XGBOD", "RandomForest", "XGBoost"]),
    ("label_flip", 0.5, ["XGBOD", "RandomForest", "XGBoost"]),
]

stat_rows = []
for scen, lvl, algos in extreme_cases:
    sub_ds = (
        df[(df["scenario"] == scen) & (df["level_requested"] == lvl)]
        .groupby(["dataset", "algorithm"])["auc_roc"]
        .mean()
        .unstack()
    )
    _, p_val = friedmanchisquare(*[sub_ds[a] for a in algos])
    best_algo = sub_ds.mean().idxmax()
    for a in algos:
        if a == best_algo:
            continue
        _, w_pval = wilcoxon(sub_ds[best_algo], sub_ds[a])
        stat_rows.append({
            "scenario": f"{scen}_{lvl}",
            "friedman_p": round(p_val, 6),
            "best_algo": best_algo,
            "compared_to": a,
            "wilcoxon_p": round(w_pval, 6),
            "significant_005": w_pval < 0.05,
        })

stat_df = pd.DataFrame(stat_rows)
stat_df.to_csv(RESULT_DIR / "statistical_tests.csv", index=False)

# 5. Cetak ringkasan angka siap pakai untuk laporan Bab 6
print("\n=== RATA-RATA AUC-ROC (%) PER SKENARIO & LEVEL ===")
piv = merged.pivot_table(index=["algorithm", "supervision"], columns=["scenario", "level_requested"], values="auc_roc") * 100
print(piv.round(2).to_string())

print("\n=== UJI STATISTIK FRIEDMAN & WILCOXON ===")
print(stat_df.to_string(index=False))
print("\nSelesai! Semua tabel CSV dan 6 grafik PNG tersimpan di folder result/.")