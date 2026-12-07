import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA

# ==============================================================================
# 1. MEMBACA DATASET 7 FITUR (365 CITRA)
# ==============================================================================
# Sesuaikan nama file jika memakai .xlsx atau .csv
FILE_PATH = "dataset_7_fitur_telur_lengkap.xlsx"  # atau "dataset_7_fitur_telur_lengkap.xlsx"

if FILE_PATH.endswith(".csv"):
    df = pd.read_csv(FILE_PATH)
else:
    df = pd.read_excel(FILE_PATH)

fitur_cols = [
    "Mean_Hue", "Mean_Saturation", "Mean_Value",
    "Contrast", "Homogeneity", "Energy", "Correlation"
]

X = df[fitur_cols].values
print(f"Total data terbaca: {len(df)} citra dengan {len(fitur_cols)} fitur.\n")

# ==============================================================================
# 2. NORMALISASI FITUR (StandardScaler / Z-Score)
# ==============================================================================
# Menyetarakan skala Hue (0-360) dengan fitur lain (0-1) agar jarak Euclidean adil
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==============================================================================
# 3. UJI ELBOW METHOD & SILHOUETTE SCORE (k = 2 s/d 6) UNTUK GRAFIK BAB 4
# ==============================================================================
k_range = range(2, 7)
inertias = []
sil_scores = []

print("=== EVALUASI JUMLAH KLASTER (k = 2 s/d 6) ===")
for k in k_range:
    km = KMeans(n_clusters=k, init="k-means++", max_iter=300, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    score = silhouette_score(X_scaled, labels)
    sil_scores.append(score)
    print(f"k = {k} | Inertia (SSE) = {km.inertia_:.2f} | Silhouette Score = {score:.4f}")

# ==============================================================================
# 4. PEMODELAN FINAL K-MEANS (k = 3)
# ==============================================================================
kmeans_final = KMeans(n_clusters=3, init="k-means++", max_iter=300, n_init=10, random_state=42)
df["Cluster"] = kmeans_final.fit_predict(X_scaled)

sil_final = silhouette_score(X_scaled, df["Cluster"])
dbi_final = davies_bouldin_score(X_scaled, df["Cluster"])

print("\n=== HASIL EVALUASI FINAL K-MEANS (k = 3) ===")
print(f"Silhouette Score      : {sil_final:.4f} (Semakin dekat ke 1 semakin baik)")
print(f"Davies-Bouldin Index  : {dbi_final:.4f} (Semakin kecil semakin baik)")

print("\n=== JUMLAH ANGGOTA PER KLASTER ===")
print(df["Cluster"].value_counts().sort_index())

# ==============================================================================
# 5. PROFIL CENTROID (RATA-RATA 7 FITUR TIAP KLASTER UNTUK PELABELAN MANUAL)
# ==============================================================================
# Gunakan tabel ini untuk memetakan Cluster 0, 1, 2 ke Mentah, Setengah Matang, & Matang
centroid_profile = df.groupby("Cluster")[fitur_cols].mean().round(4)
print("\n=== PROFIL RATA-RATA (CENTROID) TIAP KLASTER ===")
print(centroid_profile.to_string())

# Simpan hasil lengkap ke Excel untuk bahan tabel Bab 4
df.to_excel("hasil_clustering_kmeans_telur.xlsx", index=False)
print("\nFile hasil tersimpan: 'hasil_clustering_kmeans_telur.xlsx'")

# ==============================================================================
# 6. VISUALISASI GRAFIK UNTUK BAB 4 (OTOMATIS TERSIMPAN SEBAGAI PNG)
# ==============================================================================
# Grafik 1: Elbow Method & Silhouette Score
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(k_range, inertias, marker="o", color="#1f77b4", linewidth=2)
axes[0].set_title("Elbow Method (Inertia vs Jumlah Klaster)")
axes[0].set_xlabel("Jumlah Klaster (k)")
axes[0].set_ylabel("Inertia (SSE)")
axes[0].grid(True, linestyle="--", alpha=0.6)

axes[1].plot(k_range, sil_scores, marker="s", color="#2ca02c", linewidth=2)
axes[1].set_title("Silhouette Score untuk k = 2 s/d 6")
axes[1].set_xlabel("Jumlah Klaster (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig("grafik_evaluasi_kmeans.png", dpi=300)
plt.close()

# Grafik 2: Scatter Plot 2D Persebaran Klaster (Reduksi Dimensi PCA)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
centroids_pca = pca.transform(kmeans_final.cluster_centers_)

plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=X_pca[:, 0], y=X_pca[:, 1],
    hue=df["Cluster"], palette="viridis", s=60, alpha=0.85, edgecolor="k"
)
plt.scatter(
    centroids_pca[:, 0], centroids_pca[:, 1],
    c="red", marker="X", s=220, label="Centroid", edgecolor="black"
)
plt.title(f"Visualisasi Klaster K-Means (k=3) pada {len(df)} Citra Putih Telur (PCA 2D)")
plt.xlabel(f"Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)")
plt.ylabel(f"Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)")
plt.legend(title="Klaster")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("grafik_scatter_pca_kmeans.png", dpi=300)
plt.close()

print("Grafik tersimpan: 'grafik_evaluasi_kmeans.png' dan 'grafik_scatter_pca_kmeans.png'")