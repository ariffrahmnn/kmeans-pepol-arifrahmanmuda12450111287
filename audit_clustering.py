import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. Baca hasil klastering K-Means (365 citra)
df = pd.read_excel("hasil_clustering_kmeans_telur.xlsx")
fitur_cols = ["Mean_Hue", "Mean_Saturation", "Mean_Value", "Contrast", "Homogeneity", "Energy", "Correlation"]

# 2. CEK 1: Sebaran Klaster di Setiap Folder Percobaan (Cek Bias Pencahayaan)
print("=== 1. TABEL SEBARAN KLASTER PER PERCOBAAN ===")
print(pd.crosstab(df["Folder"], df["Cluster"], margins=True))

# 3. CEK 2: Urutan Kronologis (3 Foto Awal vs 3 Foto Akhir Tiap Percobaan)
print("\n=== 2. AUDIT KRONOLOGIS (AWAL -> AKHIR TIAP PERCOBAAN) ===")
for folder, group in df.groupby("Folder"):
    awal = group["Cluster"].head(3).tolist()
    tengah = group["Cluster"].iloc[len(group)//2 - 1 : len(group)//2 + 2].tolist()
    akhir = group["Cluster"].tail(3).tolist()
    print(f"{folder:<12} | 3 Awal: {awal} | 3 Tengah: {tengah} | 3 Akhir: {akhir}")

# 4. CEK 3: Tangkap Nama File Outlier di Pojok Kanan Atas PCA (PC2 > 2.5)
X_scaled = StandardScaler().fit_transform(df[fitur_cols])
X_pca = PCA(n_components=2).fit_transform(X_scaled)
df["PC1"], df["PC2"] = X_pca[:, 0], X_pca[:, 1]

print("\n=== 3. DAFTAR FOTO OUTLIER (POJOK KANAN ATAS PCA: PC2 > 2.5) ===")
outliers = df[df["PC2"] > 2.5][["Folder", "File", "Cluster", "Mean_Hue", "Mean_Saturation", "PC2"]]
print(outliers.to_string(index=False))