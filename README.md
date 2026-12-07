# Klasterisasi Tingkat Kematangan Putih Telur Menggunakan K-Means (Fitur HSV & GLCM)

Repositori ini berisi kode sumber Python, dataset 7 fitur ekstraksi citra (365 citra putih telur dari 5 percobaan), serta skrip audit klasterisasi untuk proyek mata kuliah **Pengenalan Pola (Pattern Recognition)**.

## Struktur Repositori

- `crop_tool.py` — Utilitas pemotongan (*cropping*) citra ROI ukuran `400 x 400` piksel.
- `get_RGB_sample.py` — Pengambilan sampel nilai RGB untuk validasi perhitungan manual `2 x 2` piksel.
- `feature_extraction.py` — Ekstraksi 7 fitur (3 fitur warna HSV: *Mean Hue*, *Mean Saturation*, *Mean Value*; dan 4 fitur tekstur GLCM: *Contrast*, *Homogeneity*, *Energy*, *Correlation* pada sudut `0°, 45°, 90°, 135°`).
- `kmeans_clustering.py` — Standardisasi fitur (`StandardScaler`), evaluasi $k = 2 \dots 6$ (*Elbow Method* & *Silhouette Score*), pemodelan K-Means ($k = 3$), penghitungan *Davies-Bouldin Index*, serta visualisasi PCA 2D.
- `audit_clustering.py` — Audit sebaran klaster per percobaan, audit kronologis awal–tengah–akhir tiap percobaan, serta deteksi outlier pada ruang PCA (`PC2 > 2.5`).
- `dataset_7_fitur_telur_lengkap.xlsx` — Dataset hasil ekstraksi 7 fitur untuk 365 citra.
- `hasil_clustering_kmeans_telur.xlsx` — Output label klaster dan koordinat PCA 2D untuk setiap citra.
- `grafik_evaluasi_kmeans.png` — Grafik *Elbow Method* dan *Silhouette Score*.
- `grafik_scatter_pca_kmeans.png` — Visualisasi sebaran klaster pada ruang PCA 2D.

## Cara Menjalankan Kode

1. Buat dan aktifkan virtual environment, lalu pasang dependensi:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Jalankan pemodelan K-Means ($k = 3$) dan evaluasi:
   ```bash
   python3 kmeans_clustering.py
   ```
3. Jalankan audit kronologis dan deteksi outlier:
   ```bash
   python3 audit_clustering.py
   ```

## Ringkasan Hasil Utama ($k = 3$)

- **Total Data:** 365 citra (7 fitur)
- **Silhouette Score:** `0.3485`
- **Davies-Bouldin Index (DBI):** `1.0191`
- **Sebaran Klaster:** Klaster 0 (Matang) = 102 citra, Klaster 1 (Setengah Matang) = 171 citra, Klaster 2 (Mentah) = 92 citra
