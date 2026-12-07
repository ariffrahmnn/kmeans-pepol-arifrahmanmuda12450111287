import cv2
import numpy as np

# 1. Tentukan path gambar yang ingin dijadikan sampel
IMAGE_PATH = "/Users/arifrahmanmuda/Documents/Collage Things/Academics/Semester 5/Pattern Recognition/PEPOL - The Project/putih_telur_project/Sample hitung manual/sample_matang0125.JPG"  # Sesuaikan dengan nama filemu

# 2. Baca citra menggunakan OpenCV
img_bgr = cv2.imread(IMAGE_PATH)

if img_bgr is None:
    print("Gambar tidak ditemukan! Periksa kembali path file.")
else:
    # Konversi BGR (format bawaan OpenCV) ke RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # Ambil titik tengah citra (karena ukuran 400x400, tengahnya sekitar baris 200, kolom 200)
    h, w, _ = img_rgb.shape
    cy, cx = h // 2, w // 2
    
    # Ambil potongan matriks 2x2 piksel
    sample_2x2 = img_rgb[cy:cy+2, cx:cx+2]
    
    print("=" * 52)
    print("NILAI RGB SAMPEL MATRIKS 2x2")
    print("=" * 52)
    
    labels = ["P(1,1)", "P(1,2)", "P(2,1)", "P(2,2)"]
    coords = [(0, 0), (0, 1), (1, 0), (1, 1)]
    
    print(f"{'Piksel':<10} | {'R':<8} | {'G':<8} | {'B':<8}")
    print("-" * 52)
    
    for label, (r_idx, c_idx) in zip(labels, coords):
        r, g, b = sample_2x2[r_idx, c_idx]
        print(f"{label:<10} | {r:<8} | {g:<8} | {b:<8}")
        
    print("=" * 52)
    