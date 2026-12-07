import cv2
import numpy as np
import os
import glob
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

# Arahkan langsung ke folder induknya: "data_set_clean"
INPUT_DIR = "data_set_clean"
OUTPUT_XLSX = "dataset_7_fitur_telur_lengkap.xlsx"

def extract_all():
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG")
    image_paths = []
    
    # Membaca seluruh gambar di dalam semua subfolder Percobaan 1 s/d 5
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(INPUT_DIR, "**", ext), recursive=True))

    image_paths = sorted(image_paths)
    total_imgs = len(image_paths)
    print(f"Total citra ditemukan di semua folder: {total_imgs}")

    if total_imgs == 0:
        print("Folder tidak ditemukan atau kosong!")
        return

    data = []

    for idx, path in enumerate(image_paths):
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            continue

        # 1. Fitur HSV
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        rgb_float = img_rgb.astype(np.float64)
        total_rgb = np.sum(rgb_float, axis=2, keepdims=True)
        total_rgb[total_rgb == 0] = 1.0
        
        r_norm = rgb_float[:, :, 0] / total_rgb[:, :, 0]
        g_norm = rgb_float[:, :, 1] / total_rgb[:, :, 0]
        b_norm = rgb_float[:, :, 2] / total_rgb[:, :, 0]

        v_mat = np.maximum(np.maximum(r_norm, g_norm), b_norm)
        min_mat = np.minimum(np.minimum(r_norm, g_norm), b_norm)
        
        denom = v_mat.copy() 
        denom[denom == 0] = 1.0
        s_mat = 1.0 - (min_mat / denom) #Meencari nilai Saturation

        sv = s_mat * v_mat
        sv[sv == 0] = 1.0
        
        h_mat = np.zeros_like(v_mat)
        mask_r = (v_mat == r_norm)
        h_mat[mask_r] = 60.0 * ((g_norm[mask_r] - b_norm[mask_r]) / sv[mask_r])
        
        mask_g = (v_mat == g_norm) & ~mask_r
        h_mat[mask_g] = 60.0 * (2.0 + (b_norm[mask_g] - r_norm[mask_g]) / sv[mask_g])
        
        mask_b = (v_mat == b_norm) & ~mask_r & ~mask_g
        h_mat[mask_b] = 60.0 * (4.0 + (r_norm[mask_b] - g_norm[mask_b]) / sv[mask_b])
        h_mat[h_mat < 0] += 360.0

        mean_h = np.mean(h_mat)
        mean_s = np.mean(s_mat)
        mean_v = np.mean(v_mat)

        # 2. Fitur GLCM (Grayscale ITU-R BT.601, theta=0, d=1)
        gray_img = (0.299 * img_rgb[:, :, 0] + 0.587 * img_rgb[:, :, 1] + 0.114 * img_rgb[:, :, 2]).astype(np.uint8)
        glcm = graycomatrix(gray_img, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)

        contrast = graycoprops(glcm, 'contrast')[0, 0]
        homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
        energy = graycoprops(glcm, 'energy')[0, 0]
        correlation = graycoprops(glcm, 'correlation')[0, 0]

        # Mengambil nama folder asal (misal: "Percobaan 1", "Percobaan 2")
        folder_name = os.path.basename(os.path.dirname(path))
        file_name = os.path.basename(path)

        data.append({
            "No": idx + 1,
            "Folder": folder_name,
            "File": file_name,
            "Mean_Hue": round(mean_h, 4),
            "Mean_Saturation": round(mean_s, 4),
            "Mean_Value": round(mean_v, 4),
            "Contrast": round(contrast, 4),
            "Homogeneity": round(homogeneity, 4),
            "Energy": round(energy, 4),
            "Correlation": round(correlation, 4)
        })

        if (idx + 1) % 50 == 0 or (idx + 1) == total_imgs:
            print(f"Proses: {idx + 1}/{total_imgs} citra selesai.")

    df = pd.DataFrame(data)
    df.to_excel(OUTPUT_XLSX, index=False)
    print(f"\nSelesai! Seluruh data (termasuk total 368 foto) tersimpan di '{OUTPUT_XLSX    }'.")

if __name__ == "__main__":
    extract_all()