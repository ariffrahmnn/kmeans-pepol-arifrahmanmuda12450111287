import cv2
import os
import glob

TARGET_FOLDER = "Percobaan 5" # Ganti dengan nama folder target yang sesuai
CROP_SIZE = 400  # Ukuran kotak paten 400x400 piksel (sesuaikan jika perlu)

INPUT_DIR = os.path.join("data_set_raw", TARGET_FOLDER)
OUTPUT_DIR = os.path.join("data_set_clean_400_5", TARGET_FOLDER)

def fixed_size_crop():
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG")
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(INPUT_DIR, ext)))

    image_paths = sorted(image_paths)
    if not image_paths:
        print("Folder kosong atau path salah.")
        return

    sample_img = cv2.imread(image_paths[0])
    h, w = sample_img.shape[:2]
    scale = 0.35
    display_img = cv2.resize(sample_img, (int(w * scale), int(h * scale)))

    print(f"\nPilih posisi area putih telur untuk {TARGET_FOLDER}...")
    r = cv2.selectROI(f"Pilih Posisi {TARGET_FOLDER}", display_img, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()

    # Ambil titik awal (x, y) lalu kunci lebar & tinggi sebesar CROP_SIZE
    x = int(r[0] / scale)
    y = int(r[1] / scale)
    
    # Pastikan koordinat tidak meluap keluar batas gambar
    x = max(0, min(x, w - CROP_SIZE))
    y = max(0, min(y, h - CROP_SIZE))

    print(f"Area terkunci pada x={x}, y={y} dengan ukuran tetap {CROP_SIZE}x{CROP_SIZE}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for idx, path in enumerate(image_paths):
        img = cv2.imread(path)
        if img is None:
            continue
        cropped = img[y:y+CROP_SIZE, x:x+CROP_SIZE]
        save_path = os.path.join(OUTPUT_DIR, os.path.basename(path))
        cv2.imwrite(save_path, cropped)

    print(f"Seluruh foto {TARGET_FOLDER} berhasil dipotong dengan ukuran seragam!\n")

if __name__ == "__main__":
    fixed_size_crop()