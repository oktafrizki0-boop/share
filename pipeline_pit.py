import cv2
import numpy as np
import os

#DIRECTORY ASAL DATA
input_dir = 'sample'


# Output 1: Visual individu (Masker Pembuluh Darah & CLAHE)
output_dir_visual = 'pit_output_visual'
# Output 2: Grid perbandingan visual berdampingan (Original | CLAHE | Mask)
output_dir_grid = 'pit_output_grid'
# Output 3: Tensor numerik (.npy) siap latih untuk PyTorch
output_dir_tensor = 'pit_output_tensor'

os.makedirs(output_dir_visual, exist_ok=True)
os.makedirs(output_dir_grid, exist_ok=True)
os.makedirs(output_dir_tensor, exist_ok=True)

# ===================================================================
# PARAMETER THRESHOLD & BRANCH FILTERING (TUNING AREA)
# ===================================================================
# Standarisasi resolusi global sesuai permintaan
STD_SIZE = (512, 512)

# Parameter Adaptive Threshold (Sensitivitas cahaya lokal)
BLOCK_SIZE = 31          # Wajib angka ganjil (misal: 15, 21, 31, 45)
C_VALUE = -5             # Konstanta pengurang kontras

# Parameter Branches Filtering (Seleksi atribut bentuk mikrovaskular)
MIN_ASPECT_RATIO = 0.15  # Membuang noise bulat (eksudat), mempertahankan urat
MIN_AREA = 30            # Minimal area piksel pembuluh darah yang disimpan

# Parameter CLAHE (Peningkatan Kontras)
CLAHE_CLIP_LIMIT = 2.0   
CLAHE_TILE_GRID = (8, 8) 
# ===================================================================

def process_vessel_segmentation_512(img_path):
    """
    Melakukan segmentasi pembuluh darah berbasis Max-Tree & Branch Filtering
    langsung pada resolusi terstandar 512x512 tanpa langkah morfologi ROI eksternal.
    """
    img = cv2.imread(img_path)
    if img is None:
        return None, None, None, None
        
    # Standarisasi ukuran ke 512x512 piksel
    img_512 = cv2.resize(img, STD_SIZE, interpolation=cv2.INTER_AREA)
    
    # 1. Ekstraksi Green Channel & Peningkatan Kontras CLAHE
    _, g, _ = cv2.split(img_512)
    median_filtered = cv2.medianBlur(g, 5)
    
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    clahe_green = clahe.apply(median_filtered)
    
    # 2. Inversi & Adaptive Thresholding
    complement_green = cv2.bitwise_not(clahe_green)
    thresh = cv2.adaptiveThreshold(complement_green, 255, 
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, BLOCK_SIZE, C_VALUE)
    
    # 3. Branches Filtering Simulation (Seleksi Connected Components)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    vessel_mask = np.zeros_like(thresh)
    
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        aspect_ratio = max(w/h, h/w) if min(w, h) > 0 else 0
        
        if aspect_ratio > MIN_ASPECT_RATIO and area > MIN_AREA: 
            vessel_mask[labels == i] = 255
            
    # 4. FOV Masking sederhana untuk membuang artefak di batas luar bola mata
    gray_full = cv2.cvtColor(img_512, cv2.COLOR_BGR2GRAY)
    _, fov_mask = cv2.threshold(gray_full, 10, 255, cv2.THRESH_BINARY)
    final_vessel_mask = cv2.bitwise_and(vessel_mask, vessel_mask, mask=fov_mask)
            
    return img_512, clahe_green, final_vessel_mask, fov_mask

def create_comparison_grid(orig_img, clahe_img, mask_img):
    """Menyusun gambar kompilasi Grid horizontal untuk evaluasi visual cepat."""
    clahe_bgr = cv2.cvtColor(clahe_img, cv2.COLOR_GRAY2BGR)
    mask_bgr = cv2.cvtColor(mask_img, cv2.COLOR_GRAY2BGR)
    
    # Susun berdampingan: Original (512x512) | CLAHE (512x512) | Vessel Mask (512x512)
    grid_image = np.hstack([orig_img, clahe_bgr, mask_bgr])
    return grid_image

def generate_pit_tensor_512(orig_img, clahe_green, vessel_mask):
    """Menyusun tensor komposit 3-Channel berukuran (3, 512, 512) dan normalisasi ImageNet."""
    red_channel = cv2.split(orig_img)[2]
    
    # Stack menjadi matriks (512, 512, 3): Ch0=Red, Ch1=Green CLAHE, Ch2=Vessel Mask
    composite_image = np.dstack([red_channel, clahe_green, vessel_mask])
    
    tensor_img = composite_image.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor_norm = (tensor_img - mean) / std
    
    # Transpose ke format PyTorch: (Channels, Height, Width) -> (3, 512, 512)
    pit_ready_tensor = np.transpose(tensor_norm, (2, 0, 1))
    return pit_ready_tensor

# ===================================================================
# EKSEKUSI BATCH PROCESSING (CLI TERMINAL)
# ===================================================================
if __name__ == '__main__':
    print("=" * 65)
    print("MEMULAI EKSTRAKSI GLOBAL BRANCH (PiT) - STANDAR 512x512")
    print("Metode: Max-Tree & Branches Filtering (Tanpa Langkah c Morfologi)")
    print("=" * 65)
    
    berhasil, gagal = 0, 0
    
    for i in range(1, 23):
        for side in ['left', 'right']:
            filename = f"{i}_{side}.jpeg"
            input_path = os.path.join(input_dir, filename)
            
            if not os.path.exists(input_path):
                filename = f"{i}_{side}.jpg"
                input_path = os.path.join(input_dir, filename)
                
            if os.path.exists(input_path):
                print(f"Memproses: {filename.ljust(15)} ...", end=" ", flush=True)
                
                orig, clahe, mask, fov = process_vessel_segmentation_512(input_path)
                
                if orig is None:
                    print("[ERROR] Gagal membaca file.")
                    gagal += 1
                    continue
                
                base_name = os.path.splitext(filename)[0]
                
                # Simpan Output VISUAL
                cv2.imwrite(os.path.join(output_dir_visual, f"{base_name}_vessel_mask.jpg"), mask)
                cv2.imwrite(os.path.join(output_dir_visual, f"{base_name}_clahe.jpg"), clahe)
                
                # Simpan Output GRID
                grid_visual = create_comparison_grid(orig, clahe, mask)
                cv2.imwrite(os.path.join(output_dir_grid, f"{base_name}_grid_512.jpg"), grid_visual)
                
                # Simpan Output TENSOR (.npy)
                pit_tensor = generate_pit_tensor_512(orig, clahe, mask)
                np.save(os.path.join(output_dir_tensor, f"{base_name}_tensor_512.npy"), pit_tensor)
                
                print("[SUCCESS] Saved: Visual | Grid | Tensor (.npy)")
                berhasil += 1
            else:
                print(f"Melewati : {f'{i}_{side}'.ljust(15)} ... [SKIP] File tidak ditemukan.")
                
    print("=" * 65)
    print(f"RANGKUMAN: {berhasil} file berhasil diproses ke resolusi 512x512.")
    print("=" * 65)