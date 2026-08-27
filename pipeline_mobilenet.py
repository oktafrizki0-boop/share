import cv2
import numpy as np
import os
import math

#DIRECTORY ASAL DATA
input_dir = 'sample'

#INISIALISASI OUTPUT DIRECTORY
# Output 1: Visual potongan patch individual per pasien
output_dir_visual = 'mobilenet_output_visual'
# Output 2: Grid kompilasi seluruh patch valid dalam 1 file JPEG
output_dir_grid = 'mobilenet_output_grid'
# Output 3: Tensor 4D (.npy) berformat (N_patches, 3, H_patch, W_patch)
output_dir_tensor = 'mobilenet_output_tensor'

os.makedirs(output_dir_visual, exist_ok=True)
os.makedirs(output_dir_grid, exist_ok=True)
os.makedirs(output_dir_tensor, exist_ok=True)

# Parameter Standar Resolusi 512x512
STD_SIZE = (512, 512)

# Parameter Segmentasi Pembuluh Darah
BLOCK_SIZE = 31          
C_VALUE = -5             
MIN_ASPECT_RATIO = 0.15  
MIN_AREA = 30            

# Parameter Patching resolusi
PATCH_SIZE = (224, 224)  # Ukuran input standar MobileNetV3
STRIDE = 144             # Overlap 80px (~35%) memastikan lesi kecil tidak terbelah
MIN_TISSUE_RATIO = 0.40  # Minimal 40% area patch harus berupa jaringan mata valid


def process_vessel_segmentation_512(img_path):
    """Ekstraksi masker pembuluh darah dan CLAHE pada resolusi 512x512."""
    img = cv2.imread(img_path)
    if img is None:
        return None, None, None, None
        
    img_512 = cv2.resize(img, STD_SIZE, interpolation=cv2.INTER_AREA)
    _, g, _ = cv2.split(img_512)
    median_filtered = cv2.medianBlur(g, 5)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_green = clahe.apply(median_filtered)
    
    complement_green = cv2.bitwise_not(clahe_green)
    thresh = cv2.adaptiveThreshold(complement_green, 255, 
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, BLOCK_SIZE, C_VALUE)
    
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    vessel_mask = np.zeros_like(thresh)
    
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        aspect_ratio = max(w/h, h/w) if min(w, h) > 0 else 0
        if aspect_ratio > MIN_ASPECT_RATIO and area > MIN_AREA: 
            vessel_mask[labels == i] = 255
            
    gray_full = cv2.cvtColor(img_512, cv2.COLOR_BGR2GRAY)
    _, fov_mask = cv2.threshold(gray_full, 10, 255, cv2.THRESH_BINARY)
    final_vessel_mask = cv2.bitwise_and(vessel_mask, vessel_mask, mask=fov_mask)
            
    return img_512, clahe_green, final_vessel_mask, fov_mask

def extract_patches_from_512(orig_img, clahe_green, vessel_mask, fov_mask):
    """Memotong citra 512x512 menjadi tensor 4D dan list visual patches."""
    red_channel = cv2.split(orig_img)[2]
    composite_512 = np.dstack([red_channel, clahe_green, vessel_mask])
    
    H, W = STD_SIZE
    patch_h, patch_w = PATCH_SIZE
    
    valid_tensors = []
    valid_visuals = []
    
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    
    for y in range(0, H - patch_h + 1, STRIDE):
        for x in range(0, W - patch_w + 1, STRIDE):
            mask_patch = fov_mask[y:y+patch_h, x:x+patch_w]
            tissue_ratio = np.count_nonzero(mask_patch) / (patch_h * patch_w)
            
            if tissue_ratio >= MIN_TISSUE_RATIO:
                visual_patch = composite_512[y:y+patch_h, x:x+patch_w]
                
                tensor_img = visual_patch.astype(np.float32) / 255.0
                tensor_norm = (tensor_img - mean) / std
                tensor_ready = np.transpose(tensor_norm, (2, 0, 1))
                
                valid_tensors.append(tensor_ready)
                valid_visuals.append(visual_patch)
                
    if len(valid_tensors) > 0:
        batch_tensors = np.stack(valid_tensors, axis=0)
    else:
        batch_tensors = np.empty((0, 3, patch_h, patch_w), dtype=np.float32)
        
    return batch_tensors, valid_visuals

def create_summary_grid_image(visual_list):
    """
    Menyusun seluruh potongan patch yang valid ke dalam 1 gambar kompilasi
    berbentuk grid matriks (misal: 3x3 atau 4x3) dengan batas pemisah hitam.
    """
    n_patches = len(visual_list)
    if n_patches == 0:
        return None
        
    cols = 3  # Tampilkan 3 kolom per baris
    rows = math.ceil(n_patches / cols)
    
    # PERBAIKAN: Mengambil 2 nilai (height, width) sesuai definisi PATCH_SIZE
    patch_h, patch_w = PATCH_SIZE
    
    # Buat kanvas hitam kosong berukuran total grid
    grid_canvas = np.zeros((rows * patch_h, cols * patch_w, 3), dtype=np.uint8)
    
    for idx, patch in enumerate(visual_list):
        r = idx // cols
        c = idx % cols
        grid_canvas[r*patch_h:(r+1)*patch_h, c*patch_w:(c+1)*patch_w] = patch
        
    return grid_canvas

#batch proses
if __name__ == '__main__':
    print("=" * 65)
    print("MEMULAI EKSTRAKSI PATCH LOKAL (MobileNetV3) - BASIS 512x512")
    print(f"Patch Size: {PATCH_SIZE} | Stride: {STRIDE}px | Output Grid Kompilasi")
    print("=" * 65)
    
    total_files = 0
    total_patches = 0
    
    for i in range(1, 23):
        for side in ['left', 'right']:
            filename = f"{i}_{side}.jpeg"
            input_path = os.path.join(input_dir, filename)
            
            if not os.path.exists(input_path):
                filename = f"{i}_{side}.jpg"
                input_path = os.path.join(input_dir, filename)
                
            if os.path.exists(input_path):
                total_files += 1
                base_name = os.path.splitext(filename)[0]
                print(f"Memproses: {filename.ljust(15)} ...", end=" ", flush=True)
                
                orig, clahe, mask, fov = process_vessel_segmentation_512(input_path)
                if orig is None:
                    print("[ERROR] Gagal membaca file.")
                    continue
                
                tensor_4d, visual_list = extract_patches_from_512(orig, clahe, mask, fov)
                n_patches = len(visual_list)
                total_patches += n_patches
                
                # Output TENSOR 4D (.npy)
                np.save(os.path.join(output_dir_tensor, f"{base_name}_patches_512.npy"), tensor_4d)
                
                # Output GRID Kompilasi (1 File JPEG untuk seluruh patch)
                grid_img = create_summary_grid_image(visual_list)
                if grid_img is not None:
                    cv2.imwrite(os.path.join(output_dir_grid, f"{base_name}_patch_grid.jpg"), grid_img)
                
                # Output VISUAL Individual per Patch di subfolder
                if n_patches > 0:
                    patient_visual_dir = os.path.join(output_dir_visual, base_name)
                    os.makedirs(patient_visual_dir, exist_ok=True)
                    for idx, v_patch in enumerate(visual_list):
                        cv2.imwrite(os.path.join(patient_visual_dir, f"patch_{idx+1:02d}.jpg"), v_patch)
                        
                print(f"[SUCCESS] {n_patches} patches -> Saved: Visual | Grid | Tensor (.npy)")
            else:
                print(f"Melewati : {f'{i}_{side}'.ljust(15)} ... [SKIP] File tidak ditemukan.")
                
    print("=" * 65)
    print(f"RANGKUMAN: Ekstraksi selesai. Total {total_patches} patches valid dari {total_files} file.")
    print("=" * 65)