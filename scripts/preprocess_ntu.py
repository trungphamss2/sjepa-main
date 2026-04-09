import os
import glob
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import sys

# Thêm root vào path để import
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.datasets.ntu_dataset import read_ntu_skeleton

def _preprocess_skeleton(skel_25):
    """
    Tiền xử lý xương: Centering (Lấy SpineBase làm gốc)
    """
    if skel_25 is None or len(skel_25) == 0:
        return None
    root = skel_25[:, 0:1, :] 
    skel_centered = skel_25 - root
    return skel_centered.reshape(skel_centered.shape[0], -1)

def convert_one_file(file_path):
    """Đọc file .skeleton, tiền xử lý và lưu thành .npy"""
    try:
        npy_path = file_path.replace('.skeleton', '.npy')
        if os.path.exists(npy_path): return True
        raw_skel = read_ntu_skeleton(file_path)
        if raw_skel is None: return False
        processed_skel = _preprocess_skeleton(raw_skel)
        if processed_skel is None: return False
        np.save(npy_path, processed_skel)
        return True
    except: return False

def main():
    print("--- NTU SKELETON PRE-PROCESSOR PRO ---")
    DATA_PATHS = [
        r"D:\vjepa2-main\DATA\nturgb+d_skeletons",
        r"D:\vjepa2-main\DATA\nturgb+d120_skeletons"
    ]
    BLACKLIST_FILE = r"D:\vjepa2-main\DATA\missing_skeletons.txt"
    
    blacklist = set()
    if os.path.exists(BLACKLIST_FILE):
        with open(BLACKLIST_FILE, 'r') as f:
            blacklist = {line.strip() for line in f}
        print(f"Bỏ qua {len(blacklist)} mẫu lỗi.")

    all_skeletons = []
    for dp in DATA_PATHS:
        if os.path.exists(dp):
            files = glob.glob(os.path.join(dp, "*.skeleton"))
            all_skeletons.extend([f for f in files if os.path.basename(f).split('.')[0] not in blacklist])
    
    if not all_skeletons:
        print("Không tìm thấy file .skeleton nào!")
        return

    num_workers = min(os.cpu_count() or 4, 16) 
    print(f"Xử lý song song với {num_workers} tiến trình...")
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(executor.map(convert_one_file, all_skeletons), total=len(all_skeletons)))
        
    print(f"HOÀN TẤT! Thành công: {sum(results)}/{len(all_skeletons)}")

if __name__ == "__main__":
    main()
