import argparse
import sys
import os

# Ensure the root directory is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    parser = argparse.ArgumentParser(description="S-JEPA Skeleton Training & Evaluation Center")
    parser.add_argument(
        "--mode", 
        type=str, 
        required=True, 
        choices=["pretrain", "finetune", "preprocess"],
        help="Chọn chế độ: pretrain (huấn luyện nền tảng), finetune (nhận diện hành động), preprocess (tiền xử lý .skeleton -> .npy)"
    )
    
    args = parser.parse_args()
    
    if args.mode == "pretrain":
        print(">>> KHỞI CHẠY GIAI ĐOẠN PRE-TRAINING (FOUNDATION MODEL)...")
        from train import main as pretrain_main
        pretrain_main()
        
    elif args.mode == "finetune":
        print(">>> KHỞI CHẠY GIAI ĐOẠN FINE-TUNING (ACTION RECOGNITION)...")
        from finetune import main_finetune
        main_finetune()
        
    elif args.mode == "preprocess":
        print(">>> KHỞI CHẠY GIAI ĐOẠN TIỀN XỬ LÝ DỮ LIÊU (SKELETON -> NPY)...")
        from scripts.preprocess_ntu import main as preprocess_main
        preprocess_main()

if __name__ == "__main__":
    main()
