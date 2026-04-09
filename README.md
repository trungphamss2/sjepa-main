# S-JEPA (Skeleton-Joint Embedding Predictive Architecture)

Dự án tái triển khai kiến trúc Foundation Model **S-JEPA** dựa trên bài báo phân tích hành động học tự giám sát (Self-Supervised Action Recognition) — **ECCV 2024**.

Mô hình được thiết kế để học biểu diễn bộ xương người (3D Skeleton) không cần gán nhãn (Pre-training) bằng cách học đoán lại các biến đổi ở các khung hình bị che khuất (Motion-aware masking). Sau đó, mô hình Foundation này được Fine-tune để phân loại 120 hành động trong tập dữ liệu **NTU RGB+D (60/120)**.

## 🚀 Tính năng nổi bật
- **Kiến trúc:** ViT-Base (`embed_dim=384`, `depth=12`, `num_heads=8`) chuyên biệt cho dữ liệu Skeleton (75 dimensions).
- **Motion-Aware Masking:** Tập trung che (mask) các khung hình có chuyển động mạnh, ép mô hình học cách biểu diễn đặc trưng khó thay vì học vẹt.
- **Multiple Target Blocks:** Dự đoán song song 4 khối (blocks) khác nhau trong không gian đặc trưng ẩn.
- **Tối ưu Hóa:** Hỗ trợ Automatic Mixed Precision (AMP) giúp tăng gấp đôi tốc độ huấn luyện giới hạn nhỏ VRAM trên RTX 3050.
- **Giao thức chuẩn SOTA:** Hỗ trợ xử lý X-Sub, X-View (NTU-60), và X-Set (NTU-120).

## 📂 Tổ chức dự án
- `configs/`: Thiết lập tham số YAML (`pretrain.yaml` & `finetune.yaml`).
- `src/core/`: Mã nguồn cốt lõi mô hình Transformer (`sjepa.py`).
- `src/datasets/`: Môi trường xử lý bộ dữ liệu NTU hỗ trợ Bilinear Interpolation về 120 frames.
- `src/utils/`: Tối ưu hóa, Scheduler, và module bổ trợ.
- `docs/LUONG_HOAT_DONG.md`: Tài liệu kỹ thuật chuyên cung cấp về luồng dữ liệu của S-JEPA.

## ⚙️ Cài đặt
Cài đặt các thư viện cần thiết trước khi bắt đầu:
```bash
pip install -r requirements.txt
```

## 🧠 Huấn luyện Mô hình Kiến tạo (Pre-training)
Giai đoạn nền tảng: Mô hình học không có giám sát trên ~114,000 clips. 
```bash
python main.py --mode pretrain
```

## 🎯 Tinh chỉnh & Phân loại hành động (Fine-tuning)
1. Cấu hình đường dẫn trỏ tới checkpoint của pre-training tại trường `pretrained_path` thuộc `configs/finetune.yaml`.
2. Khởi chạy:
```bash
python main.py --mode finetune
```

