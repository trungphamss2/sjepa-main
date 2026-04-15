# S-JEPA — Skeleton-Joint Embedding Predictive Architecture

Tái triển khai **S-JEPA** theo bài báo **ECCV 2024** — Self-Supervised Action Recognition từ dữ liệu Skeleton 3D.

Mô hình học biểu diễn xương người không cần nhãn (Pre-training) bằng Motion-Aware Masking, sau đó Fine-tune phân loại hành động trên **NTU RGB+D 60/120**.

---

## 🚀 Tính năng — Đúng hoàn toàn bài báo

| Thành phần | Thông số | Trạng thái |
|---|---|---|
| Encoder | `L_e=8, C_e=256, heads=8` | ✅ |
| Predictor | `L_p=5, C_p=256` | ✅ |
| Spatial PE | Learned per-joint `[25, 256]` | ✅ |
| Temporal PE | 1D Sincos Fixed | ✅ |
| EMA λ | `0.9999 → 1.0` | ✅ |
| Centering β | `0.9` | ✅ |
| Temperature | `τ_s=0.1, τ_t=0.06` | ✅ |
| Masking | Motion-Aware `r=0.9` | ✅ |
| Weight Decay | Static `0.05` | ✅ |
| Warmup pretrain | `20 epochs` | ✅ |
| Warmup finetune | `5 epochs` | ✅ |
| Layer-wise LR | `decay=0.75` | ✅ |

---

## 📂 Tổ chức dự án

```
configs/                          # 8 file YAML (4 pretrain + 4 finetune)
src/core/                         # sjepa.py, vision_transformer.py, classifier.py
src/components/                   # predictor.py, masks/utils.py
src/datasets/                     # ntu_dataset.py, transforms.py
src/utils/                        # modules, patch_embed (Spatial PE), schedulers...
scripts/preprocess_ntu.py         # Tiền xử lý .skeleton → .npy
docs/LUONG_HOAT_DONG.md           # Tài liệu kỹ thuật chi tiết
```

---

## ⚙️ Cài đặt

```bash
pip install -r requirements.txt
```

---

## 🔄 Bước 0 — Tiền xử lý (chỉ chạy 1 lần)

```bash
python main.py --mode preprocess
```

Chuyển file `.skeleton` → `.npy`, centering theo SpineBase, lọc missing skeletons.

---

## 🧠 Bước 1 — Pre-training (4 protocol riêng biệt)

Mỗi protocol pre-train trên **training split riêng** → tránh test data leak.

```bash
# NTU-60
python main.py --mode pretrain --config configs/pretrain_ntu60_xsub.yaml
python main.py --mode pretrain --config configs/pretrain_ntu60_xview.yaml

# NTU-120
python main.py --mode pretrain --config configs/pretrain_ntu120_xsub.yaml
python main.py --mode pretrain --config configs/pretrain_ntu120_xset.yaml
```

Checkpoint lưu tại: `checkpoints/pretrain_ntu{60,120}_x{sub,view,set}/`

---

## 🎯 Bước 2 — Fine-tuning (4 protocol)

```bash
python main.py --mode finetune --config configs/finetune_ntu60_xsub.yaml
python main.py --mode finetune --config configs/finetune_ntu60_xview.yaml
python main.py --mode finetune --config configs/finetune_ntu120_xsub.yaml
python main.py --mode finetune --config configs/finetune_ntu120_xset.yaml
```

---

## 📊 Kết quả kỳ vọng

| Dataset | Protocol | SOTA (S-JEPA paper) | Kỳ vọng (đồ án) |
|---|---|---|---|
| NTU RGB+D 60 | X-Sub | 91.3% | ~86–90% |
| NTU RGB+D 60 | X-View | 94.5% | ~90–93% |
| NTU RGB+D 120 | X-Sub | 84.6% | ~80–84% |
| NTU RGB+D 120 | X-Set | 86.3% | ~82–85% |

> **Khác biệt duy nhất với bài báo:**
> | Thông số | Bài báo | Đồ án | Lý do |
> |---|---|---|---|
> | Epochs | 1200 | 100 | Giới hạn phần cứng |
> | Hardware | 8× A100 | RTX 3090 | Thiết bị cá nhân |
> | Modality | J + B + M | Chỉ J | Phạm vi đồ án |
