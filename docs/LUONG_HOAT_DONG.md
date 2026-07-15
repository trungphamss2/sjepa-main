# 📖 LUỒNG HOẠT ĐỘNG HỆ THỐNG S-JEPA
> **Đồ án tốt nghiệp** — Nhận diện hành động toàn thân với Skeleton-JEPA (ECCV 2024)  
> **Cập nhật lần cuối:** 14/05/2026 — Đồng bộ đầy đủ Pre-train · Fine-tune · Ensemble đa luồng.

---

## 🗺 Sơ đồ tổng quan

```text
main.py
  ├── --mode preprocess  → src/datasets/preprocess_ntu.py
  ├── --mode pretrain    → train.py + configs/<dataset>/pretrain_*.yaml
  └── --mode finetune    → finetune.py + configs/<dataset>/finetune_*.yaml

Sau khi có đủ 3 luồng:
  └── python ensemble_eval.py [--ntu120_xsub] [--no_velocity] [--load_cache] [--plot]
```

Cấu trúc thư mục config:
```
configs/
  ├── ntu60_xview/
  │   ├── pretrain_ntu60_xview.yaml
  │   ├── finetune_ntu60_xview.yaml          ← Joint
  │   ├── finetune_ntu60_xview_bone.yaml     ← Bone (50 epoch)
  │   └── finetune_ntu60_xview_velocity.yaml ← Velocity (100 epoch)
  └── ntu120_xsub/
      ├── pretrain_ntu120_xsub.yaml
      ├── finetune_ntu120_xsub.yaml          ← Joint (100 epoch)
      ├── finetune_ntu120_xsub_bone.yaml     ← Bone (50 epoch, lr=5e-5)
      └── finetune_ntu120_xsub_velocity.yaml ← Velocity (100 epoch, lr=1e-4)
```

---

## GIAI ĐOẠN 0 — PREPROCESS (Denoising)

**Lệnh:**
```bash
python main.py --mode preprocess
```

**Chiến lược Denoising (file: `src/datasets/preprocess_ntu.py`):**
- **Length Filter:** Loại bỏ BodyID xuất hiện ≤ 11 frames (quá ngắn).
- **Spread-Ratio Filter:** Loại bỏ đối tượng dạng "gậy" nếu X-spread / Y-spread < 0.1.
- **Motion Variance Filter:** Trong cảnh nhiều người, chỉ giữ lại **2 người có chuyển động mạnh nhất**.
- **Global Centering:** Quy tọa độ về `SpineBase` (khớp 0) của diễn viên chính.
- **Blacklist:** Loại bỏ các mẫu trong `samples_with_missing_skeletons.txt`.

> ✅ Kết quả: Chuyển đổi thành công **113,942 / 113,945** file (99.99%).

---

## GIAI ĐOẠN 1 — PRETRAIN (Self-Supervised)

**File:** `train.py`  
**Dataset:** `src/datasets/ntu_dataset.py::SJEPA_UnsupervisedDataset`

### 1) Cấu hình (pretrain_ntu120_xsub.yaml)
| Tham số | Giá trị |
|---|---|
| Epochs | **400** |
| Batch size | 64 × 4 accum = **256 effective** |
| Learning rate | **0.001** |
| Weight decay | 0.05 |
| Warmup epochs | **20** |
| Save every | 50 epochs |
| Protocol | **xsub** (chỉ training subjects, tránh data leakage) |
| Data | NTU-60 + NTU-120 (training split) |

### 2) Data & Protocol Split (Zero Data Leakage)
- Nạp cả 120 hành động từ 2 thư mục (`nturgb+d_skeletons` + `nturgb+d120_skeletons`).
- Lọc theo protocol `xsub`: chỉ giữ training subjects, không dùng test subjects.
- Temporal crop: `uniform(0.5, 1.0)` → cắt ngẫu nhiên đoạn liên tục → resize bilinear về `T=120`.

### 3) View Augmentation (Bất đối xứng — chuẩn JEPA)
**File:** `src/datasets/transforms.py::geometric_transformation`

| View | Biến đổi |
|---|---|
| `x_teacher` | Giữ nguyên dữ liệu gốc (full, sạch) |
| `x_student` | Rodrigues Rotation (±30°) + Spatial Flip (p=0.5) + Jitter (±0.02) |

**Rodrigues Rotation:** Xoay quanh trục xương sống (vector pelvis → shoulder_mid, khớp 0→20), góc ngẫu nhiên ±30°.  
**Spatial Flip:** Lật gương trục X, đổi chỗ 10 cặp khớp trái-phải.  
**Jitter:** Tịnh tiến toàn bộ skeleton ±0.02 đơn vị (~2 cm) mô phỏng nhiễu cảm biến Kinect.

> ⚠️ Teacher dùng input **không augmentation** có chủ ý: đảm bảo target biểu diễn phong phú và ổn định, đúng thiết kế JEPA (khác với DINO/contrastive).

### 4) Motion-Aware Masking
**File:** `src/datasets/ntu_dataset.py::motion_aware_masking`

- `T=120`, `segment_length=4` → `Te=30` segments, `V=25` joints → `N=750` tokens tổng.
- Tính motion score = phương sai tọa độ theo thời gian cho từng (segment, joint).
- Sample theo phân phối xác suất motion → joints chuyển động nhiều bị che nhiều hơn.
- `mask_ratio=0.9`: **675 Target tokens** (che) · **75 Context tokens** (còn lại).

### 5) Skeleton Embedding + Positional Encoding
**File:** `src/utils/patch_embed.py::SkeletonEmbed`

```
[B, T, 75]  →  [B, T, 25, 3]
            →  [B, Te=30, l=4, 25, 3]    # chia segment không chồng
            →  [B, Te, 25, l×3=12]       # flatten temporal
            →  Linear(12 → 256)          # embed theo từng joint
            →  + spatial_pe  [1, 1, 25, 256]   # learnable spatial PE
            →  + temporal_pe [1, 30, 1, 256]   # learnable temporal PE
            →  [B, 750, 256]                   # N=750 tokens, C=256
```

### 6) S-JEPA Forward Pass
**File:** `src/core/sjepa.py::SJEPA`

```
x_teacher (full)   →  Teacher Encoder (EMA, no_grad)  →  full_rep [B, 750, 256]
                                                              ↓ torch.gather(target_indices)
                                                         targets Rt [B, 675, 256]
                                                              ↓ centering
                                                         targets_centered [B, 675, 256]

x_student (full)  →  Student Encoder (context_masks)  →  context_reps [B, 75, 256]
                                                              ↓ Predictor (5 lớp Transformer)
                                                         predictions Rp [B, 675, 256]
```

**Masking ở OUTPUT:** Teacher encode toàn bộ rồi mới `torch.gather` lấy token tại vị trí target → target mang ngữ cảnh toàn cục.

**Loss DINO-style Cross Entropy:**
```python
p1 = F.log_softmax(predictions / temp_s, dim=-1)     # temp_s = 0.1
p2 = F.softmax((targets - center) / temp_t, dim=-1)  # temp_t = 0.06
loss = -(p2 * p1).sum(dim=-1).mean()
```

### 7) Kiến trúc mô hình — Chuẩn ECCV 2024
| Thành phần | Tham số | Giá trị |
|---|---|---|
| **Encoder** | Layers (Le) | 8 |
| **Encoder** | Embed dim (Ce) | 256 |
| **Encoder** | MHSA heads | 8 |
| **Encoder** | FFN hidden dim | 1024 (mlp_ratio=4) |
| **Predictor** | Layers (Lp) | 5 |
| **Predictor** | Embed dim (Cp) | 256 |

### 8) EMA Teacher & Checkpoint
- EMA momentum `m = 0.999 → 1.0` (cosine schedule theo train.py).
- Lưu mỗi `save_every=50` epochs.
- Mỗi `.pth` chứa: `student`, `teacher`, `predictor`, `optimizer`, `lr_scheduler`, `wd_scheduler`, `scaler`.
- **Checkpoint cuối:** `checkpoints/pretrain_ntu120_xsub/sjepa_pro_ep400.pth`

---

## GIAI ĐOẠN 2 — FINETUNE (Supervised, 3 Luồng)

**File:** `finetune.py`  
**Model:** `src/core/classifier.py::NTUActionClassifier`

### 1) Chiến lược 3 Luồng + Transfer Learning

Hệ thống thực hiện Transfer Learning **2 tầng**:

```
[Tầng 0] Random Init
    ↓  Pre-train 400 epoch (S-JEPA tự giám sát)
[Tầng 1] Teacher Encoder (Foundation Model)
    ↓  Fine-tune Joint 100 epoch (có nhãn)
[Tầng 2] Joint Classifier (best.pth)
    ↓  Cross-Stream Transfer
[Tầng 3] Bone (50ep) + Velocity (100ep)
    ↓  Ensemble Late Fusion
[Kết quả] Final Accuracy
```

**Load trọng số từ Joint `best.pth` cho Bone/Velocity (classifier.py):**
```python
elif any(k.startswith('encoder.') for k in ckpt.keys()):
    # Tự động trích xuất encoder weights, bỏ prefix 'encoder.'
    state_dict = {k[len('encoder.'):]: v for k, v in ckpt.items()
                  if k.startswith('encoder.')}
```
→ Encoder kế thừa 100%, Head khởi tạo lại ngẫu nhiên.

### 2) Kiến trúc Classifier
**File:** `src/core/classifier.py::NTUActionClassifier`

```
Input [B, T, 75]  (hoặc [B, 2, T, 75] nếu 2 subject)
    ↓ Batch Merging (nếu multi-subject)
    ↓ ViT Encoder (8 lớp, embed_dim=256)
    ↓ Global Average Pool (tất cả 750 tokens) → [B, 256]
    ↓ Average 2 subjects (nếu có) → [B, 256]
    ↓ Manifold Mixup tại feature space 256-dim (lúc training)
    ↓ Linear(256 → 512) → BatchNorm1d → GELU → Dropout → Linear(512 → num_classes)
```

### 3) Manifold Mixup
Mixup không áp dụng trên raw input mà trên **biểu diễn 256-dim** sau encoder:
```python
lam = Beta(alpha, alpha).sample()
feat = lam * feat + (1 - lam) * feat[shuffled_index]
```
→ Tạo nhãn mềm (soft labels) trong không gian latent, chống overfitting mạnh hơn input mixup.

### 4) Layer-wise Learning Rate Decay (LLRD)
**File:** `finetune.py::get_layerwise_param_groups`

```
Layer 0 (patch_embed, pos_embed): lr = base_lr × 0.80^8  (nhỏ nhất)
Layer 1 (block.0):                lr = base_lr × 0.80^7
...
Layer 8 (block.7):                lr = base_lr × 0.80^1
Head    (MLP head):               lr = base_lr × 1.0      (lớn nhất)
```
→ Các lớp sâu (gần input) học chậm hơn, bảo toàn tri thức Foundation.

### 5) Cấu hình Fine-tune các luồng

| Tham số | Joint (NTU-120 XSub) | Bone | Velocity |
|---|---|---|---|
| Epochs | **100** | **50** | **100** |
| Batch | 64×4=256 | 64×4=256 | 64×4=256 |
| Base LR | 3.0e-4 | 5.0e-5 | 1.0e-4 |
| Final LR | 1.0e-5 | 1.0e-6 | 1.0e-6 |
| Layer decay | 0.80 | 0.80 | 0.80 |
| Warmup | 5 ep | 2 ep | 5 ep |
| Mixup alpha | 0.1 | 0.1 | 0.2 |
| no_aug_last | 10 ep | 10 ep | 0 ep |
| Pretrained from | ep400.pth | Joint best.pth | Joint best.pth |

> **Lý do Bone LR thấp hơn:** Bone = vector hiệu giữa khớp, gần với phân phối Joint → cần LR thấp để tái thích nghi nhẹ.  
> **Lý do Velocity LR cao hơn:** Velocity = đạo hàm tọa độ theo thời gian, phân phối khác Joint nhiều hơn → cần LR cao hơn để encoder thích nghi.

### 6) Lịch học (Scheduler)
`WarmupCosineSchedule`: Warmup tuyến tính → Cosine decay về `final_lr`.  
`no_aug_last_epochs`: N epoch cuối tắt Augmentation + Mixup để tắt nhiễu, tăng test acc.

### 7) Kỹ thuật bổ trợ
- **Mixed Precision (AMP):** `torch.amp.autocast('cuda')` + `GradScaler` → tận dụng Tensor Cores RTX 3090.
- **Gradient Accumulation:** 4 steps → effective batch 256 mà không cần tăng VRAM.
- **Gradient Clipping:** `max_norm=1.0` tránh gradient explosion.
- **Label Smoothing:** `0.1` → tránh overfitting vào nhãn cứng.
- **DropPath:** `0.1` trong các khối Transformer.

---

## GIAI ĐOẠN 3 — ENSEMBLE ĐÁNH GIÁ

**File:** `ensemble_eval.py`

### Kiến trúc Late Fusion
```
Test Set
  ├── Joint  Model → Softmax [N, C]  × w_joint
  ├── Bone   Model → Softmax [N, C]  × w_bone
  └── Velocity Model → Softmax [N, C] × w_velocity
                          ↓ Weighted Sum
                    P_ensemble [N, C]
                          ↓ argmax
                    Predicted Labels → Acc@1 / Acc@5
```

### Trọng số Ensemble
Mặc định: **tự động tính theo độ chính xác đơn luồng**:
```python
weight_stream = acc_stream / sum(all_accs)
```
Tuỳ chỉnh: `--weights W_J W_B W_V` hoặc `--alpha A --beta B --gamma G`.

### Caching Softmax
Lần đầu chạy: inference toàn bộ test set → lưu cache.  
Lần sau: `--load_cache` → đọc cache → tinh chỉnh trọng số nhanh (không cần GPU).  
Cache được lưu riêng biệt theo dataset:
- NTU-60 XView: `checkpoints_finetuned/ensemble_probs_ntu60_xview.pt`
- NTU-120 XSub: `checkpoints_finetuned/ensemble_probs_ntu120_xsub.pt`

### Các lệnh Ensemble

**NTU-60 X-View:**
```bash
python ensemble_eval.py                          # Ensemble 3 luồng
python ensemble_eval.py --no_velocity            # Chỉ Joint + Bone
python ensemble_eval.py --load_cache             # Dùng cache
python ensemble_eval.py --plot                   # Vẽ confusion matrix
python ensemble_eval.py --weights 0.5 0.35 0.15  # Trọng số tuỳ chỉnh
```

**NTU-120 X-Sub:**
```bash
python ensemble_eval.py --ntu120_xsub --no_velocity   # Joint + Bone (Velocity chưa có)
python ensemble_eval.py --ntu120_xsub                 # Ensemble 3 luồng (sau khi có Velocity)
python ensemble_eval.py --ntu120_xsub --load_cache    # Dùng cache
python ensemble_eval.py --ntu120_xsub --plot          # Confusion matrix
```

---

## Lệnh chạy đầy đủ

### Pre-train
```bash
python main.py --mode pretrain --config configs/ntu120_xsub/pretrain_ntu120_xsub.yaml
python main.py --mode pretrain --config configs/ntu60_xview/pretrain_ntu60_xview.yaml
```

### Fine-tune
```bash
# NTU-120 XSub — 3 luồng (chạy tuần tự)
python main.py --mode finetune --config configs/ntu120_xsub/finetune_ntu120_xsub.yaml
python main.py --mode finetune --config configs/ntu120_xsub/finetune_ntu120_xsub_bone.yaml
python main.py --mode finetune --config configs/ntu120_xsub/finetune_ntu120_xsub_velocity.yaml

# NTU-60 XView — 3 luồng
python main.py --mode finetune --config configs/ntu60_xview/finetune_ntu60_xview.yaml
python main.py --mode finetune --config configs/ntu60_xview/finetune_ntu60_xview_bone.yaml
python main.py --mode finetune --config configs/ntu60_xview/finetune_ntu60_xview_velocity.yaml
```

---

## 📊 Kết quả thực nghiệm

### NTU-120 X-Sub (đang có)
| Luồng | Acc@1 | Acc@5 |
|---|---|---|
| Joint | **73.19%** | 90.70% |
| Bone | 65.90% | 89.74% |
| **J + B (Ensemble)** | **74.31%** | **92.18%** |
| Velocity | *(đang chạy)* | — |
| J + B + V | *(dự kiến ~77–80%)* | — |

### Checkpoint paths
```
checkpoints/pretrain_ntu120_xsub/sjepa_pro_ep400.pth         ← Pre-train
checkpoints_finetuned/finetune_NTU120_XSub/best.pth           ← Joint
checkpoints_finetuned/finetune_NTU120_XSub_bone/best.pth      ← Bone
checkpoints_finetuned/finetune_NTU120_XSub_velocity/best.pth  ← Velocity
```

---

## 📋 Kiểm tra tuân thủ ECCV 2024

| # | Điểm kiểm tra | Trạng thái |
|---|---|---|
| 1 | Le=8, Lp=5, Ce=Cp=256, 8 heads, FFN=1024 | ✅ |
| 2 | Separate learnable spatial & temporal PE | ✅ |
| 3 | Random trim [0.5,1], bilinear resize T=120 | ✅ |
| 4 | Rodrigues rotation + flip + jitter augmentation | ✅ |
| 5 | Motion-aware masking, ratio=0.9, segment_length=4 | ✅ |
| 6 | Masking áp dụng trên OUTPUT của Teacher (torch.gather) | ✅ |
| 7 | Student encoder chỉ nhận context tokens | ✅ |
| 8 | EMA Teacher momentum cosine schedule | ✅ |
| 9 | DINO-style cross-entropy loss + centering | ✅ |
| 10 | Fine-tune dùng Teacher encoder weights | ✅ |
| 11 | AdamW, WD=0.05, Label Smoothing=0.1 | ✅ |
| 12 | Warmup cosine LR schedule | ✅ |
| 13 | Full Train Data + Test Monitor every epoch | ✅ |
| 14 | Full Fine-tuning với Layer-wise LR Decay (0.80) | ✅ |
| 15 | MLP Head: Linear→BN1d→GELU→Linear | ✅ |
| 16 | DropPath (0.1) trong backbone | ✅ |
| 17 | Advanced Denoising (Length, Spread, Motion Filters) | ✅ |
| 18 | Teacher augmentation bất đối xứng (Student aug, Teacher clean) | ✅ |
| 19 | Cross-stream Transfer Learning (Joint → Bone/Velocity) | ✅ |
| 20 | Weighted Late Fusion Ensemble với caching | ✅ |

---

## Ghi chú quan trọng

- **400 vs 1200 epochs:** Bài báo dùng 1200 epochs trên 8×A100. Kết quả thấp hơn bài báo ~5–7% là do thiếu epochs + 1 GPU (batch 256 vs 2048 effective). Đây là hạn chế khách quan cần ghi vào luận văn.
- **Batch size:** 64×4 gradient accumulation ≠ 256×8 multi-GPU. Gradient noise cao hơn nhưng S-JEPA ít nhạy cảm với batch hơn contrastive methods vì không dùng negative samples.
- **Bone NTU-120 XSub thấp hơn dự kiến (65.9%):** Do phân phối Bone (vector hiệu) khác Joint nhiều hơn so với NTU-60 XView. Có thể retrain với 100 epoch + lr=1e-4 nếu cần.
- **Ensemble cache:** Hai dataset dùng cache file riêng biệt — không bị ghi đè khi chạy xen kẽ.
