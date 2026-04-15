# 📖 LUỒNG HOẠT ĐỘNG HỆ THỐNG S-JEPA
> **Đồ án tốt nghiệp** — Nhận diện Hành động Toàn thân sử dụng Skeleton-JEPA (ECCV 2024)  
> **Cập nhật lần cuối:** 13/04/2026 — Đồng bộ hoàn toàn với bài báo gốc.

---

## 🗺 SƠ ĐỒ TỔNG QUAN

```
                        main.py  (Trung tâm điều khiển)
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
   --mode preprocess  --mode pretrain  --mode finetune
          │            --config ...     --config ...
  scripts/               train.py       finetune.py
  preprocess_ntu.py        │                │
                    configs/pretrain_  configs/finetune_
                    ntu{60,120}_x*.yaml  ntu{60,120}_x*.yaml
```

---

## GIAI ĐOẠN 0 — TIỀN XỬ LÝ DỮ LIỆU

**File:** `scripts/preprocess_ntu.py`  
**Lệnh:** `python main.py --mode preprocess`

### Định dạng tên file NTU:
```
S001C001P001R001A001.skeleton
│    │    │    │    └── Action:  A001="uống nước" ... A120
│    │    │    └── Replay:  R001 = lần quay 1
│    │    └── Person:  P001 = người số 1  (dùng cho X-Sub)
│    └── Camera: C001 = góc quay số 1   (dùng cho X-View)
└── Setup:   S001 = thiết lập số 1     (dùng cho X-Set)
```

### Luồng xử lý:
```
File .skeleton thô
      │
      ▼  Đọc 25 khớp × 3D (x, y, z) mỗi frame
      │
      ▼  Centering: SpineBase làm gốc tọa độ
      │  root = raw[:,:,0:1,:] → skeleton = raw - root
      │
      ▼  Multi-Subject Reshape
      │  [T, 25, 3] → [T, 2, 25, 3] → [2, T, 75]
      │
      ▼  Lọc file trong missing_skeletons.txt (self.blacklist)
      │
      ▼  Lưu thành file .npy
```

---

## GIAI ĐOẠN 1 — PRE-TRAINING (Học không giám sát)

**File:** `train.py` | **Config:** `configs/pretrain_ntu{60,120}_x*.yaml`

### Lệnh chạy (4 protocol riêng biệt — tránh data leak):
```bash
python main.py --mode pretrain --config configs/pretrain_ntu60_xsub.yaml
python main.py --mode pretrain --config configs/pretrain_ntu60_xview.yaml
python main.py --mode pretrain --config configs/pretrain_ntu120_xsub.yaml
python main.py --mode pretrain --config configs/pretrain_ntu120_xset.yaml
```

### Mục tiêu:
Mỗi config chỉ dùng **train split** của protocol tương ứng — không để test data "nhìn thấy" quá trình học.

---

### BƯỚC 1.1 — Nạp và Chuẩn hóa Dữ liệu

**File:** `src/datasets/ntu_dataset.py` → `SJEPA_UnsupervisedDataset`

```
File .npy [T_raw, 150]
      │
      ▼  Lọc theo protocol (training split):
      │  xsub  → chỉ giữ training subject IDs
      │  xview → chỉ giữ Camera C002 & C003
      │  xset  → chỉ giữ Setup ID chẵn
      │
      ▼  Random Temporal Crop — đúng bài báo
      │  crop_ratio = uniform(0.5, 1.0)
      │  Mỗi epoch AI thấy đoạn clip khác nhau
      │  → Buộc học bản chất hành động, không phụ thuộc vị trí
      │
      ▼  Bilinear Resize về T = 120 frames
      │
      ▼  Skeleton chuẩn hóa [120, 150]
```

---

### BƯỚC 1.2 — Motion-Aware Masking (Segment-based)

**File:** `src/datasets/ntu_dataset.py` → `motion_aware_masking()`

```
Skeleton [120, 150]
     │
     ▼  Chia thành 30 segments (mỗi segment = 4 frames LIÊN TIẾP)
     │  Segment 0: frames [0,1,2,3]
     │  Segment 1: frames [4,5,6,7]
     │  ...
     │  Segment 29: frames [116,117,118,119]
     │
     ▼  Tính motion mỗi segment = tổng |Δ tọa độ| của 4 frames
     │
     ▼  Sắp xếp 30 segments theo motion GIẢM DẦN
     │
     ├── TOP 27 segments (motion CAO) → TARGET bị che   (27×4 = 108 frames)
     └── BOT  3 segments (motion THẤP) → CONTEXT nhìn thấy (3×4 = 12 frames)

Tại sao phải segment-based (l=4)?
  Frame-level (cũ): Che frame 5, nhìn thấy frame 4 và 6
  → Predictor "lười": lấy trung bình frame 4+6 → đoán frame 5 (temporal leakage)
  Segment-based (đúng): Che frames 5-6-7-8 cùng lúc
  → Predictor mù hoàn toàn đoạn đó → buộc học dynamics thực sự
```

---

### BƯỚC 1.3 — Tạo 2 Góc nhìn (Views)

**File:** `src/datasets/transforms.py` → `geometric_transformation()`

```
Skeleton gốc [120, 25, 3]
       ├──────────────────────────────────┐
       ▼                                  ▼
 View 1: x_teacher                View 2: x_student
 Không biến đổi                   3 phép hình học:
 [120, 75]                        1. Rodrigues Rotation (±30°, quanh
                                     trục cột sống của cơ thể)
                                  2. Spatial Flip (lật gương, p=0.5)
                                  3. Linear Translation (±0.02)
                                  [120, 75]
```

---

### BƯỚC 1.4 — Skeleton Embedding (Spatial + Temporal PE)

**File:** `src/utils/patch_embed.py` → `SkeletonEmbed`

```
Input [B, T, 75]
   │
   ▼  Tách joints: [B, T, 75] → [B, T, 25, 3]
   │
   ▼  joint_proj: Linear(3 → 256) — embed từng khớp riêng biệt
   │  [B, T, 25, 256]
   │
   ▼  + Spatial PE [1, 1, 25, 256]  ← Learned, mạng biết "KHỚP NÀO"
   │  (đầu gối, vai, cổ tay... mỗi khớp có embedding đặc trưng)
   │
   ▼  Mean Pooling qua 25 khớp → [B, T, 256]  ← 1 token mỗi frame
```

**File:** `src/core/vision_transformer.py` → Temporal PE

```
   ▼  + Temporal PE (Sincos 1D, Fixed) ← biết "FRAME THỨ MẤY"
      pos_embed: [1, 120, 256]
```

---

### BƯỚC 1.5 — Luồng Forward S-JEPA

**File:** `src/core/sjepa.py`

```
                 ┌──────────────────────────────────────────┐
INPUT            │           MÔ HÌNH S-JEPA                 │
                 │                                          │
x_teacher ───────► Batch Merging: [B,2,120,75]→[B*2,120,75]│
                 │           │                              │
                 │           ▼                              │
                 │  Teacher Encoder (L_e=8, C_e=256)        │
                 │  @no_grad — không cập nhật gradient      │
                 │           │                              │
                 │  [B*2,120,256] → Centering (trừ EMA mean)│
                 │           │                              │
                 │  Lấy TARGET patches (108 frames cao)     │
                 │                                          │
x_student ───────► Student Encoder (L_e=8, C_e=256)         │
                 │  Chỉ nhận CONTEXT frames (12 frames thấp)│
                 │           │                              │
                 │           ▼  × 4 lần (num_targets=4)     │
                 │      Predictor (L_p=5, C_p=256)          │
                 │      Mask tokens điền vào chỗ trống      │
                 │           │                              │
                 │    Loss = mean(4 cross-entropy losses)   │
                 └──────────────────────────────────────────┘
```

---

### BƯỚC 1.6 — Hàm Loss (Centering + Sharpening)

```
Teacher output
    ▼  Centering: c ← 0.9·c + 0.1·mean(R_t)   [β=0.9]
    ▼  / temp_t=0.06  (Sharpening — phân phối nhọn, quyết đoán)
    ▼  softmax → p2

Predictor output
    ▼  / temp_s=0.1
    ▼  log_softmax → p1

Loss = -(p2 · p1).sum(dim=-1).mean()   [Cross-Entropy]
```

---

### BƯỚC 1.7 — Lịch Huấn Luyện

```
Learning Rate (WarmupCosineSchedule):
  Epoch 1-20  (Warmup): LR tăng từ 0 → 0.002
  Epoch 21-100 (Cosine): LR giảm → 0

Weight Decay: 0.05 (tĩnh)                    ← đúng bài báo

EMA Momentum λ: 0.9999 → 1.0 (tuyến tính)   ← đúng bài báo
  θ_teacher ← λ·θ_teacher + (1-λ)·θ_student

Gradient Clipping: max_norm = 0.3
```

---

## GIAI ĐOẠN 2 — FINE-TUNING (Nhận diện hành động)

**File:** `finetune.py` | **Config:** `configs/finetune_ntu{60,120}_x*.yaml`

### Lệnh chạy:
```bash
python main.py --mode finetune --config configs/finetune_ntu60_xsub.yaml
python main.py --mode finetune --config configs/finetune_ntu60_xview.yaml
python main.py --mode finetune --config configs/finetune_ntu120_xsub.yaml
python main.py --mode finetune --config configs/finetune_ntu120_xset.yaml
```

---

### BƯỚC 2.1 — Phân Chia Dữ Liệu

```
Toàn bộ clips
    │
    ├── protocol='xsub'  → Subject ID: 53 ID → TRAIN / còn lại → TEST
    ├── protocol='xview' → Camera: C002,C003 → TRAIN / C001 → TEST
    └── protocol='xset'  → Setup ID chẵn → TRAIN / lẻ → TEST
```

---

### BƯỚC 2.1.5 — Temporal Augmentation

**File:** `src/datasets/ntu_dataset.py` → `NTUActionDataset.__getitem__()`

```
Train split:
  Random Temporal Crop [0.5, 1.0] → Bilinear resize 120 frames
  (Augmentation mạnh giúp chống Overfit — giống pretrain)

Test split:
  Center Crop cố định 0.9 → Bilinear resize 120 frames
  (Deterministic: luôn lấy 90% giữa clip → kết quả nhất quán)

Lý do cần crop ở finetune:
  Không crop → model học thuộc frame đầu/cuối cố định → Overfit
  Crop train → mỗi epoch thấy đoạn clip khác → học bản chất hành động
```

---

### BƯỚC 2.2 — Kiến Trúc Classifier

**File:** `src/core/classifier.py`

```
Input  [B, 2, 120, 75]
   ▼  Batch Merging → [B*2, 120, 75]
   ▼  Encoder đã pre-train (embed_dim=256, depth=8)
   │  [B*2, 120, 256]
   ▼  Global Average Pooling → [B*2, 256]
   ▼  Subject Max Pooling (2 bodies) → [B, 256]
   ▼  LayerNorm → Linear(256→512) → GELU → Dropout(0.3) → Linear(512→60/120)
Output: logits [B, num_classes]
```

---

### BƯỚC 2.3 — Layer-wise LR Decay (đúng bài báo mục 4.3)

**File:** `finetune.py` → `get_layerwise_param_groups()`

```
Công thức: lr_i = base_lr × layer_decay^(num_layers - i)

patch_embed / pos_embed (i=0):  lr ≈ 4e-5 × 0.75^8 ≈ 6.7e-7  (chậm nhất)
Block 0 (i=1):                  lr ≈ 4e-5 × 0.75^7 ≈ 8.9e-7
Block 1 (i=2):                  lr ≈ 4e-5 × 0.75^6 ≈ 1.2e-6
...
Block 7 (i=8):                  lr ≈ 4e-5 × 0.75^0 = 4.0e-5
Classifier head:                lr = 4.0e-5  (nhanh nhất)

→ Lớp sâu (gần input) học rất chậm = bảo toàn đặc trưng pre-train
→ Lớp ngoài + head học nhanh = thích nghi với task mới
```

### BƯỚC 2.4 — LR Scheduler (Warmup + Cosine)

```
LR
↑
4e-5 |         ╭─────────────╮
     |       ╱               ╲
     |     ╱                   ╲
1e-5 |___╱_________________________╲___
     └─────────────────────────────→ Epoch
         5ep       ...        60ep
       (warmup)   (cosine decay)

Warmup 5 epochs: LR từ 0 → 4e-5     (= 3e-4 × 32/256, scaled theo batch)
Cosine Decay:    LR từ 4e-5 → 1e-5
```

---

## TỔNG KẾT: SO SÁNH VỚI BÀI BÁO

| Thành phần | Bài báo S-JEPA | Code | Trạng thái |
|---|---|---|---|
| Frames T | 120 | 120 | ✅ |
| Masking | Segment-based, l=4, r=0.9 | segment_length=4, mask_ratio=0.9 | ✅ |
| Segment length | l=4 frames/segment | segment_length=4 | ✅ |
| Num Targets | 4 groups | num_targets=4 | ✅ |
| Encoder | L_e=8, C_e=256 | depth=8, embed_dim=256 | ✅ |
| Predictor | L_p=5, C_p=256 | predictor_depth=5, dim=256 | ✅ |
| Spatial PE | Learned per-joint | spatial_pe [25, 256] | ✅ |
| Temporal PE | 1D Sincos | 1D Sincos fixed | ✅ |
| λ EMA | 0.9999→1.0 | m_base=0.9999, m_final=1.0 | ✅ |
| β Centering | 0.9 | center_momentum=0.9 | ✅ |
| τ_s, τ_t | 0.1, 0.06 | temp_s=0.1, temp_t=0.06 | ✅ |
| WD static | 0.05 | weight_decay=0.05 | ✅ |
| Warmup pretrain | 20 epochs | warmup_epochs=20 | ✅ |
| Warmup finetune | 5 epochs | 5 × len(loader) | ✅ |
| Layer-wise decay | 0.75 | layer_decay=0.75 | ✅ |
| Temporal crop pretrain | [0.5, 1.0] | uniform(0.5, 1.0) | ✅ |
| Temporal crop finetune train | [0.5, 1.0] | uniform(0.5, 1.0) | ✅ |
| Temporal crop finetune test | Center 0.9 | center crop 0.9 (fixed) | ✅ |
| Multi-Subject | Batch Merging + Max Pool | ✅ | ✅ |
| Giao thức | X-Sub/X-View/X-Set | protocol= | ✅ |
| **Epochs** | **1200** | **100** | ⚠️ Giới hạn phần cứng |
| Modality | J + B + M | Chỉ J | ⚠️ Phạm vi đồ án |

---

## KẾT QUẢ KỲ VỌNG

| Dataset | Protocol | SOTA (S-JEPA) | Kỳ vọng (đồ án) |
|---|---|---|---|
| NTU RGB+D 60 | X-Sub | 91.3% | ~86–90% |
| NTU RGB+D 60 | X-View | 94.5% | ~90–93% |
| NTU RGB+D 120 | X-Sub | 84.6% | ~80–84% |
| NTU RGB+D 120 | X-Set | 86.3% | ~82–85% |

> Thấp hơn SOTA do: (1) 100 vs 1200 epochs, (2) chỉ dùng Joint modality.

---

## CẤU TRÚC THƯ MỤC

```
sjepa-main/
├── main.py                        # Entry point
├── train.py                       # Pre-training loop
├── finetune.py                    # Fine-tuning loop
├── configs/
│   ├── pretrain_ntu60_xsub.yaml   # Pre-train NTU-60 X-Sub
│   ├── pretrain_ntu60_xview.yaml  # Pre-train NTU-60 X-View
│   ├── pretrain_ntu120_xsub.yaml  # Pre-train NTU-120 X-Sub
│   ├── pretrain_ntu120_xset.yaml  # Pre-train NTU-120 X-Set
│   ├── finetune_ntu60_xsub.yaml
│   ├── finetune_ntu60_xview.yaml
│   ├── finetune_ntu120_xsub.yaml
│   └── finetune_ntu120_xset.yaml
├── src/
│   ├── core/
│   │   ├── sjepa.py               # S-JEPA model + sjepa_base()
│   │   ├── vision_transformer.py  # Encoder (ViT)
│   │   ├── classifier.py          # Fine-tuning classifier
│   │   └── predictor.py           # (legacy alias)
│   ├── components/
│   │   ├── predictor.py           # Predictor Transformer
│   │   └── masks/utils.py         # apply_masks()
│   ├── datasets/
│   │   ├── ntu_dataset.py         # Dataset + protocol filtering
│   │   └── transforms.py          # Geometric augmentation
│   └── utils/
│       ├── __init__.py
│       ├── modules.py             # Block, MLP, Attention, DropPath
│       ├── patch_embed.py         # SkeletonEmbed + Spatial PE
│       ├── pos_embs.py            # get_1d_sincos_pos_embed
│       ├── schedulers.py          # WarmupCosineSchedule, CosineWDSchedule
│       └── tensors.py             # trunc_normal_, repeat_interleave_batch
├── scripts/
│   └── preprocess_ntu.py
└── docs/
    └── LUONG_HOAT_DONG.md
```
