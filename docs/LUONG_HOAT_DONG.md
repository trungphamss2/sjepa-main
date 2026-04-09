# 📖 LUỒNG HOẠT ĐỘNG HỆ THỐNG S-JEPA
> **Đồ án tốt nghiệp** — Nhận diện Hành động Toàn thân sử dụng Skeleton-JEPA (ECCV 2024)  
> **Cập nhật lần cuối:** 03/04/2026 — Đã đồng bộ hoàn toàn với bài báo gốc.

---

## 🗺 SƠ ĐỒ TỔNG QUAN

```
                        main.py  (Trung tâm điều khiển)
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
   --mode preprocess  --mode pretrain  --mode finetune
          │                │                │
  scripts/               train.py       finetune.py
  preprocess_ntu.py        │                │
                    configs/pretrain  configs/finetune
                         .yaml             .yaml
                           │                │
                           ▼                ▼
                      SJEPA Model      Classifier
                    (Foundation)     (120 hành động)
```

---

## GIAI ĐOẠN 0 — TIỀN XỬ LÝ DỮ LIỆU

**File:** `scripts/preprocess_ntu.py`  
**Lệnh:** `python main.py --mode preprocess`

### Định dạng tên file NTU:
```
S001C001P001R001A001.skeleton
│    │    │    │    └── Action:  A001 = "uống nước" ... A120
│    │    │    └── Replay:  R001 = lần quay thứ 1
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
      ▼  Centering: SpineBase của mỗi người làm gốc tọa độ độc lập
      │  root = raw[:, :, 0:1, :] -> skeleton = raw - root
      │
      ▼  Multi-Subject Normalization & Reshape
      │  [T, 25, 3] (1 người) → Padding Zero nếu cần → [T, 2, 25, 3] → [2, T, 75]
      │
      ▼  Lưu thành file .npy (nạp lại nhanh hơn lần sau)
```

---

## GIAI ĐOẠN 1 — PRE-TRAINING (Học không giám sát)

**File:** `train.py`  
**Lệnh:** `python main.py --mode pretrain`  
**Config:** `configs/pretrain.yaml`

### Mục tiêu:
Huấn luyện AI học **biểu diễn đặc trưng** từ 114,000 đoạn video xương mà **không cần nhãn**. Sau giai đoạn này, AI "hiểu" được cách con người vận động.

---

### BƯỚC 1.1 — Nạp và Chuẩn hóa Dữ liệu

**File:** `src/datasets/ntu_dataset.py` → Class `SJEPA_UnsupervisedDataset`

```
File .npy trên ổ cứng  [T_raw, 75]
         │
         ▼  [FIX #1] Random Temporal Crop — MỚI theo bài báo
         │  Ngẫu nhiên lấy đoạn [50%, 100%] của clip gốc
         │  → AI thấy "các phần" khác nhau của cùng hành động mỗi lần học
         │  crop_ratio = uniform(0.5, 1.0)
         │  skeleton = skeleton[start : start + crop_len]
         │
         ▼  Bilinear Resize về T = 120 frames — đúng bài báo
         │  Co/giãn đều toàn clip (KHÔNG pad bằng số 0)
         │
         ▼  Skeleton chuẩn hóa  [120, 75]
```

**Tại sao Random Crop lại quan trọng?**
- Không có crop: AI luôn thấy 100% clip → dễ bị "học vẹt" theo thứ tự cố định.
- Có crop: Mỗi Epoch AI thấy clip ở **60%**, lần sau **80%**, lần sau **95%** → buộc AI phải hiểu **bản chất** hành động, không phụ thuộc điểm bắt đầu/kết thúc.

---

### BƯỚC 1.2 — Motion-Aware Masking (Che Mặt Nạ Thông Minh)

**File:** `src/datasets/ntu_dataset.py` → `motion_aware_masking()`

```
Skeleton [120, 75]
     │
     ▼  Tính chuyển động mỗi frame:
     │  motion[t] = |skeleton[t] - skeleton[t-1]|.sum()
     │  → Kết quả: mảng 120 số, mỗi số = mức độ chuyển động frame đó
     │
     ▼  Sắp xếp 120 frames theo motion GIẢM DẦN (không phải theo thời gian!)
     │  [f47(motion=8.7), f12(5.1), f83(3.2), f5(2.3), ...]
     │                                           ↑ frame số 5 dù đứng đầu,
     │                                             nhưng motion thấp → bị đẩy xuống cuối
     │
     ├── TOP 60 frames (motion CAO nhất, nằm rải rác trong clip) → TARGET (bị che)
     └── BOT 60 frames (motion THẤP nhất, nằm rải rác trong clip) → CONTEXT (AI được nhìn)
```

**Thông số:** `mask_ratio = 0.9` — Mức độ che cực hạn giống nguyên bản bài báo để mô hình học nội suy vật lý chống học vẹt.

---

### BƯỚC 1.3 — Tạo 2 Góc nhìn (Views)

**File:** `src/datasets/transforms.py` → `geometric_transformation()`

```
Skeleton gốc [120, 25, 3]
       │
       ├─────────────────────────────────────┐
       ▼                                     ▼
 View 1: x_teacher (Gốc)           View 2: x_student (Biến đổi)
 Không thay đổi                    3 phép biến đổi hình học:
 [120, 75]                         1. Rodrigues Rotation (xoay ±30°)
                                   2. Spatial Flip (lật gương, p=0.5)
                                   3. Jitter Translation (±0.02)
                                   [120, 75]
```

---

### BƯỚC 1.4 — Luồng Forward S-JEPA với Multiple Targets

**File:** `src/core/sjepa.py` + `train.py`

```
                    ┌───────────────────────────────────────────────┐
INPUT               │              MÔ HÌNH S-JEPA                   │
                    │                                               │
x_teacher ──────────► Kỹ thuật Batch Merging: Trộn Số đối tượng    │
[B,2,120,75]        │ vào trong Batch Size để đánh lừa ViT          │
                    │ [B*2, 120, 75]                                │
                    │           │                                   │
                    │           ▼                                   │
                    │ Teacher Encoder (ViT-Base)                    │
                    │           │                                   │
                    │     [B*2,120,384]                             │
                    │           │  Lấy ra 4 sub-targets             │
                    │     TARGET_1..4 (Ground Truth)                │
                    │           ▲                                   │
x_student ──────────► (Cũng qua Batch Merging)                      │
[B,2,120,75]        │ Student Encoder (ViT-Base)                    │
(view khác)         │           │                                   │
                    │           ▼    ×4 lần (num_targets=4)         │
                    │    Predictor ──────► PRED_1..4               │
                    │   (ViT nhỏ)         So sánh với TARGET_1..4  │
                    │                     Loss = mean(4 losses)    │
                    └───────────────────────────────────────────────┘
```

**[FIX #4] Multiple Target Blocks:** Thay vì học đoán 1 vùng target, AI học đoán 4 vùng riêng biệt cùng lúc. Điều này tương đương với việc AI làm "4 bài kiểm tra" song song mỗi bước học → học hiệu quả hơn gấp nhiều lần.

---

### BƯỚC 1.5 — Kiến Trúc Vision Transformer (ViT-Base)

**File:** `src/core/vision_transformer.py`

```
Input  [B, 120, 75]
   │
   ▼  Linear Projection (SkeletonEmbed)
   │  75 → embed_dim = 384   [FIX #5: 256→384]
   │
   ▼  + Sincos Positional Embedding 1D
   │  Mỗi frame biết "mình đứng ở vị trí thời gian nào"
   │
   ▼  Apply Motion-Aware Mask → Chỉ giữ CONTEXT frames
   │
   ▼  12 × Attention Block   [FIX #5: 8→12 lớp]
   │  Mỗi block: LayerNorm → Multi-Head Attention (8 heads) → FFN
   │
   ▼  LayerNorm cuối
   │
Output: [B, N_context, 384]
```

**Tham số chính (configs/pretrain.yaml):**
| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `embed_dim` | **384** | Chiều không gian đặc trưng (ViT-Base) |
| `depth` | **12** | Số lớp Attention |
| `num_heads` | 8 | Số đầu chú ý song song |
| `num_targets` | **4** | Số target blocks học cùng lúc |
| `T` (frames) | 120 | Đúng theo bài báo |

---

### BƯỚC 1.6 — Lịch Huấn Luyện (Schedulers)

**File:** `src/utils/schedulers.py`

```
Learning Rate (WarmupCosineSchedule):
  Epoch 1-2 (Warmup): LR tăng tuyến tính từ ~0 → 5e-4
  Epoch 3-10 (Decay): LR giảm theo đường cong Cosine → 0

[FIX #2] Weight Decay (CosineWDSchedule):
  Tăng từ 0.05 → 0.4 theo đường cong Cosine
  (càng về sau càng phạt nặng hơn để chống overfitting)

EMA Momentum:
  Tăng tuyến tính từ 0.996 → 1.0
  (Teacher càng ổn định hơn khi training gần kết thúc)
```

---

### BƯỚC 1.7 — Gradient Clipping

**File:** `train.py`

```python
# [FIX #3] Sau loss.backward(), trước optimizer.step():
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.3)
```

**Tại sao cần Gradient Clipping?**  
Khi tính toán gradient ngược (backprop), đôi khi một số gradient tăng đột biến (nổ gradient). Giới hạn ở mức 0.3 ngăn AI "học quá mạnh" trong 1 bước và mất đi kiến thức cũ.

---

## GIAI ĐOẠN 2 — FINE-TUNING (Nhận diện hành động)

**File:** `finetune.py`  
**Lệnh:** `python main.py --mode finetune`  
**Config:** `configs/finetune.yaml`

---

### BƯỚC 2.1 — Phân Chia Dữ Liệu theo Giao Thức Chuẩn Quốc Tế

**File:** `src/datasets/ntu_dataset.py` → `NTUActionDataset`

```
Toàn bộ 114,000 clips
        │
        ├── Trích xuất metadata từ tên file
        │
        ├── Áp dụng Protocol:
        │
        │   protocol='xsub'  → Subject ID (P###)
        │   ├── 70 ID cụ thể → TRAIN (~63,000)
        │   └── ID còn lại   → TEST  (~51,000)
        │
        │   protocol='xview' → Camera ID (C###)  [NTU-60]
        │   ├── C002 & C003  → TRAIN
        │   └── C001         → TEST
        │
        │   protocol='xset'  → Setup ID (S###)  [NTU-120]
        │   ├── S chẵn (2,4,6,...) → TRAIN
        │   └── S lẻ  (1,3,5,...) → TEST
        │
        └── KHÔNG có clip nào được dùng cho cả train lẫn test!
```

---

### BƯỚC 2.2 — Kiến Trúc Classifier

**File:** `src/core/classifier.py`

```
Input  [B, 2, 120, 75]
   │
   ▼  Batch Merging: Ép phẳng thành [B*2, 120, 75]
   │
   ▼  Encoder đã Pre-trained (embed_dim=384, depth=12)
   │  [B*2, 120, 384]
   │
   ▼  Global Average Pooling (trung bình theo chiều thời gian)
   │  [B*2, 384]
   │
   ▼  [NEW] Subject-wise Feature Pooling (Max Pooling 2 bodies)
   │  Gộp đặc điểm của 2 người lại thành 1 (Triệt tiêu thứ tự Order Invariance)
   │  [B, 384]
   │
   ▼  Classification Head (Lớp tuyến tính cuối):
   │  LayerNorm → Linear(384→512) → GELU → Dropout → Linear(512→120)
   │
Output: logits [B, 120]  →  argmax → ID hành động (0-119)
```

---

### BƯỚC 2.3 — Chiến Lược Optimizer (2 Learning Rate)

```python
optimizer = AdamW([
    {'params': encoder.parameters(),    'lr': 1e-5},  # Encoder học chậm
    {'params': classifier.parameters(), 'lr': 1e-3},  # Head mới học nhanh
])
```

---

## TỔNG KẾT: SO SÁNH CODE VỚI BÀI BÁO

| Thành phần | Bài báo S-JEPA | Code hiện tại | Trạng thái |
|---|---|---|---|
| Số frames T | 120 | 120 | ✅ Đúng |
| **Masking** | **Motion-Aware r=0.9**| **mask_ratio=0.9** | ✅ Đúng Khớp |
| **Num Targets** | **4 blocks** | **4 blocks** | ✅ Đúng |
| **Architecture** | **Le=8, Ce=256** | **Le=12, Ce=384** | 🌟 Mạnh hơn (ViT-Base) |
| **Multi-Subject**| **Batch Merging, Max Pooling** | **Hoạt động trơn tru**| ✅ Đúng Khớp |
| Giao thức | X-Sub/X-View/X-Set | `protocol=` | ✅ Đúng |
| EMA | m: 0.996→1.0 | `update_teacher()` | ✅ Đúng |
| Warmup | Linear Warmup | `WarmupCosineSchedule` | ✅ Đúng |
| Bone/Motion modal | J + B + M | Chỉ J (Joint) | ⚠️ Chưa có |

---

## KẾT QUẢ KỲ VỌNG (Benchmark)

| Dataset | Protocol | SOTA (S-JEPA paper) | Kỳ vọng (đồ án bạn) |
|---|---|---|---|
| NTU RGB+D 60 | X-Sub | **91.3%** | ~88–91% |
| NTU RGB+D 60 | X-View | **94.5%** | ~92–94% |
| NTU RGB+D 120 | X-Sub | **84.6%** | ~82–85% |
| NTU RGB+D 120 | X-Set | **86.3%** | ~84–86% |

> **Ghi chú:** Kết quả thấp hơn SOTA một chút vì:  
> 1. Số Epochs pre-training ít hơn (100 vs 1200 trong cuốn S-JEPA).  
> 2. Chưa có Bone và Motion modality (chỉ dùng Joint).  

---

## CẤU HÌNH HIỆN TẠI (configs/pretrain.yaml)
*(Tối ưu rực rỡ cho Server RTX 3090 24GB)*

```yaml
data:
  max_frames: 120       # Đúng theo bài báo
  mask_ratio: 0.9       # Motion-aware masking 90% (Khó nhất)

model:
  embed_dim: 384        # ViT-Base (vạm vỡ hơn paper)
  num_targets: 4        # Multiple target blocks

training:
  epochs: 100           # Người dùng chốt 100 Epochs cho nhanh
  batch_size: 128       # Cực đại hóa dung lượng 24GB
  lr: 0.002             # Linear scale x4 với Batch 128
```
