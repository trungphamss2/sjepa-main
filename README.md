# S-JEPA: Skeleton-Joint Embedding Predictive Architecture

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![ECCV 2024](https://img.shields.io/badge/ECCV-2024-green.svg)](https://eccv.thecvf.com/)

This repository is a PyTorch re-implementation of **S-JEPA (Skeleton-Joint Embedding Predictive Architecture)**, matching the specifications of the **ECCV 2024** paper on self-supervised action recognition from 3D skeleton sequences.

S-JEPA learns robust spatial-temporal representations from unlabeled human skeleton data by predicting missing joint dynamics (target patches) from visible contexts using a **Vision Transformer (ViT)** encoder-predictor pipeline and **Motion-Aware Masking**. It is evaluated on the standard **NTU RGB+D 60** and **NTU RGB+D 120** benchmarks.

---

## 📖 Architecture & Key Specifications

Our implementation matches the core specifications of the S-JEPA paper:

| Component | Specification | Description |
| :--- | :---: | :--- |
| **Encoder Architecture** | `L_e = 8`, `C_e = 256`, `heads = 8` | Pure Vision Transformer (ViT) for processing visible skeleton tokens. |
| **Predictor Architecture** | `L_p = 5`, `C_p = 256` | ViT Predictor mapping context features to target regions. |
| **Spatial Positional Encoding** | Learned `[25, 256]` | Separate learnable embedding for preserving anatomical structure. |
| **Temporal Positional Encoding** | 1D Sinusoidal / Fixed | Preserves sequence order across temporal segments. |
| **Teacher Weights EMA ($\lambda$)**| `0.9999` $\rightarrow$ `1.0` | Cosine scheduled Exponential Moving Average for updating the Teacher network. |
| **Batch Centering ($\beta$)** | `0.9` | Dynamic centering of Teacher features to prevent representation collapse (DINO-style). |
| **Predictive Loss Temperatures** | $\tau_s = 0.1$, $\tau_t = 0.06$ | Temperatures for Student log-softmax and Teacher target softmax. |
| **Masking Strategy** | Motion-Aware ($r = 0.9$) | Dynamic masking favoring the preservation of high-velocity active joints. |
| **Optimizer** | AdamW | Peak LR $1.0\times 10^{-3}$ $\rightarrow$ Final LR $5.0\times 10^{-4}$ (Cosine decay). |

---

## 📂 Project Organization

```
sjepa-main/
├── _external_MAMP/               # Comparison repository codebase (MAMP framework)
├── configs/                      # YAML configurations for pre-training and fine-tuning
│   ├── pretrain_ntu60_*.yaml     # NTU-60 pre-training configurations
│   ├── finetune_ntu120_*.yaml    # NTU-120 fine-tuning configurations
│   └── ...
├── DATA/                         # Raw skeleton datasets and preprocessed .npy files
├── docs/                         # Developer technical documentation (e.g., LUONG_HOAT_DONG.md)
├── src/                          # Main S-JEPA codebase
│   ├── core/
│   │   ├── sjepa.py              # Main S-JEPA model wrapper (Student-Teacher setup)
│   │   ├── vision_transformer.py # ViT backbone for Encoder and Predictor
│   │   └── classifier.py         # Downstream classifier model wrapper
│   ├── components/
│   │   ├── masks/
│   │   │   └── utils.py          # Motion-aware and block masking utilities
│   │   └── predictor.py          # S-JEPA Transformer Predictor network
│   ├── datasets/
│   │   ├── ntu_dataset.py        # Dataset dataloaders for pre-training and evaluation
│   │   ├── transforms.py         # Geometric augmentations (rotations, shear)
│   │   └── preprocess_ntu.py     # Multithreaded raw data preprocessing (.skeleton -> .npy)
│   └── utils/
│       ├── modules.py            # Custom Transformer Blocks (MHSA & MLP)
│       ├── patch_embed.py        # Spatial-temporal patch embedding layer
│       ├── pos_embs.py           # 1D/2D fixed sinusoidal positional encodings
│       ├── schedulers.py         # Cosine learning rate and weight decay schedulers
│       └── tensors.py            # Tensor helper functions (truncation normal initialization)
├── main.py                       # Global entrypoint script (preprocess, pretrain, finetune)
├── train.py                      # Pre-training loop implementation
├── finetune.py                   # Fine-tuning loop implementation
├── benchmark.py                  # Model profiling and benchmarking utility script
├── ensemble_eval.py              # Multi-stream late fusion evaluation (Joint, Bone, Velocity)
├── find_best_weights.py          # Grid search weight optimization tool for ensembles
├── plot_wandb.py                 # Downstream evaluation accuracy curves generator
├── plot_pretrain.py              # Self-supervised pre-training loss curves generator
└── requirements.txt              # Required python dependencies
```

---

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/sjepa-main.git
   cd sjepa-main
   ```

2. **Set up environment:**
   We recommend using `conda` for python dependency management:
   ```bash
   conda create -n sjepa python=3.10 -y
   conda activate sjepa
   pip install -r requirements.txt
   ```

---

## ⚙️ Data Preparation & Preprocessing

The preprocessing pipeline cleans and standardizes the NTU RGB+D 3D skeleton datasets (removes noise, aligns the origin to the SpineBase joint, and filters out system-missing skeletons).

Run the preprocessing script (run once):
```bash
python main.py --mode preprocess
```
*Outputs are saved as `.npy` arrays under `DATA/nturgb+d_skeletons` and `DATA/nturgb+d120_skeletons`.*

---

## 🧠 Step 1: Self-Supervised Pre-Training

To prevent data leakage, pre-training is performed strictly on the **training split** of each evaluation protocol. Run the pre-training command with the appropriate config:

```bash
# NTU-60 Protocols
python main.py --mode pretrain --config configs/pretrain_ntu60_xsub.yaml
python main.py --mode pretrain --config configs/pretrain_ntu60_xview.yaml

# NTU-120 Protocols
python main.py --mode pretrain --config configs/pretrain_ntu120_xsub.yaml
python main.py --mode pretrain --config configs/pretrain_ntu120_xset.yaml
```
*Checkpoints will be saved dynamically to `checkpoints/pretrain_ntu{60,120}_x{sub,view,set}/`.*

---

## 🎯 Step 2: Fine-Tuning (Downstream Evaluation)

Fine-tune the pretrained backbone for action classification:

```bash
# Fine-tune Joint Modality
python main.py --mode finetune --config configs/finetune_ntu60_xsub.yaml
python main.py --mode finetune --config configs/finetune_ntu60_xview.yaml
python main.py --mode finetune --config configs/finetune_ntu120_xsub.yaml
python main.py --mode finetune --config configs/finetune_ntu120_xset.yaml
```

---

## 📊 Multi-Stream Ensemble & Optimization

For state-of-the-art results, we support combining probability estimates from multiple modalities: **Joint ($J$)**, **Bone ($B$)**, and **Velocity ($V$)**.

### 1. Perform Grid Search for Optimal Ensemble Weights
Run the grid search script to scan combinations of $\alpha$ (Joint), $\beta$ (Bone), and $\gamma$ (Velocity) in range `[0.0, 2.0]` with step `0.1`. The search automatically normalizes weights and targets the highest Acc@1:
```bash
# For NTU-120 X-Sub
python find_best_weights.py --ntu120_xsub

# For NTU-60 X-View
python find_best_weights.py
```

### 2. Run Ensemble Evaluation with Found Weights
Inject the discovered optimal weight values into `ensemble_eval.py` to evaluate accuracy and plot the confusion matrix:
```bash
python ensemble_eval.py --ntu120_xsub --alpha 1.0 --beta 0.8 --gamma 0.5 --plot
```

---

## 📈 Benchmarks & Results

### 1. Our Experimental Results (Single Stream vs. Ensemble)

| Stream / Modality | NTU-120 Cross-Subject (X-Sub) | NTU-60 Cross-View (X-View) |
| :--- | :---: | :---: |
| **Joint (J)** | 73.73% | 89.52% |
| **Bone (B)** | 71.72% | 88.80% |
| **Velocity (V)** | 65.81% | 84.70% |
| **Ensemble (J + B + V)** | **78.30%** | **92.94%** |

### 2. Comparison with Paper SOTA (400 Ep Pretrain / 100 Ep Finetune)

| Benchmark Dataset & Protocol | SOTA (Original S-JEPA Paper) | Our Re-implementation (Ensemble) | Performance Gap |
| :--- | :---: | :---: | :---: |
| **NTU RGB+D 60 - Cross-View (X-View)** | 94.50% | **92.94%** | -1.56% |
| **NTU RGB+D 120 - Cross-Subject (X-Sub)** | 84.60% | **78.30%** | -6.30% |

### Implementation Differences from Original Paper

To match the constraints of single-GPU workstations, we adapted training hyperparameters:
* **Epochs:** Pre-trained for `400 epochs` (compared to the paper's `1200 epochs`).
* **Compute:** Evaluated on a single local GPU workstation (compared to `8× Nvidia A100` cluster).
* **Modalities:** Fully supports single-modality evaluations and late fusion ensemble modeling.

---

## 📄 License
This repository is released under the [MIT License](LICENSE).
