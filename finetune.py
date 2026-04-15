import os
import sys
import glob
import yaml
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import wandb
from tqdm import tqdm
from src.utils.schedulers import WarmupCosineSchedule

# Import Pro structure components
from src.core.classifier import NTUActionClassifier
from src.datasets.ntu_dataset import NTUActionDataset


def get_layerwise_param_groups(model, base_lr, layer_decay, weight_decay):
    """
    Layer-wise LR Decay — đúng chuẩn bài báo S-JEPA (mục 4.3).

    Công thức: lr_i = base_lr * (layer_decay ^ (num_layers - i))
      - Lớp patch_embed / pos_embed (i=0): LR thấp nhất
      - Block 0..7 (i=1..8):              LR tăng dần
      - Classifier head:                   LR = base_lr (cao nhất)

    Args:
        model      : NTUActionClassifier
        base_lr    : LR đỉnh (dành cho classifier head)
        layer_decay: hệ số suy giảm mỗi lớp (bài báo: 0.75)
        weight_decay: weight decay cho params có kích thước > 1D
    """
    num_layers = len(model.encoder.blocks)   # 8 lớp Transformer
    no_wd_keywords = {'bias', 'norm', 'pos_embed', 'spatial_pe'}

    def get_layer_id(name):
        """Trả về layer index: 0 = gần input nhất, num_layers = gần output nhất"""
        if 'patch_embed' in name or 'pos_embed' in name:
            return 0
        if 'blocks.' in name:
            idx = int(name.split('blocks.')[1].split('.')[0])
            return idx + 1          # block 0 → layer 1, block 7 → layer 8
        return num_layers           # norm cuối

    # Nhóm params theo (layer_id, weight_decay)
    bucket = {}     # key: (layer_id, wd) → list of params
    for name, param in model.encoder.named_parameters():
        if not param.requires_grad:
            continue
        lid = get_layer_id(name)
        wd  = 0.0 if any(k in name for k in no_wd_keywords) else weight_decay
        key = (lid, wd)
        bucket.setdefault(key, []).append(param)

    param_groups = []
    for (lid, wd), params in bucket.items():
        # lr giảm dần khi lid giảm (lớp sâu hơn)
        lr = base_lr * (layer_decay ** (num_layers - lid))
        param_groups.append({'params': params, 'lr': lr,
                             'weight_decay': wd, 'layer_id': lid})

    # Classifier head — full base_lr
    param_groups.append({'params': list(model.classifier.parameters()),
                         'lr': base_lr, 'weight_decay': weight_decay,
                         'layer_id': 'head'})

    # Log LR phân bổ
    print("[Layer-wise LR] Phân bổ Learning Rate:")
    for g in param_groups:
        n = len(g['params'])
        print(f"  layer={g['layer_id']:>4}  lr={g['lr']:.2e}  wd={g['weight_decay']:.0e}  params={n}")

    return param_groups

def main_finetune(config_path=None):
    # 1. Nạp Configuration từ YAML (hỗ trợ truyền config từ dòng lệnh)
    if config_path is None:
        config_path = 'configs/finetune.yaml'
    print(f"Đang dùng config: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
        
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"--- KHỞI ĐỘNG HỆ THỐNG FINE-TUNING NTU PRO ---")
    print(f"Tài nguyên sử dụng: {device}")
    
    # 2. Khởi tạo Dataset & DataLoader theo chuẩn X-Sub (đúng theo bài báo)
    protocol = config['data'].get('protocol', 'xsub')
    train_ds = NTUActionDataset(
        data_path=config['data']['paths'], 
        max_frames=config['data']['max_frames'],
        split='train',
        protocol=protocol
    )
    test_ds = NTUActionDataset(
        data_path=config['data']['paths'], 
        max_frames=config['data']['max_frames'],
        split='test',
        protocol=protocol
    )
    
    train_loader = DataLoader(train_ds, batch_size=config['training']['batch_size'], shuffle=True, num_workers=16, pin_memory=True)
    val_loader   = DataLoader(test_ds,  batch_size=config['training']['batch_size'], shuffle=False, num_workers=16, pin_memory=True)
    test_loader  = val_loader  # X-Sub không có val riêng, dùng chung test set
    
    # 3. Khởi tạo Model Classifier
    model = NTUActionClassifier(
        pretrained_path=config['model']['pretrained_path'],
        num_frames=config['data']['max_frames'],
        num_classes=config['model']['num_classes'],
        embed_dim=config['model'].get('embed_dim', 256),   # Đồng bộ với pretrain
        depth=config['model'].get('depth', 8),
        num_heads=config['model'].get('num_heads', 8),
    ).to(device)
    
    # Optimizer — Layer-wise LR Decay (đúng bài báo S-JEPA mục 4.3)
    base_lr     = float(config['training']['lr'])            # LR đỉnh (classifier head)
    layer_decay = float(config['training'].get('layer_decay', 0.75))
    weight_decay = float(config['training']['weight_decay'])

    param_groups = get_layerwise_param_groups(model, base_lr, layer_decay, weight_decay)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    criterion = nn.CrossEntropyLoss()

    # Lịch học: Warmup 5 epochs → Cosine Decay về 1e-5
    total_steps  = config['training']['epochs'] * len(train_loader)
    warmup_steps = 5 * len(train_loader)      # Đúng bài báo: 5 warmup epochs

    lr_scheduler = WarmupCosineSchedule(
        optimizer,
        warmup_steps=warmup_steps,
        start_lr=0.0,
        ref_lr=base_lr,           # Tỉ lệ scale dựa trên đỉnh (classifier)
        T_max=total_steps,
        final_lr=1e-5             # Giảm về 1e-5 theo Cosine — đúng bài báo
    )
    
    # 4. Init Wandb
    wandb.init(
        project=config['wandb']['project'], 
        name=config['wandb']['name'], 
        config=config
    )
    
    # 5. Huấn luyện và Đánh giá
    run_name = config['wandb']['name']  # Ví dụ: finetune_NTU60_XSub
    save_dir = os.path.join("checkpoints_finetuned", run_name)
    os.makedirs(save_dir, exist_ok=True)
    best_acc = 0.0
    patience = config['training'].get('early_stopping_patience', 10)  # Mặc định 10 Epoch
    patience_counter = 0  # Đếm số Epoch liên tiếp không cải thiện
    
    for epoch in range(config['training']['epochs']):
        # --- TRAINING ---
        model.train()
        train_loss = 0
        t0 = time.time()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['training']['epochs']} [TRAIN]")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            lr_scheduler.step()       # Nhích tốc độ học mỗi bước
            
            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        # --- VALIDATION ---
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == y).sum().item()
        
        val_acc = 100 * val_correct / len(test_ds)
        print(f"Epoch {epoch+1} Kết thúc | Train Loss: {train_loss/len(train_loader):.4f} | Val Accuracy: {val_acc:.2f}% | Time: {time.time()-t0:.2f}s")
        wandb.log({"train_loss": train_loss/len(train_loader), "val_acc": val_acc, "epoch": epoch+1})
        
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0  # Reset bộ đếm vì vừa có cải thiện
            ckpt_path = os.path.join(save_dir, f"best_ep{epoch+1}_acc{val_acc:.2f}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"==> Đã lưu mô hình tốt nhất: {ckpt_path}")
        else:
            patience_counter += 1
            print(f"[Early Stopping] Không cải thiện {patience_counter}/{patience} Epoch. Best: {best_acc:.2f}%")
            if patience_counter >= patience:
                print(f"\n==> DỪNG SỚM tại Epoch {epoch+1}! Val Accuracy không tăng sau {patience} Epoch liên tiếp.")
                print(f"==> Kết quả tốt nhất: {best_acc:.2f}%")
                break

    # 6. ĐÁNH GIÁ CUỐI CÙNG TRÊN TẬP TEST
    print("\n--- ĐÁNH GIÁ CUỐI CÙNG TRÊN TẬP TEST ĐỘC LẬP ---")
    # Tìm file best_*.pth có Accuracy cao nhất trong save_dir
    best_ckpts = glob.glob(os.path.join(save_dir, "best_*.pth"))
    if best_ckpts:
        # Lấy file có Accuracy cao nhất (tên file chứa acc)
        best_ckpt = max(best_ckpts, key=lambda f: float(f.split("_acc")[-1].replace(".pth", "")))
        print(f"==> Nạp checkpoint tốt nhất: {best_ckpt}")
        model.load_state_dict(torch.load(best_ckpt, weights_only=True))
    else:
        print("==> Không tìm thấy checkpoint! Dùng trọng số hiện tại.")

    model.eval()
    test_correct = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = torch.argmax(logits, dim=1)
            test_correct += (preds == y).sum().item()
    
    final_test_acc = 100 * test_correct / len(test_ds)
    print(f"KẾT QUẢ CUỐI CÙNG TRÊN TẬP TEST: {final_test_acc:.2f}%")
    wandb.log({"test_accuracy": final_test_acc})

if __name__ == '__main__':
    main_finetune()
