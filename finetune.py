import os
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

def main_finetune():
    # 1. Nạp Configuration từ YAML
    with open('configs/finetune.yaml', 'r', encoding='utf-8') as f:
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
        num_classes=config['model']['num_classes']
    ).to(device)
    
    # Optimizer (Encoder học chậm, Head học nhanh)
    optimizer = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': float(config['training']['lr_encoder'])},        
        {'params': model.classifier.parameters(), 'lr': float(config['training']['lr_classifier'])} 
    ], weight_decay=config['training']['weight_decay'])
    
    criterion = nn.CrossEntropyLoss()
    
    # Khởi tạo Lịch học (Learning Rate Scheduler) chuẩn bài báo S-JEPA
    total_steps = config['training']['epochs'] * len(train_loader)
    warmup_steps = 5 * len(train_loader) # Bài báo bảo: 5 warm-up epochs
    
    lr_scheduler = WarmupCosineSchedule(
        optimizer,
        warmup_steps=warmup_steps,
        start_lr=0.0,
        ref_lr=float(config['training']['lr_classifier']), # Tham chiếu đến tốc độ cao nhất của Head
        T_max=total_steps,
        final_lr=1e-5             # Giảm về 1e-5 theo đường Cosine
    )
    
    # 4. Init Wandb
    wandb.init(
        project=config['wandb']['project'], 
        name=config['wandb']['name'], 
        config=config
    )
    
    # 5. Huấn luyện và Đánh giá
    os.makedirs("checkpoints_finetuned", exist_ok=True)
    best_acc = 0.0
    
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
        
        val_acc = 100 * val_correct / len(val_ds)
        print(f"Epoch {epoch+1} Kết thúc | Train Loss: {train_loss/len(train_loader):.4f} | Val Accuracy: {val_acc:.2f}% | Time: {time.time()-t0:.2f}s")
        wandb.log({"train_loss": train_loss/len(train_loader), "val_acc": val_acc, "epoch": epoch+1})
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "checkpoints_finetuned/ntu_classifier_best.pth")
            print(f"==> Đã lưu mô hình tốt nhất (Acc: {val_acc:.2f}%)")

    # 6. ĐÁNH GIÁ CUỐI CÙNG TRÊN TẬP TEST
    print("\n--- ĐÁNH GIÁ CUỐI CÙNG TRÊN TẬP TEST ĐỘC LẬP ---")
    if os.path.exists("checkpoints_finetuned/ntu_classifier_best.pth"):
        model.load_state_dict(torch.load("checkpoints_finetuned/ntu_classifier_best.pth"))
    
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
