import os
import yaml
import time
import glob
import torch
from torch.cuda.amp import GradScaler, autocast  # [AMP] Mixed Precision
from torch.utils.data import DataLoader
import wandb
from tqdm import tqdm

# Import Pro structure components
from src.core.sjepa import sjepa_base
from src.datasets.ntu_dataset import SJEPA_UnsupervisedDataset
from src.utils.schedulers import WarmupCosineSchedule, CosineWDSchedule

def main(config_path=None):
    # 1. Nạp Configuration từ YAML
    if config_path is None:
        config_path = 'configs/pretrain.yaml'
    print(f"Đang dùng config: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"--- KHỞI ĐỘNG HỆ THỐNG HUẤN LUYỆN S-JEPA PRO ---")
    print(f"Tài nguyên sử dụng: {device}")
    
    # 2. Khởi tạo Dataset & DataLoader
    dataset = SJEPA_UnsupervisedDataset(
        data_path=config['data']['paths'],
        max_frames=config['data']['max_frames'],
        mask_ratio=config['data'].get('mask_ratio', 0.9),
        protocol=config['data'].get('protocol', None),      # Lọc theo protocol nếu có
        num_classes=config['data'].get('num_classes', None) # Giới hạn NTU-60 hoặc NTU-120
    )
    # Tối ưu hóa: num_workers=4 (Windows ổn định hơn với 4 thay vì 8)
    dataloader = DataLoader(
        dataset, 
        batch_size=config['training']['batch_size'], 
        shuffle=True, 
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )
    
    # 3. Khởi tạo Model S-JEPA (đọc kiến trúc từ config)
    model = sjepa_base(
        num_frames=config['data']['max_frames'],
        skel_input_dim=config['model']['input_dim'],
        temp_s=config['model']['temp_s'],
        temp_t=config['model']['temp_t'],
        # Kiến trúc từ YAML (default = đúng bài báo nếu không có config)
        embed_dim=config['model'].get('embed_dim', 256),   # C_e = 256
        depth=config['model'].get('depth', 8),             # L_e = 8
        num_heads=config['model'].get('num_heads', 8),
    ).to(device)
    
    # Optimizer (Sử dụng cấu hình từ YAML)
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=float(config['training']['lr']), 
        weight_decay=config['training']['weight_decay']
    )
    
    total_steps = config['training']['epochs'] * len(dataloader)
    warmup_steps = config['training']['warmup_epochs'] * len(dataloader)

    # LR Scheduler: Linear Warmup + Cosine Decay
    lr_scheduler = WarmupCosineSchedule(
        optimizer,
        warmup_steps=warmup_steps,
        start_lr=1e-6,
        ref_lr=float(config['training']['lr']),
        T_max=total_steps
    )

    # [FIX #2] WD Scheduler: Weight Decay tăng từ 0.04 → 0.4 theo Cosine (đúng theo bài báo)
    wd_scheduler = CosineWDSchedule(
        optimizer,
        ref_wd=config['training']['weight_decay'],
        T_max=total_steps,
        final_wd=config['training'].get('weight_decay_final', 0.4)
    )

    # [FIX #3] Gradient Clipping threshold
    grad_clip = config['training'].get('grad_clip', 0.3)
    
    # 4. Init Wandb 
    wandb.init(
        project=config['wandb']['project'], 
        name=config['wandb']['name'], 
        config=config
    )
    
    # [AMP] Khởi tạo GradScaler — giữ gradient ổn định khi dùng float16
    scaler = GradScaler()

    # 5. Vòng lặp Huấn luyện (Main Loop)
    os.makedirs(config['training']['checkpoint_dir'], exist_ok=True)
    m_base, m_final = 0.9999, 1.0  # Teacher Momentum — đúng bài báo: λ từ 0.9999 → 1.0
    start_epoch = 0
    
    # [MỚI] LOGIC RESUME: Tự động tìm checkpoint gần nhất
    if config.get('training_options', {}).get('resume', False):
        checkpoints = glob.glob(os.path.join(config['training']['checkpoint_dir'], "sjepa_pro_ep*.pth"))
        if checkpoints:
            latest_ckpt = max(checkpoints, key=os.path.getctime)
            print(f"==> RESUME: Phát hiện checkpoint cũ tại {latest_ckpt}")
            try:
                # Tìm số epoch từ tên file (ví dụ: sjepa_pro_ep2.pth -> 2)
                epoch_num = int(os.path.basename(latest_ckpt).split('ep')[-1].split('.pth')[0])
                state_dict = torch.load(latest_ckpt, map_location=device)
                model.student_encoder.load_state_dict(state_dict)
                model.teacher_encoder.load_state_dict(state_dict) # Thầy giáo cũng nạp từ đây để sync
                start_epoch = epoch_num
                print(f"==> Nạp thành công! Sẽ bắt đầu chạy tiếp từ Epoch {start_epoch + 1}")
            except Exception as e:
                print(f"BỎ QUA RESUME: Lỗi nạp checkpoint: {e}")

    for epoch in range(start_epoch, config['training']['epochs']):
        model.train()
        dataset.set_epoch(epoch)
        epoch_loss = 0
        t0 = time.time()
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config['training']['epochs']}")
        for batch_idx, (x_student, x_teacher, ctx_idx, tgt_idx) in enumerate(pbar):
            x_student, x_teacher = x_student.to(device), x_teacher.to(device)
            ctx_idx, tgt_idx = ctx_idx.to(device), tgt_idx.to(device)
            
            # Update LR và WD Schedulers
            curr_lr = lr_scheduler.step()
            curr_wd = wd_scheduler.step()  # [FIX #2]

            # Update Teacher Momentum (EMA)
            progress = (epoch * len(dataloader) + batch_idx) / (config['training']['epochs'] * len(dataloader))
            curr_m = m_base + progress * (m_final - m_base)

            optimizer.zero_grad()

            # [FIX #4] Multiple Target Blocks + [AMP] autocast
            num_targets = config['model'].get('num_targets', 4)
            B, N_tgt = tgt_idx.shape
            chunk = N_tgt // num_targets
            total_loss = 0.0
            with autocast():  # [AMP] Forward pass dùng float16
                for t_i in range(num_targets):
                    sub_tgt = tgt_idx[:, t_i * chunk : (t_i + 1) * chunk]
                    total_loss = total_loss + model(x_student, x_teacher, [ctx_idx], [sub_tgt])
                loss = total_loss / num_targets

            scaler.scale(loss).backward()            # [AMP] Scale gradient
            scaler.unscale_(optimizer)               # [AMP] Unscale trước khi clip
            # [FIX #3] Gradient Clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)                   # [AMP] Update weights
            scaler.update()                          # [AMP] Cập nhật scale factor

            model.update_teacher(m=curr_m)
            
            epoch_loss += loss.item()
            # [MỚI] Theo dõi VRAM
            vram_used = torch.cuda.memory_allocated(device) / (1024**3) # Đổi sang GB
            
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{curr_lr:.2e}", "vram": f"{vram_used:.2f}GB"})
            
            if batch_idx % 10 == 0:
                wandb.log({
                    "iter_loss": loss.item(),
                    "lr": curr_lr,
                    "weight_decay": curr_wd,
                    "momentum": curr_m,
                    "vram_gb": vram_used
                })

        avg_loss = epoch_loss / len(dataloader)
        print(f"Kết thúc Epoch {epoch+1} | Loss: {avg_loss:.4f} | Time: {time.time()-t0:.2f}s")
        wandb.log({"epoch_loss": avg_loss, "epoch": epoch+1})
        
        if (epoch + 1) % config['training']['save_every'] == 0:
            save_path = os.path.join(config['training']['checkpoint_dir'], f"sjepa_pro_ep{epoch+1}.pth")
            torch.save(model.student_encoder.state_dict(), save_path)
            print(f"==> Đã lưu checkpoint: {save_path}")

if __name__ == '__main__':
    main()
