import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import os
import glob

# Tìm tất cả các file CSV wandb trong mục Downloads
downloads_dir = r"c:\Users\trung\Downloads"
csv_files = glob.glob(os.path.join(downloads_dir, "wandb_export_*.csv"))

# Sắp xếp theo thời gian tải về (cũ đến mới nhất)
csv_files.sort(key=os.path.getmtime)

# Không giới hạn 5 file nữa, quét toàn bộ thư mục Downloads
# csv_files = csv_files[-5:]

for idx, csv_path in enumerate(csv_files):
    print(f"\n[{idx+1}/{len(csv_files)}] Reading data from: {os.path.basename(csv_path)}")
    df = pd.read_csv(csv_path)

    # Lấy tên cột Accuracy chính (bỏ qua cột MIN, MAX)
    try:
        acc_col = [c for c in df.columns if 'test_acc1' in c and 'MIN' not in c and 'MAX' not in c][0]
    except IndexError:
        print("  -> Lỗi: Không tìm thấy cột 'test_acc1' trong file này, bỏ qua.")
        continue

    # Tự động lấy tên cấu hình (ví dụ: finetune_NTU120_XSub_bone_from_pretrain)
    raw_name = acc_col.split(' - ')[0]

    # Tiền xử lý để tạo Tên hiển thị (Title) đẹp mắt
    dataset_str = "NTU60 - XView" if "NTU60_XView" in raw_name else "NTU120 - XSub"
    
    if "bone" in raw_name.lower():
        stream_str = "Bone"
    elif "velocity" in raw_name.lower() or "velo" in raw_name.lower():
        stream_str = "Velocity"
    else:
        stream_str = "Joint"
        
    display_title = f"Finetune {dataset_str} - {stream_str}"

    # --- VẼ BIỂU ĐỒ ---
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))

    # Vẽ đường cong
    plt.plot(df['Step'], df[acc_col], color='#2a9d8f', linewidth=2.5, label=f'Test Accuracy')

    # Điểm cao nhất (Best Epoch)
    best_epoch = df[acc_col].idxmax()
    best_acc = df[acc_col].max()

    # Đánh dấu điểm cực đại bằng chấm đỏ và mũi tên chỉ vào
    plt.scatter(best_epoch, best_acc, color='#e63946', s=100, zorder=5)
    
    # Tính toán toạ độ đặt chữ chú thích để không bị văng ra ngoài
    x_text = max(0, best_epoch - 20)
    y_text = max(0, best_acc - 15)
    
    plt.annotate(f'Best: {best_acc:.2f}%\n(Epoch {best_epoch})', 
                 xy=(best_epoch, best_acc), 
                 xytext=(x_text, y_text),
                 arrowprops=dict(facecolor='#e63946', shrink=0.05, width=2, headwidth=8),
                 fontsize=12, fontweight='bold', color='#e63946',
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#e63946", lw=1.5))

    # Tùy chỉnh nhãn dán
    plt.title(f'Test Accuracy over Epochs\n({display_title})', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Epochs', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # Giới hạn trục toạ độ (tự động mở rộng theo dữ liệu thực tế)
    max_step = df['Step'].max()
    plt.xlim(0, max_step if pd.notna(max_step) else 100)
    plt.ylim(0, min(100, best_acc + 5))

    # Hiển thị chú thích
    plt.legend(loc='lower right', fontsize=12, frameon=True, shadow=True)

    plt.tight_layout()

    # Lưu ra file ảnh chất lượng cao 300 DPI với tên file tự động
    safe_stream_name = display_title.replace(" - ", "_").replace(" ", "_")
    output_path = rf"d:\sjepa-main\training_acc_{safe_stream_name}.png"
    plt.savefig(output_path, dpi=300)
    
    # Đóng biểu đồ hiện tại để giải phóng RAM và vẽ biểu đồ tiếp theo
    plt.close() 
    print(f"  -> Success! Saved to: {output_path}")

print("\nDa ve xong toan bo cac bieu do!")
