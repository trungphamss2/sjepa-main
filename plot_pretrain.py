import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def find_pretrain_csvs(downloads_dir=r"C:\Users\trung\Downloads"):
    csv_files = glob.glob(os.path.join(downloads_dir, "*.csv"))
    
    xsub_file = None
    xview_file = None
    
    for f in csv_files:
        try:
            df = pd.read_csv(f, nrows=5)
            cols = df.columns
            if any("pretrain_NTU120_XSub - epoch_loss" in c for c in cols):
                xsub_file = f
            elif any("pretrain_NTU120_XViewSafe - epoch_loss" in c for c in cols) or any("pretrain_NTU60_XView" in c for c in cols):
                xview_file = f
        except Exception:
            continue
            
    # Fallback to the exact filenames detected if auto-detection fails
    if not xsub_file:
        xsub_file = os.path.join(downloads_dir, "wandb_export_2026-06-11T01_02_09.349+07_00.csv")
    if not xview_file:
        xview_file = os.path.join(downloads_dir, "wandb_export_2026-06-11T01_01_50.098+07_00.csv")
        
    return xsub_file, xview_file

def main():
    xsub_path, xview_path = find_pretrain_csvs()
    
    print("Detected CSV files:")
    print(f"  NTU-120 XSub: {xsub_path}")
    print(f"  NTU-60 XView: {xview_path}")
    
    if not os.path.exists(xsub_path) or not os.path.exists(xview_path):
        print("[ERR] Could not find the pretrain CSV files in Downloads.")
        return
        
    # Read datasets
    df_xsub = pd.read_csv(xsub_path)
    df_xview = pd.read_csv(xview_path)
    
    # Calculate Epoch (since both have exactly 400 rows representing 400 epochs)
    df_xsub['Epoch'] = range(1, len(df_xsub) + 1)
    df_xview['Epoch'] = range(1, len(df_xview) + 1)
    
    # Get the exact loss column names
    xsub_loss_col = [c for c in df_xsub.columns if "epoch_loss" in c and "__" not in c][0]
    xview_loss_col = [c for c in df_xview.columns if "epoch_loss" in c and "__" not in c][0]
    
    # Set premium Seaborn style
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'axes.edgecolor': '#cccccc',
        'axes.linewidth': 1.2
    })
    
    # Colors
    color_xsub = '#4361ee'  # Royal Blue
    color_xview = '#f72585' # Neon Pink/Rose
    
    # ----------------------------------------------------
    # Plot 1: Combined Comparison Chart (Best for Slides!)
    # ----------------------------------------------------
    plt.figure(figsize=(10, 6), dpi=300)
    plt.plot(df_xsub['Epoch'], df_xsub[xsub_loss_col], color=color_xsub, linewidth=2.5, label='Pretrain NTU120 - XSub')
    plt.plot(df_xview['Epoch'], df_xview[xview_loss_col], color=color_xview, linewidth=2.5, label='Pretrain NTU60 - XView')
    
    # Add titles and labels
    plt.title('S-JEPA Pretraining Loss over Epochs', fontsize=16, fontweight='bold', pad=15, color='#2c3e50')
    plt.xlabel('Epochs', fontsize=12, fontweight='bold', labelpad=10, color='#2c3e50')
    plt.ylabel('Epoch Loss', fontsize=12, fontweight='bold', labelpad=10, color='#2c3e50')
    
    # Set ticks styling
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.xlim(0, 400)
    plt.ylim(0.5, 3.5)
    
    # Legend
    plt.legend(loc='upper right', fontsize=11, frameon=True, facecolor='white', edgecolor='#e0e0e0', shadow=True)
    
    plt.tight_layout()
    combined_path = r"d:\sjepa-main\pretrain_loss_comparison.png"
    plt.savefig(combined_path, dpi=300)
    plt.close()
    print(f"Saved combined plot to: {combined_path}")
    
    # ----------------------------------------------------
    # Plot 2: NTU120 XSub Individual Plot
    # ----------------------------------------------------
    plt.figure(figsize=(9, 5.5), dpi=300)
    plt.plot(df_xsub['Epoch'], df_xsub[xsub_loss_col], color=color_xsub, linewidth=2.5, label='Pretrain Loss')
    # Fill under curve for modern look
    plt.fill_between(df_xsub['Epoch'], df_xsub[xsub_loss_col], 0.5, color=color_xsub, alpha=0.08)
    
    plt.title('Pretraining Loss: NTU120 - XSub', fontsize=15, fontweight='bold', pad=15, color='#2c3e50')
    plt.xlabel('Epochs', fontsize=12, fontweight='bold', color='#2c3e50')
    plt.ylabel('Epoch Loss', fontsize=12, fontweight='bold', color='#2c3e50')
    plt.xlim(0, 400)
    plt.ylim(0.5, 3.5)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.legend(loc='upper right', fontsize=11, frameon=True)
    plt.tight_layout()
    
    xsub_path_out = r"d:\sjepa-main\pretrain_loss_ntu120_xsub.png"
    plt.savefig(xsub_path_out, dpi=300)
    plt.close()
    print(f"Saved NTU120 XSub plot to: {xsub_path_out}")
    
    # ----------------------------------------------------
    # Plot 3: NTU60 XView Individual Plot
    # ----------------------------------------------------
    plt.figure(figsize=(9, 5.5), dpi=300)
    plt.plot(df_xview['Epoch'], df_xview[xview_loss_col], color=color_xview, linewidth=2.5, label='Pretrain Loss')
    # Fill under curve for modern look
    plt.fill_between(df_xview['Epoch'], df_xview[xview_loss_col], 0.5, color=color_xview, alpha=0.08)
    
    plt.title('Pretraining Loss: NTU60 - XView', fontsize=15, fontweight='bold', pad=15, color='#2c3e50')
    plt.xlabel('Epochs', fontsize=12, fontweight='bold', color='#2c3e50')
    plt.ylabel('Epoch Loss', fontsize=12, fontweight='bold', color='#2c3e50')
    plt.xlim(0, 400)
    plt.ylim(0.5, 3.5)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.legend(loc='upper right', fontsize=11, frameon=True)
    plt.tight_layout()
    
    xview_path_out = r"d:\sjepa-main\pretrain_loss_ntu60_xview.png"
    plt.savefig(xview_path_out, dpi=300)
    plt.close()
    print(f"Saved NTU60 XView plot to: {xview_path_out}")
    
    print("\nAll pretrain plots generated successfully!")

if __name__ == "__main__":
    main()
