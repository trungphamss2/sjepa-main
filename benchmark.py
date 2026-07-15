import torch

from src.core.sjepa import sjepa_base
from src.core.classifier import NTUActionClassifier

try:
    from thop import profile, clever_format
except ImportError:
    print("Vui lòng cài đặt thop: pip install thop")
    exit(1)


# ─────────────────────────────────────────────────────────────
def benchmark_pretrain(device) -> dict:
    """Đo Params / FLOPs / Throughput cho giai đoạn Pre-training."""
    print("  [1/2] Đang đo Pre-training...", flush=True)

    model = sjepa_base(
        num_frames=120,
        skel_input_dim=75,
        embed_dim=256,
        depth=8,
        predictor_depth=5,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler()

    # ── Params ──
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # ── FLOPs (batch_size=1, chuẩn thop) ──
    N = 750
    x_s = torch.randn(1, 120, 75).to(device)
    x_t = torch.randn(1, 120, 75).to(device)
    ctx = torch.arange(0,  75).unsqueeze(0).to(device)
    tgt = torch.arange(75, N).unsqueeze(0).to(device)

    flops_str = "N/A"
    try:
        flops, _ = profile(model, inputs=(x_s, x_t, ctx, tgt), verbose=False)
        flops_str, _ = clever_format([flops, 0], "%.2f")
        flops_str = flops_str.strip()
    except Exception as e:
        flops_str = f"Err({e})"

    # ── Training Throughput ──
    # Batch vật lý = 64 / bước; Effective batch = 64 × 4 grad_accum = 256
    batch_size = 64
    x_s_b = torch.randn(batch_size, 120, 75).to(device)
    x_t_b = torch.randn(batch_size, 120, 75).to(device)
    ctx_b = torch.arange(0,  75).repeat(batch_size, 1).to(device)
    tgt_b = torch.arange(75, N).repeat(batch_size, 1).to(device)

    model.train()
    for _ in range(10):   # warm-up
        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            loss = model(x_s_b, x_t_b, ctx_b, tgt_b)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        model.update_teacher(m=0.999)

    num_iters = 100
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(num_iters):
        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            loss = model(x_s_b, x_t_b, ctx_b, tgt_b)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        model.update_teacher(m=0.999)
    end.record()
    torch.cuda.synchronize()

    ms  = start.elapsed_time(end)
    fps = (num_iters * batch_size) / (ms / 1000)

    return {
        "total_params":     total_params,
        "trainable_params": trainable_params,
        "flops":            flops_str,
        "fps":              fps,                   # samples/sec (AMP FP16)
        "fps_note":         f"Training, physical_batch={batch_size}, effective_batch={batch_size*4}",
    }


# ─────────────────────────────────────────────────────────────
def benchmark_finetune(device) -> dict:
    """Đo Params / FLOPs / FPS cho giai đoạn Fine-tuning (Inference)."""
    print("  [2/2] Đang đo Fine-tuning...", flush=True)

    model = NTUActionClassifier(
        num_frames=120,
        num_classes=60,
        embed_dim=256,
        depth=8,
        num_heads=8,
    ).to(device)
    model.eval()

    # ── Params ──
    total_params = sum(p.numel() for p in model.parameters())

    # ── FLOPs (batch_size=1) ──
    dummy = torch.randn(1, 2, 120, 75).to(device)
    flops_str = "N/A"
    try:
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        flops_str, _ = clever_format([flops, 0], "%.2f")
        flops_str = flops_str.strip()
    except Exception as e:
        flops_str = f"Err({e})"

    # ── Inference FPS (batch_size=1, để so sánh công bằng với các phương pháp khác) ──
    batch_size = 1
    inp = torch.randn(batch_size, 2, 120, 75).to(device)

    def measure_fps(use_amp):
        with torch.no_grad():
            for _ in range(30):   # warm-up
                if use_amp:
                    with torch.amp.autocast('cuda'): model(inp)
                else:
                    model(inp)
        num_iters = 200
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        with torch.no_grad():
            for _ in range(num_iters):
                if use_amp:
                    with torch.amp.autocast('cuda'): model(inp)
                else:
                    model(inp)
        e.record()
        torch.cuda.synchronize()
        return (num_iters * batch_size) / (s.elapsed_time(e) / 1000)

    fps_fp32 = measure_fps(use_amp=False)
    fps_fp16 = measure_fps(use_amp=True)

    return {
        "total_params": total_params,
        "flops":        flops_str,
        "fps_fp32":     fps_fp32,
        "fps_fp16":     fps_fp16,
        "fps_note":     f"Inference, batch_size={batch_size} (fair comparison)",
    }


# ─────────────────────────────────────────────────────────────
def benchmark_ensemble(device) -> dict:
    """Đo Params / FLOPs / FPS cho 3-stream Ensemble (Joint + Bone + Velocity).

    Mô phỏng đúng luồng inference thực tế:
    - Sequential: load từng model, forward, xóa → chỉ 1 model trên GPU tại 1 lúc
    - Parallel  : cả 3 model cùng trên GPU → latency thấp hơn nếu VRAM đủ
    """
    print("  [3/3] Đang đo 3-stream Ensemble...", flush=True)

    STREAMS = ['joint', 'bone', 'velocity']
    batch_size = 1
    inp = torch.randn(batch_size, 2, 120, 75).to(device)

    def make_model():
        m = NTUActionClassifier(
            num_frames=120, num_classes=60,
            embed_dim=256, depth=8, num_heads=8,
        ).to(device)
        m.eval()
        return m

    # ── Tổng Params (3 models) ──
    single_params = sum(p.numel() for p in make_model().parameters())
    total_params  = single_params * 3

    # ── Tổng FLOPs (3 forward passes, batch=1) ──
    try:
        from thop import profile, clever_format
        m_tmp = make_model()
        flops_single, _ = profile(m_tmp, inputs=(inp,), verbose=False)
        del m_tmp
        torch.cuda.empty_cache()
        total_flops = flops_single * 3
        flops_str, _ = clever_format([total_flops, 0], "%.2f")
        flops_str = flops_str.strip()
    except Exception as e:
        flops_str = f"Err({e})"

    # ── Sequential FPS: load từng model, forward, xóa ──
    # (Phản ánh đúng khi VRAM hạn chế)
    def measure_sequential_fps(use_amp, num_iters=200):
        # Warm-up
        for _ in range(10):
            for _ in STREAMS:
                m = make_model()
                with torch.no_grad():
                    if use_amp:
                        with torch.amp.autocast('cuda'): m(inp)
                    else:
                        m(inp)
                del m
            torch.cuda.empty_cache()

        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(num_iters):
            for _ in STREAMS:
                m = make_model()
                with torch.no_grad():
                    if use_amp:
                        with torch.amp.autocast('cuda'): m(inp)
                    else:
                        m(inp)
                del m
            torch.cuda.empty_cache()
        e.record()
        torch.cuda.synchronize()
        return (num_iters * batch_size) / (s.elapsed_time(e) / 1000)

    # ── Parallel FPS: cả 3 model cùng trên GPU ──
    # (Phản ánh khi VRAM đủ lớn — latency thấp nhất)
    def measure_parallel_fps(use_amp, num_iters=200):
        models = [make_model() for _ in STREAMS]
        # Warm-up
        for _ in range(10):
            with torch.no_grad():
                for m in models:
                    if use_amp:
                        with torch.amp.autocast('cuda'): m(inp)
                    else:
                        m(inp)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(num_iters):
            with torch.no_grad():
                for m in models:
                    if use_amp:
                        with torch.amp.autocast('cuda'): m(inp)
                    else:
                        m(inp)
        e.record()
        torch.cuda.synchronize()
        for m in models: del m
        torch.cuda.empty_cache()
        return (num_iters * batch_size) / (s.elapsed_time(e) / 1000)

    fps_seq_fp32  = measure_sequential_fps(use_amp=False)
    fps_seq_fp16  = measure_sequential_fps(use_amp=True)
    fps_par_fp32  = measure_parallel_fps(use_amp=False)
    fps_par_fp16  = measure_parallel_fps(use_amp=True)

    return {
        "single_params": single_params,
        "total_params":  total_params,
        "flops":         flops_str,
        "fps_seq_fp32":  fps_seq_fp32,
        "fps_seq_fp16":  fps_seq_fp16,
        "fps_par_fp32":  fps_par_fp32,
        "fps_par_fp16":  fps_par_fp16,
    }


# ─────────────────────────────────────────────────────────────
def print_summary(r1: dict, r2: dict, r3: dict):
    """In bảng tổng hợp kết quả Params / FLOPs / FPS."""
    W = 78
    DIV = "─" * W

    def row(label, v1, v2, v3):
        print(f"  {label:<24} {v1:>16}  {v2:>16}  {v3:>16}")

    print("\n" + "=" * W)
    print("  S-JEPA BENCHMARK SUMMARY")
    print("=" * W)
    print(f"  {'Metric':<24} {'Pre-training':>16}  {'Fine-tune (1 luồng)':>16}  {'Ensemble (3 luồng)':>16}")
    print(DIV)

    # Params
    pt_total  = f"{r1['total_params']     / 1e6:.2f} M"
    pt_train  = f"({r1['trainable_params']/ 1e6:.2f} M trainable)"
    ft_total  = f"{r2['total_params']     / 1e6:.2f} M"
    ens_total = f"{r3['total_params']     / 1e6:.2f} M (3×{r3['single_params']/1e6:.2f}M)"
    row("Total Params", pt_total, ft_total, ens_total)
    print(f"  {'':24} {pt_train:>16}")
    print(DIV)

    # FLOPs
    row("GFLOPs (batch=1)", r1["flops"], r2["flops"], r3["flops"])
    print(DIV)

    # FPS — Finetune single stream
    row("FPS FP32 (single)",
        "— (train/AMP)",
        f"{r2['fps_fp32']:.0f} samp/s",
        "—")
    row("FPS FP16 (single)",
        f"{r1['fps']:.0f} samp/s",
        f"{r2['fps_fp16']:.0f} samp/s",
        "—")
    print(DIV)

    # FPS — Ensemble
    row("FPS FP32 Sequential", "—", "—", f"{r3['fps_seq_fp32']:.0f} samp/s")
    row("FPS FP16 Sequential", "—", "—", f"{r3['fps_seq_fp16']:.0f} samp/s")
    row("FPS FP32 Parallel",   "—", "—", f"{r3['fps_par_fp32']:.0f} samp/s")
    row("FPS FP16 Parallel",   "—", "—", f"{r3['fps_par_fp16']:.0f} samp/s")
    print(DIV)
    print(f"  Sequential = load từng model (VRAM tiết kiệm)")
    print(f"  Parallel   = cả 3 model cùng GPU (VRAM đủ)")
    print("=" * W + "\n")


# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"=== S-JEPA BENCHMARK  |  device: {dev} ===\n")

    r1 = benchmark_pretrain(dev)
    torch.cuda.empty_cache()
    r2 = benchmark_finetune(dev)
    torch.cuda.empty_cache()
    r3 = benchmark_ensemble(dev)

    print_summary(r1, r2, r3)
