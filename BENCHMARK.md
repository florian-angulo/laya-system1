# Reproducible GPU Benchmark Protocol (ONNX Runtime CUDA vs. PyTorch `bf16` SDPA)

This guide documents the hardware hygiene and execution steps required to obtain
low-variance, publication-grade latency (`p50` / `p95`), peak VRAM, and LBFGS
calibration (`ECE`) measurements on a consumer CUDA GPU (e.g., 8 GB laptop GPU).

---

## 1. Pre-Flight Hardware Hygiene

To prevent thermal throttling, clock drift, and allocator contention from skewing
the comparison between ONNX Runtime and PyTorch:

1. **AC Power & Fixed Power Profile:** Connect the laptop to AC power and select
   a fixed performance/turbo thermal profile (avoid battery or silent/eco modes
   that cap GPU TGP mid-run).
2. **Idle Dedicated GPU:** Ensure no other CUDA workload (local LLM server,
   background inference daemon, GPU container, or 3D application) is active.
   Verify with:
   ```bash
   nvidia-smi --query-gpu=pstate,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,utilization.gpu --format=csv
   nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
   ```
   Target before starting: `memory.used <= 100 MiB`, `utilization.gpu == 0 %`,
   `temperature.gpu <= 55 C`.
3. **WSL2 CUDA Health Check (Windows + WSL2 hosts only):**
   After sleep/resume cycles, `/dev/dxg` inside WSL2 can lose NVML/CUDA handles
   (`Failed to initialize NVML`). Verify inside WSL2:
   ```bash
   nvidia-smi -L
   python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'"
   ```
   If NVML fails, restart only the WSL2 VM from PowerShell (`wsl --shutdown`, wait
   5 seconds, then reopen WSL2). A full host reboot is only required if NVML still
   fails after `wsl --shutdown`.

---

## 2. Running the Benchmark

### A. Full CUDA Benchmark (Encoder Checkpoint + ONNX Export)

```bash
uv run --extra benchmark python scripts/benchmark_inference.py \
  --model-dir /path/to/encoder-checkpoint \
  --onnx-path /path/to/model.onnx \
  --device cuda \
  --batch-size 1 \
  --seq-lengths 128 256 512 1024 2048 \
  --warmup 30 \
  --runs 100 \
  --output results/local_benchmark_cuda.json
```

### B. Synthetic Backbone Benchmark (Zero External Weights)

```bash
uv run --extra benchmark python scripts/benchmark_inference.py \
  --synthetic-backbone \
  --device cuda \
  --batch-size 1 \
  --seq-lengths 128 256 512 1024 2048 \
  --warmup 30 \
  --runs 100 \
  --output results/local_benchmark_synthetic_cuda.json
```

### C. Calibration-Only Evaluation (`cal` -> `test` Group-Disjoint Split)

```bash
uv run --extra dev python scripts/benchmark_inference.py \
  --calibration-only \
  --logits-npz /path/to/router_logits.npz \
  --output results/local_calibration_lbfgs.json
```

---

## 3. Validity Checks on the Output

Before citing numbers in a manuscript:

- **Clock Stability:** Re-run `nvidia-smi` immediately after the benchmark and
  verify that GPU temperature stayed below thermal throttling (< 85 C) and that
  `p95_ms / p50_ms` remains tight (`< 1.15` in compute-bound regimes at
  `L >= 1024`, and typically `1.16–1.50` on short kernel-launch-bound sequences
  at `L <= 512`).
- **Numerical Parity:** Check `max_abs_diff_vs_torch` in the JSON report to
  confirm that the ONNX graph matches the PyTorch reference within `bf16`/`fp32`
  tolerance.
- **Calibration Integrity:** Verify `lbfgs_converged == true`, identical
  classification accuracy before and after scaling, and `after.ece < before.ece`.
- **Reproducibility:** Run the benchmark 3 times (cooling down 30 s between runs)
  and report the median `p50`/`p95` across runs.
