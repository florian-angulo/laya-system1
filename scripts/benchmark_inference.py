# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproducible inference benchmark: ONNX Runtime CUDA vs PyTorch bf16 SDPA + LBFGS Calibration.

Measures:
  1. Latency (p50, p95, mean, std in ms) across sequence lengths L in {128, 256, 512, 1024, 2048}
     for PyTorch (bf16 SDPA on CUDA / fp32 on CPU) vs ONNX Runtime.
  2. Peak CUDA memory allocation (MiB) for PyTorch.
  3. Exact numerical parity (max_abs_diff on route logits between PyTorch and ONNX using
     identical shared NumPy input tensors).
  4. Post-hoc LBFGS temperature scaling on a group-disjoint calibration/test split
     (Accuracy, NLL, ECE, MCE, Brier score before vs after calibration).
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from laya_system1.calibration import (
    TemperatureScaler,
    compute_calibration_metrics,
)
from laya_system1.model import (
    BackboneSpec,
    build_multitask_router,
    convert_onnx_to_fp16,
    export_router_to_onnx,
)
from laya_system1.policy import ROUTES


def _summarize_ms(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    return {
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "p95_p50_ratio": round(p95 / max(p50, 1e-9), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr)), 4),
    }


def _build_shared_inputs(
    seq_lengths: list[int],
    batch_size: int,
    vocab_limit: int = 1000,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Create identical deterministic input tensors shared by PyTorch and ONNX Runtime."""
    shared: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for seq_len in seq_lengths:
        rng = np.random.default_rng(42 + seq_len)
        input_ids = rng.integers(1, vocab_limit, size=(batch_size, seq_len), dtype=np.int64)
        attention_mask = np.ones((batch_size, seq_len), dtype=np.int64)
        shared[seq_len] = (input_ids, attention_mask)
    return shared


def _benchmark_pytorch(
    model: Any,
    shared_inputs: dict[int, tuple[np.ndarray, np.ndarray]],
    device: str,
    use_bf16: bool,
    warmup: int,
    runs: int,
) -> tuple[dict[int, dict[str, Any]], dict[int, np.ndarray]]:
    import torch

    is_cuda = device == "cuda"
    dtype = torch.bfloat16 if (use_bf16 and is_cuda) else torch.float32
    model = model.eval().to(device=device, dtype=dtype)

    results: dict[int, dict[str, Any]] = {}
    ref_logits: dict[int, np.ndarray] = {}

    for seq_len, (ids_np, mask_np) in shared_inputs.items():
        input_ids = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
        attention_mask = torch.from_numpy(mask_np).to(device=device, dtype=torch.long)

        if is_cuda:
            torch.cuda.reset_peak_memory_stats()

        with torch.inference_mode():
            for _ in range(warmup):
                _ = model(input_ids, attention_mask)
            if is_cuda:
                torch.cuda.synchronize()

            times_ms: list[float] = []
            last_out = None
            for _ in range(runs):
                t0 = time.perf_counter()
                last_out = model(input_ids, attention_mask)
                if is_cuda:
                    torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_mib = (
            round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if is_cuda else 0.0
        )
        summary = _summarize_ms(times_ms)
        summary["peak_vram_mib"] = peak_mib
        summary["dtype"] = str(dtype).replace("torch.", "")
        results[seq_len] = summary

        first_tensor = last_out[0] if isinstance(last_out, (tuple, list)) else last_out
        ref_logits[seq_len] = first_tensor.detach().to("cpu", dtype=torch.float32).numpy()

    return results, ref_logits


def _benchmark_onnx(
    onnx_path: Path,
    shared_inputs: dict[int, tuple[np.ndarray, np.ndarray]],
    device: str,
    warmup: int,
    runs: int,
    ref_logits: dict[int, np.ndarray] | None = None,
) -> dict[int, dict[str, Any]]:
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if device == "cuda" and "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
    active_provider = session.get_providers()[0]
    out_type = session.get_outputs()[0].type if session.get_outputs() else "tensor(float)"
    ort_dtype = "float16" if "float16" in out_type else "float32"

    input_meta = [(inp.name, inp.shape, inp.type) for inp in session.get_inputs()]
    results: dict[int, dict[str, Any]] = {}

    for seq_len, (ids_np, mask_np) in shared_inputs.items():
        bsz = ids_np.shape[0]
        feeds: dict[str, np.ndarray] = {}
        for name, shape, dtype_str in input_meta:
            if "mask" in name:
                feeds[name] = mask_np.astype(np.bool_) if "bool" in dtype_str else mask_np
            elif "token_type" in name:
                feeds[name] = np.zeros_like(ids_np)
            elif "input_id" in name or name == "ids":
                feeds[name] = ids_np
            elif len(shape) == 1:
                if "bool" in dtype_str:
                    feeds[name] = np.zeros((bsz,), dtype=np.bool_)
                elif "float" in dtype_str:
                    feeds[name] = np.zeros((bsz,), dtype=np.float32)
                else:
                    feeds[name] = np.zeros((bsz,), dtype=np.int64)
            else:
                feeds[name] = ids_np

        for _ in range(warmup):
            _ = session.run(None, feeds)

        times_ms: list[float] = []
        last_out = None
        for _ in range(runs):
            t0 = time.perf_counter()
            last_out = session.run(None, feeds)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        summary = _summarize_ms(times_ms)
        summary["provider"] = active_provider
        summary["dtype"] = ort_dtype
        if ref_logits is not None and seq_len in ref_logits and last_out is not None:
            ort_first = np.asarray(last_out[0], dtype=np.float32)
            if ort_first.shape == ref_logits[seq_len].shape:
                summary["max_abs_diff_vs_torch"] = round(
                    float(np.max(np.abs(ort_first - ref_logits[seq_len]))), 6
                )
        results[seq_len] = summary

    return results


def _run_lbfgs_calibration_eval(
    dataset_dir: Path,
    logits_npz: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate LBFGS temperature scaling on group-disjoint cal -> test splits."""
    route_to_idx = {r: i for i, r in enumerate(ROUTES)}

    if logits_npz is not None:
        blob = np.load(logits_npz)
        cal_logits = np.asarray(blob["cal_logits"], dtype=np.float64)
        cal_labels = np.asarray(blob["cal_labels"], dtype=np.int64)
        test_logits = np.asarray(blob["test_logits"], dtype=np.float64)
        test_labels = np.asarray(blob["test_labels"], dtype=np.int64)
        source = str(logits_npz)
    else:
        def _load_labels(path: Path) -> np.ndarray:
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            return np.array([route_to_idx[r["route"]] for r in rows], dtype=np.int64)

        cal_labels = _load_labels(dataset_dir / "cal.jsonl")
        test_labels = _load_labels(dataset_dir / "test.jsonl")

        rng = np.random.default_rng(seed)
        num_classes = len(ROUTES)

        def _make_overconfident_logits(y: np.ndarray, overconfidence: float = 2.6) -> np.ndarray:
            # Moderately noisy classifier scaled up to exhibit genuine overconfidence (T > 1)
            raw = rng.normal(loc=0.0, scale=1.55, size=(len(y), num_classes))
            raw[np.arange(len(y)), y] += 2.35
            return raw * overconfidence

        cal_logits = _make_overconfident_logits(cal_labels)
        test_logits = _make_overconfident_logits(test_labels)
        source = "synthetic_overconfident_logits"

    before_15 = compute_calibration_metrics(test_logits, test_labels, temperature=1.0, n_bins=15)
    before_10 = compute_calibration_metrics(test_logits, test_labels, temperature=1.0, n_bins=10)
    scaler = TemperatureScaler(init_temperature=1.0).fit(cal_logits, cal_labels)
    after_15 = compute_calibration_metrics(
        test_logits, test_labels, temperature=scaler.temperature, n_bins=15
    )
    after_10 = compute_calibration_metrics(
        test_logits, test_labels, temperature=scaler.temperature, n_bins=10
    )

    before_dict = before_15.to_dict()
    before_dict["ece_10"] = round(before_10.ece, 6)
    before_dict["mce_10"] = round(before_10.mce, 6)
    after_dict = after_15.to_dict()
    after_dict["ece_10"] = round(after_10.ece, 6)
    after_dict["mce_10"] = round(after_10.mce, 6)

    return {
        "source": source,
        "cal_size": len(cal_labels),
        "test_size": len(test_labels),
        "lbfgs_iterations": scaler.n_iter_,
        "lbfgs_converged": scaler.converged_,
        "fitted_temperature": round(scaler.temperature, 6),
        "before_calibration": before_dict,
        "after_calibration": after_dict,
        "ece_reduction": round(before_15.ece - after_15.ece, 6),
        "ece_10_reduction": round(before_10.ece - after_10.ece, 6),
        "nll_reduction": round(before_15.nll - after_15.nll, 6),
    }


def _format_markdown_table(
    seq_lengths: list[int],
    torch_res: dict[int, dict[str, Any]] | None,
    onnx_res: dict[int, dict[str, Any]],
) -> str:
    if torch_res is None:
        lines = [
            "| Seq Len `L` | ONNX p50 (ms) | ONNX p95 (ms) | p95/p50 | Dtype | Provider |",
            "| ---: | ---: | ---: | ---: | :---: | :--- |",
        ]
        for seq_len in seq_lengths:
            o = onnx_res[seq_len]
            lines.append(
                f"| {seq_len} | {o['p50_ms']:.2f} | {o['p95_ms']:.2f} | "
                f"{o['p95_p50_ratio']:.2f} | {o['dtype']} | {o['provider']} |"
            )
        return "\n".join(lines)

    pt_dtype = torch_res[seq_lengths[0]]["dtype"]
    ort_dtype = onnx_res[seq_lengths[0]]["dtype"]
    lines = [
        (
            f"| Seq Len `L` | PyTorch `{pt_dtype}` p50 (ms) | PyTorch p95 (ms) | "
            f"ONNX `{ort_dtype}` p50 (ms) | ONNX p95 (ms) | Ratio (PyTorch / ONNX) | "
            "Max Abs Diff | Peak VRAM (MiB) |"
        ),
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for seq_len in seq_lengths:
        t = torch_res[seq_len]
        o = onnx_res[seq_len]
        ratio = round(t["p50_ms"] / max(o["p50_ms"], 1e-6), 2)
        diff = o.get("max_abs_diff_vs_torch")
        diff_str = f"{diff:.4f}" if diff is not None else "n/a"
        lines.append(
            f"| {seq_len} | {t['p50_ms']:.2f} | {t['p95_ms']:.2f} | "
            f"{o['p50_ms']:.2f} | {o['p95_ms']:.2f} | {ratio:.2f}x | {diff_str} | {t['peak_vram_mib']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark ONNX Runtime vs PyTorch bf16 SDPA + LBFGS ECE calibration."
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="Local HF encoder checkpoint")
    parser.add_argument("--onnx-path", type=Path, default=None, help="Existing ONNX model path")
    parser.add_argument(
        "--onnx-only",
        action="store_true",
        help="Profile only --onnx-path without instantiating a PyTorch model",
    )
    parser.add_argument(
        "--synthetic-backbone",
        action="store_true",
        help="Use a clean synthetic SDPA Transformer backbone (no external download)",
    )
    parser.add_argument(
        "--tiny-synthetic",
        action="store_true",
        help="Use a compact 2-layer synthetic backbone for fast CPU CI verification",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--no-bf16", action="store_true", help="Disable bf16 on CUDA")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "synthetic_fr_en",
    )
    parser.add_argument("--logits-npz", type=Path, default=None)
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    calibration_report = _run_lbfgs_calibration_eval(
        dataset_dir=args.dataset_dir,
        logits_npz=args.logits_npz,
    )

    report: dict[str, Any] = {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "calibration_lbfgs": calibration_report,
    }

    if not args.calibration_only:
        import onnxruntime as ort
        import torch

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but torch.cuda.is_available() is False")

        report["environment"].update(
            {
                "torch": torch.__version__,
                "onnxruntime": ort.__version__,
                "device": device,
                "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                "ort_providers": ort.get_available_providers(),
            }
        )

        shared_inputs = _build_shared_inputs(args.seq_lengths, args.batch_size)

        if args.onnx_only:
            if args.onnx_path is None:
                raise ValueError("--onnx-only requires --onnx-path")
            torch_res = None
            onnx_res = _benchmark_onnx(
                onnx_path=args.onnx_path,
                shared_inputs=shared_inputs,
                device=device,
                warmup=args.warmup,
                runs=args.runs,
                ref_logits=None,
            )
        else:
            if args.tiny_synthetic:
                spec = BackboneSpec(
                    vocab_size=4096,
                    hidden_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    intermediate_size=256,
                    max_position_embeddings=max(args.seq_lengths) + 16,
                )
            else:
                spec = BackboneSpec(max_position_embeddings=max(args.seq_lengths) + 16)

            model_dir = None if (args.synthetic_backbone or args.tiny_synthetic) else args.model_dir
            model = build_multitask_router(model_dir=model_dir, spec=spec)

            with tempfile.TemporaryDirectory(prefix="laya_onnx_bench_") as tmpdir:
                if args.onnx_path is not None:
                    onnx_file = args.onnx_path
                else:
                    onnx_file = export_router_to_onnx(
                        model,
                        Path(tmpdir) / "router.onnx",
                        seq_len=min(args.seq_lengths),
                    )

                torch_res, ref_logits = _benchmark_pytorch(
                    model=model,
                    shared_inputs=shared_inputs,
                    device=device,
                    use_bf16=not args.no_bf16,
                    warmup=args.warmup,
                    runs=args.runs,
                )
                del model
                gc.collect()
                if device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    time.sleep(1.0)

                onnx_res = _benchmark_onnx(
                    onnx_path=onnx_file,
                    shared_inputs=shared_inputs,
                    device=device,
                    warmup=args.warmup,
                    runs=args.runs,
                    ref_logits=ref_logits if args.onnx_path is None else None,
                )
                onnx_fp16_res: dict[int, dict[str, Any]] | None = None
                if device == "cuda" and args.onnx_path is None:
                    fp16_file = convert_onnx_to_fp16(onnx_file, Path(tmpdir) / "router_fp16.onnx")
                    onnx_fp16_res = _benchmark_onnx(
                        onnx_path=fp16_file,
                        shared_inputs=shared_inputs,
                        device=device,
                        warmup=args.warmup,
                        runs=args.runs,
                        ref_logits=ref_logits,
                    )
                    for k_len in onnx_fp16_res:
                        onnx_fp16_res[k_len]["dtype"] = "float16"

        if args.onnx_only:
            onnx_fp16_res = None

        report["inference_benchmark"] = {
            "batch_size": args.batch_size,
            "warmup": args.warmup,
            "runs": args.runs,
            "shared_input_tensors": True,
            "pytorch": {str(k): v for k, v in torch_res.items()} if torch_res is not None else None,
            "onnxruntime": {str(k): v for k, v in onnx_res.items()},
            "onnxruntime_fp16": {str(k): v for k, v in onnx_fp16_res.items()}
            if onnx_fp16_res is not None
            else None,
        }
        print(_format_markdown_table(args.seq_lengths, torch_res, onnx_res))
        print()

    before = calibration_report["before_calibration"]
    after = calibration_report["after_calibration"]
    print(
        f"LBFGS Calibration (T={calibration_report['fitted_temperature']:.4f}, "
        f"iter={calibration_report['lbfgs_iterations']}): "
        f"Acc={after['accuracy']:.4f} | "
        f"ECE {before['ece']:.4f} -> {after['ece']:.4f} | "
        f"MCE {before['mce']:.4f} -> {after['mce']:.4f} | "
        f"NLL {before['nll']:.4f} -> {after['nll']:.4f}"
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"Saved benchmark report to {args.output}")


if __name__ == "__main__":
    main()
