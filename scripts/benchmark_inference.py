# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproducible inference benchmark: PyTorch (eager & torch.compile) vs. ONNX (run & IOBinding).

Measures across sequence lengths L in {128, 256, 512, 1024, 2048}:
  1. Single-query (B=1) latency (p50, p95, mean, std in ms) and peak VRAM (MiB) for:
       - Eager PyTorch bfloat16 SDPA
       - Compiled PyTorch bfloat16 SDPA (torch.compile inductor reduce-overhead / CUDA Graphs)
       - ONNX Runtime CUDA EP float32 (standard session.run & zero-copy GPU IOBinding)
       - ONNX Runtime CUDA EP float16 (standard session.run & zero-copy GPU IOBinding)
       - TensorrtExecutionProvider availability / shared-library probe
  2. Exact held-out accuracy, Macro-F1, ECE, and logit parity verification of exported ONNX
     fp32 and ONNX fp16 against PyTorch bf16 on all 504 queries of ``test.jsonl``.
  3. Hardware telemetry snapshots via ``nvidia-smi`` (P-state, temperature, power draw, clocks).
  4. Post-hoc LBFGS temperature scaling on ``cal -> test``.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import subprocess
import sys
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
from laya_system1.policy import (
    AGENT_MODES,
    ROUTES,
    PolicyConfig,
    RouterOutputs,
    decide_three_way,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))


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


def _query_nvidia_smi() -> dict[str, Any] | None:
    """Capture a structured GPU telemetry snapshot (clocks, power, temperature, VRAM)."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                (
                    "--query-gpu=pstate,temperature.gpu,power.draw,clocks.current.graphics,"
                    "clocks.current.memory,memory.used,utilization.gpu"
                ),
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        parts = [p.strip() for p in res.stdout.splitlines()[0].split(",")]
        if len(parts) < 7:
            return None

        def _num(val: str) -> float | None:
            try:
                return round(float(val), 2)
            except ValueError:
                return None

        return {
            "pstate": parts[0],
            "temperature_c": _num(parts[1]),
            "power_draw_w": _num(parts[2]),
            "graphics_clock_mhz": _num(parts[3]),
            "memory_clock_mhz": _num(parts[4]),
            "vram_used_mib": _num(parts[5]),
            "gpu_util_pct": _num(parts[6]),
        }
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None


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
    use_compile: bool = False,
    compile_mode: str = "reduce-overhead",
    ref_eager_logits: dict[int, np.ndarray] | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[int, np.ndarray]]:
    import torch

    is_cuda = device == "cuda"
    dtype = torch.bfloat16 if (use_bf16 and is_cuda) else torch.float32
    model = model.eval().to(device=device, dtype=dtype)

    results: dict[int, dict[str, Any]] = {}
    out_logits: dict[int, np.ndarray] = {}

    for seq_len, (ids_np, mask_np) in shared_inputs.items():
        input_ids = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
        attention_mask = torch.from_numpy(mask_np).to(device=device, dtype=torch.long)

        runner: Any = model
        if use_compile:
            torch._dynamo.reset()
            runner = torch.compile(model, backend="inductor", mode=compile_mode, dynamic=False)

        if is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        with torch.inference_mode():
            for _ in range(warmup):
                _ = runner(input_ids, attention_mask)
            if is_cuda:
                torch.cuda.synchronize()

            times_ms: list[float] = []
            last_out = None
            for _ in range(runs):
                t0 = time.perf_counter()
                last_out = runner(input_ids, attention_mask)
                if is_cuda:
                    torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_mib = (
            round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if is_cuda else 0.0
        )
        summary = _summarize_ms(times_ms)
        summary["peak_vram_mib"] = peak_mib
        summary["dtype"] = str(dtype).replace("torch.", "")
        if use_compile:
            summary["compile_mode"] = compile_mode

        first_tensor = last_out[0] if isinstance(last_out, (tuple, list)) else last_out
        logits_np = first_tensor.detach().to("cpu", dtype=torch.float32).numpy()
        out_logits[seq_len] = logits_np
        if ref_eager_logits is not None and seq_len in ref_eager_logits:
            summary["max_abs_diff_vs_eager"] = round(
                float(np.max(np.abs(logits_np - ref_eager_logits[seq_len]))), 6
            )
        results[seq_len] = summary

    if use_compile:
        torch._dynamo.reset()
    return results, out_logits


def _probe_tensorrt_ep(onnx_path: Path) -> dict[str, Any]:
    """Check whether TensorrtExecutionProvider loads native TensorRT shared libraries."""
    import onnxruntime as ort

    listed = "TensorrtExecutionProvider" in ort.get_available_providers()
    if not listed:
        return {"listed_in_ort": False, "active": False, "reason": "Not in ort.get_available_providers()"}

    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    try:
        sess = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        active = sess.get_providers()[0] == "TensorrtExecutionProvider"
        return {
            "listed_in_ort": True,
            "active": active,
            "resolved_primary_provider": sess.get_providers()[0],
            "note": (
                "TensorRT EP active"
                if active
                else "ORT fell back to CUDAExecutionProvider (libnvinfer.so.10 not installed in WSL2)"
            ),
        }
    except Exception as exc:  # noqa: BLE001
        return {"listed_in_ort": True, "active": False, "error": str(exc)[:200]}


def _benchmark_onnx(
    onnx_path: Path,
    shared_inputs: dict[int, tuple[np.ndarray, np.ndarray]],
    device: str,
    warmup: int,
    runs: int,
    ref_logits: dict[int, np.ndarray] | None = None,
    use_iobinding: bool = False,
) -> dict[int, dict[str, Any]]:
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if device == "cuda" and "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        target_dev = "cuda"
    else:
        providers = ["CPUExecutionProvider"]
        target_dev = "cpu"

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.log_severity_level = 3
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
    active_provider = session.get_providers()[0]
    out_type = session.get_outputs()[0].type if session.get_outputs() else "tensor(float)"
    ort_dtype = "float16" if "float16" in out_type else "float32"

    input_meta = [(inp.name, inp.shape, inp.type) for inp in session.get_inputs()]
    output_names = [o.name for o in session.get_outputs()]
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

        if use_iobinding and target_dev == "cuda" and active_provider == "CUDAExecutionProvider":
            io_binding = session.io_binding()
            ort_inputs = []
            for k_name, arr_val in feeds.items():
                ov = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(arr_val), "cuda", 0)
                ort_inputs.append(ov)
                io_binding.bind_ortvalue_input(k_name, ov)
            for out_name in output_names:
                io_binding.bind_output(out_name, "cuda", 0)

            for _ in range(warmup):
                session.run_with_iobinding(io_binding)
                io_binding.synchronize_outputs()

            times_ms: list[float] = []
            for _ in range(runs):
                t0 = time.perf_counter()
                session.run_with_iobinding(io_binding)
                io_binding.synchronize_outputs()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            last_out = [o.numpy() for o in io_binding.get_outputs()]
        else:
            for _ in range(warmup):
                _ = session.run(None, feeds)

            times_ms = []
            last_out = None
            for _ in range(runs):
                t0 = time.perf_counter()
                last_out = session.run(None, feeds)
                times_ms.append((time.perf_counter() - t0) * 1000.0)

        summary = _summarize_ms(times_ms)
        summary["provider"] = active_provider
        summary["dtype"] = ort_dtype
        summary["iobinding"] = bool(use_iobinding and active_provider == "CUDAExecutionProvider")
        if ref_logits is not None and seq_len in ref_logits and last_out is not None:
            ort_first = np.asarray(last_out[0], dtype=np.float32)
            if ort_first.shape == ref_logits[seq_len].shape:
                summary["max_abs_diff_vs_torch"] = round(
                    float(np.max(np.abs(ort_first - ref_logits[seq_len]))), 6
                )
        results[seq_len] = summary

    return results


def _verify_onnx_accuracy_on_test_split(
    pytorch_model: Any,
    tokenizer: Any,
    onnx_fp32_path: Path,
    onnx_fp16_path: Path | None,
    cal_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    """Verify held-out test.jsonl accuracy, Macro-F1, ECE, and parity for ONNX fp32 & fp16."""
    import onnxruntime as ort
    from _router_eval_shared import (
        ROUTE_TO_IDX,
        apply_calibrators,
        fit_calibrators,
        predict_router_batches,
    )
    from evaluate_public_baselines import _macro_f1

    cfg = PolicyConfig()
    cal_raw = predict_router_batches(
        pytorch_model, tokenizer, [r["text"] for r in cal_rows], device=device, max_length=256
    )
    cals = fit_calibrators(cal_raw, cal_rows)
    pt_test = predict_router_batches(
        pytorch_model, tokenizer, [r["text"] for r in test_rows], device=device, max_length=256
    )

    def _eval_raw_dict(raw_d: dict[str, np.ndarray]) -> tuple[dict[str, Any], np.ndarray, list[str]]:
        y_true = np.array([ROUTE_TO_IDX[r["route"]] for r in test_rows], dtype=np.int64)
        probs = apply_calibrators(raw_d, cals, use_platt_2dof=True)
        cal_m = compute_calibration_metrics(
            raw_d["route_logits"], y_true, temperature=cals["route_temp"].temperature, n_bins=10
        )
        preds, acts = [], []
        for idx, row in enumerate(test_rows):
            ri = int(np.argmax(probs["route_probs"][idx]))
            dec = decide_three_way(
                row["text"],
                RouterOutputs(
                    route=ROUTES[ri],
                    route_confidence=float(probs["route_probs"][idx, ri]),
                    agent_mode=AGENT_MODES[int(probs["mode_preds"][idx])],
                    complexity=float(probs["comp_preds"][idx]),
                    is_sensitive_prob=float(probs["sens_probs"][idx]),
                    prompt_injection_prob=float(probs["inj_probs"][idx]),
                ),
                cfg,
            )
            preds.append(ROUTE_TO_IDX[dec.selected_route])
            acts.append(dec.action)
        yp = np.array(preds, dtype=np.int64)
        return {
            "policy_accuracy": round(float(np.mean(yp == y_true)), 6),
            "policy_macro_f1": round(_macro_f1(y_true, yp, len(ROUTES)), 6),
            "ece_10": round(cal_m.ece, 6),
            "nll": round(cal_m.nll, 6),
        }, yp, acts

    pt_metrics, pt_yp, pt_acts = _eval_raw_dict(pt_test)

    def _infer_ort_test(path: Path) -> dict[str, np.ndarray]:
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if (device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers())
            else ["CPUExecutionProvider"]
        )
        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(str(path), sess_options=so, providers=providers)
        r_l, m_l, c_l, s_l, i_l = [], [], [], [], []
        for s in range(0, len(test_rows), 16):
            enc = tokenizer(
                [r["text"] for r in test_rows[s : s + 16]],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="np",
            )
            outs = sess.run(
                None,
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )
            r_l.append(np.asarray(outs[0], dtype=np.float32))
            m_l.append(np.asarray(outs[1], dtype=np.float32))
            c_l.append(np.asarray(outs[2], dtype=np.float32))
            s_l.append(np.asarray(outs[3], dtype=np.float32))
            i_l.append(np.asarray(outs[4], dtype=np.float32))
        return {
            "route_logits": np.concatenate(r_l, axis=0),
            "mode_logits": np.concatenate(m_l, axis=0),
            "comp_preds": np.concatenate(c_l, axis=0),
            "sens_logits": np.concatenate(s_l, axis=0),
            "inj_logits": np.concatenate(i_l, axis=0),
        }

    ort32_raw = _infer_ort_test(onnx_fp32_path)
    ort32_metrics, ort32_yp, ort32_acts = _eval_raw_dict(ort32_raw)
    ort32_metrics.update(
        {
            "route_agreement_vs_pt_bf16": round(float(np.mean(ort32_yp == pt_yp)), 6),
            "action_agreement_vs_pt_bf16": round(
                float(np.mean([a == b for a, b in zip(ort32_acts, pt_acts, strict=True)])), 6
            ),
            "max_abs_route_logit_diff_vs_pt_bf16": round(
                float(np.max(np.abs(ort32_raw["route_logits"] - pt_test["route_logits"]))), 6
            ),
        }
    )

    ort16_metrics = None
    if onnx_fp16_path is not None and onnx_fp16_path.is_file():
        ort16_raw = _infer_ort_test(onnx_fp16_path)
        ort16_metrics, ort16_yp, ort16_acts = _eval_raw_dict(ort16_raw)
        ort16_metrics.update(
            {
                "route_agreement_vs_pt_bf16": round(float(np.mean(ort16_yp == pt_yp)), 6),
                "action_agreement_vs_pt_bf16": round(
                    float(np.mean([a == b for a, b in zip(ort16_acts, pt_acts, strict=True)])), 6
                ),
                "route_agreement_vs_onnx_fp32": round(float(np.mean(ort16_yp == ort32_yp)), 6),
                "max_abs_route_logit_diff_vs_pt_bf16": round(
                    float(np.max(np.abs(ort16_raw["route_logits"] - pt_test["route_logits"]))), 6
                ),
                "max_abs_route_logit_diff_vs_onnx_fp32": round(
                    float(np.max(np.abs(ort16_raw["route_logits"] - ort32_raw["route_logits"]))), 6
                ),
            }
        )

    return {
        "n_test_queries": len(test_rows),
        "pytorch_bf16": pt_metrics,
        "onnx_fp32": ort32_metrics,
        "onnx_fp16": ort16_metrics,
    }


def _run_lbfgs_calibration_eval(
    dataset_dir: Path,
    logits_npz: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate LBFGS temperature scaling on group-disjoint cal -> test splits."""
    route_to_idx = {r: i for i, r in enumerate(ROUTES)}

    if logits_npz is not None and logits_npz.is_file():
        blob = np.load(logits_npz)
        cal_logits = np.asarray(blob["cal_logits"], dtype=np.float64)
        cal_labels = np.asarray(blob["cal_labels"], dtype=np.int64)
        test_logits = np.asarray(blob["test_logits"], dtype=np.float64)
        test_labels = np.asarray(blob["test_labels"], dtype=np.int64)
        source = "mmbert_seed42_cached_logits"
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


def _profile_backbone_suite(
    model: Any,
    shared_inputs: dict[int, tuple[np.ndarray, np.ndarray]],
    device: str,
    use_bf16: bool,
    warmup: int,
    runs: int,
    enable_compile: bool,
    onnx_override_path: Path | None = None,
    tokenizer_for_test_verify: Any = None,
    dataset_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    telemetry: dict[str, Any] = {"pre_benchmark": _query_nvidia_smi()}

    with tempfile.TemporaryDirectory(prefix="laya_onnx_bench_") as tmpdir:
        if onnx_override_path is not None:
            onnx_file = onnx_override_path
        else:
            onnx_file = export_router_to_onnx(
                model, Path(tmpdir) / "router.onnx", seq_len=min(shared_inputs)
            )
        fp16_file: Path | None = None
        if device == "cuda" and onnx_override_path is None:
            fp16_file = convert_onnx_to_fp16(onnx_file, Path(tmpdir) / "router_fp16.onnx")

        # 1. Verify ONNX fp32 & fp16 accuracy on test.jsonl if tokenizer + dataset provided
        test_verify = None
        if tokenizer_for_test_verify is not None and dataset_dir is not None:
            cal_rows = [
                json.loads(x)
                for x in (dataset_dir / "cal.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip()
            ]
            test_rows = [
                json.loads(x)
                for x in (dataset_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip()
            ]
            model_dev = model.eval().to(
                device=device, dtype=torch.bfloat16 if (use_bf16 and device == "cuda") else torch.float32
            )
            test_verify = _verify_onnx_accuracy_on_test_split(
                model_dev, tokenizer_for_test_verify, onnx_file, fp16_file, cal_rows, test_rows, device
            )

        # 2. Eager PyTorch bf16 SDPA
        torch_res, ref_logits = _benchmark_pytorch(
            model=model,
            shared_inputs=shared_inputs,
            device=device,
            use_bf16=use_bf16,
            warmup=warmup,
            runs=runs,
            use_compile=False,
        )
        telemetry["post_pytorch_eager"] = _query_nvidia_smi()

        # 3. Compiled PyTorch bf16 SDPA (torch.compile inductor reduce-overhead)
        torch_compiled_res = None
        if enable_compile and device == "cuda":
            torch_compiled_res, _ = _benchmark_pytorch(
                model=model,
                shared_inputs=shared_inputs,
                device=device,
                use_bf16=use_bf16,
                warmup=warmup,
                runs=runs,
                use_compile=True,
                compile_mode="reduce-overhead",
                ref_eager_logits=ref_logits,
            )
            telemetry["post_pytorch_compile"] = _query_nvidia_smi()

        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            time.sleep(0.5)

        # 4. TensorRT EP probe + ONNX Runtime CUDA fp32 / fp16 (session.run & IOBinding)
        trt_probe = _probe_tensorrt_ep(fp16_file or onnx_file) if device == "cuda" else None

        onnx_res = _benchmark_onnx(
            onnx_path=onnx_file,
            shared_inputs=shared_inputs,
            device=device,
            warmup=warmup,
            runs=runs,
            ref_logits=ref_logits if onnx_override_path is None else None,
            use_iobinding=False,
        )
        onnx_iob_res = None
        if device == "cuda":
            onnx_iob_res = _benchmark_onnx(
                onnx_path=onnx_file,
                shared_inputs=shared_inputs,
                device=device,
                warmup=warmup,
                runs=runs,
                ref_logits=ref_logits if onnx_override_path is None else None,
                use_iobinding=True,
            )
        telemetry["post_onnx_fp32"] = _query_nvidia_smi()

        onnx_fp16_res = None
        onnx_fp16_iob_res = None
        if fp16_file is not None:
            onnx_fp16_res = _benchmark_onnx(
                onnx_path=fp16_file,
                shared_inputs=shared_inputs,
                device=device,
                warmup=warmup,
                runs=runs,
                ref_logits=ref_logits,
                use_iobinding=False,
            )
            onnx_fp16_iob_res = _benchmark_onnx(
                onnx_path=fp16_file,
                shared_inputs=shared_inputs,
                device=device,
                warmup=warmup,
                runs=runs,
                ref_logits=ref_logits,
                use_iobinding=True,
            )
            for d_map in (onnx_fp16_res, onnx_fp16_iob_res):
                for k_len in d_map:
                    d_map[k_len]["dtype"] = "float16"
            telemetry["post_onnx_fp16_iobinding"] = _query_nvidia_smi()

    suite_out = {
        "pytorch": {str(k): v for k, v in torch_res.items()},
        "pytorch_compiled": {str(k): v for k, v in torch_compiled_res.items()}
        if torch_compiled_res is not None
        else None,
        "onnxruntime": {str(k): v for k, v in onnx_res.items()},
        "onnxruntime_iobinding": {str(k): v for k, v in onnx_iob_res.items()}
        if onnx_iob_res is not None
        else None,
        "onnxruntime_fp16": {str(k): v for k, v in onnx_fp16_res.items()}
        if onnx_fp16_res is not None
        else None,
        "onnxruntime_fp16_iobinding": {str(k): v for k, v in onnx_fp16_iob_res.items()}
        if onnx_fp16_iob_res is not None
        else None,
        "tensorrt_ep_probe": trt_probe,
        "onnx_test_split_verification": test_verify,
    }
    return suite_out, telemetry


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark PyTorch (eager & compile) vs ONNX (run & IOBinding) + ONNX fp16 parity."
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="Local HF encoder checkpoint")
    parser.add_argument(
        "--checkpoint-pt",
        type=Path,
        default=None,
        help="Optional trained MultiTaskRouter .pt state_dict for held-out test.jsonl verification",
    )
    parser.add_argument("--onnx-path", type=Path, default=None, help="Existing ONNX model path")
    parser.add_argument("--onnx-only", action="store_true")
    parser.add_argument("--synthetic-backbone", action="store_true")
    parser.add_argument("--tiny-synthetic", action="store_true")
    parser.add_argument(
        "--include-synthetic-control",
        action="store_true",
        help="Also benchmark the 12-layer uniform full-attention control in the same report",
    )
    parser.add_argument(
        "--enable-torch-compile",
        action="store_true",
        help="Profile torch.compile(mode='reduce-overhead') alongside eager PyTorch",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument(
        "--dataset-dir", type=Path, default=ROOT_DIR / "data" / "synthetic_fr_en"
    )
    parser.add_argument("--logits-npz", type=Path, default=None)
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    calibration_report = _run_lbfgs_calibration_eval(dataset_dir=args.dataset_dir, logits_npz=None)
    real_cal_report = (
        _run_lbfgs_calibration_eval(dataset_dir=args.dataset_dir, logits_npz=args.logits_npz)
        if (args.logits_npz is not None and args.logits_npz.is_file())
        else None
    )

    report: dict[str, Any] = {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "calibration_lbfgs": calibration_report,
        "calibration_lbfgs_mmbert_seed42": real_cal_report,
    }

    if not args.calibration_only:
        import onnxruntime as ort
        import torch

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but CUDA is unavailable")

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
            onnx_res = _benchmark_onnx(
                onnx_path=args.onnx_path,
                shared_inputs=shared_inputs,
                device=device,
                warmup=args.warmup,
                runs=args.runs,
            )
            report["inference_benchmark"] = {
                "batch_size": args.batch_size,
                "warmup": args.warmup,
                "runs": args.runs,
                "shared_input_tensors": True,
                "pytorch": None,
                "onnxruntime": {str(k): v for k, v in onnx_res.items()},
                "onnxruntime_fp16": None,
            }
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
            tokenizer = None
            if model_dir is not None and args.checkpoint_pt is not None and args.checkpoint_pt.is_file():
                from transformers import AutoTokenizer

                sd = torch.load(str(args.checkpoint_pt), map_location="cpu", weights_only=True)
                model.load_state_dict(sd, strict=True)
                tok_dir = model_dir / "tokenizer" if (model_dir / "tokenizer").is_dir() else model_dir
                tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)

            primary_suite, telemetry = _profile_backbone_suite(
                model=model,
                shared_inputs=shared_inputs,
                device=device,
                use_bf16=not args.no_bf16,
                warmup=args.warmup,
                runs=args.runs,
                enable_compile=args.enable_torch_compile,
                onnx_override_path=args.onnx_path,
                tokenizer_for_test_verify=tokenizer,
                dataset_dir=args.dataset_dir if tokenizer is not None else None,
            )

            control_suite = None
            if args.include_synthetic_control:
                ctrl_spec = BackboneSpec(max_position_embeddings=max(args.seq_lengths) + 16)
                ctrl_model = build_multitask_router(model_dir=None, spec=ctrl_spec)
                control_suite, ctrl_tel = _profile_backbone_suite(
                    model=ctrl_model,
                    shared_inputs=shared_inputs,
                    device=device,
                    use_bf16=not args.no_bf16,
                    warmup=40,
                    runs=args.runs,
                    enable_compile=args.enable_torch_compile,
                )
                telemetry["synthetic_control_post"] = ctrl_tel.get("post_onnx_fp16_iobinding")

            report["gpu_telemetry"] = telemetry
            report["inference_benchmark"] = {
                "batch_size": args.batch_size,
                "warmup": args.warmup,
                "runs": args.runs,
                "shared_input_tensors": True,
                **primary_suite,
                "synthetic_12l_control": control_suite,
            }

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
