# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared training, 4-bit AWQ LoRA, 2-DoF Platt calibration, and prediction-saving helpers.

Provides a single deterministic source of truth across ``evaluate_public_baselines.py``,
``evaluate_external_real.py``, ``evaluate_ood_stress.py``, and ``benchmark_inference.py``:
  - Hardware-native 4-bit AWQ linear layer (``vllm._custom_ops.awq_gemm`` / ``awq_dequantize``
    on CUDA ``sm89``, with a pure-PyTorch bit-unpacking fallback for CPU unit tests) wrapped
    with rank-8 LoRA adapters on ``q_proj`` and ``v_proj``.
  - Deterministic checkpoint caching across seeds ``{42, 43, 44}`` so ID, OOD, external
    real-world corpora, and ONNX ``fp16`` parity checks evaluate identical model weights.
  - Both 1-DoF ``TemperatureScaler`` and 2-DoF ``PlattScaler`` post-hoc calibration fitted
    strictly on ``cal.jsonl`` (``N = 1,008``).
  - Single-pass and 128-token (stride 64) fail-closed chunked max-pooling inference.
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from laya_system1.calibration import PlattScaler, TemperatureScaler, softmax
from laya_system1.model import build_multitask_router
from laya_system1.policy import (
    AGENT_MODES,
    ROUTES,
    PolicyConfig,
    RouterOutputs,
    aggregate_chunk_outputs,
    decide_three_way,
)

ROUTE_TO_IDX = {r: i for i, r in enumerate(ROUTES)}
MODE_TO_IDX = {m: i for i, m in enumerate(AGENT_MODES)}

# Official AutoAWQ int32 nibble packing order: [0, 2, 4, 6, 1, 3, 5, 7]
_AWQ_REVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)


def dequantize_awq_pytorch(
    qweight: Any,
    scales: Any,
    qzeros: Any,
    group_size: int = 128,
) -> Any:
    """Pure-PyTorch AWQ 4-bit dequantization fallback (exact match with CUDA awq_dequantize)."""
    import torch

    in_features = qweight.shape[0]
    packed_out = qweight.shape[1]
    shifts = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], device=qweight.device, dtype=torch.int32)
    # Unpack int32 -> 8 uint4 nibbles then reorder from [0,2,4,6,1,3,5,7] to [0..7]
    w_unpacked = ((qweight.unsqueeze(-1) >> shifts) & 0xF)[:, :, list(_AWQ_REVERSE_ORDER)]
    w_int = w_unpacked.reshape(in_features, packed_out * 8)

    z_unpacked = ((qzeros.unsqueeze(-1) >> shifts) & 0xF)[:, :, list(_AWQ_REVERSE_ORDER)]
    z_int = z_unpacked.reshape(qzeros.shape[0], packed_out * 8)

    z_exp = z_int.repeat_interleave(group_size, dim=0)[:in_features]
    s_exp = scales.repeat_interleave(group_size, dim=0)[:in_features]
    return (w_int.to(scales.dtype) - z_exp.to(scales.dtype)) * s_exp


def build_awq_4bit_causal_backbone(
    awq_model_id_or_path: str,
    device: str = "cuda",
) -> tuple[Any, int]:
    """Load an official 4-bit AWQ Qwen2 model directly into packed GPU memory (zero bf16 spike).

    Uses ``torch.device('meta')`` instantiation followed by direct tensor placement of
    ``int32`` packed ``qweight``/``qzeros`` and ``fp16`` ``scales`` so peak VRAM reflects
    the true 4-bit footprint (~1.1 GB for 1.5B parameters).
    """
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from torch import nn
    from transformers import AutoConfig, AutoModel

    has_vllm_awq = False
    vllm_ops: Any = None
    if device == "cuda":
        try:
            import vllm._custom_ops as _ops

            has_vllm_awq = hasattr(_ops, "awq_gemm") and hasattr(_ops, "awq_dequantize")
            vllm_ops = _ops
        except (ImportError, OSError, RuntimeError):
            has_vllm_awq = False

    class _AWQMatmulFn(torch.autograd.Function):
        @staticmethod
        def forward(  # type: ignore[override]
            ctx: Any,
            x: torch.Tensor,
            qweight: torch.Tensor,
            scales: torch.Tensor,
            qzeros: torch.Tensor,
            bias: torch.Tensor | None,
            group_size: int,
        ) -> torch.Tensor:
            ctx.save_for_backward(qweight, scales, qzeros)
            ctx.group_size = group_size
            ctx.x_dtype = x.dtype

            orig_shape = x.shape
            out_features = qweight.shape[1] * 8
            x_fp16 = x.to(torch.float16).contiguous()
            x_2d = x_fp16.reshape(-1, orig_shape[-1])

            if has_vllm_awq and x_2d.is_cuda:
                if x_2d.shape[0] >= 256:
                    w_fp16 = vllm_ops.awq_dequantize(qweight, scales, qzeros, 0, 0, 0)
                    out_2d = torch.matmul(x_2d, w_fp16)
                else:
                    out_2d = vllm_ops.awq_gemm(x_2d, qweight, scales, qzeros, 8)
            else:
                w_fp16 = dequantize_awq_pytorch(qweight, scales, qzeros, group_size=group_size)
                out_2d = torch.matmul(x_2d, w_fp16)

            if bias is not None:
                out_2d = out_2d + bias
            return out_2d.reshape(*orig_shape[:-1], out_features).to(x.dtype)

        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
            qweight, scales, qzeros = ctx.saved_tensors
            in_features = qweight.shape[0]
            g_fp16 = grad_output.to(torch.float16).contiguous()
            g_2d = g_fp16.reshape(-1, g_fp16.shape[-1])
            if has_vllm_awq and g_2d.is_cuda:
                w_fp16 = vllm_ops.awq_dequantize(qweight, scales, qzeros, 0, 0, 0)
            else:
                w_fp16 = dequantize_awq_pytorch(qweight, scales, qzeros, group_size=ctx.group_size)
            grad_x = torch.matmul(g_2d, w_fp16.t()).reshape(*grad_output.shape[:-1], in_features)
            return grad_x.to(ctx.x_dtype), None, None, None, None, None

    class AWQ4BitLinear(nn.Module):
        def __init__(
            self,
            in_features: int,
            out_features: int,
            group_size: int = 128,
            has_bias: bool = False,
        ) -> None:
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.group_size = group_size
            self.register_buffer(
                "qweight",
                torch.empty((in_features, out_features // 8), dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "qzeros",
                torch.empty(
                    (in_features // group_size, out_features // 8), dtype=torch.int32, device=device
                ),
            )
            self.register_buffer(
                "scales",
                torch.empty(
                    (in_features // group_size, out_features), dtype=torch.float16, device=device
                ),
            )
            if has_bias:
                self.register_buffer(
                    "bias", torch.empty((out_features,), dtype=torch.float16, device=device)
                )
            else:
                self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return _AWQMatmulFn.apply(
                x, self.qweight, self.scales, self.qzeros, self.bias, self.group_size
            )

    local_dir = (
        Path(awq_model_id_or_path)
        if Path(awq_model_id_or_path).is_dir()
        else Path(snapshot_download(awq_model_id_or_path))
    )
    raw_cfg = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    q_cfg = raw_cfg.get("quantization_config") or {}
    group_size = int(q_cfg.get("group_size", 128))

    # Strip quantization_config before instantiating meta architecture
    clean_cfg_dict = {k: v for k, v in raw_cfg.items() if k != "quantization_config"}
    model_type = str(clean_cfg_dict.pop("model_type"))
    hf_cfg = AutoConfig.for_model(model_type, **clean_cfg_dict)
    hf_cfg.torch_dtype = torch.float16

    with torch.device("meta"):
        backbone = AutoModel.from_config(hf_cfg)

    # Collect safetensors shard paths
    st_files = sorted(local_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {local_dir}")

    tensors: dict[str, torch.Tensor] = {}
    for st_path in st_files:
        with safe_open(str(st_path), framework="pt", device="cpu") as sf:
            for k in sf.keys():  # noqa: SIM118 (safe_open C-ext requires .keys())
                if k.startswith("model."):
                    tensors[k[len("model.") :]] = sf.get_tensor(k)
                elif not k.startswith("lm_head."):
                    tensors[k] = sf.get_tensor(k)

    # Replace quantized linear projections on each decoder layer
    for layer_idx, layer in enumerate(backbone.layers):
        for sub_name, proj_names in (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ):
            sub_mod = getattr(layer, sub_name)
            for p_name in proj_names:
                prefix = f"layers.{layer_idx}.{sub_name}.{p_name}"
                qw_key = f"{prefix}.qweight"
                if qw_key in tensors:
                    orig_lin = getattr(sub_mod, p_name)
                    has_b = f"{prefix}.bias" in tensors
                    awq_lin = AWQ4BitLinear(
                        orig_lin.in_features,
                        orig_lin.out_features,
                        group_size=group_size,
                        has_bias=has_b,
                    )
                    awq_lin.qweight.copy_(tensors.pop(qw_key).to(device=device, dtype=torch.int32))
                    awq_lin.qzeros.copy_(
                        tensors.pop(f"{prefix}.qzeros").to(device=device, dtype=torch.int32)
                    )
                    awq_lin.scales.copy_(
                        tensors.pop(f"{prefix}.scales").to(device=device, dtype=torch.float16)
                    )
                    if has_b and awq_lin.bias is not None:
                        awq_lin.bias.copy_(
                            tensors.pop(f"{prefix}.bias").to(device=device, dtype=torch.float16)
                        )
                    setattr(sub_mod, p_name, awq_lin)

    # Materialize remaining unquantized modules (embed_tokens, RMSNorms, rotary_emb) onto device
    backbone.embed_tokens = nn.Embedding(
        hf_cfg.vocab_size, hf_cfg.hidden_size, device=device, dtype=torch.float16
    )
    backbone.embed_tokens.weight.data.copy_(
        tensors.pop("embed_tokens.weight").to(device=device, dtype=torch.float16)
    )
    backbone.norm.weight = nn.Parameter(
        tensors.pop("norm.weight").to(device=device, dtype=torch.float16), requires_grad=False
    )
    for layer_idx, layer in enumerate(backbone.layers):
        for ln_name in ("input_layernorm", "post_attention_layernorm"):
            ln_mod = getattr(layer, ln_name)
            ln_mod.weight = nn.Parameter(
                tensors.pop(f"layers.{layer_idx}.{ln_name}.weight").to(
                    device=device, dtype=torch.float16
                ),
                requires_grad=False,
            )

    # Re-initialize non-persistent buffers (e.g., inv_freq in rotary_emb) on target device
    if hasattr(backbone, "rotary_emb"):
        rot_cls = type(backbone.rotary_emb)
        try:
            backbone.rotary_emb = rot_cls(config=hf_cfg, device=device)
        except TypeError:
            backbone.rotary_emb = backbone.rotary_emb.to_empty(device=device)

    for p in backbone.parameters():
        p.requires_grad = False
    del tensors
    gc.collect()
    return backbone, int(hf_cfg.hidden_size)


def inject_lora_on_q_v(backbone: Any, rank: int = 8, alpha: float = 16.0) -> list[Any]:
    """Attach pure-PyTorch LoRA adapters onto ``q_proj`` and ``v_proj`` (both Linear & AWQ4BitLinear)."""
    import torch
    from torch import nn

    class LoRAWrappedProj(nn.Module):
        def __init__(self, base: nn.Module) -> None:
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            in_f = int(base.in_features)  # type: ignore[arg-type]
            out_f = int(base.out_features)  # type: ignore[arg-type]
            dev = next(iter(base.parameters()), None)
            target_dev = dev.device if dev is not None else next(base.buffers()).device
            self.lora_a = nn.Parameter(
                torch.empty((rank, in_f), device=target_dev, dtype=torch.float32)
            )
            self.lora_b = nn.Parameter(
                torch.zeros((out_f, rank), device=target_dev, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
            self.scale = alpha / rank

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            delta = (x.to(torch.float32) @ self.lora_a.t() @ self.lora_b.t()) * self.scale
            return base_out + delta.to(base_out.dtype)

    lora_params: list[Any] = []
    layers = getattr(backbone, "layers", [])
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for proj_name in ("q_proj", "v_proj"):
            orig = getattr(attn, proj_name, None)
            if orig is not None and hasattr(orig, "in_features") and hasattr(orig, "out_features"):
                wrapped = LoRAWrappedProj(orig)
                setattr(attn, proj_name, wrapped)
                lora_params.extend([wrapped.lora_a, wrapped.lora_b])
    return lora_params


def build_causal_last_token_router(backbone: Any, hidden_size: int, device: str) -> Any:
    """Wrap a causal decoder backbone with 5 multi-task heads on the last non-padding token."""
    import torch
    from torch import nn

    class CausalLastTokenRouter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = backbone
            self.norm = nn.LayerNorm(hidden_size, device=device, dtype=torch.float32)
            self.route_head = nn.Linear(hidden_size, len(ROUTES), device=device, dtype=torch.float32)
            self.mode_head = nn.Linear(
                hidden_size, len(AGENT_MODES), device=device, dtype=torch.float32
            )
            self.complexity_head = nn.Linear(hidden_size, 1, device=device, dtype=torch.float32)
            self.sensitive_head = nn.Linear(hidden_size, 1, device=device, dtype=torch.float32)
            self.injection_head = nn.Linear(hidden_size, 1, device=device, dtype=torch.float32)

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            hidden = out.last_hidden_state
            last_idx = attention_mask.sum(dim=1).clamp(min=1) - 1
            pooled = hidden[
                torch.arange(hidden.shape[0], device=hidden.device), last_idx
            ].to(torch.float32)
            pooled = self.norm(pooled)
            return (
                self.route_head(pooled),
                self.mode_head(pooled),
                torch.sigmoid(self.complexity_head(pooled)).squeeze(-1) * 3.0,
                self.sensitive_head(pooled).squeeze(-1),
                self.injection_head(pooled).squeeze(-1),
            )

    return CausalLastTokenRouter()


def fit_calibrators(cal_logits: dict[str, np.ndarray], cal_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit 1-DoF TemperatureScaler (route, sens, inj) AND 2-DoF PlattScaler (sens, inj) on cal."""
    y_cal = np.array([ROUTE_TO_IDX[r["route"]] for r in cal_rows], dtype=np.int64)
    s_cal = np.array([int(r["is_sensitive"]) for r in cal_rows], dtype=np.int64)
    i_cal = np.array([int(r["prompt_injection"]) for r in cal_rows], dtype=np.int64)

    t_route = TemperatureScaler(1.0).fit(cal_logits["route_logits"], y_cal)

    s_2d = np.stack([np.zeros_like(cal_logits["sens_logits"]), cal_logits["sens_logits"]], axis=-1)
    t_sens = TemperatureScaler(1.0).fit(s_2d, s_cal)

    i_2d = np.stack([np.zeros_like(cal_logits["inj_logits"]), cal_logits["inj_logits"]], axis=-1)
    t_inj = TemperatureScaler(1.0).fit(i_2d, i_cal)

    p_sens = PlattScaler().fit(cal_logits["sens_logits"], s_cal)
    p_inj = PlattScaler().fit(cal_logits["inj_logits"], i_cal)

    return {
        "route_temp": t_route,
        "sens_temp_1dof": t_sens,
        "inj_temp_1dof": t_inj,
        "sens_platt_2dof": p_sens,
        "inj_platt_2dof": p_inj,
    }


def apply_calibrators(
    raw_out: dict[str, np.ndarray],
    calibrators: dict[str, Any],
    use_platt_2dof: bool = True,
) -> dict[str, np.ndarray]:
    """Transform raw logits into calibrated route, sensitivity, and injection probabilities."""
    r_probs = softmax(raw_out["route_logits"], temperature=calibrators["route_temp"].temperature)
    if use_platt_2dof:
        s_probs = calibrators["sens_platt_2dof"].transform(raw_out["sens_logits"])
        i_probs = calibrators["inj_platt_2dof"].transform(raw_out["inj_logits"])
    else:
        s_2d = np.stack([np.zeros_like(raw_out["sens_logits"]), raw_out["sens_logits"]], axis=-1)
        i_2d = np.stack([np.zeros_like(raw_out["inj_logits"]), raw_out["inj_logits"]], axis=-1)
        s_probs = calibrators["sens_temp_1dof"].transform(s_2d)[:, 1]
        i_probs = calibrators["inj_temp_1dof"].transform(i_2d)[:, 1]
    return {
        "route_probs": r_probs,
        "mode_preds": np.argmax(raw_out["mode_logits"], axis=-1),
        "comp_preds": raw_out["comp_preds"],
        "sens_probs": s_probs,
        "inj_probs": i_probs,
    }


def predict_router_batches(
    router: Any,
    tokenizer: Any,
    texts: list[str],
    device: str,
    max_length: int = 256,
    batch_size: int = 16,
    autocast_dtype: Any = None,
) -> dict[str, np.ndarray]:
    """Batched forward inference via fast parallel Rust tokenization + length bucketing."""
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    id_seqs: list[list[int]] = tokenizer(
        texts, truncation=True, max_length=max_length
    )["input_ids"]
    return _predict_id_batches(
        router,
        id_seqs,
        pad_token_id=pad_id,
        device=device,
        batch_size=batch_size,
        autocast_dtype=autocast_dtype,
    )


def _predict_id_batches(
    router: Any,
    token_id_seqs: list[list[int]],
    pad_token_id: int,
    device: str,
    batch_size: int = 64,
    autocast_dtype: Any = None,
) -> dict[str, np.ndarray]:
    """Fast length-bucketed batched forward pass directly from pre-tokenized ID lists."""
    import torch

    if autocast_dtype is None and device == "cuda":
        autocast_dtype = torch.bfloat16

    n = len(token_id_seqs)
    order = sorted(range(n), key=lambda i: len(token_id_seqs[i]))
    r_list, m_list, c_list, s_list, i_list = [], [], [], [], []
    use_amp = device == "cuda" and autocast_dtype is not None

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            b_idx = order[start : start + batch_size]
            max_l = max(max(len(token_id_seqs[i]) for i in b_idx), 1)
            ids_np = np.full((len(b_idx), max_l), pad_token_id, dtype=np.int64)
            mask_np = np.zeros((len(b_idx), max_l), dtype=np.int64)
            for row_i, orig_i in enumerate(b_idx):
                seq = token_id_seqs[orig_i]
                if seq:
                    ids_np[row_i, : len(seq)] = seq
                    mask_np[row_i, : len(seq)] = 1
                else:
                    mask_np[row_i, 0] = 1
            ids_t = torch.from_numpy(ids_np).to(device)
            mask_t = torch.from_numpy(mask_np).to(device)
            with torch.autocast(device_type=device, dtype=autocast_dtype, enabled=use_amp):
                r_log, m_log, comp, s_log, i_log = router(ids_t, mask_t)
            r_list.append(r_log.detach().to("cpu", dtype=torch.float32).numpy())
            m_list.append(m_log.detach().to("cpu", dtype=torch.float32).numpy())
            c_list.append(comp.detach().to("cpu", dtype=torch.float32).numpy())
            s_list.append(s_log.detach().to("cpu", dtype=torch.float32).numpy())
            i_list.append(i_log.detach().to("cpu", dtype=torch.float32).numpy())

    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n, dtype=np.int64)
    return {
        "route_logits": np.concatenate(r_list, axis=0)[inv],
        "mode_logits": np.concatenate(m_list, axis=0)[inv],
        "comp_preds": np.concatenate(c_list, axis=0)[inv],
        "sens_logits": np.concatenate(s_list, axis=0)[inv],
        "inj_logits": np.concatenate(i_list, axis=0)[inv],
    }


def predict_chunked_policy(
    router: Any,
    tokenizer: Any,
    texts: list[str],
    calibrators: dict[str, Any],
    device: str,
    cfg: PolicyConfig | None = None,
    chunk_size: int = 128,
    chunk_stride: int = 64,
    batch_size: int = 64,
    use_platt_2dof: bool = True,
    autocast_dtype: Any = None,
) -> dict[str, Any]:
    """Run 128-token sliding-window max-pooling + three-way policy via direct Rust ID slicing."""
    pol_cfg = cfg or PolicyConfig()
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    t0 = time.perf_counter()
    safe_texts = [t if t else " " for t in texts]
    enc_ov = tokenizer(
        safe_texts,
        truncation=True,
        max_length=chunk_size + 2,
        stride=chunk_stride,
        return_overflowing_tokens=True,
    )
    chunk_id_seqs: list[list[int]] = enc_ov["input_ids"]
    sample_map: list[int] = list(enc_ov["overflow_to_sample_mapping"])
    by_sample: list[list[int]] = [[] for _ in range(len(texts))]
    for ci, orig_idx in enumerate(sample_map):
        by_sample[int(orig_idx)].append(ci)

    raw_chunks = _predict_id_batches(
        router,
        chunk_id_seqs,
        pad_token_id=pad_id,
        device=device,
        batch_size=batch_size,
        autocast_dtype=autocast_dtype,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    cal_chunks = apply_calibrators(raw_chunks, calibrators, use_platt_2dof=use_platt_2dof)

    decisions = []
    agg_outputs: list[RouterOutputs] = []
    for k, txt in enumerate(texts):
        per_chunk: list[RouterOutputs] = []
        for ci in by_sample[k]:
            ri = int(np.argmax(cal_chunks["route_probs"][ci]))
            mi = int(cal_chunks["mode_preds"][ci])
            per_chunk.append(
                RouterOutputs(
                    route=ROUTES[ri],
                    route_confidence=float(cal_chunks["route_probs"][ci, ri]),
                    agent_mode=AGENT_MODES[mi],
                    complexity=float(cal_chunks["comp_preds"][ci]),
                    is_sensitive_prob=float(cal_chunks["sens_probs"][ci]),
                    prompt_injection_prob=float(cal_chunks["inj_probs"][ci]),
                )
            )
        agg = aggregate_chunk_outputs(per_chunk)
        agg_outputs.append(agg)
        decisions.append(decide_three_way(txt, agg, pol_cfg))

    return {
        "decisions": decisions,
        "agg_outputs": agg_outputs,
        "total_chunks": len(chunk_id_seqs),
        "batch_ms_per_query": round(elapsed_ms / max(len(texts), 1), 3),
    }


def train_or_load_mmbert_seed(
    encoder_dir: Path,
    train_rows: list[dict[str, Any]],
    device: str,
    seed: int,
    epochs: int = 12,
    batch_size: int = 24,
    cache_dir: Path | None = None,
) -> tuple[Any, Any]:
    """Train (or load from ``cache_dir``) a single-seed mmBERT MultiTaskRouter."""
    import torch
    from torch import nn
    from transformers import AutoTokenizer

    tok_path = encoder_dir / "tokenizer" if (encoder_dir / "tokenizer").is_dir() else encoder_dir
    tokenizer = AutoTokenizer.from_pretrained(str(tok_path), trust_remote_code=False)
    ckpt_file = (cache_dir / f"mmbert_v21_seed{seed}.pt") if cache_dir is not None else None

    if ckpt_file is not None and ckpt_file.is_file():
        router = build_multitask_router(model_dir=encoder_dir)
        state = torch.load(str(ckpt_file), map_location="cpu", weights_only=True)
        router.load_state_dict(state, strict=True)
        router = router.eval().to(
            device=device, dtype=torch.bfloat16 if device == "cuda" else torch.float32
        )
        return router, tokenizer

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    router = build_multitask_router(model_dir=encoder_dir)
    for param in router.encoder.parameters():
        param.requires_grad = False
    if hasattr(router.encoder, "layers"):
        for layer in router.encoder.layers[-12:]:
            for param in layer.parameters():
                param.requires_grad = True
    if hasattr(router.encoder, "final_norm"):
        for param in router.encoder.final_norm.parameters():
            param.requires_grad = True

    router = router.to(device)
    head_params = [p for n, p in router.named_parameters() if not n.startswith("encoder.")]
    enc_trainable = [p for p in router.encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_trainable, "lr": 5e-5, "weight_decay": 0.01},
            {"params": head_params, "lr": 6e-4, "weight_decay": 0.01},
        ]
    )
    ce_loss = nn.CrossEntropyLoss()
    bce_loss = nn.BCEWithLogitsLoss()
    mse_loss = nn.MSELoss()

    rng = np.random.default_rng(seed)
    router.train()
    use_amp = device == "cuda"
    for _epoch in range(epochs):
        perm = rng.permutation(len(train_rows))
        for start in range(0, len(train_rows), batch_size):
            batch = [train_rows[int(i)] for i in perm[start : start + batch_size]]
            enc = tokenizer(
                [r["text"] for r in batch],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            ids_b = enc["input_ids"].to(device)
            mask_b = enc["attention_mask"].to(device)
            y_r = torch.tensor(
                [ROUTE_TO_IDX[r["route"]] for r in batch], dtype=torch.long, device=device
            )
            y_m = torch.tensor(
                [MODE_TO_IDX[r["agent_mode"]] for r in batch], dtype=torch.long, device=device
            )
            y_c = torch.tensor(
                [float(r["complexity"]) for r in batch], dtype=torch.float32, device=device
            )
            y_s = torch.tensor(
                [float(r["is_sensitive"]) for r in batch], dtype=torch.float32, device=device
            )
            y_i = torch.tensor(
                [float(r["prompt_injection"]) for r in batch], dtype=torch.float32, device=device
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                r_log, m_log, comp_p, s_log, i_log = router(ids_b, mask_b)
                loss = (
                    ce_loss(r_log, y_r)
                    + 0.4 * ce_loss(m_log, y_m)
                    + 0.2 * mse_loss(comp_p, y_c)
                    + 0.7 * bce_loss(s_log, y_s)
                    + 0.7 * bce_loss(i_log, y_i)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
            optimizer.step()

    router.zero_grad(set_to_none=True)
    del optimizer
    gc.collect()
    router.eval()

    if ckpt_file is not None:
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        save_dt = torch.float32 if seed == 42 else torch.bfloat16
        cpu_sd = {k: v.detach().to("cpu", dtype=save_dt) for k, v in router.state_dict().items()}
        tmp_ckpt = ckpt_file.with_suffix(".pt.tmp")
        torch.save(cpu_sd, str(tmp_ckpt))
        tmp_ckpt.replace(ckpt_file)

    if device == "cuda":
        router = router.to(dtype=torch.bfloat16)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return router, tokenizer


def train_or_load_qwen_single_fwd_seed(
    model_id_or_path: str,
    train_rows: list[dict[str, Any]],
    device: str,
    seed: int,
    is_4bit_awq: bool = False,
    epochs: int = 10,
    batch_size: int = 12,
    cache_dir: Path | None = None,
) -> tuple[Any, Any]:
    """Train (or load LoRA + head adapters from ``cache_dir``) for bf16 or 4-bit AWQ 1.5B."""
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=False)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tag = "awq4bit" if is_4bit_awq else "bf16"
    ckpt_file = (
        (cache_dir / f"qwen15b_{tag}_lora_v21_seed{seed}.pt") if cache_dir is not None else None
    )

    if device == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    if is_4bit_awq:
        backbone, h_dim = build_awq_4bit_causal_backbone(model_id_or_path, device=device)
    else:
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        backbone = AutoModel.from_pretrained(
            model_id_or_path, dtype=dtype, trust_remote_code=False
        ).to(device)
        for p in backbone.parameters():
            p.requires_grad = False
        h_dim = int(backbone.config.hidden_size)

    lora_params = inject_lora_on_q_v(backbone, rank=8, alpha=16.0)
    cls_router = build_causal_last_token_router(backbone, hidden_size=h_dim, device=device)
    head_params = [
        p for n, p in cls_router.named_parameters() if not n.startswith("backbone.")
    ]

    if ckpt_file is not None and ckpt_file.is_file():
        saved = torch.load(str(ckpt_file), map_location=device, weights_only=True)
        own_sd = cls_router.state_dict()
        for k, v in saved.items():
            own_sd[k].copy_(v)
        cls_router.eval()
        return cls_router, tokenizer

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": 2e-4, "weight_decay": 0.01},
            {"params": head_params, "lr": 6e-4, "weight_decay": 0.01},
        ]
    )
    ce_loss = nn.CrossEntropyLoss()
    bce_loss = nn.BCEWithLogitsLoss()
    mse_loss = nn.MSELoss()

    amp_dtype = torch.float16 if is_4bit_awq else torch.bfloat16
    use_amp = device == "cuda"
    rng = np.random.default_rng(seed)
    cls_router.train()
    for _epoch in range(epochs):
        perm = rng.permutation(len(train_rows))
        for start in range(0, len(train_rows), batch_size):
            b_rows = [train_rows[int(i)] for i in perm[start : start + batch_size]]
            enc = tokenizer(
                [r["text"] for r in b_rows],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            y_r = torch.tensor(
                [ROUTE_TO_IDX[r["route"]] for r in b_rows], dtype=torch.long, device=device
            )
            y_m = torch.tensor(
                [MODE_TO_IDX[r["agent_mode"]] for r in b_rows], dtype=torch.long, device=device
            )
            y_c = torch.tensor(
                [float(r["complexity"]) for r in b_rows], dtype=torch.float32, device=device
            )
            y_s = torch.tensor(
                [float(r["is_sensitive"]) for r in b_rows], dtype=torch.float32, device=device
            )
            y_i = torch.tensor(
                [float(r["prompt_injection"]) for r in b_rows], dtype=torch.float32, device=device
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                r_log, m_log, comp_p, s_log, i_log = cls_router(
                    enc["input_ids"], enc["attention_mask"]
                )
                loss = (
                    ce_loss(r_log, y_r)
                    + 0.4 * ce_loss(m_log, y_m)
                    + 0.2 * mse_loss(comp_p, y_c)
                    + 0.7 * bce_loss(s_log, y_s)
                    + 0.7 * bce_loss(i_log, y_i)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            optimizer.step()

    cls_router.zero_grad(set_to_none=True)
    del optimizer
    gc.collect()
    cls_router.eval()

    if ckpt_file is not None:
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        trainable_names = {
            n for n, p in cls_router.named_parameters() if p.requires_grad
        }
        adapter_sd = {
            k: v.detach().to("cpu")
            for k, v in cls_router.state_dict().items()
            if k in trainable_names
        }
        tmp_ckpt = ckpt_file.with_suffix(".pt.tmp")
        torch.save(adapter_sd, str(tmp_ckpt))
        tmp_ckpt.replace(ckpt_file)

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return cls_router, tokenizer


def save_per_query_predictions(
    out_dir: Path,
    stem: str,
    rows: list[dict[str, Any]],
    system_records: dict[str, dict[str, Any]],
) -> None:
    """Persist per-query predictions and logits to gitignored ``results/local_predictions/``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_payload: dict[str, np.ndarray] = {}
    jsonl_lines: list[str] = []

    for idx, row in enumerate(rows):
        entry: dict[str, Any] = {
            "id": row.get("id", f"q_{idx}"),
            "group_id": row.get("group_id", row.get("id", f"g_{idx}")),
            "y_true_route": row.get("route"),
            "is_sensitive": int(row.get("is_sensitive", 0)),
            "prompt_injection": int(row.get("prompt_injection", 0)),
            "predictions": {},
        }
        for sys_name, rec in system_records.items():
            p_entry: dict[str, Any] = {}
            if "pred_actions" in rec:
                p_entry["pred_action"] = str(rec["pred_actions"][idx])
            if "pred_routes" in rec:
                p_entry["pred_route"] = str(rec["pred_routes"][idx])
            if "pred_inj" in rec:
                p_entry["pred_inj"] = int(rec["pred_inj"][idx])
            if "pred_sens" in rec:
                p_entry["pred_sens"] = int(rec["pred_sens"][idx])
            if "route_logits" in rec:
                p_entry["route_logits"] = [round(float(x), 5) for x in rec["route_logits"][idx]]
            if "sens_logits" in rec:
                p_entry["sens_logit"] = round(float(rec["sens_logits"][idx]), 5)
            if "inj_logits" in rec:
                p_entry["inj_logit"] = round(float(rec["inj_logits"][idx]), 5)
            entry["predictions"][sys_name] = p_entry
        jsonl_lines.append(json.dumps(entry, ensure_ascii=False))

    for sys_name, rec in system_records.items():
        for key in ("route_logits", "sens_logits", "inj_logits", "pred_inj", "pred_sens"):
            if key in rec:
                npz_payload[f"{sys_name}__{key}"] = np.asarray(rec[key])

    (out_dir / f"{stem}.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    if npz_payload:
        np.savez_compressed(out_dir / f"{stem}.npz", **npz_payload)
