# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generic multi-task non-autoregressive System 1 encoder & ONNX export helper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from laya_system1.policy import AGENT_MODES, ROUTES


@dataclass(frozen=True)
class BackboneSpec:
    """Configuration for a synthetic or HuggingFace encoder backbone."""

    vocab_size: int = 32768
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    max_position_embeddings: int = 2048
    num_routes: int = len(ROUTES)
    num_agent_modes: int = len(AGENT_MODES)


def build_multitask_router(
    model_dir: str | Path | None = None,
    spec: BackboneSpec | None = None,
) -> Any:
    """Instantiate a PyTorch multi-task non-autoregressive routing encoder.

    If ``model_dir`` is provided, loads a local HuggingFace-compatible encoder
    (``trust_remote_code=False``). Otherwise builds a clean PyTorch Transformer
    encoder matching ``BackboneSpec`` (defaulting to base-encoder dimensions)
    using PyTorch native SDPA (``F.scaled_dot_product_attention``) for
    reproducible latency/memory benchmarking without private weights.
    """
    import torch
    from torch import nn

    cfg = spec or BackboneSpec()

    class MultiTaskRouter(nn.Module):
        def __init__(self, encoder: nn.Module, hidden_size: int, is_hf: bool) -> None:
            super().__init__()
            self.encoder = encoder
            self.is_hf = is_hf
            self.norm = nn.LayerNorm(hidden_size)
            self.route_head = nn.Linear(hidden_size, cfg.num_routes)
            self.mode_head = nn.Linear(hidden_size, cfg.num_agent_modes)
            self.complexity_head = nn.Linear(hidden_size, 1)
            self.sensitive_head = nn.Linear(hidden_size, 1)
            self.injection_head = nn.Linear(hidden_size, 1)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if self.is_hf:
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                hidden = out.last_hidden_state
            else:
                hidden = self.encoder(input_ids, attention_mask)
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            pooled = self.norm(pooled)
            route_logits = self.route_head(pooled)
            mode_logits = self.mode_head(pooled)
            complexity = torch.sigmoid(self.complexity_head(pooled)).squeeze(-1) * 3.0
            sensitive_logit = self.sensitive_head(pooled).squeeze(-1)
            injection_logit = self.injection_head(pooled).squeeze(-1)
            return route_logits, mode_logits, complexity, sensitive_logit, injection_logit

    if model_dir is not None:
        from transformers import AutoConfig, AutoModel

        mdir = Path(model_dir)
        if (mdir / "encoder" / "config.json").is_file() and (mdir / "model.safetensors").is_file():
            from safetensors.torch import load_file

            hf_cfg = AutoConfig.from_pretrained(str(mdir / "encoder"), trust_remote_code=False)
            hf_encoder = AutoModel.from_config(hf_cfg)
            raw_sd = load_file(str(mdir / "model.safetensors"))
            enc_sd = {
                k[len("encoder.") :]: v for k, v in raw_sd.items() if k.startswith("encoder.")
            }
            hf_encoder.load_state_dict(enc_sd, strict=True)
        else:
            hf_encoder = AutoModel.from_pretrained(str(mdir), trust_remote_code=False)
        hidden_size = int(getattr(hf_encoder.config, "hidden_size", cfg.hidden_size))
        return MultiTaskRouter(hf_encoder, hidden_size=hidden_size, is_hf=True)

    class SDPABlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_heads = cfg.num_attention_heads
            self.head_dim = cfg.hidden_size // cfg.num_attention_heads
            self.ln1 = nn.LayerNorm(cfg.hidden_size)
            self.qkv = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size)
            self.proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
            self.ln2 = nn.LayerNorm(cfg.hidden_size)
            self.ffn = nn.Sequential(
                nn.Linear(cfg.hidden_size, cfg.intermediate_size),
                nn.GELU(),
                nn.Linear(cfg.intermediate_size, cfg.hidden_size),
            )

        def forward(
            self,
            x: torch.Tensor,
            attn_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            bsz, seq_len, dim = x.shape
            h = self.ln1(x)
            qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            attn = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            attn = attn.transpose(1, 2).reshape(bsz, seq_len, dim)
            x = x + self.proj(attn)
            x = x + self.ffn(self.ln2(x))
            return x

    class SDPATransformerEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.pos_emb = nn.Embedding(cfg.max_position_embeddings, cfg.hidden_size)
            self.layers = nn.ModuleList([SDPABlock() for _ in range(cfg.num_hidden_layers)])

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            seq_len = input_ids.shape[1]
            pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
            x = self.tok_emb(input_ids) + self.pos_emb(pos)
            # Avoid data-dependent host sync during ONNX tracing or torch.compile graph capture
            attn_mask = None
            is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
            if is_compiling or (not torch.jit.is_tracing() and bool((attention_mask == 0).any())):
                attn_mask = attention_mask.bool().unsqueeze(1).unsqueeze(2)
            for layer in self.layers:
                x = layer(x, attn_mask=attn_mask)
            return x

    return MultiTaskRouter(SDPATransformerEncoder(), hidden_size=cfg.hidden_size, is_hf=False)


def export_router_to_onnx(
    model: Any,
    output_path: str | Path,
    seq_len: int = 128,
    opset: int = 17,
) -> Path:
    """Export a MultiTaskRouter to ONNX with dynamic batch and sequence axes."""
    import torch

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().to("cpu", dtype=torch.float32)
    dummy_ids = torch.ones((1, seq_len), dtype=torch.long)
    dummy_mask = torch.ones((1, seq_len), dtype=torch.long)

    enc_cfg = getattr(getattr(model_cpu, "encoder", None), "config", None)
    prev_attn_impl = getattr(enc_cfg, "_attn_implementation", None) if enc_cfg is not None else None
    if enc_cfg is not None and prev_attn_impl is not None:
        enc_cfg._attn_implementation = "eager"

    try:
        torch.onnx.export(
            model_cpu,
            (dummy_ids, dummy_mask),
            str(out),
            opset_version=opset,
            input_names=["input_ids", "attention_mask"],
            output_names=[
                "route_logits",
                "mode_logits",
                "complexity",
                "sensitive_logit",
                "injection_logit",
            ],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "route_logits": {0: "batch_size"},
                "mode_logits": {0: "batch_size"},
                "complexity": {0: "batch_size"},
                "sensitive_logit": {0: "batch_size"},
                "injection_logit": {0: "batch_size"},
            },
            dynamo=False,
        )
    finally:
        if enc_cfg is not None and prev_attn_impl is not None:
            enc_cfg._attn_implementation = prev_attn_impl
    return out


def convert_onnx_to_fp16(input_onnx_path: str | Path, output_onnx_path: str | Path) -> Path:
    """Convert an exported FP32 ONNX graph to FP16 while preserving I/O tensor types."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    out = Path(output_onnx_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_fp32 = onnx.load(str(input_onnx_path))
    model_fp16 = convert_float_to_float16(model_fp32, keep_io_types=True)
    onnx.save(model_fp16, str(out))
    return out
