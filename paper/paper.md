---
title: 'Laya System 1: A Calibrated Non-Autoregressive Routing and Local Privacy Gating Library for Frugal Agentic Workflows'
tags:
  - Python
  - machine learning
  - agentic workflows
  - uncertainty calibration
  - prompt injection
  - privacy-preserving AI
  - ONNX Runtime
authors:
  - name: Florian Angulo
    affiliation: 1
affiliations:
  - name: Independent Researcher, France
    index: 1
date: 29 November 2026
bibliography: references.bib
---

# Summary

`laya-system1-paper` (`laya_system1`) is an open-source Python library and reproducible evaluation suite for sub-15 ms, zero-token turn-level routing, prompt-injection screening, and local privacy confinement in tool-using language model agents. Rather than delegating control-plane routing to an autoregressive decoder model, `laya_system1` pairs a single forward pass of a bidirectional multilingual encoder (`mmBERT-base` [@marone2026mmbert], compatible with ModernBERT [@warner2025modernbert]) with five parallel prediction heads, exact log-sum-exp L-BFGS temperature scaling [@guo2017calibration], and a fail-closed three-way decision policy (`reject_injection`, `block_cloud`, and `auto_accept` versus `escalate`). The repository also provides a deterministic, strictly group-disjoint bilingual (French/English) synthetic benchmark of 720 queries across 120 semantic families (`CC BY-SA 4.0`) and reproducible hardware profiling scripts comparing PyTorch `bfloat16` scaled dot-product attention [@dao2024flashattention2] against `float32` and `float16` ONNX Runtime CUDA execution.

# Statement of Need

Production and local agentic frameworks must evaluate every incoming user turn along three coupled axes before invoking external tools or cloud APIs: adversarial prompt-injection detection [@greshake2023indirect], confidential data confinement, and cost-aware model routing [@strubell2019energy; @luccioni2024power]. Existing open-source routers such as FrugalGPT [@chen2024frugalgpt], Hybrid LLM [@ding2024hybrid], and RouteLLM [@ong2025routellm] focus primarily on binary cost-quality selection between cloud decoders. In practice, delegating agentic triage to even a compact 1.5B-parameter autoregressive decoder introduces four operational bottlenecks:

1. **Latency and VRAM footprint:** Generating structured JSON routing decisions requires 18–35 decoding steps (500–800 ms) and reserves ~3.0–3.2 GB of VRAM, preventing co-residency with quantized 7B local workers on 8 GB consumer GPUs.
2. **Pre-decision privacy leakage:** Routing raw prompts through a remote LLM exposes personal identifiers, credentials, or internal records across the network before sensitivity gating occurs.
3. **Uncalibrated confidence thresholds:** Raw neural logits are systematically overconfident [@guo2017calibration], inflating false auto-acceptances under fixed confidence thresholds.
4. **KV-cache invalidation:** Interleaving dynamic routing prompts inside multi-step tool-calling loops mutates decoder token prefixes and invalidates paged key-value caches [@kwon2023pagedattention].

`laya_system1` addresses these gaps for researchers and engineers building local-first or hybrid cloud-edge agentic systems who need deterministic privacy guards, calibrated selective abstention, and reproducible latency-memory benchmarks on commodity hardware.

# Software Architecture and Functionality

The package (`src/laya_system1`, licensed under `GNU AGPL-3.0-or-later`) is structured around three modular components with minimal core dependencies (`numpy` and `scipy`) and optional deep-learning extras (`torch`, `transformers`, `safetensors`, `onnx`, `onnxruntime`):

- **Multi-Task Bidirectional Router (`laya_system1.model`):** `build_multitask_router` instantiates a `MultiTaskRouter` wrapping a pretrained Hugging Face or local `safetensors` encoder (`mmBERT-base`, 22 layers, 306.95M total router parameters; or classical encoders such as XLM-RoBERTa [@conneau2020xlmr] and lightweight synthetic `SDPABlock` backbones via `BackboneSpec` for CPU continuous integration). Masked mean pooling and affine layer normalization feed five linear heads in a single parallel pass (0 generated tokens): 6-way `route`, 4-way `agent_mode`, continuous `complexity` in $[0, 3]$, binary `is_sensitive`, and binary `prompt_injection`. Helper functions (`export_router_to_onnx`, `convert_onnx_to_fp16`) export static ONNX graphs and Tensor-Core `float16` models while preserving input/output tensor types.
- **Exact Log-Space Calibration (`laya_system1.calibration`):** `TemperatureScaler` fits a positive scalar temperature $T = \exp(u)$ ($u \in [-5, 5]$) on held-out calibration logits via bounded L-BFGS-B (`scipy.optimize.minimize`, with a `torch.optim.LBFGS` fallback) using exact shifted log-sum-exp negative log-likelihood and analytic gradients, avoiding probability-clipping gradient distortion on extreme logits. `compute_calibration_metrics` evaluates multiclass NLL, Brier score, and $B$-bin Expected and Maximum Calibration Errors ($\mathrm{ECE}_B$, $\mathrm{MCE}_B$).
- **Fail-Closed Three-Way Policy (`laya_system1.policy`):** `decide_three_way` combines calibrated probabilities with `detect_generic_sensitive_patterns`, a zero-dependency validator for public secret/PII standards (PEM/PGP private keys, structured API tokens, modulo-97 verified ISO 13616 IBANs, US SSNs, and French NIR identifiers including Corsican `2A`/`2B` codes). Non-finite probabilities (`NaN`/`Inf`) or unknown labels fail closed. Invoking the router once out-of-band at turn entry ($1\times$) and $0\times$ across intra-turn tool steps keeps downstream decoder prefixes byte-stable.

# Reproducible Evaluation and Performance Summary

To enable clean-room benchmarking without exposing private operational logs, `scripts/generate_synthetic_dataset.py` deterministically synthesizes 720 bilingual queries across 120 semantic families partitioned strictly by `group_id` into training (432), calibration (144), and test (144; 24 unseen families) splits, including 48 balanced adversarial hard negatives (e.g., benign ISO 13616 math or `.env.example` placeholders).

On an 8 GB NVIDIA RTX 4070 Laptop GPU (`sm89`), `scripts/evaluate_public_baselines.py` compares heuristic rules, zero-shot and LoRA-adapted [@hu2022lora] `Qwen2.5-1.5B` decoders, and a 3-seed (`{42, 43, 44}`) factorial ablation of `mmBERT-base`:

- **Frugal Pareto Regime:** Laya System 1 achieves $86.81\% \pm 0.98\%$ policy accuracy ($0.8660 \pm 0.0102$ macro-F1) in **13.42 ms** median end-to-end latency (**10.30 ms** in `fp16` ONNX Runtime CUDA at $L = 256$) and **612.9 MiB** VRAM—beating guard-assisted zero-shot 1.5B ($76.39\%$, 718.46 ms, 2,976.8 MiB) by $+10.42$ points at $53.5\times$ lower latency and $4.86\times$ lower VRAM. Compared against supervised 1.5B LoRA baselines ($93.06\%$ generative at 520.88 ms; $90.28\%$ single-forward classifier at 29.44 ms, both requiring 3,202.6–3,202.8 MiB VRAM), Laya System 1 uses **$5.23\times$ less VRAM**—preserving co-residency with 4-bit 7B local models on 8 GB GPUs—and attains higher prompt-injection F1 than the unidirectional 1.5B classifier ($0.8656$ vs. $0.8000$).
- **Calibration Impact:** Post-hoc L-BFGS scaling ($T^* = 1.543 \pm 0.070$) reduces NLL by 12.9%, $\mathrm{ECE}_{10}$ by 31.3% ($0.0662 \to 0.0455$), and post-policy false auto-acceptances by 30.8% ($8.67 \to 6.00$).
- **Precision-Aware Crossover:** `scripts/benchmark_inference.py` shows that converting static ONNX graphs from `float32` to `float16` shifts the latency crossover against fused PyTorch `bfloat16` SDPA from $L \approx 294$ to $L \approx 462$, above which FlashAttention/SDPA [@dao2024flashattention2] dominates ($1.74\times$ faster at $L = 1024$).

# Research Impact and Availability

`laya_system1` provides both a drop-in local routing guard for privacy-sensitive agentic workflows and a fully deterministic testbed (`pytest` suite and `scripts/check_public_boundary.py` hygiene verifier) for studying multi-task encoder calibration and edge inference trade-offs.

# References
