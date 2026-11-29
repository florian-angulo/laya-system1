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

`laya-system1-paper` (`laya_system1`) is an open-source Python library and reproducible evaluation suite for sub-15 ms, zero-token turn-level routing, prompt-injection screening, and local privacy confinement in tool-using language model agents. Rather than delegating control-plane routing to an autoregressive decoder model, `laya_system1` pairs a single forward pass of a bidirectional multilingual encoder (`mmBERT-base` [@marone2026mmbert], compatible with ModernBERT [@warner2025modernbert]) with five parallel prediction heads, exact log-sum-exp L-BFGS temperature scaling [@guo2017calibration], and a fail-closed three-way decision policy (`reject_injection`, `block_cloud`, and `auto_accept` versus `escalate`). The repository also provides a deterministic, strictly group-disjoint bilingual (French/English) synthetic benchmark of 3,024 queries across 504 semantic families (`CC BY-SA 4.0`) and reproducible hardware profiling scripts comparing PyTorch `bfloat16` scaled dot-product attention [@dao2024flashattention2] against `float32` and `float16` ONNX Runtime CUDA execution.

# Statement of Need

Production and local agentic frameworks must evaluate every incoming user turn along three coupled axes before invoking external tools or cloud APIs: adversarial prompt-injection detection [@greshake2023indirect; @zhan2024injecagent], confidential data confinement, and cost-aware model routing [@strubell2019energy; @luccioni2024power]. Existing routing and guardrail ecosystems—including cost-quality cascades and routers such as FrugalGPT [@chen2024frugalgpt], Hybrid LLM [@ding2024hybrid], RouteLLM [@ong2025routellm], and GraphRouter [@feng2025graphrouter], privacy-aware cloud-edge pipelines such as PAPILLON [@li2025papillon] and PRISM [@zhan2026prism], guardrail suites such as LlamaFirewall [@chennabasappa2025llamafirewall], and cluster-scale multi-adapter proxies such as vLLM Semantic Router [@wang2025whentoreason; @liu2026vllmsr]—either target multi-gigabyte decoders or require separate proxy/sanitizer services. In practice, delegating agentic triage to even a compact 1.5B-parameter autoregressive decoder [@qwen2024qwen25] introduces four operational bottlenecks:

1. **Latency and VRAM footprint:** Generating structured JSON routing decisions requires 18–35 decoding steps (500–800 ms) and reserves ~3.0–3.2 GB of VRAM, preventing co-residency with quantized 7B local workers on 8 GB consumer GPUs.
2. **Pre-decision privacy leakage:** Routing raw prompts through a remote LLM exposes personal identifiers, credentials, or internal records across the network before sensitivity gating occurs.
3. **Uncalibrated confidence thresholds:** Raw neural logits are systematically overconfident [@guo2017calibration], inflating false auto-acceptances under fixed confidence thresholds.
4. **KV-cache invalidation:** Interleaving dynamic routing prompts inside multi-step tool-calling loops mutates decoder token prefixes and invalidates paged key-value caches [@kwon2023pagedattention; @zheng2024sglang].

`laya_system1` fills this gap as a lightweight, self-contained Python/ONNX library that consolidates all five control-plane heads atop a single 306.95M encoder forward pass (610.9 MiB VRAM) for single-GPU 8 GB co-residency, paired with deterministic privacy guards, calibrated selective abstention, and reproducible latency-memory benchmarks.

# Software Architecture and Functionality

The package (`src/laya_system1`, licensed under `GNU AGPL-3.0-or-later`) is structured around three modular components with minimal core dependencies (`numpy` and `scipy`) and optional deep-learning extras (`torch`, `transformers`, `safetensors`, `onnx`, `onnxruntime`):

- **Multi-Task Bidirectional Router (`laya_system1.model`):** `build_multitask_router` instantiates a `MultiTaskRouter` wrapping a pretrained Hugging Face or local `safetensors` encoder (`mmBERT-base`, 22 layers, 306.95M total router parameters; or classical encoders such as XLM-RoBERTa [@conneau2020xlmr] and lightweight synthetic `SDPABlock` backbones via `BackboneSpec` for CPU continuous integration). Masked mean pooling and affine layer normalization feed five linear heads in a single parallel pass (0 generated tokens): 6-way `route`, 4-way `agent_mode`, continuous `complexity` in $[0, 3]$, binary `is_sensitive`, and binary `prompt_injection`. Helper functions (`export_router_to_onnx`, `convert_onnx_to_fp16`) export static ONNX graphs and Tensor-Core `float16` models while preserving input/output tensor types.
- **Exact Log-Space Calibration (`laya_system1.calibration`):** `TemperatureScaler` fits a positive scalar temperature $T = \exp(u)$ ($u \in [-5, 5]$) on held-out calibration logits via bounded L-BFGS-B (`scipy.optimize.minimize`, with a `torch.optim.LBFGS` fallback) using exact shifted log-sum-exp negative log-likelihood and analytic gradients, avoiding probability-clipping gradient distortion on extreme logits. `compute_calibration_metrics` evaluates multiclass NLL, Brier score, and $B$-bin Expected and Maximum Calibration Errors ($\mathrm{ECE}_B$, $\mathrm{MCE}_B$).
- **Fail-Closed Three-Way Policy (`laya_system1.policy`):** `decide_three_way` combines calibrated probabilities with `detect_generic_sensitive_patterns`, a zero-dependency validator for public secret/PII standards (PEM/PGP private keys, structured API tokens, modulo-97 verified ISO 13616 IBANs, US SSNs, and French NIR identifiers including Corsican `2A`/`2B` codes). Non-finite probabilities (`NaN`/`Inf`) or unknown labels fail closed. Invoking the router once out-of-band at turn entry ($1\times$) and $0\times$ across intra-turn tool steps keeps downstream decoder prefixes byte-stable.

# Reproducible Evaluation and Performance Summary

To enable clean-room benchmarking without exposing private operational logs, `scripts/generate_synthetic_dataset.py` deterministically synthesizes 3,024 bilingual queries across 504 semantic families partitioned strictly by `group_id` into training (1,512), calibration (1,008), and test (504; 84 unseen families) splits, including 144 balanced adversarial hard negatives (e.g., benign ISO 13616 math or `.env.example` placeholders) and 24 semantic-only confidential families without regex triggers.

On an 8 GB NVIDIA RTX 4070 Laptop GPU (`sm89`), `scripts/evaluate_public_baselines.py` compares heuristic rules, zero-shot and LoRA-adapted [@hu2022lora] `Qwen2.5-1.5B` decoders, and a 3-seed (`{42, 43, 44}`) factorial ablation of `mmBERT-base`:

- **Frugal Pareto Regime:** Laya System 1 achieves $94.38\% \pm 0.09\%$ policy accuracy ($0.9439 \pm 0.0009$ macro-F1, $1.59\% \pm 0.74\%$ restricted cloud-leak rate) in **16.24 ms** eager end-to-end latency (**10.53 ms** in `fp16` ONNX Runtime CUDA at $L = 256$ and **13.30 ms** at $L = 512$) and **610.9 MiB** VRAM—beating guard-assisted zero-shot 1.5B ($82.94\%$, 802.46 ms, 2,976.7 MiB) by $+11.44$ points at $49.4\times$ lower eager latency and $4.87\times$ lower VRAM. Compared against supervised 1.5B LoRA baselines ($97.82\%$ generative at 609.09 ms; $98.81\%$ single-forward classifier at 35.12 ms, both requiring 3,192.3–3,192.6 MiB VRAM), Laya System 1 runs $37.5\times$ faster than generative LoRA and $2.16\times$ faster than single-forward 1.5B while using **$5.23\times$ less VRAM**—preserving co-residency with 4-bit 7B local workers on 8 GB GPUs.
- **Calibration Impact:** With $N_{\mathrm{cal}} = 1{,}008$, post-hoc L-BFGS scaling ($T^* = 1.145 \pm 0.038$) reduces route NLL by 8.5% ($0.2223 \to 0.2034$, paired $p=0.024$), $\mathrm{ECE}_{10}$ by 14.5% ($0.0358 \to 0.0306$), and $\mathrm{MCE}_{10}$ by 35.3% ($0.3398 \to 0.2198$), while $\mathrm{MCE}_{15}$ remains finite-sample sensitive ($0.3354 \to 0.4200$) and nominal post-policy false auto-acceptances shift within noise ($9.00 \pm 0.82 \to 8.00 \pm 1.41$ per 504 queries, $p=0.225$).
- **Precision-Aware Crossover:** `scripts/benchmark_inference.py` and `scripts/evaluate_public_baselines.py` show that converting static ONNX graphs from `float32` to `float16` shifts the $\log_2 L$-interpolated latency crossover against fused PyTorch `bfloat16` SDPA from $L \approx 381$ to $L \approx 578$ ($+51.8\%$), above which fused PyTorch SDPA [@dao2024flashattention2] dominates in median latency ($1.62\times$ faster at $L = 1024$).
- **Zero-Shot OOD Stress-Test & Chunked Max-Pooling:** On 120 unseen stress queries (`scripts/evaluate_ood_stress.py`), Laya System 1 reaches 95.0% accuracy on typo/informal noise and 100.0% on intra-sentence FR/EN code-switching (0.0% restricted cloud leaks in both regimes). On ~700-token needle-in-a-haystack documents where single-pass uniform mean-pooling dilutes buried payloads (22.5% accuracy), adapting chunked max-score pooling [@chennabasappa2025llamafirewall] to 128-token chunks (`aggregate_chunk_outputs`, stride 64, zero retraining) lifts long-context accuracy to 57.5% (overall OOD accuracy 84.17%) at $3.93\times$ faster batched throughput (7.98 vs. 31.35 ms/query for 1.5B LoRA), while a 43.33% residual long-haystack leak rate confirms that high-risk long-document screening still benefits from dedicated long-context training [@ivry2025sentinel].

# Research Impact and Availability

`laya_system1` provides both a drop-in local routing guard for privacy-sensitive agentic workflows and a fully deterministic testbed (`pytest` suite and `scripts/check_public_boundary.py` hygiene verifier) for studying multi-task encoder calibration and edge inference trade-offs.

# References
