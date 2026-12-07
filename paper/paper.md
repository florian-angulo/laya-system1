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

`laya-system1-paper` (`laya_system1`) is an open-source Python library and reproducible evaluation suite for sub-15 ms, zero-token turn-level routing, prompt-injection screening, and local privacy confinement in tool-using language model agents. Rather than delegating control-plane routing to an autoregressive decoder model, `laya_system1` pairs a single forward pass of a bidirectional multilingual encoder (`mmBERT-base` [@marone2026mmbert], compatible with ModernBERT [@warner2025modernbert]) with five parallel prediction heads, exact log-sum-exp L-BFGS and 2-DoF Platt scaling [@guo2017calibration; @platt1999probabilistic], and a fail-closed three-way decision policy (`reject_injection`, `block_cloud`, and `auto_accept` versus `escalate`). The repository provides a strictly group-disjoint bilingual (French/English) synthetic benchmark of 3,024 queries across 504 semantic families with balanced privacy stratification (`CC BY-SA 4.0`), zero-shot evaluations on external attack benchmarks (`NotInject` [@li2025piguard] and `InjecAgent` [@zhan2024injecagent]), and reproducible hardware profiling scripts comparing eager PyTorch `bfloat16`, compiled PyTorch (`torch.compile`), and ONNX Runtime CUDA with zero-copy `IOBinding`.

# Statement of Need

Production and local agentic frameworks must evaluate every incoming user turn along three coupled axes before invoking external tools or cloud APIs: adversarial prompt-injection detection [@greshake2023indirect; @zhan2024injecagent], confidential data confinement, and cost-aware model routing [@strubell2019energy; @luccioni2024power]. Existing routing and guardrail ecosystems—including cost-quality cascades and routers such as FrugalGPT [@chen2024frugalgpt], Hybrid LLM [@ding2024hybrid], RouteLLM [@ong2025routellm], and GraphRouter [@feng2025graphrouter], privacy-aware cloud-edge pipelines such as PAPILLON [@li2025papillon] and PRISM [@zhan2026prism], guardrail suites such as Llama Guard [@inan2023llamaguard] and LlamaFirewall [@chennabasappa2025llamafirewall], and cluster-scale multi-adapter proxies such as vLLM Semantic Router [@wang2025whentoreason; @liu2026vllmsr]—either target multi-gigabyte decoders or require separate proxy/sanitizer services. In practice, delegating agentic triage to even a compact 1.5B-parameter autoregressive decoder [@qwen2024qwen25] introduces four operational bottlenecks:

1. **Latency and VRAM footprint:** Generating structured JSON routing decisions requires 18–35 decoding steps (500–800 ms) and reserves ~3.0–3.2 GB of VRAM in `bf16` (or ~1.14 GB in 4-bit AWQ [@lin2024awq]), preventing or constraining co-residency with quantized 7B local workers on 8 GB consumer GPUs.
2. **Pre-decision privacy leakage:** Routing raw prompts through a remote LLM exposes personal identifiers, credentials, or internal records across the network before sensitivity gating occurs.
3. **Uncalibrated confidence thresholds:** Raw neural logits are systematically overconfident [@guo2017calibration], inflating false auto-acceptances under fixed confidence thresholds.
4. **KV-cache invalidation:** Interleaving dynamic routing prompts inside multi-step tool-calling loops mutates decoder token prefixes and invalidates paged key-value caches [@kwon2023pagedattention; @zheng2024sglang].

`laya_system1` fills this gap as a lightweight, self-contained Python/ONNX library that consolidates all five control-plane heads atop a single 394.80M encoder forward pass (771.4 MiB VRAM) for single-GPU 8 GB co-residency, paired with deterministic privacy guards, calibrated selective abstention, and reproducible latency-memory benchmarks.

# Software Architecture and Functionality

The package (`src/laya_system1`, licensed under `GNU AGPL-3.0-or-later`) is structured around three modular components with minimal core dependencies (`numpy` and `scipy`) and optional deep-learning extras (`torch`, `transformers`, `safetensors`, `onnx`, `onnxruntime`):

- **Multi-Task Bidirectional Router (`laya_system1.model`):** `build_multitask_router` instantiates a `MultiTaskRouter` wrapping a pretrained Hugging Face or local `safetensors` encoder (`mmBERT-base`, 22 layers, 394.80M total router parameters including multilingual embeddings; or classical encoders such as XLM-RoBERTa [@conneau2020xlmr] and lightweight synthetic `SDPABlock` backbones via `BackboneSpec` for CPU continuous integration). Masked mean pooling and affine layer normalization feed five linear heads in a single parallel pass (0 generated tokens): 6-way `route`, 4-way `agent_mode`, continuous `complexity` in $[0, 3]$, binary `is_sensitive`, and binary `prompt_injection`. Helper functions (`export_router_to_onnx`, `convert_onnx_to_fp16`) export static ONNX graphs and Tensor-Core `float16` models while preserving input/output tensor types, with support for `torch.compile` graph optimization.
- **Exact Calibration and Selective Risk (`laya_system1.calibration`):** `TemperatureScaler` fits multiclass temperature $T = \exp(u)$ on held-out calibration logits via bounded L-BFGS-B using exact shifted log-sum-exp negative log-likelihood and analytic gradients. `PlattScaler` implements 2-DoF scale-and-shift calibration ($\sigma(a \cdot z + b)$) for asymmetric security heads. `compute_risk_coverage_aurc` measures Area Under the Risk-Coverage curve and excess risk (E-AURC), while `exact_mcnemar_test` and `stratified_cluster_bootstrap_ci` provide non-parametric paired hypothesis testing.
- **Fail-Closed Three-Way Policy (`laya_system1.policy`):** `decide_three_way` combines calibrated probabilities with `detect_generic_sensitive_patterns`, a zero-dependency validator for public secret/PII standards (PEM/PGP private keys, structured API tokens, modulo-97 verified ISO 13616 IBANs, US SSNs, and French NIR identifiers including Corsican `2A`/`2B` codes). Non-finite probabilities (`NaN`/`Inf`) or unknown labels fail closed. Invoking the router once out-of-band at turn entry ($1\times$) and $0\times$ across intra-turn tool steps keeps downstream decoder prefixes byte-stable. Overlapping chunked max-score pooling (`aggregate_chunk_outputs`, $w=128, s=64$) prevents mean-pooling dilution on long tool observations ($o_k$) and multi-step trajectories.

# Reproducible Evaluation and Performance Summary

To enable clean-room benchmarking without exposing private operational logs, `scripts/generate_synthetic_dataset.py` deterministically synthesizes 3,024 bilingual queries across 504 semantic families partitioned strictly by `group_id` into training (1,512), calibration (1,008), and test (504; 84 unseen families) splits with balanced privacy stratification (50% regex / 50% semantic-neutral).

On an 8 GB NVIDIA RTX 4070 Laptop GPU (`sm89`), evaluation scripts reproduce the full experimental campaign across three seeds (`{42, 43, 44}`):

- **Frugal Pareto Regime:** Laya System 1 achieves $95.37\% \pm 0.25\%$ policy accuracy ($0.9536 \pm 0.0025$ macro-F1, $1.99\% \pm 0.28\%$ restricted cloud-leak rate) in **19.28 ms** eager end-to-end latency (**5.45 ms** with `torch.compile` mode `reduce-overhead` at $L=128$, **8.34 ms** at $L=256$, and **11.61 ms** in `fp16` ONNX Runtime) and **771.4 MiB** VRAM. It significantly outperforms guard-assisted zero-shot 1.5B decoders by $+14.29$ percentage points on seed 42 ($p < 10^{-5}$, exact McNemar test; cluster-bootstrap 95% CI $[+9.33\%, +19.05\%]$; $+14.62$ pp multi-seed average) at $37.6\times$ lower eager latency. Compared against a 4-bit AWQ single-forward LoRA 1.5B classifier ($94.91\% \pm 0.09\%$, 1,135.4 MiB), Laya matches accuracy ($+0.46$ pt nominal difference, exact McNemar $p = 1.0$) while running **$2.37\times$ faster** (18.31 ms vs. 43.43 ms forward latency; $2.30\times$ faster end-to-end) in **$1.47\times$ lower VRAM**.
- **Calibration Impact:** 2-DoF Platt scaling and L-BFGS reduce route NLL by 27.0% ($0.2381 \to 0.1739$) and 10-bin ECE by 57.0% ($0.0356 \to 0.0153$), dropping post-policy false auto-acceptances by 65.5% ($9.67 \to 3.33$ per 504 queries) while sustaining 61.64% auto-accept coverage.
- **External Real-World Transfer:** On the public `NotInject` benchmark [@li2025piguard] ($N=339$), Laya System 1 exhibits a 31.36% over-defense false positive rate, preserving $+12.00$ percentage points of benign query utility overall ($+13.86$ pp on seed 42, $p = 1.05\times 10^{-4}$) over specialized safety classifiers (`DeBERTa-v3` guardrail at 43.36% over-defense FPR). On `InjecAgent` [@zhan2024injecagent] ($N=2{,}108$ attacks), chunked max-score pooling over multi-step agent trajectories raises injection detection from 88.71% to **98.33%** ($p < 10^{-5}$), achieving 99.15% overall detection across base and enhanced attacks.
- **Hardware Optimization:** `scripts/benchmark_inference.py` demonstrates that compiled PyTorch (`torch.compile` mode `reduce-overhead`) slashes kernel launch overhead ($3.36\times$ speedup at $L=128$), while ONNX Runtime `fp16` with zero-copy `IOBinding` delivers 99.80% route agreement and 99.21% action agreement with eager PyTorch.

# Research Impact and Availability

`laya_system1` provides both a drop-in local routing guard for privacy-sensitive agentic workflows and a fully deterministic testbed (`pytest` suite and `scripts/check_public_boundary.py` hygiene verifier) for studying multi-task encoder calibration and edge inference trade-offs.

# References
