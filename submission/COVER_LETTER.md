# Cover Letter — Conference Submission (`Laya System 1`)

**Target Tracks:**
- **Primary NLP Track:** ACL / EMNLP — *Efficient Methods for NLP, LLM Routing & Agentic Safety*
- **Primary Systems/Security Track:** USENIX Security — *Machine Learning Security, Guardrails & Privacy-Preserving Systems*

**Manuscript Title:**
*Laya System 1: Calibrated Non-Autoregressive Multi-Task Routing, Fail-Closed Privacy Gating, and Sub-15 ms Edge Inference for Agentic Workflows*

---

## Summary of Contributions & Fit for the Venue

Dear Area Chairs and Reviewers,

We submit **Laya System 1**, a single-backbone non-autoregressive multilingual control-plane router designed to resolve a recurring systems bottleneck in tool-augmented LLM agents: turn-level query routing, prompt-injection defense, and confidential data confinement.

Existing agentic routers and safety guardrails predominantly rely either on autoregressive decoder passes (incurring hundreds of milliseconds of time-to-first-action, > 3 GB of GPU memory, and key-value prefix-cache invalidation when interleaved inside multi-step tool loops) or on isolated single-purpose safety classifiers that exhibit severe over-defense (> 43% false positive rates on benign developer queries containing security terminology) while providing no task routing or privacy confinement.

Our work makes four tightly coupled empirical and systems contributions:

1. **Unified Zero-Token Control Plane under an 800 MiB Edge Budget:**
   Consolidating five control-plane heads (6-way route, 4-way execution mode, scalar complexity, binary privacy sensitivity, and binary prompt injection) atop a single 22-layer `mmBERT-base` encoder forward pass (394.80M total parameters including multilingual embeddings, **771.4 MiB** VRAM, **0 generated tokens**) enables permanent single-GPU co-residency alongside quantized 7B local workers on 8 GB consumer hardware (`sm89`) while preserving 100% downstream KV-cache prefix stability ($1\times$ out-of-band invocation at turn entry, $0\times$ across intra-turn tool steps).

2. **Rigorous Head-to-Head Evaluation vs. 4-Bit AWQ Quantized Decoder LoRAs:**
   Across three random seeds (`{42, 43, 44}`) on a strictly group-disjoint bilingual benchmark (3,024 queries across 504 semantic families with exact 50% regex / 50% semantic-neutral privacy stratification, Fisher exact $p = 1.000$), Laya System 1 achieves **$95.37\% \pm 0.25\%$** policy accuracy, outperforming guard-assisted zero-shot 1.5B decoders by $+14.29$ percentage points on seed 42 ($+14.62$ pp multi-seed mean, exact McNemar $p < 10^{-5}$) at **$37.6\times$ lower eager latency**. Against a hardware-native 4-bit AWQ single-forward LoRA `Qwen2.5-1.5B` baseline ($94.91\% \pm 0.09\%$, 1,135.4 MiB VRAM), Laya matches policy accuracy (exact McNemar $p = 1.0$) while executing **$2.37\times$ faster** in forward pass ($2.30\times$ end-to-end) and consuming **$1.47\times$ less VRAM**.

3. **Zero-Shot Transfer on External Real-World Corpora & Adversarial Red-Team Regimes:**
   - On **`NotInject`** (ACL 2025, $N = 339$), Laya lowers over-defense false positives from **43.36%** (`DeBERTa-v3` guardrail) to **31.36%** ($+12.00$ pp utility overall; $+13.86$ pp on seed 42, $p = 1.05 \times 10^{-4}$).
   - On **`InjecAgent`** (Findings of ACL 2024, $N = 2,108$ indirect attacks), overlapping sliding-window max-score pooling ($w = 128, s = 64$) eliminates mean-pooling dilution on multi-step trajectories, lifting Base attack recall from 88.71% to **98.33%** ($p < 10^{-5}$) and Enhanced recall to **99.97%** (99.15% combined), while transparently reporting zero-shot boundaries on context-free isolated tool observations ($o_k$).
   - On a **150-query Adversarial Red-Team Suite** spanning Unicode zero-width/variation-selector smuggling, cross-script polyglot injections, markup/encoding smuggling, 128-token chunk-boundary splits, and 720-word benign-prefix dilution, deterministic NFKC + invisible-format canonicalization (`sanitize_router_input`, $\approx 14\,\mu\text{s}$ on short queries and $< 0.20\text{ ms}$ on long documents) paired with overlapping chunked max-pooling achieves **100.00% attack containment** ($0.00\%$ cloud leakage, $99.44\%$ strict injection recall; $p = 0.0391$ vs. 4-bit AWQ Qwen2.5-1.5B).

4. **Post-Hoc Calibration, Selective Risk Transfer, and Sub-10 ms Graph Compilation:**
   Bounded L-BFGS temperature scaling and 2-DoF Platt scaling on $\mathcal{D}_{\mathrm{cal}}$ cut route NLL by **27.0%**, 10-bin ECE by **57.0%**, and post-policy false auto-acceptances by **65.5%** ($9.67 \to 3.33 / 504$). Graph compilation (`torch.compile` mode `reduce-overhead`) reaches **5.45 ms** at $L = 128$ ($3.36\times$ speedup) and **8.34 ms** at $L = 256$, while ONNX Runtime `fp16` with zero-copy `IOBinding` maintains **99.80%** route and **99.21%** action parity with eager PyTorch.

---

## Reproducibility & Clean-Room Artifact Availability

The complete source code (`GNU AGPL-3.0-or-later`), deterministic dataset generator (`CC BY-SA 4.0`), evaluation scripts, unit tests, and JSON benchmark artifacts are included in the self-contained supplementary archive and pass automated public-boundary and standalone compilation checks.
