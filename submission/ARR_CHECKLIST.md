# ACL Rolling Review (ARR) — Responsible NLP Research Checklist

**Manuscript:** *Laya System 1: Calibrated Non-Autoregressive Multi-Task Routing, Fail-Closed Privacy Gating, and Sub-15 ms Edge Inference for Agentic Workflows*

---

## A. For Every Submission

- **A1. Did you describe the limitations of your work?**
  **Yes — Section 6 (`\label{sec:discussion}`, paragraph *Limitations*).**
  We explicitly document four concrete operational limitations:
  1. Conservative fail-closed window aggregation on unstructured > 500-word haystacks trades off nominal route accuracy (36.67%) to guarantee 0.00% cloud leakage, motivating token/span-level long-context heads.
  2. Engineering trade-offs against full-precision `bf16` 1.5B single-forward LoRA decoders (which reach higher in-domain accuracy at $3.85\times$ higher VRAM: 2,969 MiB vs. 771.4 MiB) and 4-bit AWQ decoders ($2.37\times$ slower forward latency).
  3. Zero-shot recall limits on isolated context-free tool observations (`InjecAgent` $o_k$ Base TPR 38.17% without trajectory framing vs. 98.33% on full trajectories) and multi-layer cipher/Base64 payloads.
  4. Primary training coverage focused on French and English, requiring dedicated typological expansion for low-resource scripts.

- **A2. Did you discuss any potential risks and ethical considerations of your work?**
  **Yes — Section 6 (`\label{sec:discussion}`, paragraph *Ethical Considerations*).**
  We analyze asymmetric failure modes in privacy confinement (false negatives risking confidential data exfiltration to external APIs vs. false positives causing over-defense) and verify that all PII/secret strings in our released benchmark (`train.jsonl`, `cal.jsonl`, `test.jsonl`) are 100% synthetic patterns validated by deterministic hygiene checks (`scripts/check_public_boundary.py`).

- **A3. Do the abstract and introduction accurately reflect the paper's claims and scope?**
  **Yes — Abstract and Section 1 (`\label{sec:intro}`).**
  Latency claims explicitly distinguish eager end-to-end execution (19.28 ms), compiled `reduce-overhead` execution (5.45 ms at $L=128$, 8.34 ms at $L=256$, `dynamic=False` per sequence length), and ONNX `fp16` execution (11.61–14.45 ms for $L \le 256$). Parameter counts report exact measured router totals (394.80M = `394,797,069` parameters including multilingual embeddings).

---

## B. Did You Use or Create Scientific Artifacts?

- **B1. Did you cite the creators of all artifacts you used?**
  **Yes — Section 4 & `paper/references.bib`.**
  All 50+ cited works and software/data artifacts are formally cited with verified venues/identifiers, including ModernBERT (`warner2025modernbert`), mmBERT (`marone2026mmbert`), Qwen2.5 (`qwen2024qwen25`), AWQ (`lin2024awq`), DeBERTaV3 (`he2023debertav3`), PyTorch 2 (`ansel2024pytorch2`), `NotInject` (`li2025piguard`), and `InjecAgent` (`zhan2024injecagent`).

- **B2. Did you discuss the license or terms for use and distribution of artifacts?**
  **Yes — Section 6, `LICENSE`, and `DATA_LICENSE`.**
  Code is released under `GNU AGPL-3.0-or-later`; the synthetic bilingual benchmark (`data/synthetic_fr_en/`) is released under `CC BY-SA 4.0`. External benchmarks (`NotInject`, `InjecAgent`) and pretrained weights (`mmBERT-base`, `Qwen2.5-1.5B-Instruct`, `protectai/deberta-v3-base-prompt-injection-v2`) are used strictly under their respective open-source licenses for academic evaluation.

- **B3. Did you check that your released dataset contains no personally identifiable information or offensive content?**
  **Yes.**
  All 3,024 synthetic benchmark queries, 120 OOD stress queries, and 150 adversarial Red-Team queries are generated deterministically by code (`scripts/generate_synthetic_dataset.py`, `scripts/evaluate_ood_stress.py`, `scripts/evaluate_adversarial_redteam.py`) using synthetic placeholders and ISO-13616 test checksums. `scripts/check_public_boundary.py` scans 100% of repository files for host paths and real credential formats (`0 violations`).

- **B4. Did you provide documentation/statistics for created datasets?**
  **Yes — Section 4.1 & `data/synthetic_fr_en/dataset_card.json`.**
  Exact split sizes (1,512 train / 1,008 cal / 504 test), zero `group_id` overlap across 504 semantic families, language balance (50% French / 50% English), and balanced privacy stratification (50% regex-bearing / 50% semantic-neutral across all splits; Fisher exact $p = 1.000$) are documented and enforced by unit tests (`tests/test_dataset_and_calibration.py`).

---

## C. Computational Experiments

- **C1. Did you report model size, hardware infrastructure, and total compute budget?**
  **Yes — Sections 3.1, 4.1, and 5.**
  - Hardware: Single consumer laptop GPU — NVIDIA GeForce RTX 4070 Laptop (8 GB GDDR6 VRAM, `sm89`), Linux kernel 6.18 (WSL2), Python 3.12, PyTorch 2.14 (`cu130`), ONNX Runtime 1.32.
  - Parameter counts: `mmBERT-base` router = 394.80M (`394,797,069`); `DeBERTa-v3` guardrail = 184.42M; `Qwen2.5-1.5B` LoRA = 1.54B.
  - Compute budget: Full 3-seed training, baseline fine-tuning, external real-world evaluation, OOD stress testing, adversarial Red-Team evaluation, and hardware profiling complete in **< 2.0 GPU-hours total** on a single 8 GB laptop GPU.

- **C2. Did you report descriptive statistics (mean $\pm$ std) across multiple random seeds and statistical significance tests?**
  **Yes — Section 4 (`Tables 1–6`) & `src/laya_system1/calibration.py`.**
  - All trained neural models (`mmBERT-base`, `Qwen2.5-1.5B` 4-bit AWQ LoRA, `Qwen2.5-1.5B` `bf16` LoRA) are trained and evaluated across three independent seeds (`{42, 43, 44}`) with mean $\pm$ std reported.
  - Paired comparisons report exact two-sided binomial McNemar $p$-values (`exact_mcnemar_test`) and stratified cluster-bootstrap 95% confidence intervals ($B = 10,000$ resamples clustered by `group_id` via `stratified_cluster_bootstrap_ci`).

- **C3. Are all hyperparameters, calibration bounds, and thresholds explicitly specified?**
  **Yes — Sections 3.2, 3.3, 4.1 & `results/public_evaluation_sm89.json`.**
  Learning rates, batch sizes, epochs (12 encoder, 10 single-fwd LoRA, 6 generative LoRA), LoRA rank ($r=8, \alpha=16$), L-BFGS temperature bounds ($T \in [\exp(-5), \exp(5)]$), 2-DoF Platt bounds ($a \in [\exp(-5), \exp(5)], b \in [-10, 10], \lambda = 10^{-4}$), and three-way policy thresholds ($\tau_{\mathrm{inj}} = 0.50, \tau_{\mathrm{sens}} = 0.55, \tau_{\mathrm{acc}} = 0.72$) are fixed and versioned in code.
