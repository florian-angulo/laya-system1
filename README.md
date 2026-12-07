# Laya System 1

**Calibrated Non-Autoregressive Routing, Privacy Gating, and Sub-15ms Inference for Frugal Agentic Workflows**

- **Author:** Florian Angulo (Independent Researcher)
- **Code & Benchmark License:** `GNU AGPL-3.0-or-later` (see [LICENSE](LICENSE))
- **Synthetic Dataset License:** `CC BY-SA 4.0` (see [DATA_LICENSE](DATA_LICENSE))

> **Scope & Reproducibility Boundary:** This repository contains exclusively the generic non-autoregressive System 1 routing engine, three-way safety/privacy policy, LBFGS temperature calibration, synthetic FR/EN group-disjoint evaluation benchmark, and reproducible ONNX Runtime CUDA vs. PyTorch `bf16` SDPA profiling scripts. No personal, employer, or client data is included.

---

## Architecture Overview

```mermaid
flowchart LR
  IN["User Turn (1x at entry, 0x intra-turn)"] --> ENC["mmBERT-base Encoder (394.80M, 771.4 MiB)"]
  ENC --> H["5 Parallel Heads (0 tokens): route, mode, complexity, is_sensitive, prompt_injection"]
  H --> CAL["L-BFGS (T) + 2-DoF Platt Calibration"]
  CAL --> G1{"prompt_injection >= 0.50?"}
  G1 -- Yes --> R1["reject_injection (fail-closed)"]
  G1 -- No --> G2{"is_sensitive >= 0.55 or regex?"}
  G2 -- Yes --> R2["block_cloud (local confinement)"]
  G2 -- No --> G3{"conf >= 0.72?"}
  G3 -- Yes --> R3["auto_accept"]
  G3 -- No --> R4["escalate"]
```

Laya System 1 replaces autoregressive LLM-based routing with a single forward pass of a bidirectional multilingual encoder (`mmBERT-base` / ModernBERT-compatible, **0 generated tokens**) equipped with multi-task heads:

- `route`: categorical routing target (`direct_chat`, `local_search`, `code_edit`, `web_browse`, `local_private`, `reject_injection`)
- `agent_mode`: execution mode (`direct`, `tool_use`, `subagent`, `workflow`)
- `complexity`: continuous complexity score in `[0.0, 3.0]`
- `is_sensitive`: binary privacy/PII/secret probability
- `prompt_injection`: binary prompt-injection probability

### Three-Way Decision Policy

1. **`reject_injection`**: immediate rejection when `prompt_injection >= 0.50` or the route head predicts `reject_injection` (fail-closed on `NaN`/`Inf`).
2. **`block_cloud`**: strict local confinement when `is_sensitive >= 0.55`, the route head predicts `local_private`, or a generic deterministic secret/PII pattern matches (NFKC-normalized with invisible `Cf` characters stripped).
3. **`auto_accept` / `escalate`**: accept the predicted route when calibrated confidence `>= 0.72`; otherwise escalate (malformed routes/confidences fail closed with `allow_cloud=False`).

### Turn-Entry Prefix-Cache Contract

The router runs **out-of-band `1×` at user-turn entry** and **`0×` on intra-turn system-prompt mutations**, keeping append-only decoder prefixes byte-stable (untrusted tool observations $o_k$ can be screened out-of-band pre-append without mutating the preceding prefix).

---

## Repository Layout

```text
laya-system1-paper/
├── LICENSE
├── DATA_LICENSE
├── CITATION.cff
├── CONTRIBUTING.md
├── pyproject.toml
├── .github/workflows/
│   └── ci.yml              # Automated lint, pytest, reproducibility & boundary CI
├── src/laya_system1/
│   ├── __init__.py
│   ├── policy.py           # Three-way decision policy & generic deterministic guards
│   ├── calibration.py      # LBFGS temperature scaling & ECE / MCE / Brier / NLL metrics
│   └── model.py            # Multi-task non-autoregressive encoder & ONNX export helper
├── scripts/
│   ├── generate_synthetic_dataset.py   # Deterministic FR/EN group-disjoint generator (3,024 queries)
│   ├── synthetic_families_v2.py        # 384 v2 semantic expansion families (504 families total)
│   ├── benchmark_inference.py          # ONNX Runtime CUDA vs PyTorch bf16 SDPA + LBFGS ECE
│   ├── evaluate_public_baselines.py    # Multi-seed ablation & heuristic/LLM/encoder evaluation
│   ├── evaluate_external_real.py       # Zero-shot transfer on NotInject & InjecAgent benchmarks
│   ├── evaluate_adversarial_redteam.py # 150-query Adversarial Red-Team suite (Unicode, polyglot, splits)
│   ├── _router_eval_shared.py          # Shared policy & chunked max-score evaluation utilities
│   ├── evaluate_ood_stress.py          # Zero-shot OOD stress-test (typos, code-switch, long docs)
│   ├── build_release_archives.py       # Clean-room arXiv & JOSS tarball bundler (dist/)
│   └── check_public_boundary.py        # Public/private boundary & hygiene check
├── paper/
│   ├── main.tex                        # Preprint LaTeX manuscript
│   ├── paper.md                        # JOSS software companion manuscript
│   └── references.bib                  # Verified BibTeX bibliography
├── submission/
│   ├── COVER_LETTER.md                 # Area Chair cover letter (ACL/EMNLP & USENIX Security)
│   ├── ARR_CHECKLIST.md                # ACL Rolling Review Responsible NLP checklist
│   └── USENIX_ARTIFACT_APPENDIX.tex    # USENIX Security Artifact Evaluation appendix
├── results/
│   ├── benchmark_cuda_sm89.json        # Shared-tensor PyTorch bf16 vs ONNX fp32/fp16 control
│   ├── public_evaluation_sm89.json     # Multi-seed + LoRA 1.5B + ONNX fp32/fp16 evaluation
│   ├── external_real_sm89.json         # Zero-shot transfer on NotInject & InjecAgent
│   ├── adversarial_redteam_sm89.json   # Zero-shot 150-query Adversarial Red-Team benchmark
│   └── ood_stress_sm89.json            # Zero-shot OOD stress-test (120 unseen queries)
├── data/synthetic_fr_en/
│   ├── train.jsonl
│   ├── cal.jsonl
│   ├── test.jsonl
│   └── dataset_card.json
└── tests/
    ├── test_adversarial_redteam.py
    ├── test_dataset_and_calibration.py
    ├── test_external_real.py
    ├── test_joss_metadata.py
    └── test_ood_stress.py
```

---

## Quick Start

### 1. Regenerate the Synthetic FR/EN Group-Disjoint Dataset

```bash
uv run --extra dev python scripts/generate_synthetic_dataset.py
```

### 2. Run Unit Tests & Public-Boundary Check

```bash
uv run --extra dev pytest -q
uv run --extra dev python scripts/check_public_boundary.py
```

### 3. Run the Reproducible Benchmark (ONNX Runtime vs PyTorch + LBFGS Calibration)

**Synthetic / CPU-compatible dry run (zero external model download required):**

```bash
uv run --extra benchmark python scripts/benchmark_inference.py \
  --synthetic-backbone \
  --seq-lengths 128 256 512 1024 \
  --warmup 5 --runs 20 \
  --output results/benchmark_synthetic.json
```

**Full CUDA benchmark (`sm89` RTX 4070 Laptop 8 GB or any CUDA GPU) with an existing HuggingFace / local checkpoint and ONNX export:**

```bash
uv run --extra benchmark python scripts/benchmark_inference.py \
  --model-dir /path/to/encoder-checkpoint \
  --onnx-path /path/to/model.onnx \
  --device cuda \
  --seq-lengths 128 256 512 1024 2048 \
  --warmup 30 --runs 100 \
  --output results/benchmark_cuda_sm89.json
```

---

## Contributing & Community Guidelines

Contributions, bug reports, and reproducibility checks are welcome under our clean-room policy (100% synthetic data, zero private identifiers). See [CONTRIBUTING.md](CONTRIBUTING.md) for setup instructions and pre-submission checks.

## Citation

Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff), alongside the full technical manuscript ([paper/main.tex](paper/main.tex)) and JOSS software companion paper ([paper/paper.md](paper/paper.md)).
