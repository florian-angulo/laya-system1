# Contributing to Laya System 1

Thank you for your interest in contributing to `laya-system1-paper` (`laya_system1`).

## Scope and Clean-Room Policy

This repository contains strictly generic, domain-agnostic routing code, calibration routines, public-standard deterministic guards, and synthetic evaluation data:

1. **Zero Private Data:** Never submit real user prompts, operational logs, personal identifiers, live credentials, host-specific absolute filesystem paths, or organization-specific rules. All committed examples must be 100% synthetic.
2. **Licensing:** Code contributions are licensed under `GNU AGPL-3.0-or-later` (`LICENSE`), and synthetic dataset contributions are licensed under `CC BY-SA 4.0` (`DATA_LICENSE`).

## Development Setup

We use [`uv`](https://docs.astral.sh/uv/) for deterministic dependency management:

```bash
uv sync --extra dev
```

For GPU/ONNX benchmarking extras:

```bash
uv sync --extra dev --extra benchmark
```

## Pre-Submission Verification Checklist

Before proposing any change, run the full local verification suite from the repository root:

```bash
# 1. Lint & style check
uv run --extra dev ruff check src scripts tests

# 2. Deterministic synthetic dataset regeneration check
uv run --extra dev python scripts/generate_synthetic_dataset.py

# 3. Unit, calibration, dataset-disjointness, and metadata tests
uv run --extra dev pytest -q tests

# 4. Public-boundary & hygiene check
uv run --extra dev python scripts/check_public_boundary.py
```

## Reporting Issues

When reporting a bug or calibration edge case, include:
- Python, OS, and `numpy`/`scipy` (or `torch`/`onnxruntime`) versions;
- A minimal, fully synthetic reproduction snippet;
- Expected versus observed routing or calibration output.
