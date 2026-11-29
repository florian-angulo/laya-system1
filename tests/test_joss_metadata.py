# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic checks for JOSS companion manuscript, CITATION.cff, and CI config."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import laya_system1
from laya_system1 import model as model_mod

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_citation_cff_matches_pyproject() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    cff_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")

    assert "cff-version: 1.2.0" in cff_text
    assert f"version: {pyproject['project']['version']}" in cff_text
    assert "license: AGPL-3.0-or-later" in cff_text
    assert "family-names: Angulo" in cff_text
    assert "given-names: Florian" in cff_text


def test_joss_paper_structure_citations_and_api_parity() -> None:
    paper_md = (REPO_ROOT / "paper" / "paper.md").read_text(encoding="utf-8")
    bib_text = (REPO_ROOT / "paper" / "references.bib").read_text(encoding="utf-8")

    # 1. Valid YAML frontmatter block
    assert paper_md.startswith("---\n")
    parts = paper_md.split("---\n", 2)
    assert len(parts) == 3, "Missing closing YAML frontmatter delimiter in paper/paper.md"
    frontmatter, body = parts[1], parts[2]

    for required_key in ("title:", "tags:", "authors:", "affiliations:", "date:", "bibliography: references.bib"):
        assert required_key in frontmatter, f"Missing {required_key} in paper/paper.md frontmatter"

    # 2. Required JOSS sections
    for section in (
        "# Summary",
        "# Statement of Need",
        "# Software Architecture and Functionality",
        "# Reproducible Evaluation and Performance Summary",
        "# References",
    ):
        assert section in body, f"Missing section {section!r} in paper/paper.md"

    # 3. JOSS target word count (250 to 1500 words)
    words = re.findall(r"\b\w+\b", body)
    assert 500 <= len(words) <= 1400, f"Unexpected JOSS body word count: {len(words)}"

    # 4. Every Pandoc [@key] citation resolves in paper/references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
    cited_keys = set(re.findall(r"@([A-Za-z0-9_:-]+)", body))
    unresolved = cited_keys - bib_keys
    assert not unresolved, f"Unresolved BibTeX citations in paper/paper.md: {sorted(unresolved)}"
    assert len(cited_keys) >= 10, f"Expected >= 10 cited references, got {len(cited_keys)}"

    # 5. Exported symbols referenced in paper.md exist in the package
    exported = set(dir(laya_system1)) | set(dir(model_mod))
    for sym in (
        "BackboneSpec",
        "build_multitask_router",
        "export_router_to_onnx",
        "convert_onnx_to_fp16",
        "TemperatureScaler",
        "compute_calibration_metrics",
        "decide_three_way",
        "detect_generic_sensitive_patterns",
    ):
        assert sym in exported, f"Symbol {sym} referenced in paper.md not found in laya_system1"


def test_ci_workflow_and_contributing_exist() -> None:
    ci_file = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    contrib_file = REPO_ROOT / "CONTRIBUTING.md"
    assert ci_file.is_file()
    assert contrib_file.is_file()

    ci_text = ci_file.read_text(encoding="utf-8")
    assert "ruff check" in ci_text
    assert "pytest" in ci_text
    assert "check_public_boundary.py" in ci_text
