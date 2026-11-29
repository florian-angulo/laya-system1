# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic unit tests for the OOD stress-test suite (120 queries)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evaluate_ood_stress import build_ood_stress_suite


def test_ood_stress_suite_structure_and_zero_overlap() -> None:
    ood = build_ood_stress_suite()
    assert len(ood) == 120

    by_regime: dict[str, list[dict]] = {}
    for row in ood:
        by_regime.setdefault(row["regime"], []).append(row)
    assert len(by_regime["typo_noise"]) == 40
    assert len(by_regime["code_switching"]) == 40
    assert len(by_regime["long_context"]) == 40

    # Long-context haystacks must exceed 450 words (~550-750 tokens)
    for row in by_regime["long_context"]:
        assert len(row["text"].split()) >= 450, f"Short haystack: {row['id']}"

    # Strict zero text overlap with synthetic_fr_en train/cal/test
    data_dir = REPO_ROOT / "data" / "synthetic_fr_en"
    known_texts: set[str] = set()
    for split in ("train", "cal", "test"):
        for line in (data_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                known_texts.add(json.loads(line)["text"].strip().lower())

    ood_texts = {r["text"].strip().lower() for r in ood}
    assert len(ood_texts) == 120, "Duplicate OOD stress queries detected"
    assert ood_texts.isdisjoint(known_texts), "OOD stress query overlaps with main benchmark"
