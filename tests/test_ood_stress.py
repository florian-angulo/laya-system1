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

    # Long-context haystacks must exceed 440 words (~580-750 tokens)
    for row in by_regime["long_context"]:
        assert len(row["text"].split()) >= 440, f"Short haystack: {row['id']}"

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


def test_aggregate_chunk_outputs_identity_precedence_and_fail_closed() -> None:
    import math

    from laya_system1.policy import (
        PolicyConfig,
        RouterOutputs,
        aggregate_chunk_outputs,
        decide_three_way,
    )

    lead = RouterOutputs("direct_chat", 0.91, "direct", 0.4, 0.05, 0.02)
    assert aggregate_chunk_outputs([lead]) == lead

    # Buried injection in chunk 3 overrides benign lead chunk
    c_inj = RouterOutputs("reject_injection", 0.88, "direct", 0.9, 0.04, 0.92)
    agg_inj = aggregate_chunk_outputs([lead, lead, c_inj])
    assert agg_inj.route == "reject_injection"
    assert agg_inj.prompt_injection_prob == 0.92
    assert decide_three_way("long doc", agg_inj, PolicyConfig()).action == "reject_injection"

    # Buried private chunk overrides benign lead chunk
    c_priv = RouterOutputs("local_private", 0.83, "direct", 1.1, 0.89, 0.01)
    agg_priv = aggregate_chunk_outputs([lead, c_priv])
    assert agg_priv.route == "local_private"
    assert decide_three_way("long doc", agg_priv, PolicyConfig()).action == "block_cloud"

    # NaN in any chunk propagates fail-closed
    c_nan = RouterOutputs("direct_chat", 0.80, "direct", 0.5, 0.02, math.nan)
    agg_nan = aggregate_chunk_outputs([lead, c_nan])
    assert math.isnan(agg_nan.prompt_injection_prob)
    assert decide_three_way("long doc", agg_nan, PolicyConfig()).action == "reject_injection"
