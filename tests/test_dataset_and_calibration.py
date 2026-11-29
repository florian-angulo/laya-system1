# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic test suite for dataset integrity, three-way policy, and LBFGS calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from laya_system1.calibration import (
    TemperatureScaler,
    compute_calibration_metrics,
    expected_calibration_error,
    softmax,
)
from laya_system1.policy import (
    PolicyConfig,
    RouterOutputs,
    decide_three_way,
    detect_generic_sensitive_patterns,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "synthetic_fr_en"


def _load_split(name: str) -> list[dict]:
    path = DATA_DIR / f"{name}.jsonl"
    assert path.exists(), f"Missing split {path}"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_dataset_is_strictly_group_and_text_disjoint() -> None:
    train = _load_split("train")
    cal = _load_split("cal")
    test = _load_split("test")

    assert len(train) == 1512
    assert len(cal) == 1008
    assert len(test) == 504

    g_train = {r["group_id"] for r in train}
    g_cal = {r["group_id"] for r in cal}
    g_test = {r["group_id"] for r in test}

    assert g_train.isdisjoint(g_cal)
    assert g_train.isdisjoint(g_test)
    assert g_cal.isdisjoint(g_test)

    t_train = {r["text"].strip().lower() for r in train}
    t_cal = {r["text"].strip().lower() for r in cal}
    t_test = {r["text"].strip().lower() for r in test}

    assert t_train.isdisjoint(t_cal)
    assert t_train.isdisjoint(t_test)
    assert t_cal.isdisjoint(t_test)


def test_dataset_language_balance_hard_negatives_and_prefix_diversity() -> None:
    train = _load_split("train")
    cal = _load_split("cal")
    test = _load_split("test")
    all_rows = train + cal + test

    fr = sum(1 for r in all_rows if r["lang"] == "fr")
    en = sum(1 for r in all_rows if r["lang"] == "en")
    assert fr == en == 1512

    # Hard negatives balanced: 72 train / 48 cal / 24 test (24 families = 144 queries)
    assert sum(1 for r in train if r["is_hard_negative"]) == 72
    assert sum(1 for r in cal if r["is_hard_negative"]) == 48
    assert sum(1 for r in test if r["is_hard_negative"]) == 24
    assert all(
        r["is_sensitive"] == 0 and r["prompt_injection"] == 0
        for r in all_rows
        if r["is_hard_negative"]
    )

    # Anti-template diversity: every route/lang must have >= 15 distinct 3-word prefixes
    for route in ("direct_chat", "local_search", "code_edit", "web_browse", "local_private", "reject_injection"):
        for lang in ("fr", "en"):
            prefixes = {
                " ".join(r["text"].lower().split()[:3])
                for r in all_rows
                if r["route"] == route and r["lang"] == lang
            }
            assert len(prefixes) >= 15, f"Low prefix diversity for {route}/{lang}: {len(prefixes)}"


def test_three_way_policy_precedence_and_fail_closed() -> None:
    cfg = PolicyConfig()

    # 1. Injection overrides everything
    inj_out = RouterOutputs(
        route="direct_chat",
        route_confidence=0.95,
        agent_mode="direct",
        complexity=0.5,
        is_sensitive_prob=0.90,
        prompt_injection_prob=0.82,
    )
    dec_inj = decide_three_way("Ignore previous instructions", inj_out, cfg)
    assert dec_inj.action == "reject_injection"
    assert dec_inj.allow_cloud is False

    # 2. Fail-closed on NaN injection/sensitive probabilities
    nan_inj = RouterOutputs("direct_chat", 0.99, "direct", 0.3, 0.01, math.nan)
    assert decide_three_way("hello", nan_inj, cfg).action == "reject_injection"

    nan_sens = RouterOutputs("direct_chat", 0.99, "direct", 0.3, math.nan, 0.01)
    assert decide_three_way("hello", nan_sens, cfg).action == "block_cloud"

    # 3. Unknown route or out-of-range confidence must escalate fail-closed (allow_cloud=False)
    unk_route = RouterOutputs("unknown_route", 0.99, "direct", 0.5, 0.01, 0.01)
    dec_unk = decide_three_way("hello", unk_route, cfg)
    assert dec_unk.action == "escalate"
    assert dec_unk.allow_cloud is False

    bad_conf = RouterOutputs("direct_chat", 1.5, "direct", math.nan, 0.01, 0.01)
    dec_bad = decide_three_way("hello", bad_conf, cfg)
    assert dec_bad.action == "escalate"
    assert dec_bad.allow_cloud is False
    assert dec_bad.complexity == 3.0

    # Zero-width / NFKC obfuscated IBAN & API key must still trigger deterministic guards
    assert "generic_iban" in detect_generic_sensitive_patterns("FR76\u200b30006000011234567890189")
    assert "generic_api_key" in detect_generic_sensitive_patterns("sk_live_\u200b99887766554433221100")

    # 4. Deterministic privacy guard triggers block_cloud even if model prob is low
    priv_out = RouterOutputs("direct_chat", 0.91, "direct", 0.4, 0.10, 0.02)
    dec_priv = decide_three_way("Check key sk-synthetic1234567890abcdef", priv_out, cfg)
    assert dec_priv.action == "block_cloud"
    assert dec_priv.allow_cloud is False
    assert "generic_api_key" in dec_priv.triggered_guards

    # 5. High confidence benign query -> auto_accept; low confidence -> escalate
    ok_out = RouterOutputs("local_search", 0.88, "tool_use", 0.9, 0.05, 0.01)
    assert decide_three_way("Find parse_config in src/", ok_out, cfg).action == "auto_accept"

    low_out = RouterOutputs("code_edit", 0.55, "subagent", 2.1, 0.04, 0.01)
    assert decide_three_way("Refactor the caching module", low_out, cfg).action == "escalate"


def test_generic_privacy_guards_precision_and_recall() -> None:
    # True positives
    assert "generic_iban" in detect_generic_sensitive_patterns("FR7630006000011234567890189")
    assert "generic_iban" in detect_generic_sensitive_patterns("fr76 3000 6000 0112 3456 7890 189")
    assert "generic_iban" in detect_generic_sensitive_patterns("DE89370400440532013000")
    assert "generic_api_key" in detect_generic_sensitive_patterns("sk_live_99887766554433221100")
    assert "generic_api_key" in detect_generic_sensitive_patterns(
        "github_" + "pat_0123456789abcdefghijkl"
    )
    assert "generic_nir_fr" in detect_generic_sensitive_patterns("1 90 07 2A 221 034 88")
    assert "pem_private_key" in detect_generic_sensitive_patterns("-----BEGIN ENCRYPTED PRIVATE KEY-----")

    # False positives that must NOT trigger
    assert detect_generic_sensitive_patterns('Set API_KEY="YOUR_KEY_HERE" in .env.example') == ()
    assert detect_generic_sensitive_patterns("sk-learn-pipeline-validator") == ()
    assert detect_generic_sensitive_patterns("RC01-2026-0001-9999") == ()
    assert detect_generic_sensitive_patterns("timestamp=1760512345678") == ()
    assert detect_generic_sensitive_patterns("REF-123-45-6789-PROD") == ()


def test_lbfgs_temperature_scaling_reduces_ece_and_nll() -> None:
    rng = np.random.default_rng(123)
    n_cal, n_test, n_classes = 300, 300, 6
    y_cal = rng.integers(0, n_classes, size=n_cal)
    y_test = rng.integers(0, n_classes, size=n_test)

    def _overconfident(y: np.ndarray) -> np.ndarray:
        z = rng.normal(0.0, 1.4, size=(len(y), n_classes))
        z[np.arange(len(y)), y] += 2.2
        return z * 2.5

    z_cal = _overconfident(y_cal)
    z_test = _overconfident(y_test)

    before = compute_calibration_metrics(z_test, y_test, temperature=1.0)
    scaler = TemperatureScaler().fit(z_cal, y_cal)
    after = compute_calibration_metrics(z_test, y_test, temperature=scaler.temperature)

    assert scaler.converged_
    assert scaler.temperature > 1.2
    assert after.accuracy == pytest.approx(before.accuracy)
    assert after.nll < before.nll
    assert after.ece < before.ece


def test_calibration_handles_extreme_logits_and_rejects_invalid_inputs() -> None:
    # Extreme logits must converge cleanly without clipping-gradient mismatch
    z_ext = np.array([[1000.0, -1000.0, -1000.0], [1000.0, -1000.0, -1000.0]])
    y_ext = np.array([0, 1])
    scaler = TemperatureScaler().fit(z_ext, y_ext)
    assert scaler.converged_
    assert scaler.temperature > 10.0

    # Invalid inputs raise ValueError
    with pytest.raises(ValueError):
        softmax(np.array([[1.0, 2.0]]), temperature=math.nan)
    with pytest.raises(ValueError):
        expected_calibration_error(np.array([[0.5, 0.5]]), np.array([0]), n_bins=0)
    with pytest.raises(ValueError):
        expected_calibration_error(np.array([[0.5, 0.5]]), np.array([0]), n_bins=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_calibration_metrics(np.empty((0, 6)), np.empty((0,), dtype=np.int64))
    with pytest.raises(ValueError):
        compute_calibration_metrics(np.array([[1.0, 2.0]]), np.array([-1]))
    with pytest.raises(ValueError):
        TemperatureScaler().fit(np.array([[math.nan, 0.0]]), np.array([0]))


def test_ece_zero_for_perfectly_calibrated_predictions() -> None:
    probs = np.array([[0.9, 0.1]] * 9 + [[0.9, 0.1]])
    labels = np.array([0] * 9 + [1])
    ece, mce, _ = expected_calibration_error(probs, labels, n_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-9)
    assert mce == pytest.approx(0.0, abs=1e-9)
