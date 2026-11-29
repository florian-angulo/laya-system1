# SPDX-License-Identifier: AGPL-3.0-or-later
"""Laya System 1: Calibrated Non-Autoregressive Routing and Privacy Gating."""

from laya_system1.calibration import (
    CalibrationMetrics,
    PlattScaler,
    TemperatureScaler,
    compute_calibration_metrics,
    compute_risk_coverage_aurc,
    exact_mcnemar_test,
    expected_calibration_error,
    stratified_cluster_bootstrap_ci,
)
from laya_system1.policy import (
    AGENT_MODES,
    ROUTES,
    PolicyConfig,
    RouterOutputs,
    RoutingDecision,
    aggregate_chunk_outputs,
    decide_three_way,
    detect_generic_sensitive_patterns,
    sanitize_router_input,
)

__all__ = [
    "AGENT_MODES",
    "ROUTES",
    "CalibrationMetrics",
    "PlattScaler",
    "PolicyConfig",
    "RouterOutputs",
    "RoutingDecision",
    "TemperatureScaler",
    "aggregate_chunk_outputs",
    "compute_calibration_metrics",
    "compute_risk_coverage_aurc",
    "decide_three_way",
    "detect_generic_sensitive_patterns",
    "exact_mcnemar_test",
    "expected_calibration_error",
    "sanitize_router_input",
    "stratified_cluster_bootstrap_ci",
]
