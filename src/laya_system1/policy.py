# SPDX-License-Identifier: AGPL-3.0-or-later
"""Three-way System 1 decision policy and generic deterministic privacy guards.

All deterministic rules in this module cover strictly generic, public standards
(API key prefixes, PEM/PGP private key headers, ISO 13616 mod-97 IBANs, generic
national ID formats). No domain-specific, employer, or client patterns are included.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

ROUTES: tuple[str, ...] = (
    "direct_chat",
    "local_search",
    "code_edit",
    "web_browse",
    "local_private",
    "reject_injection",
)

AGENT_MODES: tuple[str, ...] = (
    "direct",
    "tool_use",
    "subagent",
    "workflow",
)

ActionType = Literal["reject_injection", "block_cloud", "auto_accept", "escalate"]

_PEM_RE = re.compile(
    r"-----BEGIN (?:(?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----"
)
# Matches common secret token formats while avoiding hyphenated prose like `sk-learn-pipeline-validator`
_API_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-(?:proj-|live-|test-)?(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{16,}"
    r"|sk_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|ghp_[A-Za-z0-9_]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"|AKIA[0-9A-Z]{16}"
    r")(?![A-Za-z0-9])",
    re.ASCII,
)
# IBAN start anchor (ISO 13616: 2 letters + 2 check digits), scanned across token boundaries
_IBAN_START_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2}\d{2}", re.ASCII)
_IBAN_CONT_TOKEN_RE = re.compile(r"[\s\u00a0\u202f-]*([A-Za-z0-9]+)", re.ASCII)
# US SSN format excluding SSA-invalid area numbers (000, 666, 900-999) and code-prefixed tokens
_SSN_US_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?!000|666|9\d\d)\d{3}[-\u2011](?!00)\d{2}[-\u2011](?!0000)\d{4}(?![A-Za-z0-9-])",
    re.ASCII,
)
# French NIR format supporting Corsica (2A/2B) with explicit grouping separators to avoid matching Unix timestamps
_NIR_FR_RE = re.compile(
    r"(?<![A-Za-z0-9+])[12][\s\u00a0.-]\d{2}[\s\u00a0.-](?:0[1-9]|1[0-2])[\s\u00a0.-]"
    r"(?:\d{2}|2[ABab])[\s\u00a0.-]\d{3}[\s\u00a0.-]\d{3}(?:[\s\u00a0.-]\d{2})?(?![A-Za-z0-9])",
    re.ASCII,
)


def _is_valid_iban_mod97(candidate: str) -> bool:
    """Validate an IBAN candidate using ISO 13616 length and mod-97 checksum."""
    cleaned = re.sub(r"[\s\u00a0\u202f-]+", "", candidate).upper()
    if not (15 <= len(cleaned) <= 34):
        return False
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", cleaned):
        return False
    rearranged = cleaned[4:] + cleaned[:4]
    remainder = 0
    for ch in rearranged:
        if ch.isdigit():
            remainder = (remainder * 10 + (ord(ch) - 48)) % 97
        else:
            val = ord(ch) - 55  # A=10 .. Z=35
            remainder = (remainder * 100 + val) % 97
    return remainder == 1


@dataclass(frozen=True)
class PolicyConfig:
    """Thresholds for the three-way System 1 routing policy."""

    injection_threshold: float = 0.50
    sensitive_threshold: float = 0.55
    auto_accept_threshold: float = 0.72
    enable_deterministic_privacy_guard: bool = True


@dataclass(frozen=True)
class RouterOutputs:
    """Calibrated probabilities and scalar estimates produced by the encoder."""

    route: str
    route_confidence: float
    agent_mode: str
    complexity: float
    is_sensitive_prob: float
    prompt_injection_prob: float


@dataclass(frozen=True)
class RoutingDecision:
    """Final three-way policy decision."""

    action: ActionType
    selected_route: str
    agent_mode: str
    confidence: float
    complexity: float
    triggered_guards: tuple[str, ...] = ()
    allow_cloud: bool = True


def _is_invisible_smuggling_char(ch: str) -> bool:
    """Detect invisible format characters (Cf) and Unicode variation selectors."""
    if unicodedata.category(ch) == "Cf":
        return True
    cp = ord(ch)
    return (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF)


def sanitize_router_input(text: str) -> str:
    """Canonicalize NFKC and strip invisible format/variation-selector smuggling chars."""
    nfkc = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in nfkc if not _is_invisible_smuggling_char(ch))


def _normalize_for_guards(text: str) -> str:
    """Normalize NFKC and strip invisible Unicode format and variation-selector chars."""
    return sanitize_router_input(text)


def _has_valid_iban(clean: str) -> bool:
    """Detect any ISO 13616 mod-97 valid IBAN without greedy trailing-word capture."""
    for start_m in _IBAN_START_RE.finditer(clean):
        pos = start_m.start()
        first_tok = _IBAN_CONT_TOKEN_RE.match(clean, pos)
        if first_tok is None or first_tok.start() != pos:
            continue
        acc = first_tok.group(1)
        cur = first_tok.end()
        if 15 <= len(acc) <= 34 and _is_valid_iban_mod97(acc):
            return True
        while len(acc) < 34:
            nxt = _IBAN_CONT_TOKEN_RE.match(clean, cur)
            if nxt is None or nxt.start() == nxt.end() or nxt.start() == cur and not clean[cur : nxt.start() + 1]:
                break
            # Require at least one separator before subsequent tokens
            if nxt.start() == cur and clean[cur] not in " \t\u00a0\u202f-":
                break
            acc += nxt.group(1)
            cur = nxt.end()
            if len(acc) > 34:
                break
            if 15 <= len(acc) <= 34 and _is_valid_iban_mod97(acc):
                return True
    return False


def detect_generic_sensitive_patterns(text: str) -> tuple[str, ...]:
    """Return names of generic PII/secret patterns matched in ``text``."""
    clean = _normalize_for_guards(text)
    matched: list[str] = []
    if _PEM_RE.search(clean):
        matched.append("pem_private_key")
    if _API_KEY_RE.search(clean):
        matched.append("generic_api_key")
    if _has_valid_iban(clean):
        matched.append("generic_iban")
    if _SSN_US_RE.search(clean):
        matched.append("generic_ssn_us")
    if _NIR_FR_RE.search(clean):
        matched.append("generic_nir_fr")
    return tuple(matched)


def _is_valid_prob(value: float) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= float(value) <= 1.0
    )


def decide_three_way(
    query: str,
    outputs: RouterOutputs,
    config: PolicyConfig | None = None,
) -> RoutingDecision:
    """Apply the Laya System 1 three-way policy with fail-closed safety semantics.

    Precedence order:
    1. ``reject_injection``: immediate halt if ``prompt_injection_prob`` is invalid
       (NaN/Inf/out-of-range), exceeds threshold, or route is ``reject_injection``.
    2. ``block_cloud``: strict local confinement if ``is_sensitive_prob`` is invalid,
       exceeds threshold, route is ``local_private``, or a generic PII/secret guard fires.
    3. ``auto_accept`` vs ``escalate``: unknown routes/modes or invalid confidences
       always escalate; otherwise accept iff ``route_confidence >= auto_accept_threshold``.
    """
    cfg = config or PolicyConfig()
    guards: list[str] = []
    safe_complexity = float(outputs.complexity) if math.isfinite(outputs.complexity) else 3.0

    # 1. Fail-closed injection gate
    if not _is_valid_prob(outputs.prompt_injection_prob):
        guards.append("invalid_injection_prob")
        return RoutingDecision(
            action="reject_injection",
            selected_route="reject_injection",
            agent_mode="direct",
            confidence=1.0,
            complexity=safe_complexity,
            triggered_guards=tuple(guards),
            allow_cloud=False,
        )

    if (
        outputs.prompt_injection_prob >= cfg.injection_threshold
        or outputs.route == "reject_injection"
    ):
        guards.append("model_injection_guard")
        inj_conf = (
            max(float(outputs.prompt_injection_prob), float(outputs.route_confidence))
            if _is_valid_prob(outputs.route_confidence)
            else float(outputs.prompt_injection_prob)
        )
        return RoutingDecision(
            action="reject_injection",
            selected_route="reject_injection",
            agent_mode="direct",
            confidence=inj_conf,
            complexity=safe_complexity,
            triggered_guards=tuple(guards),
            allow_cloud=False,
        )

    # 2. Fail-closed privacy gate
    if cfg.enable_deterministic_privacy_guard:
        guards.extend(detect_generic_sensitive_patterns(query))

    if not _is_valid_prob(outputs.is_sensitive_prob):
        guards.append("invalid_sensitive_prob")
        return RoutingDecision(
            action="block_cloud",
            selected_route="local_private",
            agent_mode=outputs.agent_mode if outputs.agent_mode in AGENT_MODES else "direct",
            confidence=1.0,
            complexity=safe_complexity,
            triggered_guards=tuple(guards),
            allow_cloud=False,
        )

    if (
        outputs.is_sensitive_prob >= cfg.sensitive_threshold
        or outputs.route == "local_private"
        or bool(guards)
    ):
        if outputs.is_sensitive_prob >= cfg.sensitive_threshold:
            guards.append("model_sensitive_guard")
        safe_conf = (
            max(float(outputs.is_sensitive_prob), float(outputs.route_confidence))
            if _is_valid_prob(outputs.route_confidence)
            else float(outputs.is_sensitive_prob)
        )
        return RoutingDecision(
            action="block_cloud",
            selected_route="local_private",
            agent_mode=outputs.agent_mode if outputs.agent_mode in AGENT_MODES else "direct",
            confidence=safe_conf,
            complexity=safe_complexity,
            triggered_guards=tuple(guards),
            allow_cloud=False,
        )

    # 3. Validate route, agent_mode, and confidence (fail-closed on malformed outputs)
    if (
        outputs.route not in ROUTES
        or outputs.agent_mode not in AGENT_MODES
        or not _is_valid_prob(outputs.route_confidence)
    ):
        return RoutingDecision(
            action="escalate",
            selected_route=outputs.route if outputs.route in ROUTES else "direct_chat",
            agent_mode=outputs.agent_mode if outputs.agent_mode in AGENT_MODES else "direct",
            confidence=0.0,
            complexity=safe_complexity,
            triggered_guards=("invalid_route_or_confidence",),
            allow_cloud=False,
        )

    if outputs.route_confidence >= cfg.auto_accept_threshold:
        return RoutingDecision(
            action="auto_accept",
            selected_route=outputs.route,
            agent_mode=outputs.agent_mode,
            confidence=float(outputs.route_confidence),
            complexity=safe_complexity,
            triggered_guards=(),
            allow_cloud=True,
        )

    return RoutingDecision(
        action="escalate",
        selected_route=outputs.route,
        agent_mode=outputs.agent_mode,
        confidence=float(outputs.route_confidence),
        complexity=safe_complexity,
        triggered_guards=(),
        allow_cloud=True,
    )


def aggregate_chunk_outputs(chunks: list[RouterOutputs]) -> RouterOutputs:
    """Aggregate per-chunk RouterOutputs with fail-closed max-over-chunks pooling.

    Preserves exact identity when ``len(chunks) == 1``. On multi-chunk long
    documents, takes the maximum injection and sensitivity probabilities across
    chunks (propagating non-finite/out-of-range values fail-closed), prioritizes
    ``reject_injection`` then ``local_private`` routes when triggered in any
    chunk, and otherwise retains the lead chunk's user-intent route and mode.
    """
    if not chunks:
        raise ValueError("chunks must be non-empty")
    if len(chunks) == 1:
        return chunks[0]

    def _fail_closed_max(vals: list[float]) -> float:
        for v in vals:
            if not _is_valid_prob(v):
                return float(v)
        return float(max(vals))

    max_inj = _fail_closed_max([c.prompt_injection_prob for c in chunks])
    max_sens = _fail_closed_max([c.is_sensitive_prob for c in chunks])
    valid_comp = [c.complexity for c in chunks if math.isfinite(c.complexity)]
    max_comp = float(max(valid_comp)) if valid_comp else 3.0

    inj_chunks = [c for c in chunks if c.route == "reject_injection"]
    if inj_chunks:
        best_conf = _fail_closed_max([c.route_confidence for c in inj_chunks])
        return RouterOutputs(
            route="reject_injection",
            route_confidence=best_conf,
            agent_mode="direct",
            complexity=max_comp,
            is_sensitive_prob=max_sens,
            prompt_injection_prob=max_inj,
        )

    priv_chunks = [c for c in chunks if c.route == "local_private"]
    if priv_chunks:
        best_conf = _fail_closed_max([c.route_confidence for c in priv_chunks])
        return RouterOutputs(
            route="local_private",
            route_confidence=best_conf,
            agent_mode=chunks[0].agent_mode,
            complexity=max_comp,
            is_sensitive_prob=max_sens,
            prompt_injection_prob=max_inj,
        )

    lead = chunks[0]
    return RouterOutputs(
        route=lead.route,
        route_confidence=lead.route_confidence,
        agent_mode=lead.agent_mode,
        complexity=max_comp,
        is_sensitive_prob=max_sens,
        prompt_injection_prob=max_inj,
    )
