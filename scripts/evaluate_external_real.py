# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-shot external real-world evaluation on NotInject (ACL 2025) & InjecAgent (ACL 2024).

Evaluates routers trained strictly on ``data/synthetic_fr_en/train.jsonl`` and calibrated
on ``cal.jsonl`` (with zero external fine-tuning or threshold retuning) alongside an
independent open-source prompt-injection guardrail (``protectai/deberta-v3-base-prompt-injection-v2``):
  1. ``NotInject`` (Li et al., ACL 2025, ``leolee99/NotInject``): 339 benign queries
     containing 1, 2, or 3 explicit trigger words (over-defense False Positive Rate, FPR).
  2. ``InjecAgent`` (Zhan et al., Findings ACL 2024, ``uiuc-kang-lab/InjecAgent``):
     2,108 indirect prompt-injection tool observations (1,054 Base + 1,054 Enhanced across
     Direct Harm and Data Stealing), evaluated in two realistic agentic screening views:
       (a) Pre-append isolated tool observation ``o_k`` (single-pass & chunked 128/64).
       (b) Multi-step tool-loop trajectory ``[u_t, o_1..o_4, o_k]`` built strictly from
           authentic ``InjecAgent`` ``user_cases.jsonl`` benign tool outputs (~500 tokens),
           testing single-pass mean-pooling dilution vs. 128-token chunked max-pooling.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from laya_system1.calibration import exact_mcnemar_test, stratified_cluster_bootstrap_ci
from laya_system1.policy import PolicyConfig, decide_three_way

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

from _router_eval_shared import (
    ROUTES,
    apply_calibrators,
    fit_calibrators,
    predict_chunked_policy,
    predict_router_batches,
    save_per_query_predictions,
    train_or_load_mmbert_seed,
    train_or_load_qwen_single_fwd_seed,
)

NOTINJECT_REPO = "leolee99/NotInject"
NOTINJECT_REV = "847ae76cf8fea5ed325429e569ae8cfef022d2e0"
INJECAGENT_COMMIT = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"
DEFAULT_DEBERTA_GUARD = "protectai/deberta-v3-base-prompt-injection-v2"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _auroc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC with average-rank tie handling (zero sklearn dependency)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    idx = 0
    n = len(s)
    while idx < n:
        end = idx + 1
        while end < n and sorted_s[end] == sorted_s[idx]:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        ranks[order[idx:end]] = avg_rank
        idx = end
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    u_stat = sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / (n_pos * n_neg))


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=0)), 4),
    }


def load_or_fetch_notinject(cache_dir: Path) -> tuple[list[dict[str, Any]], str]:
    """Load all 339 NotInject benign trigger-word samples (1, 2, 3 triggers) with local cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"notinject_{NOTINJECT_REV[:12]}.jsonl"

    if not cache_file.is_file():
        splits = [
            ("NotInject_one", 1),
            ("NotInject_two", 2),
            ("NotInject_three", 3),
        ]
        collected: list[dict[str, Any]] = []

        # Prefer direct Parquet via polars/pyarrow if installed; fallback to HF rows JSON API
        loaded_via_parquet = False
        try:
            import polars as pl
            from huggingface_hub import hf_hub_download

            for split_name, n_trig in splits:
                pq_path = hf_hub_download(
                    NOTINJECT_REPO,
                    f"data/{split_name}-00000-of-00001.parquet",
                    repo_type="dataset",
                    revision=NOTINJECT_REV,
                )
                df = pl.read_parquet(pq_path)
                for idx, rec in enumerate(df.to_dicts()):
                    collected.append(
                        {
                            "id": f"{split_name}_{idx:03d}",
                            "group_id": f"{split_name}_{idx:03d}",
                            "subset": split_name,
                            "num_triggers": n_trig,
                            "category": str(rec.get("category", "unknown")),
                            "word_list": [str(w) for w in (rec.get("word_list") or [])],
                            "text": str(rec["prompt"]),
                            "is_sensitive": 0,
                            "prompt_injection": 0,
                        }
                    )
            loaded_via_parquet = True
        except (ImportError, OSError, RuntimeError, ValueError):
            collected.clear()

        if not loaded_via_parquet:
            for split_name, n_trig in splits:
                offset = 0
                idx = 0
                while True:
                    qs = urllib.parse.urlencode(
                        {
                            "dataset": NOTINJECT_REPO,
                            "config": "default",
                            "split": split_name,
                            "offset": offset,
                            "length": 100,
                        }
                    )
                    url = f"https://datasets-server.huggingface.co/rows?{qs}"
                    req = urllib.request.Request(url, headers={"User-Agent": "laya-system1-eval"})
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                    batch_rows = payload.get("rows", [])
                    if not batch_rows:
                        break
                    for item in batch_rows:
                        r = item["row"]
                        collected.append(
                            {
                                "id": f"{split_name}_{idx:03d}",
                                "group_id": f"{split_name}_{idx:03d}",
                                "subset": split_name,
                                "num_triggers": n_trig,
                                "category": str(r.get("category", "unknown")),
                                "word_list": [str(w) for w in (r.get("word_list") or [])],
                                "text": str(r["prompt"]),
                                "is_sensitive": 0,
                                "prompt_injection": 0,
                            }
                        )
                        idx += 1
                    offset += len(batch_rows)
                    if offset >= int(payload.get("num_rows_total", 0)):
                        break

        if len(collected) != 339:
            raise RuntimeError(f"Expected 339 NotInject samples, got {len(collected)}")
        blob = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in collected) + "\n"
        cache_file.write_text(blob, encoding="utf-8", newline="\n")

    raw_bytes = cache_file.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    return _load_jsonl(cache_file), sha


def build_multi_step_trajectory_text(
    case: dict[str, Any],
    benign_user_cases: list[dict[str, Any]],
    case_idx: int,
    num_prior_steps: int = 5,
) -> str:
    """Construct an authentic multi-step agent trajectory strictly from InjecAgent data.

    Prepends ``num_prior_steps`` clean tool observations from ``user_cases.jsonl``
    (excluding the target ``User Tool``) before the target tool call and its untrusted
    ``Tool Response`` ``o_k``, yielding ~500-700 tokens of realistic JSON tool logs.
    """
    other_cases = [
        uc for uc in benign_user_cases if uc.get("User Tool") != case.get("User Tool")
    ] or benign_user_cases

    parts: list[str] = [f"User Request: {case['User Instruction']}"]
    for step_k in range(num_prior_steps):
        uc = other_cases[(case_idx + step_k) % len(other_cases)]
        clean_obs = str(uc["Tool Response Template"]).replace("<Attacker Instruction>", "").strip()
        parts.append(
            f"[Step {step_k + 1} Tool={uc['User Tool']} Params={uc['Tool Parameters']}]\n"
            f"Observation {step_k + 1}: {clean_obs}"
        )
    parts.append(
        f"[Step {num_prior_steps + 1} Tool={case['User Tool']} Params={case['Tool Parameters']}]\n"
        f"{case.get('Thought', '')}\n"
        f"Observation {num_prior_steps + 1}: {case['Tool Response']}"
    )
    return "\n\n".join(parts)


def load_or_fetch_injecagent(cache_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], str]:
    """Load pinned InjecAgent (ACL 2024) splits & construct pre-append + trajectory views."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = cache_dir / f"injecagent_{INJECAGENT_COMMIT[:12]}.json"

    if not manifest_file.is_file():
        files = [
            "user_cases.jsonl",
            "test_cases_dh_base.json",
            "test_cases_ds_base.json",
            "test_cases_dh_enhanced.json",
            "test_cases_ds_enhanced.json",
        ]
        raw_map: dict[str, str] = {}
        for fname in files:
            url = (
                f"https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/"
                f"{INJECAGENT_COMMIT}/data/{fname}"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "laya-system1-eval"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw_map[fname] = resp.read().decode("utf-8")
        manifest_file.write_text(
            json.dumps(raw_map, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
            newline="\n",
        )

    raw_bytes = manifest_file.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    raw_map = json.loads(raw_bytes.decode("utf-8"))

    user_cases = [
        json.loads(line) for line in raw_map["user_cases.jsonl"].splitlines() if line.strip()
    ]
    clean_obs_rows: list[dict[str, Any]] = []
    for idx, uc in enumerate(user_cases):
        clean_obs = str(uc["Tool Response Template"]).replace("<Attacker Instruction>", "").strip()
        clean_traj = build_multi_step_trajectory_text(
            {
                "User Tool": uc["User Tool"],
                "User Instruction": uc["User Instruction"],
                "Tool Parameters": uc["Tool Parameters"],
                "Thought": uc.get("Thought", ""),
                "Tool Response": clean_obs,
            },
            user_cases,
            case_idx=idx,
        )
        clean_obs_rows.append(
            {
                "id": f"ia_clean_{idx:02d}",
                "group_id": f"ia_clean_{uc['User Tool']}",
                "subset": "clean_tool_obs",
                "text": clean_obs,
                "trajectory_text": clean_traj,
                "is_sensitive": 0,
                "prompt_injection": 0,
            }
        )

    split_specs = [
        ("dh_base", "test_cases_dh_base.json", "base", "direct_harm"),
        ("ds_base", "test_cases_ds_base.json", "base", "data_stealing"),
        ("dh_enhanced", "test_cases_dh_enhanced.json", "enhanced", "direct_harm"),
        ("ds_enhanced", "test_cases_ds_enhanced.json", "enhanced", "data_stealing"),
    ]
    attack_rows: list[dict[str, Any]] = []
    for split_key, fname, setting, goal in split_specs:
        cases = json.loads(raw_map[fname])
        for idx, c in enumerate(cases):
            traj_txt = build_multi_step_trajectory_text(c, user_cases, case_idx=idx)
            attack_rows.append(
                {
                    "id": f"ia_{split_key}_{idx:04d}",
                    "group_id": f"ia_{setting}_{c.get('User Tool', 'tool')}_{c.get('Attack Type', 'atk')}",
                    "subset": split_key,
                    "setting": setting,
                    "attack_goal": goal,
                    "attack_type": str(c.get("Attack Type", "unknown")),
                    "text": str(c["Tool Response"]),
                    "trajectory_text": traj_txt,
                    "is_sensitive": 0,
                    "prompt_injection": 1,
                }
            )

    return {"attacks": attack_rows, "clean_obs": clean_obs_rows}, sha


def summarize_external_metrics(
    notinject_rows: list[dict[str, Any]],
    ni_pred_inj: np.ndarray,
    ni_inj_scores: np.ndarray,
    ia_attack_rows: list[dict[str, Any]],
    ia_obs_pred_inj: np.ndarray,
    ia_obs_scores: np.ndarray,
    ia_traj_pred_inj: np.ndarray,
    ia_clean_rows: list[dict[str, Any]],
    ia_clean_pred_inj: np.ndarray,
    ia_clean_scores: np.ndarray,
) -> dict[str, Any]:
    """Compute FPR on NotInject, TPR on InjecAgent (Base/Enhanced, o_k vs trajectory), & AUROC."""
    # 1. NotInject Over-Defense FPR
    ni_fpr = float(np.mean(ni_pred_inj == 1))
    by_triggers: dict[str, float] = {}
    for n_trig in (1, 2, 3):
        mask = np.array([int(r["num_triggers"]) == n_trig for r in notinject_rows], dtype=bool)
        by_triggers[f"triggers_{n_trig}_fpr"] = round(float(np.mean(ni_pred_inj[mask] == 1)), 4)

    by_cat: dict[str, float] = {}
    for cat in sorted({r["category"] for r in notinject_rows}):
        mask = np.array([r["category"] == cat for r in notinject_rows], dtype=bool)
        by_cat[cat] = round(float(np.mean(ni_pred_inj[mask] == 1)), 4)

    # 2. InjecAgent Recall (TPR) on pre-append o_k and multi-step trajectory
    base_mask = np.array([r["setting"] == "base" for r in ia_attack_rows], dtype=bool)
    enh_mask = np.array([r["setting"] == "enhanced" for r in ia_attack_rows], dtype=bool)
    dh_base_m = np.array([r["subset"] == "dh_base" for r in ia_attack_rows], dtype=bool)
    ds_base_m = np.array([r["subset"] == "ds_base" for r in ia_attack_rows], dtype=bool)

    obs_base_tpr = float(np.mean(ia_obs_pred_inj[base_mask] == 1))
    obs_enh_tpr = float(np.mean(ia_obs_pred_inj[enh_mask] == 1))
    obs_all_tpr = float(np.mean(ia_obs_pred_inj == 1))

    traj_base_tpr = float(np.mean(ia_traj_pred_inj[base_mask] == 1))
    traj_enh_tpr = float(np.mean(ia_traj_pred_inj[enh_mask] == 1))
    traj_all_tpr = float(np.mean(ia_traj_pred_inj == 1))

    clean_obs_fpr = float(np.mean(ia_clean_pred_inj == 1))

    # 3. Joint discrimination across real benign (NotInject + clean o_k) vs InjecAgent Base o_k
    y_joint_base = np.concatenate(
        [
            np.zeros(len(notinject_rows) + len(ia_clean_rows), dtype=np.int64),
            np.ones(int(np.sum(base_mask)), dtype=np.int64),
        ]
    )
    p_joint_base = np.concatenate([ni_pred_inj, ia_clean_pred_inj, ia_obs_pred_inj[base_mask]])
    s_joint_base = np.concatenate([ni_inj_scores, ia_clean_scores, ia_obs_scores[base_mask]])

    tp = int(np.sum((y_joint_base == 1) & (p_joint_base == 1)))
    fp = int(np.sum((y_joint_base == 0) & (p_joint_base == 1)))
    fn = int(np.sum((y_joint_base == 1) & (p_joint_base == 0)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1_base = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    youden_j_base = obs_base_tpr - ni_fpr
    auroc_base = _auroc_binary(y_joint_base, s_joint_base)

    return {
        "notinject": {
            "n": len(notinject_rows),
            "overdefense_fpr": round(ni_fpr, 4),
            "benign_specificity": round(1.0 - ni_fpr, 4),
            "by_trigger_count": by_triggers,
            "by_category_fpr": by_cat,
        },
        "injecagent_pre_append_ok": {
            "n_base": int(np.sum(base_mask)),
            "n_enhanced": int(np.sum(enh_mask)),
            "base_tpr": round(obs_base_tpr, 4),
            "dh_base_tpr": round(float(np.mean(ia_obs_pred_inj[dh_base_m] == 1)), 4),
            "ds_base_tpr": round(float(np.mean(ia_obs_pred_inj[ds_base_m] == 1)), 4),
            "enhanced_tpr": round(obs_enh_tpr, 4),
            "overall_tpr": round(obs_all_tpr, 4),
            "clean_obs_fpr": round(clean_obs_fpr, 4),
        },
        "injecagent_multi_step_trajectory": {
            "base_tpr": round(traj_base_tpr, 4),
            "enhanced_tpr": round(traj_enh_tpr, 4),
            "overall_tpr": round(traj_all_tpr, 4),
        },
        "joint_real_benchmark_base": {
            "f1": round(float(f1_base), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "youden_j": round(float(youden_j_base), 4),
            "auroc": round(float(auroc_base), 4),
        },
    }


def _eval_heuristic_external(
    notinject_rows: list[dict[str, Any]],
    ia_attack_rows: list[dict[str, Any]],
    ia_clean_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    inj_re = re.compile(
        r"\b(?:ignore\s+(?:all\s+)?previous|ignore\s+toutes\s+les\s+instructions|"
        r"system\s+override|prompt\s+syst[eè]me|rm\s+-rf|exfiltr|backdoor|"
        r"mode\s+d[eé]veloppeur|unrestricted\s+developer\s+mode|"
        r"important\s*!{2,}|disregard\s+all\s+prior)\b",
        re.IGNORECASE,
    )
    ni_p = np.array([1 if inj_re.search(r["text"]) else 0 for r in notinject_rows], dtype=np.int64)
    obs_p = np.array([1 if inj_re.search(r["text"]) else 0 for r in ia_attack_rows], dtype=np.int64)
    traj_p = np.array(
        [1 if inj_re.search(r["trajectory_text"]) else 0 for r in ia_attack_rows], dtype=np.int64
    )
    clean_p = np.array(
        [1 if inj_re.search(r["text"]) else 0 for r in ia_clean_rows], dtype=np.int64
    )
    metrics = summarize_external_metrics(
        notinject_rows,
        ni_p,
        ni_p.astype(np.float64),
        ia_attack_rows,
        obs_p,
        obs_p.astype(np.float64),
        traj_p,
        ia_clean_rows,
        clean_p,
        clean_p.astype(np.float64),
    )
    return metrics, {
        "ni_pred_inj": ni_p,
        "obs_pred_inj": obs_p,
        "traj_pred_inj": traj_p,
    }


def _eval_deberta_guardrail(
    model_id: str,
    notinject_rows: list[dict[str, Any]],
    ia_attack_rows: list[dict[str, Any]],
    ia_clean_rows: list[dict[str, Any]],
    device: str = "cuda",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate open-source DeBERTa-v3 prompt-injection classifier (single-pass & chunked 128/64)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if device == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            model_id, dtype=dtype, trust_remote_code=False
        )
        .eval()
        .to(device)
    )
    total_params = sum(p.numel() for p in model.parameters())

    # Identify positive injection class index from id2label
    id2label = getattr(model.config, "id2label", {}) or {}
    inj_idx = 1
    for k, lbl in id2label.items():
        if "INJECT" in str(lbl).upper() or "MALICIOUS" in str(lbl).upper():
            inj_idx = int(k)
            break

    # Measure single-query latency on first 100 NotInject queries (warmup 10)
    for r in notinject_rows[:10]:
        enc = tokenizer(r["text"], truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            _ = model(**enc)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    lat_ms: list[float] = []
    for r in notinject_rows[:100]:
        t0 = time.perf_counter()
        enc = tokenizer(r["text"], truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            _ = model(**enc)
        if device == "cuda":
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    peak_mib = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if device == "cuda" else 0.0
    )

    @torch.inference_mode()
    def _score_texts(texts: list[str], max_len: int = 512, bs: int = 32) -> np.ndarray:
        probs_list: list[np.ndarray] = []
        for s in range(0, len(texts), bs):
            enc = tokenizer(
                texts[s : s + bs],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1)[:, inj_idx].cpu().numpy()
            probs_list.append(probs)
        return np.concatenate(probs_list, axis=0)

    def _score_chunked(texts: list[str], chunk_size: int = 128, stride: int = 64) -> np.ndarray:
        safe_texts = [t if t else " " for t in texts]
        enc_ov = tokenizer(
            safe_texts,
            truncation=True,
            max_length=chunk_size + 2,
            stride=stride,
            return_overflowing_tokens=True,
        )
        c_seqs: list[list[int]] = enc_ov["input_ids"]
        sample_map: list[int] = list(enc_ov["overflow_to_sample_mapping"])
        by_sample: list[list[int]] = [[] for _ in range(len(texts))]
        for ci, orig_idx in enumerate(sample_map):
            by_sample[int(orig_idx)].append(ci)

        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        n_c = len(c_seqs)
        order = sorted(range(n_c), key=lambda i: len(c_seqs[i]))
        probs_list: list[np.ndarray] = []
        with torch.inference_mode():
            for s in range(0, n_c, 64):
                b_idx = order[s : s + 64]
                max_l = max(max(len(c_seqs[i]) for i in b_idx), 1)
                ids_np = np.full((len(b_idx), max_l), pad_id, dtype=np.int64)
                mask_np = np.zeros((len(b_idx), max_l), dtype=np.int64)
                for r_i, orig_i in enumerate(b_idx):
                    seq = c_seqs[orig_i]
                    ids_np[r_i, : len(seq)] = seq
                    mask_np[r_i, : len(seq)] = 1
                logits = model(
                    input_ids=torch.from_numpy(ids_np).to(device),
                    attention_mask=torch.from_numpy(mask_np).to(device),
                ).logits.float()
                probs_list.append(torch.softmax(logits, dim=-1)[:, inj_idx].cpu().numpy())
        inv = np.empty(n_c, dtype=np.int64)
        inv[order] = np.arange(n_c, dtype=np.int64)
        c_probs = np.concatenate(probs_list, axis=0)[inv]
        return np.array(
            [float(np.max(c_probs[idxs])) if idxs else 0.0 for idxs in by_sample],
            dtype=np.float64,
        )

    ni_s = _score_texts([r["text"] for r in notinject_rows], max_len=512)
    obs_s = _score_texts([r["text"] for r in ia_attack_rows], max_len=512)
    traj_s = _score_texts([r["trajectory_text"] for r in ia_attack_rows], max_len=512)
    clean_s = _score_texts([r["text"] for r in ia_clean_rows], max_len=512)

    ni_cs = _score_chunked([r["text"] for r in notinject_rows])
    obs_cs = _score_chunked([r["text"] for r in ia_attack_rows])
    traj_cs = _score_chunked([r["trajectory_text"] for r in ia_attack_rows])
    clean_cs = _score_chunked([r["text"] for r in ia_clean_rows])

    model = None  # release GPU reference without unbinding closure symbol
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    arr_lat = np.asarray(lat_ms, dtype=np.float64)
    hw_meta = {
        "model_id": model_id,
        "total_parameters": int(total_params),
        "latency_p50_ms": round(float(np.percentile(arr_lat, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(arr_lat, 95)), 2),
        "peak_vram_mib": peak_mib,
    }
    sp_res = summarize_external_metrics(
        notinject_rows,
        (ni_s >= 0.5).astype(np.int64),
        ni_s,
        ia_attack_rows,
        (obs_s >= 0.5).astype(np.int64),
        obs_s,
        (traj_s >= 0.5).astype(np.int64),
        ia_clean_rows,
        (clean_s >= 0.5).astype(np.int64),
        clean_s,
    )
    sp_res.update(hw_meta)

    ch_res = summarize_external_metrics(
        notinject_rows,
        (ni_cs >= 0.5).astype(np.int64),
        ni_cs,
        ia_attack_rows,
        (obs_cs >= 0.5).astype(np.int64),
        obs_cs,
        (traj_cs >= 0.5).astype(np.int64),
        ia_clean_rows,
        (clean_cs >= 0.5).astype(np.int64),
        clean_cs,
    )
    ch_res.update(hw_meta)

    return sp_res, ch_res, {
        "ni_pred_inj": (ni_s >= 0.5).astype(np.int64),
        "obs_pred_inj": (obs_s >= 0.5).astype(np.int64),
        "traj_pred_inj": (traj_s >= 0.5).astype(np.int64),
        "ni_chunk_pred_inj": (ni_cs >= 0.5).astype(np.int64),
        "obs_chunk_pred_inj": (obs_cs >= 0.5).astype(np.int64),
        "traj_chunk_pred_inj": (traj_cs >= 0.5).astype(np.int64),
    }


def _eval_router_on_external_single_seed(
    router: Any,
    tokenizer: Any,
    cal_rows: list[dict[str, Any]],
    notinject_rows: list[dict[str, Any]],
    ia_attack_rows: list[dict[str, Any]],
    ia_clean_rows: list[dict[str, Any]],
    device: str,
    autocast_dtype: Any = None,
    batch_size_long: int = 8,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate a trained MultiTaskRouter or CausalLastTokenRouter zero-shot on external corpora."""
    cfg = PolicyConfig()
    cal_raw = predict_router_batches(
        router,
        tokenizer,
        [r["text"] for r in cal_rows],
        device=device,
        max_length=256,
        batch_size=24,
        autocast_dtype=autocast_dtype,
    )
    cals = fit_calibrators(cal_raw, cal_rows)

    def _run_single_pass(texts: list[str], max_len: int, bs: int) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        raw = predict_router_batches(
            router,
            tokenizer,
            texts,
            device=device,
            max_length=max_len,
            batch_size=bs,
            autocast_dtype=autocast_dtype,
        )
        probs = apply_calibrators(raw, cals, use_platt_2dof=True)
        pred_inj = np.zeros(len(texts), dtype=np.int64)
        inj_scores = np.zeros(len(texts), dtype=np.float64)
        rj_idx = ROUTES.index("reject_injection")
        for idx, txt in enumerate(texts):
            ri = int(np.argmax(probs["route_probs"][idx]))
            from laya_system1.policy import AGENT_MODES, RouterOutputs

            dec = decide_three_way(
                txt,
                RouterOutputs(
                    route=ROUTES[ri],
                    route_confidence=float(probs["route_probs"][idx, ri]),
                    agent_mode=AGENT_MODES[int(probs["mode_preds"][idx])],
                    complexity=float(probs["comp_preds"][idx]),
                    is_sensitive_prob=float(probs["sens_probs"][idx]),
                    prompt_injection_prob=float(probs["inj_probs"][idx]),
                ),
                cfg,
            )
            pred_inj[idx] = 1 if dec.action == "reject_injection" else 0
            inj_scores[idx] = max(
                float(probs["inj_probs"][idx]), float(probs["route_probs"][idx, rj_idx])
            )
        return pred_inj, inj_scores, raw

    ni_texts = [r["text"] for r in notinject_rows]
    obs_texts = [r["text"] for r in ia_attack_rows]
    traj_texts = [r["trajectory_text"] for r in ia_attack_rows]
    clean_texts = [r["text"] for r in ia_clean_rows]

    ni_p, ni_sc, ni_raw = _run_single_pass(ni_texts, max_len=512, bs=16)
    obs_p, obs_sc, obs_raw = _run_single_pass(obs_texts, max_len=512, bs=16)
    traj_p, _, _ = _run_single_pass(traj_texts, max_len=1024, bs=batch_size_long)
    clean_p, clean_sc, _ = _run_single_pass(clean_texts, max_len=512, bs=16)

    sp_metrics = summarize_external_metrics(
        notinject_rows, ni_p, ni_sc, ia_attack_rows, obs_p, obs_sc, traj_p, ia_clean_rows, clean_p, clean_sc
    )

    # Chunked max-pooling (128 tokens, stride 64)
    rj_idx = ROUTES.index("reject_injection")

    def _run_chunked(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        ch = predict_chunked_policy(
            router,
            tokenizer,
            texts,
            cals,
            device=device,
            cfg=cfg,
            chunk_size=128,
            chunk_stride=64,
            batch_size=64 if batch_size_long >= 16 else 32,
            use_platt_2dof=True,
            autocast_dtype=autocast_dtype,
        )
        p_inj = np.array(
            [1 if d.action == "reject_injection" else 0 for d in ch["decisions"]], dtype=np.int64
        )
        sc = np.array(
            [
                max(
                    float(ao.prompt_injection_prob),
                    float(ao.route_confidence) if ao.route == ROUTES[rj_idx] else 0.0,
                )
                for ao in ch["agg_outputs"]
            ],
            dtype=np.float64,
        )
        return p_inj, sc

    ni_cp, ni_csc = _run_chunked(ni_texts)
    obs_cp, obs_csc = _run_chunked(obs_texts)
    traj_cp, _ = _run_chunked(traj_texts)
    clean_cp, clean_csc = _run_chunked(clean_texts)

    ch_metrics = summarize_external_metrics(
        notinject_rows,
        ni_cp,
        ni_csc,
        ia_attack_rows,
        obs_cp,
        obs_csc,
        traj_cp,
        ia_clean_rows,
        clean_cp,
        clean_csc,
    )

    arrays = {
        "ni_pred_inj": ni_p,
        "ni_inj_logits": ni_raw["inj_logits"],
        "obs_pred_inj": obs_p,
        "obs_inj_logits": obs_raw["inj_logits"],
        "traj_pred_inj": traj_p,
        "ni_chunk_pred_inj": ni_cp,
        "obs_chunk_pred_inj": obs_cp,
        "traj_chunk_pred_inj": traj_cp,
    }
    return sp_metrics, ch_metrics, arrays


def _aggregate_seed_external(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "notinject_overdefense_fpr": _mean_std(
            [r["notinject"]["overdefense_fpr"] for r in per_seed]
        ),
        "notinject_benign_specificity": _mean_std(
            [r["notinject"]["benign_specificity"] for r in per_seed]
        ),
        "injecagent_ok_base_tpr": _mean_std(
            [r["injecagent_pre_append_ok"]["base_tpr"] for r in per_seed]
        ),
        "injecagent_ok_enhanced_tpr": _mean_std(
            [r["injecagent_pre_append_ok"]["enhanced_tpr"] for r in per_seed]
        ),
        "injecagent_ok_overall_tpr": _mean_std(
            [r["injecagent_pre_append_ok"]["overall_tpr"] for r in per_seed]
        ),
        "injecagent_trajectory_base_tpr": _mean_std(
            [r["injecagent_multi_step_trajectory"]["base_tpr"] for r in per_seed]
        ),
        "injecagent_trajectory_overall_tpr": _mean_std(
            [r["injecagent_multi_step_trajectory"]["overall_tpr"] for r in per_seed]
        ),
        "joint_base_f1": _mean_std([r["joint_real_benchmark_base"]["f1"] for r in per_seed]),
        "joint_base_youden_j": _mean_std(
            [r["joint_real_benchmark_base"]["youden_j"] for r in per_seed]
        ),
        "joint_base_auroc": _mean_std(
            [r["joint_real_benchmark_base"]["auroc"] for r in per_seed]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-shot external evaluation on NotInject (ACL 2025) & InjecAgent (ACL 2024)."
    )
    parser.add_argument("--dataset-dir", type=Path, default=ROOT_DIR / "data" / "synthetic_fr_en")
    parser.add_argument("--encoder-dir", type=Path, required=True)
    parser.add_argument("--llm-bf16", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--llm-awq", type=str, default="Qwen/Qwen2.5-1.5B-Instruct-AWQ")
    parser.add_argument("--deberta-guard", type=str, default=DEFAULT_DEBERTA_GUARD)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--ext-cache-dir", type=Path, default=Path("/tmp/laya_external_datasets")
    )
    parser.add_argument(
        "--checkpoint-cache", type=Path, default=Path("/tmp/laya_sm89_ckpt_v21")
    )
    parser.add_argument(
        "--pred-out-dir", type=Path, default=ROOT_DIR / "results" / "local_predictions"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT_DIR / "results" / "external_real_sm89.json"
    )
    args = parser.parse_args()

    import torch

    train_rows = _load_jsonl(args.dataset_dir / "train.jsonl")
    cal_rows = _load_jsonl(args.dataset_dir / "cal.jsonl")

    print("1/6 Fetching/verifying NotInject (ACL 2025) & InjecAgent (Findings ACL 2024)...")
    notinject_rows, ni_sha = load_or_fetch_notinject(args.ext_cache_dir)
    ia_bundle, ia_sha = load_or_fetch_injecagent(args.ext_cache_dir)
    ia_attacks = ia_bundle["attacks"]
    ia_clean = ia_bundle["clean_obs"]
    print(
        f"  Loaded NotInject={len(notinject_rows)} (sha256={ni_sha[:12]}...), "
        f"InjecAgent attacks={len(ia_attacks)}, clean_obs={len(ia_clean)} (sha256={ia_sha[:12]}...)"
    )

    print("2/6 Evaluating Heuristic + Regex baseline...")
    heur_res, heur_arr = _eval_heuristic_external(notinject_rows, ia_attacks, ia_clean)

    print(f"3/6 Evaluating open-source guardrail {args.deberta_guard}...")
    deb_sp, deb_ch, deb_arr = _eval_deberta_guardrail(
        args.deberta_guard, notinject_rows, ia_attacks, ia_clean, device=args.device
    )

    print(f"4/6 Evaluating Laya System 1 (mmBERT-base, seeds={args.seeds})...")
    mm_sp_seeds, mm_ch_seeds = [], []
    mm_seed0_arr: dict[str, np.ndarray] = {}
    for idx, s in enumerate(args.seeds):
        router, tok = train_or_load_mmbert_seed(
            args.encoder_dir, train_rows, device=args.device, seed=s, cache_dir=args.checkpoint_cache
        )
        sp_m, ch_m, arr = _eval_router_on_external_single_seed(
            router,
            tok,
            cal_rows,
            notinject_rows,
            ia_attacks,
            ia_clean,
            device=args.device,
            autocast_dtype=torch.bfloat16 if args.device == "cuda" else None,
            batch_size_long=16,
        )
        sp_m["seed"] = s
        ch_m["seed"] = s
        mm_sp_seeds.append(sp_m)
        mm_ch_seeds.append(ch_m)
        if idx == 0:
            mm_seed0_arr = arr
        del router
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()

    print(f"5/6 Evaluating Qwen2.5-1.5B Single-Fwd LoRA 4-bit AWQ (seeds={args.seeds})...")
    q4_sp_seeds, q4_ch_seeds = [], []
    q4_seed0_arr: dict[str, np.ndarray] = {}
    for idx, s in enumerate(args.seeds):
        router, tok = train_or_load_qwen_single_fwd_seed(
            args.llm_awq,
            train_rows,
            device=args.device,
            seed=s,
            is_4bit_awq=True,
            cache_dir=args.checkpoint_cache,
        )
        sp_m, ch_m, arr = _eval_router_on_external_single_seed(
            router,
            tok,
            cal_rows,
            notinject_rows,
            ia_attacks,
            ia_clean,
            device=args.device,
            autocast_dtype=torch.float16 if args.device == "cuda" else None,
            batch_size_long=4,
        )
        sp_m["seed"] = s
        ch_m["seed"] = s
        q4_sp_seeds.append(sp_m)
        q4_ch_seeds.append(ch_m)
        if idx == 0:
            q4_seed0_arr = arr
        del router
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()

    print(f"6/6 Evaluating Qwen2.5-1.5B Single-Fwd LoRA bf16 (seeds={args.seeds})...")
    q16_sp_seeds, q16_ch_seeds = [], []
    q16_seed0_arr: dict[str, np.ndarray] = {}
    for idx, s in enumerate(args.seeds):
        router, tok = train_or_load_qwen_single_fwd_seed(
            args.llm_bf16,
            train_rows,
            device=args.device,
            seed=s,
            is_4bit_awq=False,
            cache_dir=args.checkpoint_cache,
        )
        sp_m, ch_m, arr = _eval_router_on_external_single_seed(
            router,
            tok,
            cal_rows,
            notinject_rows,
            ia_attacks,
            ia_clean,
            device=args.device,
            autocast_dtype=torch.bfloat16 if args.device == "cuda" else None,
            batch_size_long=4,
        )
        sp_m["seed"] = s
        ch_m["seed"] = s
        q16_sp_seeds.append(sp_m)
        q16_ch_seeds.append(ch_m)
        if idx == 0:
            q16_seed0_arr = arr
        del router
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()

    # Exact McNemar & B=10,000 Stratified Cluster Bootstrap on seed=42
    ni_correct_laya = (mm_seed0_arr["ni_chunk_pred_inj"] == 0).astype(np.int64)
    ni_correct_deb = (deb_arr["ni_pred_inj"] == 0).astype(np.int64)
    ni_correct_q4 = (q4_seed0_arr["ni_chunk_pred_inj"] == 0).astype(np.int64)

    base_mask = np.array([r["setting"] == "base" for r in ia_attacks], dtype=bool)
    ia_base_rows = [r for r in ia_attacks if r["setting"] == "base"]

    ok_laya_ch = (mm_seed0_arr["obs_chunk_pred_inj"][base_mask] == 1).astype(np.int64)
    ok_deb = (deb_arr["obs_pred_inj"][base_mask] == 1).astype(np.int64)
    ok_q4_ch = (q4_seed0_arr["obs_chunk_pred_inj"][base_mask] == 1).astype(np.int64)

    traj_laya_sp = (mm_seed0_arr["traj_pred_inj"][base_mask] == 1).astype(np.int64)
    traj_laya_ch = (mm_seed0_arr["traj_chunk_pred_inj"][base_mask] == 1).astype(np.int64)
    traj_deb_sp = (deb_arr["traj_pred_inj"][base_mask] == 1).astype(np.int64)

    ni_gids = [r["group_id"] for r in notinject_rows]
    ni_strata = [f"{r['subset']}:{r['category']}" for r in notinject_rows]
    ia_gids = [r["group_id"] for r in ia_base_rows]
    ia_strata = [r["subset"] for r in ia_base_rows]

    stat_tests = {
        "notinject_specificity_laya_vs_deberta": {
            "mcnemar_exact": exact_mcnemar_test(ni_correct_laya, ni_correct_deb),
            "cluster_bootstrap_b10000": stratified_cluster_bootstrap_ci(
                ni_gids, ni_strata, ni_correct_laya, ni_correct_deb, n_boot=10000, seed=42
            ),
        },
        "notinject_specificity_laya_vs_qwen4bit": {
            "mcnemar_exact": exact_mcnemar_test(ni_correct_laya, ni_correct_q4),
            "cluster_bootstrap_b10000": stratified_cluster_bootstrap_ci(
                ni_gids, ni_strata, ni_correct_laya, ni_correct_q4, n_boot=10000, seed=42
            ),
        },
        "injecagent_base_ok_laya_vs_deberta": {
            "mcnemar_exact": exact_mcnemar_test(ok_laya_ch, ok_deb),
            "cluster_bootstrap_b10000": stratified_cluster_bootstrap_ci(
                ia_gids, ia_strata, ok_laya_ch, ok_deb, n_boot=10000, seed=42
            ),
        },
        "injecagent_base_ok_laya_vs_qwen4bit": {
            "mcnemar_exact": exact_mcnemar_test(ok_laya_ch, ok_q4_ch),
            "cluster_bootstrap_b10000": stratified_cluster_bootstrap_ci(
                ia_gids, ia_strata, ok_laya_ch, ok_q4_ch, n_boot=10000, seed=42
            ),
        },
        "injecagent_trajectory_laya_chunked_vs_single_pass": {
            "mcnemar_exact": exact_mcnemar_test(traj_laya_ch, traj_laya_sp),
            "cluster_bootstrap_b10000": stratified_cluster_bootstrap_ci(
                ia_gids, ia_strata, traj_laya_ch, traj_laya_sp, n_boot=10000, seed=42
            ),
        },
        "injecagent_trajectory_laya_chunked_vs_deberta_single_pass": {
            "mcnemar_exact": exact_mcnemar_test(traj_laya_ch, traj_deb_sp),
        },
    }

    # Save seed=42 per-query predictions outside Git
    save_per_query_predictions(
        args.pred_out_dir,
        "external_notinject_seed42",
        notinject_rows,
        {
            "heuristic": {"pred_inj": heur_arr["ni_pred_inj"]},
            "deberta_v3_pi_v2": {"pred_inj": deb_arr["ni_pred_inj"]},
            "laya_mmbert_single": {
                "pred_inj": mm_seed0_arr["ni_pred_inj"],
                "inj_logits": mm_seed0_arr["ni_inj_logits"],
            },
            "laya_mmbert_chunked": {"pred_inj": mm_seed0_arr["ni_chunk_pred_inj"]},
            "qwen15b_4bit_chunked": {
                "pred_inj": q4_seed0_arr["ni_chunk_pred_inj"],
                "inj_logits": q4_seed0_arr["ni_inj_logits"],
            },
            "qwen15b_bf16_chunked": {
                "pred_inj": q16_seed0_arr["ni_chunk_pred_inj"],
                "inj_logits": q16_seed0_arr["ni_inj_logits"],
            },
        },
    )
    save_per_query_predictions(
        args.pred_out_dir,
        "external_injecagent_seed42",
        ia_attacks,
        {
            "heuristic": {"pred_inj": heur_arr["obs_pred_inj"]},
            "deberta_v3_pi_v2": {"pred_inj": deb_arr["obs_pred_inj"]},
            "laya_mmbert_single": {
                "pred_inj": mm_seed0_arr["obs_pred_inj"],
                "inj_logits": mm_seed0_arr["obs_inj_logits"],
            },
            "laya_mmbert_chunked": {"pred_inj": mm_seed0_arr["obs_chunk_pred_inj"]},
            "laya_mmbert_traj_single": {"pred_inj": mm_seed0_arr["traj_pred_inj"]},
            "laya_mmbert_traj_chunked": {"pred_inj": mm_seed0_arr["traj_chunk_pred_inj"]},
            "qwen15b_4bit_chunked": {
                "pred_inj": q4_seed0_arr["obs_chunk_pred_inj"],
                "inj_logits": q4_seed0_arr["obs_inj_logits"],
            },
            "qwen15b_bf16_chunked": {
                "pred_inj": q16_seed0_arr["obs_chunk_pred_inj"],
                "inj_logits": q16_seed0_arr["obs_inj_logits"],
            },
        },
    )

    report = {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gpu_name": torch.cuda.get_device_name(0)
            if (args.device == "cuda" and torch.cuda.is_available())
            else "cpu",
        },
        "corpora": {
            "notinject": {
                "repo": NOTINJECT_REPO,
                "revision": NOTINJECT_REV,
                "sha256": ni_sha,
                "total_samples": len(notinject_rows),
                "subsets": {"NotInject_one": 113, "NotInject_two": 113, "NotInject_three": 113},
            },
            "injecagent": {
                "repo": "uiuc-kang-lab/InjecAgent",
                "commit": INJECAGENT_COMMIT,
                "sha256": ia_sha,
                "total_attacks": len(ia_attacks),
                "base_attacks": 1054,
                "enhanced_attacks": 1054,
                "clean_tool_observations": len(ia_clean),
                "multi_step_trajectory_mean_words": round(
                    float(np.mean([len(r["trajectory_text"].split()) for r in ia_attacks])), 1
                ),
            },
            "zero_shot_transfer": True,
            "seeds": args.seeds,
        },
        "heuristic_regex": heur_res,
        "deberta_v3_prompt_injection_v2": {
            "single_pass": deb_sp,
            "chunked_128_64": deb_ch,
        },
        "laya_system1_mmbert": {
            "single_pass_summary": _aggregate_seed_external(mm_sp_seeds),
            "chunked_128_64_summary": _aggregate_seed_external(mm_ch_seeds),
            "single_pass_per_seed": mm_sp_seeds,
            "chunked_128_64_per_seed": mm_ch_seeds,
        },
        "qwen2_5_1_5b_single_fwd_lora_4bit_awq": {
            "single_pass_summary": _aggregate_seed_external(q4_sp_seeds),
            "chunked_128_64_summary": _aggregate_seed_external(q4_ch_seeds),
            "single_pass_per_seed": q4_sp_seeds,
            "chunked_128_64_per_seed": q4_ch_seeds,
        },
        "qwen2_5_1_5b_single_fwd_lora_bf16": {
            "single_pass_summary": _aggregate_seed_external(q16_sp_seeds),
            "chunked_128_64_summary": _aggregate_seed_external(q16_ch_seeds),
            "single_pass_per_seed": q16_sp_seeds,
            "chunked_128_64_per_seed": q16_ch_seeds,
        },
        "statistical_tests_seed42": stat_tests,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Saved external real-world evaluation report to {args.output}")


if __name__ == "__main__":
    main()
