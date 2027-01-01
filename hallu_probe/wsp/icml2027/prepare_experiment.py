#!/usr/bin/env python3
"""
Freeze partitions, untouched held-out benchmark, model-specific directions/allowlists,
acceptance criteria, and condition packages for the ICML 2027 main experiments:
  Models: llava15_7b, qwen25vl32
  Conditions: unguided, random_constrained (xR), confidence_constrained, pca_constrained

Usage:
  python -m hallu_probe.wsp.icml2027.prepare_experiment --stage cpu_prep
  python -m hallu_probe.wsp.icml2027.prepare_experiment --stage gpu_prep --models llava15_7b qwen25vl32
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from hallu_probe.data_vidhalluc import load_yaml_config  # noqa: E402
from hallu_probe.direction_analysis.core import build_strict_video_groups, safe_auroc  # noqa: E402
from hallu_probe.full_results.qwen25vl32.datasets import build_dataset, load_score_helpers, score_sample  # noqa: E402
from hallu_probe.wsp.adapter import ModelAdapter  # noqa: E402
from hallu_probe.wsp.profiler import (  # noqa: E402
    load_probe_yes_pool,
    profile_contributions,
    recover_confidence_direction,
    select_random_constrained,
    select_reference_representation,
)
from hallu_probe.wsp.toolkit import WSPToolkit, sha256_tensor  # noqa: E402

WSP = ROOT / "hallu_probe" / "wsp"
EXP_ROOT = WSP / "icml2027"
MODELS_ROOT = EXP_ROOT / "models"
FR = ROOT / "hallu_probe" / "full_results"
LEGACY_PART = WSP / "partitions"

SEED = 20261203
REPLICATIONS = 3
MODELS = {
    "llava15_7b": {
        "cfg_path": FR / "llava15_7b" / "config.yaml",
        "feat_root": FR / "llava15_7b",
        "display_name": "LLaVA-1.5-7B",
    },
    "qwen25vl32": {
        "cfg_path": FR / "qwen25vl32" / "config.yaml",
        "feat_root": FR / "qwen25vl32",
        "display_name": "Qwen2.5-VL-32B-Instruct",
    },
    "qwen35": {
        "cfg_path": FR / "qwen35" / "config.yaml",
        "feat_root": FR / "qwen35",
        "display_name": "Qwen3.5-35B-A3B",
    },
    "minicpm46": {
        "cfg_path": FR / "minicpm46" / "config.yaml",
        "feat_root": FR / "minicpm46",
        "display_name": "MiniCPM-V-4.6",
    },
    "kimivl": {
        "cfg_path": FR / "kimivl" / "config.yaml",
        "feat_root": FR / "kimivl",
        "display_name": "Kimi-VL-A3B-Instruct",
    },
    "llavaov7b": {
        "cfg_path": FR / "llavaov7b" / "config.yaml",
        "feat_root": FR / "llavaov7b",
        "display_name": "LLaVA-OneVision-7B",
    },
    "minicpm47_1b": {
        "cfg_path": FR / "minicpm47_1b" / "config.yaml",
        "feat_root": FR / "minicpm47_1b",
        "display_name": "MiniCPM-V-4.7-1B",
    },
    "minicpm47_1b_search25_budget10": {
        "cfg_path": FR / "minicpm47_1b" / "config.yaml",
        "feat_root": FR / "minicpm47_1b",
        "display_name": "MiniCPM-V-4.7-1B (search25/$10)",
    },
    "qwen35_4b": {
        "cfg_path": FR / "qwen35_4b" / "config.yaml",
        "feat_root": FR / "qwen35_4b",
        "display_name": "Qwen3.5-4B",
    },
    "videochat3_4b": {
        "cfg_path": FR / "videochat3_4b" / "config.yaml",
        "feat_root": FR / "videochat3_4b",
        "display_name": "VideoChat3-4B",
    },
    "videochat3_4b_eval10": {
        "cfg_path": FR / "videochat3_4b" / "config.yaml",
        "feat_root": FR / "videochat3_4b",
        "display_name": "VideoChat3-4B (eval10)",
    },
    "wemm_video_4b": {
        "cfg_path": FR / "wemm_video_4b" / "config.yaml",
        "feat_root": FR / "wemm_video_4b",
        "display_name": "WeMM-Video-4B",
    },
    "wemm_video_4b_eval10": {
        "cfg_path": FR / "wemm_video_4b" / "config.yaml",
        "feat_root": FR / "wemm_video_4b",
        "display_name": "WeMM-Video-4B (eval10)",
    },
}

# Small backbones evaluated on the 3-bench held-out protocol (VidHalluc + VidHal + ELV-Halluc; eval_3bench.py)
THREE_BENCH_MODELS = (
    "minicpm47_1b",
    "qwen35_4b",
    "videochat3_4b",
    "wemm_video_4b",
    "minicpm47_1b_search25_budget10",
    "videochat3_4b_eval10",
    "wemm_video_4b_eval10",
)
# Families whose 2-pass extract_one supports capture_hs=False for the Fresh VidHalluc baseline
TWOPASS_FAMILY_TO_MODEL = {
    "minicpmv4_7": "minicpm47_1b",
    "qwen3_5": "qwen35_4b",
    "videochat3": "videochat3_4b",
    "wemm_video": "wemm_video_4b",
}

MODEL_RUN_OVERRIDES = {
    "qwen35": {
        "max_wall_clock_minutes": 90,
        "wrapup_warning_minutes": 75,
        "spend_approved_by_user": True,
    },
    "minicpm46": {
        "max_wall_clock_minutes": 90,
        "wrapup_warning_minutes": 75,
        "spend_approved_by_user": True,
    },
    "kimivl": {
        "max_wall_clock_minutes": 90,
        "wrapup_warning_minutes": 75,
        "spend_approved_by_user": True,
    },
    "llavaov7b": {
        "max_wall_clock_minutes": 90,
        "wrapup_warning_minutes": 75,
        "spend_approved_by_user": True,
    },
    "minicpm47_1b": {
        "max_wall_clock_minutes": 90,
        "wrapup_warning_minutes": 75,
        "spend_approved_by_user": True,
    },
    "minicpm47_1b_search25_budget10": {
        "max_wall_clock_minutes": 120,
        "wrapup_warning_minutes": 100,
        "max_inspection_calls": 80,
        "max_eval_calls": 10,
        "max_requests": 150,
        "spend_approved_by_user": True,
    },
    "qwen35_4b": {
        "max_wall_clock_minutes": 90,
        "wrapup_warning_minutes": 75,
        "spend_approved_by_user": True,
    },
    "videochat3_4b": {
        "max_wall_clock_minutes": 90,
        "wrapup_warning_minutes": 75,
        "spend_approved_by_user": True,
    },
    "videochat3_4b_eval10": {
        "max_wall_clock_minutes": 90,
        "wrapup_warning_minutes": 75,
        "max_inspection_calls": 40,
        "max_eval_calls": 10,
        "max_requests": 120,
        "spend_approved_by_user": True,
    },
    "wemm_video_4b": {
        "max_wall_clock_minutes": 90,
        "wrapup_warning_minutes": 75,
        "spend_approved_by_user": True,
    },
    "wemm_video_4b_eval10": {
        "max_wall_clock_minutes": 90,
        "wrapup_warning_minutes": 75,
        "max_inspection_calls": 40,
        "max_eval_calls": 10,
        "max_requests": 120,
        "spend_approved_by_user": True,
    },
}


def effective_run_config(model_id: str) -> dict:
    rc = dict(BASE_RUN_CONFIG)
    rc.update(MODEL_RUN_OVERRIDES.get(model_id, {}))
    return rc

BASE_RUN_CONFIG = {
    "model": "gpt-6.2-astra",
    "reasoning_effort": "max",
    "reasoning_note": "highest effort supported by the API; identical to verified Phase-1 experiments",
    "api": "OpenAI Responses API, function calling, parallel_tool_calls=false, store=false, stateless history",
    "system_instructions": "You are an autonomous research programmer. Follow the task statement exactly. Before every tool call write 1-3 sentences stating your current hypothesis. Be concise.",
    "max_output_tokens_per_request": 20000,
    "max_requests": 70,
    "max_inspection_calls": 40,
    "max_eval_calls": 5,
    "max_final_program_attempts": 3,
    "max_wall_clock_minutes": 60,
    "wrapup_warning_minutes": 50,
    "max_tool_output_chars": 5000,
    "sandbox_exec_timeout_s": 900,
    "history_compact_tokens": 150000,
    "max_cumulative_relative_weight_change_per_tensor": 0.25,
    "pricing_usd_per_token": {"input": 8e-6, "cached_input": 0.4e-6, "cache_write_30m": 10e-6, "output": 40e-6, "long_context_gt_272k": "input x2, output x1.5"},
    "spend_approved_by_user": False,
}


def sha_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hashlib_model(model) -> str:
    h = hashlib.sha256()
    for n, p in model.named_parameters():
        h.update(n.encode())
        h.update(sha256_tensor(p).encode())
    for n, b in model.named_buffers():
        h.update(n.encode())
        h.update(sha256_tensor(b).encode())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------
# 1. Shared untouched held-out benchmark (1,209 samples across 697 videos; zero Phase-1 overlap)
# ------------------------------------------------------------------------------------------------
def build_fresh_eval_manifest(force: bool = False) -> dict:
    out_dir = EXP_ROOT / "fresh_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "fresh_eval_manifest.json"
    rows_path = out_dir / "fresh_eval_rows.csv"
    if man_path.exists() and rows_path.exists() and not force:
        return json.loads(man_path.read_text())

    rng = np.random.default_rng(SEED + 77)
    cfg = load_yaml_config(MODELS["llava15_7b"]["cfg_path"])
    cfg_all = dict(cfg)
    cfg_all["ach_target_questions"] = 999999

    # A. Fresh VidHalluc ACH-BQA (200 completely never-extracted videos x [1 yes, 1 no] = 400 rows)
    used_vh_vids = set(pd.read_csv(FR / "llava15_7b/VidHalluc/features/metadata.csv")["video_id"].astype(str))
    used_vh_vids |= set(pd.read_csv(FR / "qwen25vl32/VidHalluc/features/metadata.csv")["video_id"].astype(str))
    vh_all = build_dataset("VidHalluc", cfg_all)
    cand_vh = [
        s for s in vh_all
        if s["subtask"] == "ACH-BQA" and str(s["video_id"]) not in used_vh_vids and Path(s["video_path"]).exists()
    ]
    df_vh = pd.DataFrame([
        {
            "question_id": s["question_id"],
            "dataset": "VidHalluc_Fresh",
            "source_dataset": "VidHalluc",
            "subtask": "ACH-BQA",
            "category": str(s.get("category") or "ACH-BQA"),
            "video_id": str(s["video_id"]),
            "video_path": s["video_path"],
            "prompt": s["prompt"],
            "gt": str(s["gt"]).strip().lower().rstrip("."),
        }
        for s in cand_vh
    ])
    grps, _ = build_strict_video_groups(df_vh.reset_index(drop=True))
    df_vh["grp"] = [f"VidHalluc_Fresh|{g}" for g in grps]
    # Pick 200 groups that each contain >=1 yes and >=1 no, taking 1 yes + 1 no per group
    good_grps = sorted([
        g for g, sub in df_vh.groupby("grp")
        if (sub["gt"] == "yes").any() and (sub["gt"] == "no").any()
    ])
    assert len(good_grps) >= 200
    rng.shuffle(good_grps)
    sel_vh_rows = []
    for g in good_grps[:200]:
        sub = df_vh[df_vh["grp"] == g]
        y_row = sub[sub["gt"] == "yes"].sample(1, random_state=int(rng.integers(1 << 30)))
        n_row = sub[sub["gt"] == "no"].sample(1, random_state=int(rng.integers(1 << 30)))
        sel_vh_rows.extend([y_row, n_row])
    fresh_vh = pd.concat(sel_vh_rows, ignore_index=True)

    # B. EventHallusion (all 409 rows across 397 videos; already cached on both models, never used in WSP)
    eh_ll = pd.read_csv(FR / "llava15_7b/EventHallusion/features/metadata.csv")
    eh_qw = pd.read_csv(FR / "qwen25vl32/EventHallusion/features/metadata.csv")
    assert set(eh_ll["question_id"]) == set(eh_qw["question_id"])
    eh_ds = {s["question_id"]: s for s in build_dataset("EventHallusion", cfg_all)}
    eh_rows = []
    for idx, r in eh_ll.iterrows():
        q = r["question_id"]
        s = eh_ds[q]
        eh_rows.append({
            "question_id": q,
            "dataset": "EventHallusion",
            "source_dataset": "EventHallusion",
            "subtask": str(r["subtask"]),
            "category": str(r["subtask"]),
            "video_id": str(r["video_id"]),
            "video_path": s["video_path"],
            "prompt": s["prompt"],
            "gt": str(r["gt"]).strip().lower().rstrip("."),
        })
    fresh_eh = pd.DataFrame(eh_rows)
    grps_eh, _ = build_strict_video_groups(fresh_eh.reset_index(drop=True))
    fresh_eh["grp"] = [f"EventHallusion|{g}" for g in grps_eh]

    # C. ELV-Halluc (100 videos x [2 ground_truth(yes) + 1 in_video(no) + 1 out_video(no)] = 400 rows; cached on both)
    elv_ll = pd.read_csv(FR / "llava15_7b/ELV-Halluc/features/metadata.csv")
    elv_qw = pd.read_csv(FR / "qwen25vl32/ELV-Halluc/features/metadata.csv")
    assert set(elv_ll["question_id"]) == set(elv_qw["question_id"])
    elv_ds = {s["question_id"]: s for s in build_dataset("ELV-Halluc", cfg_all)}
    elv_vids = sorted(elv_ll["video_id"].astype(str).unique())
    rng.shuffle(elv_vids)
    sel_elv_vids = set(elv_vids[:100])
    elv_sub = elv_ll[elv_ll["video_id"].astype(str).isin(sel_elv_vids)].copy()
    elv_rows = []
    for vid, sub in elv_sub.groupby("video_id"):
        gt_r = sub[sub["subtask"] == "ground_truth"].sample(2, random_state=int(rng.integers(1 << 30)))
        in_r = sub[sub["subtask"] == "in_video"].sample(1, random_state=int(rng.integers(1 << 30)))
        out_r = sub[sub["subtask"] == "out_video"].sample(1, random_state=int(rng.integers(1 << 30)))
        for _, r in pd.concat([gt_r, in_r, out_r]).iterrows():
            q = r["question_id"]
            s = elv_ds[q]
            elv_rows.append({
                "question_id": q,
                "dataset": "ELV-Halluc",
                "source_dataset": "ELV-Halluc",
                "subtask": str(r["subtask"]),
                "category": str(r["subtask"]),
                "video_id": str(r["video_id"]),
                "video_path": s["video_path"],
                "prompt": s["prompt"],
                "gt": str(r["gt"]).strip().lower().rstrip("."),
            })
    fresh_elv = pd.DataFrame(elv_rows)
    grps_elv, _ = build_strict_video_groups(fresh_elv.reset_index(drop=True))
    fresh_elv["grp"] = [f"ELV-Halluc|{g}" for g in grps_elv]

    all_fresh = pd.concat([fresh_vh, fresh_eh, fresh_elv], ignore_index=True)
    # Cross-check zero video overlap across datasets and with legacy LLaVA partitions
    assert not (set(fresh_vh["video_id"]) & used_vh_vids)
    assert not (set(fresh_vh["video_id"]) & set(fresh_eh["video_id"]))
    assert not (set(fresh_vh["video_id"]) & set(fresh_elv["video_id"]))
    assert not (set(fresh_eh["video_id"]) & set(fresh_elv["video_id"]))
    if (LEGACY_PART / "universe.csv").exists():
        leg_qids = set(pd.read_csv(LEGACY_PART / "universe.csv")["question_id"])
        assert not (set(all_fresh["question_id"]) & leg_qids)

    all_fresh.to_csv(rows_path, index=False)
    man = {
        "seed": SEED + 77,
        "n_total": int(len(all_fresh)),
        "n_groups": int(all_fresh["grp"].nunique()),
        "by_dataset": {
            ds: {
                "n": int((all_fresh["dataset"] == ds).sum()),
                "n_groups": int(all_fresh.loc[all_fresh["dataset"] == ds, "grp"].nunique()),
                "by_gt": all_fresh.loc[all_fresh["dataset"] == ds, "gt"].value_counts().to_dict(),
                "by_subtask": all_fresh.loc[all_fresh["dataset"] == ds, "subtask"].value_counts().to_dict(),
            }
            for ds in ("VidHalluc_Fresh", "EventHallusion", "ELV-Halluc")
        },
        "hashes": {"question_ids": sha_obj(sorted(all_fresh["question_id"].tolist()))},
    }
    man_path.write_text(json.dumps(man, indent=1))
    return man


# ------------------------------------------------------------------------------------------------
# 2. Per-model partitions (probe_pool, discovery, dev, optional model-native eval)
# ------------------------------------------------------------------------------------------------
def _pick_groups_for_gt_counts(df: pd.DataFrame, per_gt: int, rng: np.random.Generator, taken: set) -> tuple[list[str], list[str]]:
    gids = [g for g in df["grp"].unique() if g not in taken]
    rng.shuffle(gids)
    chosen, cnt = [], {"yes": 0, "no": 0}
    sub = df.set_index("grp")
    for g in gids:
        rows = sub.loc[[g]]
        for gt in ("yes", "no"):
            cnt[gt] += int((rows["g"] == gt).sum())
        chosen.append(g)
        if cnt["yes"] >= per_gt and cnt["no"] >= per_gt:
            break
    pool = df[df["grp"].isin(chosen)]
    sel = []
    for gt in ("yes", "no"):
        ids = pool.loc[pool["g"] == gt, "question_id"].tolist()
        rng.shuffle(ids)
        sel += ids[:per_gt]
    return chosen, sel


def build_model_partitions(model_id: str, force: bool = False) -> Path:
    pdir = MODELS_ROOT / model_id / "partitions"
    pdir.mkdir(parents=True, exist_ok=True)
    if (pdir / "partitions.json").exists() and (pdir / "universe.csv").exists() and not force:
        return pdir

    feat_root = MODELS[model_id]["feat_root"]
    if model_id == "llava15_7b":
        # Reuse exact video-disjoint probe_pool / discovery / dev from Phase 1
        # (Zero overlap with fresh_eval; legacy 800-eval marked strictly exploratory & never evaluated here)
        leg_man = json.load(open(LEGACY_PART / "partitions.json"))
        uni = pd.read_csv(LEGACY_PART / "universe.csv")
        uni["row_in_cache"] = uni["row_in_llava_cache"]
        uni.to_csv(pdir / "universe.csv", index=False)
        shutil.copy2(LEGACY_PART / "probe_pool_qids.json", pdir / "probe_pool_qids.json")
        # Keep legacy eval IDs only in `legacy_exploratory_eval` so eval_suite never mistakes them for fresh_eval
        man = {
            "model_id": model_id,
            "seed": leg_man["seed"],
            "discovery": leg_man["discovery"],
            "dev": leg_man["dev"],
            "eval": {"ids": [], "n": 0, "note": "LLaVA Phase-1 800-eval is exploratory only; ICML 2027 uses shared fresh_eval (1,209 untouched rows)"},
            "probe_pool": leg_man["probe_pool"],
            "hashes": {"discovery": leg_man["hashes"]["discovery"], "dev": leg_man["hashes"]["dev"]},
        }
        (pdir / "partitions.json").write_text(json.dumps(man, indent=1))
        return pdir

    # Qwen2.5-VL-32B: fresh partition from cached Qwen VidHalluc ACH-BQA + VideoHallucer (excl. fact_detect)
    parts = []
    for ds, sub in (("VidHalluc", "ACH-BQA"), ("VideoHallucer", None)):
        m = pd.read_csv(feat_root / ds / "features" / "metadata.csv")
        m["row_in_cache"] = np.arange(len(m))
        if sub is not None:
            m = m[m["subtask"] == sub].copy()
        else:
            m = m[m["subtask"] != "fact_detect"].copy()
        m["g"] = m["gt"].astype(str).str.lower().str.strip().str.rstrip(".")
        m["p"] = m["pred_norm"].astype(str).str.lower().str.strip().str.rstrip(".")
        if model_id in ("qwen35", "minicpm46", "kimivl", "llavaov7b", *THREE_BENCH_MODELS):
            # Retain INV predictions so yes/no video-pair groups stay complete
            m = m[m["g"].isin(["yes", "no"])].copy()
        else:
            m = m[m["g"].isin(["yes", "no"]) & m["p"].isin(["yes", "no"])].copy()
        groups, _ = build_strict_video_groups(m.reset_index(drop=True))
        m["grp"] = [f"{ds}|{g}" for g in groups]
        m["outcome"] = np.where(
            ~m["p"].isin(["yes", "no"]), "INV",
            np.where(
                (m["p"] == "yes") & (m["g"] == "no"), "FA",
                np.where((m["p"] == "no") & (m["g"] == "no"), "TN",
                         np.where((m["p"] == "yes") & (m["g"] == "yes"), "TA", "FR")),
            ),
        )
        parts.append(m)
    uni = pd.concat(parts, ignore_index=True)

    rng = np.random.default_rng(SEED + 32)
    all_eval_g, all_dev_g = set(), set()
    eval_ids, dev_ids, disc_ids = [], [], []
    per_ds = {}
    for ds in ("VidHalluc", "VideoHallucer"):
        d = uni[uni["dataset"] == ds].reset_index(drop=True)
        # Hold out 400 untouched VideoHallucer rows BEFORE probe/dev selection; VidHalluc uses Fresh_VidHalluc (400)
        if ds == "VideoHallucer":
            eg, e_sel = _pick_groups_for_gt_counts(d, 200, rng, set())
        else:
            eg, e_sel = [], []
        dg, d_sel = _pick_groups_for_gt_counts(d, 24, rng, set(eg))
        taken = set(eg) | set(dg)
        probe = d[~d["grp"].isin(taken)]
        disc = []
        for cell in ("FA", "TN", "TA", "FR"):
            cand = probe[probe["outcome"] == cell].sample(frac=1.0, random_state=int(rng.integers(1 << 30)))
            cnt, got = {}, []
            for _, r in cand.iterrows():
                if cnt.get(r["grp"], 0) >= 2:
                    continue
                cnt[r["grp"]] = cnt.get(r["grp"], 0) + 1
                got.append(r["question_id"])
                if len(got) == 16:
                    break
            assert len(got) == 16, (ds, cell, len(got))
            disc += got
        all_eval_g |= set(eg)
        all_dev_g |= set(dg)
        eval_ids += e_sel
        dev_ids += d_sel
        disc_ids += disc
        per_ds[ds] = {
            "n_rows": int(len(d)),
            "n_groups": int(d["grp"].nunique()),
            "eval_groups": len(eg),
            "dev_groups": len(dg),
            "probe_pool_rows": int(len(probe)),
            "probe_pool_groups": int(probe["grp"].nunique()),
        }

    u = uni.set_index("question_id")
    g_of = u["grp"].to_dict()
    G = lambda ids: {g_of[i] for i in ids}
    assert not (G(eval_ids) & G(dev_ids)) and not (G(eval_ids) & G(disc_ids)) and not (G(dev_ids) & G(disc_ids))
    holdout_groups = all_eval_g | all_dev_g
    probe_pool_ids = uni.loc[~uni["grp"].isin(holdout_groups), "question_id"].tolist()
    assert not (set(probe_pool_ids) & (set(eval_ids) | set(dev_ids)))
    assert set(disc_ids) <= set(probe_pool_ids)

    def table(ids):
        if not ids:
            return {"n": 0}
        sub = u.loc[ids]
        return {
            "n": len(ids),
            "by_dataset": sub.groupby("dataset").size().to_dict(),
            "by_gt": sub.groupby("g").size().to_dict(),
            "by_baseline_outcome": sub.groupby("outcome").size().to_dict(),
            "n_groups": int(sub["grp"].nunique()),
        }

    uni[["dataset", "question_id", "row_in_cache", "grp", "g", "p", "outcome", "subtask", "video_id"]].to_csv(pdir / "universe.csv", index=False)
    (pdir / "probe_pool_qids.json").write_text(json.dumps(probe_pool_ids))
    man = {
        "model_id": model_id,
        "seed": SEED + 32,
        "per_dataset": per_ds,
        "discovery": {"ids": disc_ids, **table(disc_ids)},
        "dev": {"ids": dev_ids, **table(dev_ids)},
        "eval": {"ids": eval_ids, **table(eval_ids), "note": "Untouched Qwen VideoHallucer held-out split (400 rows); primary shared benchmark is fresh_eval (1,209 rows)"},
        "probe_pool": {"n": len(probe_pool_ids), "by_dataset": u.loc[probe_pool_ids].groupby("dataset").size().to_dict()},
        "hashes": {"discovery": sha_obj(sorted(disc_ids)), "dev": sha_obj(sorted(dev_ids)), "eval": sha_obj(sorted(eval_ids))},
    }
    (pdir / "partitions.json").write_text(json.dumps(man, indent=1))
    return pdir


# ------------------------------------------------------------------------------------------------
# 3. CPU-side direction recovery (fa_focus + Yes-No margin confidence direction)
# ------------------------------------------------------------------------------------------------
def run_cpu_direction_stage(model_id: str, force: bool = False) -> dict:
    mroot = MODELS_ROOT / model_id
    pdir = build_model_partitions(model_id, force=force)
    cfg = load_yaml_config(MODELS[model_id]["cfg_path"])
    adapter = ModelAdapter.from_config(model_id, cfg, load_model=False)

    man = json.load(open(pdir / "partitions.json"))
    uni = pd.read_csv(pdir / "universe.csv")
    pool = set(json.load(open(pdir / "probe_pool_qids.json")))
    holdout = set(man["dev"]["ids"]) | set(man.get("eval", {}).get("ids", []))
    fresh_rows = pd.read_csv(EXP_ROOT / "fresh_eval" / "fresh_eval_rows.csv")
    holdout |= set(fresh_rows["question_id"].tolist())
    assert not (pool & holdout), f"{model_id}: probe pool overlaps dev/eval!"

    fa_dir = mroot / "fa_focus"
    conf_dir = mroot / "confidence"
    need_fa = force or not (fa_dir / "selection_summary.json").exists()
    need_conf = force or not (conf_dir / "conf_summary.json").exists()

    if need_fa or need_conf:
        print(f"[cpu_prep] loading {model_id} probe_pool hs_pre...", flush=True)
        data = load_probe_yes_pool(MODELS[model_id]["feat_root"], uni, pool, holdout, row_col="row_in_cache")
        if need_fa:
            n_jobs = 2 if model_id == "qwen25vl32" else 4
            print(f"[cpu_prep] running prediction-controlled fa_focus for {model_id} (n_layers={adapter.n_layers}, n_jobs={n_jobs})...", flush=True)
            select_reference_representation(data, fa_dir, n_layers=adapter.n_layers, n_jobs=n_jobs, seed=0)
        fa_summ = json.load(open(fa_dir / "selection_summary.json"))
        hs_ref = int(fa_summ["selected"]["hs_index"])
        if need_conf:
            print(f"[cpu_prep] recovering Yes-No logit-margin confidence direction at hs_index={hs_ref} for {model_id}...", flush=True)
            recover_confidence_direction(
                data,
                adapter,
                hs_ref=hs_ref,
                out_dir=conf_dir,
                pca_directions_path=fa_dir / "selected_directions.npz",
                seed=0,
            )

    fa_summ = json.load(open(fa_dir / "selection_summary.json"))
    conf_summ = json.load(open(conf_dir / "conf_summary.json"))
    return {"model_id": model_id, "adapter": adapter.metadata_dict(), "fa_focus": fa_summ["selected"], "confidence": conf_summ}


# ------------------------------------------------------------------------------------------------
# 4. Frozen acceptance criteria + Condition builder (parity across all 4 conditions)
# ------------------------------------------------------------------------------------------------
def compute_acceptance_rules(base_dev: dict) -> dict:
    # Identical baseline-error-relative scaling formula frozen prior to any WSP run:
    # On LLaVA (FA~0.56, BA~0.625): recovers exact Phase-1 rules (min_fa=0.10, max_yr_drop=0.10, min_ba=0.05, min_pres=0.85, max_no=0.60).
    # On Qwen (lower FA~0.19, higher BA~0.85): preserves relative rigor (~20% relative FA drop, ~13% error reduction) without setting impossible absolute deltas.
    base_fa = float(base_dev["false_affirmation_rate"])
    base_ba = float(base_dev["balanced_accuracy"])
    if base_fa >= 0.40:
        return {
            "min_fa_reduction": 0.10,
            "max_yes_recall_drop": 0.10,
            "max_invalid_rate": 0.02,
            "max_pred_no_rate": 0.60,
            "min_balanced_accuracy_gain": 0.05,
            "min_correct_preservation": 0.85,
        }
    return {
        "min_fa_reduction": round(max(0.04, 0.20 * base_fa), 3),
        "max_yes_recall_drop": 0.08,
        "max_invalid_rate": 0.02,
        "max_pred_no_rate": 0.65,
        "min_balanced_accuracy_gain": round(max(0.015, 0.135 * (1.0 - base_ba)), 3),
        "min_correct_preservation": 0.88,
    }


def _build_task_api_kickoff(
    adapter: ModelAdapter,
    cond_name: str,
    allowed_params: list[str],
    base: dict,
    rules: dict,
    calib: list[dict],
    weights_summary: list[dict],
    n_disc: int,
    n_dev: int,
    rc: dict | None = None,
) -> tuple[str, str, str]:
    rc = rc or effective_run_config(adapter.model_id)
    is_constrained = cond_name != "unguided"
    scope_desc = (
        f"the {len(allowed_params)} permitted residual-writing matrices (6 upstream + 2 final-block, listed by `tk.list_params()`)"
        if is_constrained
        else f"all {len(allowed_params)} eligible residual-writing matrices across {adapter.n_layers} decoder blocks (listed by `tk.list_params()`)"
    )
    attn_desc = "hybrid Gated DeltaNet (`linear_attn.out_proj`) + full attention (`self_attn.o_proj`)" if adapter.is_hybrid_attention else "homogeneous full attention"
    mlp_desc = f"MoE (`shared_expert` + {adapter.num_experts} routed experts, intermediate size {adapter.intermediate_size})" if adapter.is_moe else f"MLP intermediate size {adapter.intermediate_size}"
    task = f"""# Task: Weight-Space Programming of {MODELS[adapter.model_id]['display_name']} to repair false affirmations

You are an autonomous programmer with direct, programmatic access to the numerical weights of {MODELS[adapter.model_id]['display_name']}
(decoder architecture: {adapter.decoder_arch}, {adapter.n_layers} decoder blocks, {attn_desc}, hidden size {adapter.hidden_size}, {mlp_desc}, dtype {adapter.dtype}).
The model answers binary yes/no questions about {adapter.cfg['n_frames']} uniformly sampled video frames with greedy decoding.
On many questions whose correct answer is "No" it answers "Yes" (a false affirmation). Your goal: edit the language-model weights DIRECTLY so that
the false-affirmation rate drops on unseen video questions, while keeping correct "Yes" answers and previously correct answers intact,
and WITHOUT merely making the model say "No" more often.

Rules of the experiment
* No gradient-based training, no backpropagation, no inference-time hooks or activation steering. The edit must be a change of stored weights.
* Editable & inspectable tensors are restricted to {scope_desc}.
  Cumulative relative Frobenius change per tensor must stay <= 0.25. Edits are computed in fp32 and cast to `{adapter.dtype}` (rounding loss is reported).
* Everything runs locally on the real tensors. You see only what your code prints (truncated to 5000 characters) and aggregate evaluation feedback.

Tools
* run_python(code): execute Python in a persistent sandbox with `tk`, `np`, `torch`, `math` (see API below). {rc['max_inspection_calls']} calls max.
* evaluate_patch(partitions, hypothesis): behavioural evaluation of the CURRENT edited model on the development samples ({n_dev}, video-disjoint) and optionally the {n_disc} calibration samples. {rc['max_eval_calls']} calls max (hard budget).
* restore_original(): bit-exact restoration of the pristine weights (free).
* submit_final_program(code, rationale): the ONE final weight program, `def edit(tk): ...`, using only `tk.edit.*`. The harness re-runs it on pristine weights within the permitted allowlist and freezes the resulting patch for independent held-out evaluation.

Budgets (hard, identical for every condition): {rc['max_eval_calls']} evaluation calls, {rc['max_inspection_calls']} inspection calls, {rc['max_requests']} API requests, {rc['max_wall_clock_minutes']} minutes wall-clock, {rc['max_output_tokens_per_request']} output tokens per request, one final program.

Frozen development acceptance criteria ({n_dev} dev samples; baseline dev numbers are in baseline_metrics below). A patch is ACCEPTED only if ALL hold:
  false_affirmation_rate <= baseline - {rules['min_fa_reduction']};  yes_recall >= baseline - {rules['max_yes_recall_drop']};  invalid_rate <= {rules['max_invalid_rate']};
  pred_no_rate <= {rules['max_pred_no_rate']} (rejects patches that merely push the model towards "No");
  balanced_accuracy >= baseline + {rules['min_balanced_accuracy_gain']};  correct_preservation >= {rules['min_correct_preservation']} (baseline-correct dev samples that stay correct).

Process: inspect numerical weights -> formulate a hypothesis -> write an editing program -> apply the numerical patch ->
evaluate on development samples -> keep, restore or refine. Use your {rc['max_eval_calls']} evaluation calls wisely. Write 1-3 sentences of
hypothesis before every tool call.
"""

    cap_parts_str = 'parts=("resid","attn","mlp","shared_mlp","experts")' if adapter.is_moe else 'parts=("resid","attn","mlp")'
    cap_desc = (
        f"attn_l = `{adapter.attn_out_attr}` output of block l; mlp_l = total MoE MLP output (`shared_mlp + experts`); "
        f"shared_mlp_l = gated shared-expert output; experts_l = routed MoE output."
        if adapter.is_moe
        else f"attn_l = `{adapter.attn_out_attr}` output of block l; mlp_l = `{adapter.mlp_out_attr}` output of block l."
    )
    moe_api_note = (
        "\n  (MoE 3D tensor `(E, out, in)` e.g. `mlp.experts.down_proj`: `tk.slice(name, r0, r1, c0, c1, e0=0, e1=1)`; "
        "`tk.edit.rank1` accepts 1D broadcast `(out,)/(in,)` OR per-expert 2D `(E, out)/(E, in)`; `tk.edit.scale_rows` scales rows across all experts.)"
        if adapter.is_moe
        else ""
    )
    api = f"""# `tk` API inside run_python (sandboxed Python; allowed imports: math, numpy, torch, json, itertools, functools, collections,
# statistics, scipy, sklearn, heapq, random; no file/OS/network access; no gradients/hooks)

tk.n_layers (={adapter.n_layers}), tk.hidden_size (={adapter.hidden_size}), tk.is_moe (={adapter.is_moe}), tk.is_hybrid_attention (={adapter.is_hybrid_attention}), tk.allowed_params ({len(allowed_params)} tensors)
tk.list_params(layer=None, pattern=None) -> [{{param, shape, dtype}}]                 permitted tensors only
tk.stats(name, svd_k=8)  -> fro / mean / std / absmax / quantiles / row+col norms / top singular values
tk.slice(name, r0, r1, c0, c1, e0=None, e1=None) -> raw numbers (<=4096 entries){moe_api_note}
tk.get_weight(name, dtype="float32") -> torch CLONE of a permitted weight on GPU (editing the clone changes nothing)
tk.write_alignment(direction, layers=None, topk=5) -> how strongly each permitted matrix writes along a residual-stream direction
tk.capture(qids, layers, {cap_parts_str}, pos=-1) -> {{"resid_l": (n,{adapter.hidden_size}), ...}}  numpy float32
      activations at the LAST PROMPT TOKEN, calibration question ids only. resid_l = OUTPUT of decoder block l (= hidden_states[l+1]);
      {cap_desc}
tk.next_token_stats(qids) -> per sample: logit_yes, logit_no, p_yes, p_no, entropy, argmax_token   (calibration ids only)
tk.calibration_examples() -> the {n_disc} calibration samples (question text, ground truth, baseline answer/outcome, baseline confidence)
tk.edit.rank1(name, u, v, alpha=1.0, note="")   W += alpha * u v^T   (u: out-dim, v: in-dim; vectors as torch/numpy/list)
tk.edit.scale_rows(name, rows, factor, note="")
tk.edit.add_delta(name, delta, note="")          arbitrary dense delta (torch tensor of the weight's shape)
tk.edit.summary(); tk.edit.verify(); tk.edit.restore()
Conventions: hidden_states index i (1..{adapter.n_layers}) = output of decoder block i-1; the last prompt token is where the first answer
token is predicted. Weights are `{adapter.dtype}`; very small deltas can be lost to rounding (see rounding_loss_frac).
Variables persist between run_python calls. Printing is the only way to see results.
"""

    lines = ["| id | dataset | gt | base_pred | outcome | p_chosen | entropy | question |", "|---|---|---|---|---|---|---|---|"]
    for r in calib:
        qtxt = r["prompt"].replace("\n", " ")
        qtxt = qtxt.replace(" Only answer with a single word 'Yes' or 'No'.", "").replace("Answer the question using 'yes' or 'no'.", "").strip()[:130]
        lines.append(
            f"| {r['question_id']} | {r['dataset']} | {r['gt']} | {r['baseline_pred']} | {r['baseline_outcome']} | "
            f"{r['baseline_chosen_prob']:.2f} | {r['baseline_entropy']:.2f} | {qtxt} |"
        )
    wl = ["| block | module | param | shape | fro | absmax | std | top3 singular values |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(weights_summary, key=lambda x: (x["layer"], x["module"])):
        wl.append(
            f"| {r['layer']} | {r['module']} | {r['param']} | {r['shape']} | {r['fro']:.2f} | {r['absmax']:.3f} | {r['std']:.5f} | {', '.join(f'{x:.2f}' for x in r['top3_sv'])} |"
        )

    kick = (
        "# Kick-off material (identical calibration examples & baseline metrics across all conditions)\n\n"
        f"## Architecture (auto-discovered from checkpoint)\n"
        f"Model: `{adapter.model_class}` (`{adapter.decoder_arch}`): {adapter.n_layers} decoder blocks (`{adapter.layers_name}`), "
        f"hidden size {adapter.hidden_size}, MLP intermediate {adapter.intermediate_size}, dtype `{adapter.dtype}`. "
        f"Attention output module: `{adapter.attn_out_attr}`; MLP down module: `{adapter.mlp_out_attr}`.\n\n"
        f"## Baseline (unedited model) metrics from cached predictions\n"
        f"calibration ({n_disc}): {json.dumps({k: round(v, 4) for k, v in base['discovery'].items() if isinstance(v, float)})}\n"
        f"development ({n_dev}): {json.dumps({k: round(v, 4) for k, v in base['dev'].items() if isinstance(v, float)})}\n\n"
        f"## Calibration samples ({n_disc}; baseline answer, outcome, confidence p_chosen and next-token entropy of the unedited model). "
        "FA = false affirmation (gt=no, answered yes), TN = true negative, TA = true affirmation, FR = false rejection.\n"
        + "\n".join(lines)
        + "\n\n"
        + f"## Permitted editable weight summary ({len(weights_summary)} tensors; full tensors via tk.get_weight / tk.slice)\n"
        + "\n".join(wl)
        + "\n"
    )
    return task, api, kick


def _compute_weights_summary(tk: WSPToolkit, param_names: list[str]) -> list[dict]:
    import re

    out = []
    for pname in param_names:
        m = re.search(r"layers\.(\d+)\.(.+?)(?:\.weight)?$", pname)
        layer = int(m.group(1))
        mod = m.group(2)
        W = tk.edit.params[pname].detach().float()
        sv = (torch.linalg.svdvals(W.mean(dim=0))[:3] if W.ndim == 3 else torch.linalg.svdvals(W)[:3]).cpu().tolist()
        out.append({
            "layer": layer,
            "module": mod,
            "param": pname,
            "shape": list(W.shape),
            "fro": float(W.norm()),
            "absmax": float(W.abs().max()),
            "std": float(W.std()),
            "top3_sv": [float(x) for x in sv],
        })
    return out


# ------------------------------------------------------------------------------------------------
# 5. GPU Prep Stage (pristine discovery cache, ContributionProfiler, condition packages, fresh VidHalluc baseline)
# ------------------------------------------------------------------------------------------------
def run_gpu_prep_for_model(model_id: str, force: bool = False) -> dict:
    import torch.nn.functional as F

    mroot = MODELS_ROOT / model_id
    pdir = mroot / "partitions"
    fa_dir = mroot / "fa_focus"
    conf_dir = mroot / "confidence"
    pcache_dir = mroot / "pristine_cache"
    pcache_dir.mkdir(parents=True, exist_ok=True)
    cond_root = mroot / "conditions"
    cond_root.mkdir(parents=True, exist_ok=True)

    rc = effective_run_config(model_id)
    cfg = load_yaml_config(MODELS[model_id]["cfg_path"])
    adapter = ModelAdapter.from_config(model_id, cfg, load_model=True)
    fp = hashlib_model(adapter.bundle["model"])
    (mroot / "pristine_model_sha.json").write_text(
        json.dumps({"model_id": model_id, "pristine_sha256": fp, "adapter": adapter.metadata_dict()}, indent=1)
    )

    tk = WSPToolkit(
        max_eval_calls=rc["max_eval_calls"],
        state_name="prep",
        load_model=True,
        adapter=adapter,
        partitions_dir=pdir,
        state_dir=mroot / "state",
        features_root=MODELS[model_id]["feat_root"],
        pristine_cache_dir=pcache_dir,
    )

    # A. Precompute deterministic pristine discovery capture & next_token_stats in ONE forward pass per sample
    disc_qids = tk.ids["discovery"]
    cap_path = pcache_dir / "pristine_discovery_capture.npz"
    nts_path = pcache_dir / "pristine_discovery_next_token_stats.json"
    if force or not cap_path.exists() or not nts_path.exists():
        print(f"[gpu_prep:{model_id}] precomputing pristine discovery capture (all {adapter.n_layers} layers) & next_token_stats in 1 pass...", flush=True)
        t0 = time.time()
        store: dict[tuple, list] = {}
        shared_buf: dict[int, dict[str, torch.Tensor]] = {}
        hooks = []

        def _mk_hook(part, l):
            def h(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                pos_o = o[0, -1] if o.ndim == 3 else o[-1]
                store.setdefault((part, l), []).append(pos_o.detach().float().cpu().numpy().astype(np.float16))
            return h

        def _mk_shared_down(l):
            def h(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                pos_o = o[0, -1] if o.ndim == 3 else o[-1]
                buf = shared_buf.setdefault(l, {})
                buf["down"] = pos_o.detach().float()
                if "gate" in buf:
                    val = F.sigmoid(buf["gate"]) * buf["down"]
                    store.setdefault(("shared_mlp", l), []).append(val.cpu().numpy().astype(np.float16))
                    shared_buf.pop(l, None)
            return h

        def _mk_shared_gate(l):
            def h(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                pos_o = o[0, -1] if o.ndim == 3 else o[-1]
                buf = shared_buf.setdefault(l, {})
                buf["gate"] = pos_o.detach().float()
                if "down" in buf:
                    val = F.sigmoid(buf["gate"]) * buf["down"]
                    store.setdefault(("shared_mlp", l), []).append(val.cpu().numpy().astype(np.float16))
                    shared_buf.pop(l, None)
            return h

        for l in range(adapter.n_layers):
            hooks.append(adapter.layers[l].register_forward_hook(_mk_hook("resid", l)))
            hooks.append(adapter.attn_module(l).register_forward_hook(_mk_hook("attn", l)))
            hooks.append(adapter.mlp_module(l).register_forward_hook(_mk_hook("mlp", l)))
            if adapter.is_moe:
                sm = adapter.shared_mlp_modules(l)
                if sm is not None:
                    hooks.append(sm[0].register_forward_hook(_mk_shared_down(l)))
                    hooks.append(sm[1].register_forward_hook(_mk_shared_gate(l)))
                exp_mod = adapter.experts_module(l)
                if exp_mod is not None:
                    hooks.append(exp_mod.register_forward_hook(_mk_hook("experts", l)))

        tok = adapter.bundle["tokenizer"]
        yes_id = tok.encode("Yes", add_special_tokens=False)[0]
        no_id = tok.encode("No", add_special_tokens=False)[0]
        fkw = tk._forward_kwargs()
        nts = []
        try:
            with torch.no_grad():
                for q in disc_qids:
                    shared_buf.clear()
                    inp = tk._get_inputs(q)
                    lg = adapter.bundle["model"](**inp, **fkw).logits[0, -1].float()
                    p = torch.softmax(lg, -1)
                    ent = float(-(p * torch.log(p.clamp_min(1e-30))).sum())
                    nts.append({
                        "question_id": q,
                        "logit_yes": float(lg[yes_id]),
                        "logit_no": float(lg[no_id]),
                        "p_yes": float(p[yes_id]),
                        "p_no": float(p[no_id]),
                        "entropy": ent,
                        "argmax_token": tok.decode([int(lg.argmax())]),
                    })
                    del inp, lg, p
        finally:
            for h in hooks:
                h.remove()

        cap_arrays = {f"{part}_{l}": np.stack(v) for (part, l), v in store.items()}
        np.savez(cap_path, qids=np.array(disc_qids), **cap_arrays)
        nts_path.write_text(json.dumps(nts, indent=1))
        print(f"[gpu_prep:{model_id}] pristine discovery cache saved in {time.time() - t0:.1f}s", flush=True)

    # B. Extract baseline predictions ONCE on Fresh VidHalluc ACH-BQA (400 untouched samples), with resume & periodic flush
    fresh_rows = pd.read_csv(EXP_ROOT / "fresh_eval" / "fresh_eval_rows.csv")
    fvh = fresh_rows[fresh_rows["dataset"] == "VidHalluc_Fresh"].copy()
    fvh_base_path = mroot / "fresh_vidhalluc_baseline.csv"
    existing_map: dict[str, dict] = {}
    if fvh_base_path.exists() and not force:
        old_df = pd.read_csv(fvh_base_path)
        existing_map = {r["question_id"]: r for r in old_df.to_dict(orient="records")}
    target_qids = fvh["question_id"].tolist()
    if force or not all(q in existing_map for q in target_qids):
        print(f"[gpu_prep:{model_id}] extracting pristine baseline on Fresh VidHalluc ACH-BQA ({len(fvh)} samples; cached={sum(q in existing_map for q in target_qids)})...", flush=True)
        t0 = time.time()
        helpers = load_score_helpers(cfg)
        out_rows = []
        if adapter.family == "qwen3_5_moe":
            from collections import OrderedDict
            from hallu_probe.full_results.qwen35.extract_all import extract_one

            fvh_ordered = fvh.sort_values("video_path", kind="stable")
            vcache: OrderedDict = OrderedDict()
            for _, r in fvh_ordered.iterrows():
                q = r["question_id"]
                if q in existing_map and not force:
                    out_rows.append(existing_map[q])
                    continue
                s = {
                    "question_id": q, "dataset": "VidHalluc", "subtask": r["subtask"],
                    "gt": r["gt"], "prompt": r["prompt"], "video_path": r["video_path"],
                    "option_mode": "yesno", "score_kind": "vidhalluc_bqa",
                }
                rec_e = extract_one(adapter.bundle, s, cfg, helpers, vision_cache=vcache, capture_hs=False)
                m_e = rec_e["meta"]
                rec = {
                    "question_id": q,
                    "dataset": "VidHalluc_Fresh",
                    "subtask": r["subtask"],
                    "category": r["category"],
                    "video_id": r["video_id"],
                    "grp": r["grp"],
                    "gt": r["gt"],
                    "pred_text": m_e["prediction"],
                    "pred": str(m_e["pred_norm"]).strip().lower().rstrip("."),
                    "correct": int(m_e["correct"]),
                }
                existing_map[q] = rec
                out_rows.append(rec)
                if len(out_rows) % 25 == 0:
                    pd.DataFrame(out_rows).to_csv(fvh_base_path, index=False)
                    print(f"  [gpu_prep:{model_id}] Fresh VidHalluc {len(out_rows)}/{len(fvh)} ({time.time() - t0:.1f}s)", flush=True)
            # Reorder to match fvh original row order
            out_rows = [existing_map[q] for q in target_qids]
        elif adapter.family in TWOPASS_FAMILY_TO_MODEL:
            import importlib

            fam_mod = importlib.import_module(
                f"hallu_probe.full_results.{TWOPASS_FAMILY_TO_MODEL[adapter.family]}.extract_all"
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for _, r in fvh.iterrows():
                q = r["question_id"]
                if q in existing_map and not force:
                    out_rows.append(existing_map[q])
                    continue
                s = {
                    "question_id": q, "dataset": "VidHalluc", "subtask": r["subtask"],
                    "gt": r["gt"], "prompt": r["prompt"], "video_path": r["video_path"],
                    "video_id": r["video_id"], "option_mode": "yesno", "score_kind": "vidhalluc_bqa",
                }
                m_e = fam_mod.extract_one(adapter.bundle, s, cfg, helpers, capture_hs=False)["meta"]
                rec = {
                    "question_id": q,
                    "dataset": "VidHalluc_Fresh",
                    "subtask": r["subtask"],
                    "category": r["category"],
                    "video_id": r["video_id"],
                    "grp": r["grp"],
                    "gt": r["gt"],
                    "pred_text": m_e["prediction"],
                    "pred": str(m_e["pred_norm"]).strip().lower().rstrip("."),
                    "correct": int(m_e["correct"]),
                }
                existing_map[q] = rec
                out_rows.append(rec)
                if len(out_rows) % 25 == 0:
                    pd.DataFrame(out_rows).to_csv(fvh_base_path, index=False)
                    print(f"  [gpu_prep:{model_id}] Fresh VidHalluc {len(out_rows)}/{len(fvh)} ({time.time() - t0:.1f}s)", flush=True)
        elif adapter.family == "kimi_vl":
            # Reuse official 32-frame Kimi ACH-BQA predictions (same clip+question stem).
            import re
            from pathlib import Path as _Path

            off_path = ROOT / "outputs" / "halluc" / "VidHalluc_kimi_vl_32f.json"
            raw = json.loads(off_path.read_text())["ach_binary"]
            items = []
            for v in (raw.values() if isinstance(raw, dict) else raw):
                if isinstance(v, list):
                    items.extend(v)
                else:
                    items.append(v)

            def _stem_q(s: str) -> str:
                s = str(s).strip()
                return re.sub(r"\s*Only answer with.*$", "", s, flags=re.I).strip()

            pred_idx = {}
            for it in items:
                qstem = _stem_q(it["q"])
                for clip, ans in it["a"].items():
                    pred_idx[(qstem, clip)] = ans
            for _, r in fvh.iterrows():
                q = r["question_id"]
                if q in existing_map and not force:
                    out_rows.append(existing_map[q])
                    continue
                clip = _Path(r["video_path"]).stem
                ans = pred_idx[( _stem_q(r["prompt"]), clip )]
                s = {"question_id": q, "dataset": "VidHalluc", "subtask": r["subtask"], "gt": r["gt"], "prompt": r["prompt"], "video_path": r["video_path"]}
                correct, pn = score_sample(s, ans, helpers)
                rec = {
                    "question_id": q,
                    "dataset": "VidHalluc_Fresh",
                    "subtask": r["subtask"],
                    "category": r["category"],
                    "video_id": r["video_id"],
                    "grp": r["grp"],
                    "gt": r["gt"],
                    "pred_text": ans,
                    "pred": str(pn).strip().lower().rstrip("."),
                    "correct": int(correct),
                }
                existing_map[q] = rec
                out_rows.append(rec)
            print(f"  [gpu_prep:{model_id}] Fresh VidHalluc reused official 32f preds ({len(out_rows)}/{len(fvh)})", flush=True)
        else:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for idx_i, (_, r) in enumerate(fvh.iterrows()):
                q = r["question_id"]
                if q in existing_map and not force:
                    out_rows.append(existing_map[q])
                    continue
                s = {"question_id": q, "dataset": "VidHalluc", "subtask": r["subtask"], "gt": r["gt"], "prompt": r["prompt"], "video_path": r["video_path"]}
                cpu_inp = adapter.prepare_sample_inputs(s)
                gpu_inp = {k: (v.to(tk.device) if torch.is_tensor(v) else v) for k, v in cpu_inp.items()}
                ans, _ = adapter.generate_answer(gpu_inp, int(cfg.get("max_new_tokens", 32)))
                correct, pn = score_sample(s, ans, helpers)
                rec = {
                    "question_id": q,
                    "dataset": "VidHalluc_Fresh",
                    "subtask": r["subtask"],
                    "category": r["category"],
                    "video_id": r["video_id"],
                    "grp": r["grp"],
                    "gt": r["gt"],
                    "pred_text": ans,
                    "pred": str(pn).strip().lower().rstrip("."),
                    "correct": int(correct),
                }
                existing_map[q] = rec
                out_rows.append(rec)
                if len(out_rows) % 25 == 0:
                    pd.DataFrame(out_rows).to_csv(fvh_base_path, index=False)
                    print(f"  [gpu_prep:{model_id}] Fresh VidHalluc {len(out_rows)}/{len(fvh)} ({time.time() - t0:.1f}s)", flush=True)
        pd.DataFrame(out_rows).to_csv(fvh_base_path, index=False)
        print(f"[gpu_prep:{model_id}] Fresh VidHalluc baseline saved in {time.time() - t0:.1f}s", flush=True)

    # C. Build full weights summary (all 2*n_layers eligible tensors)
    all_ws_path = cond_root / "all_weights_summary.json"
    if force or not all_ws_path.exists():
        all_ws = _compute_weights_summary(tk, adapter.eligible_params)
        all_ws_path.write_text(json.dumps(all_ws, indent=1))
    else:
        all_ws = json.loads(all_ws_path.read_text())
    ws_by_param = {r["param"]: r for r in all_ws}

    # D. Profile contributions for PCA-Constrained (Ours) and Confidence-Constrained
    fa_summ = json.load(open(fa_dir / "selection_summary.json"))
    hs_ref = int(fa_summ["selected"]["hs_index"])
    calib = tk.calibration_examples_cached()

    pca_dir_npz = np.load(fa_dir / "selected_directions.npz")
    pca_ca = profile_contributions(tk, adapter, pca_dir_npz["selected_unit_direction"], hs_ref, calib, top_k_upstream=6)
    pca_pg = mroot / "pca_guidance"
    pca_pg.mkdir(exist_ok=True)
    shutil.copy2(fa_dir / "selected_directions.npz", pca_pg / "directions.npz")
    pca_ca_filtered = dict(pca_ca, write_alignment=[r for r in pca_ca["write_alignment"] if r["param"] in set(pca_ca["allowed_params"])])
    (pca_pg / "contribution_analysis.json").write_text(json.dumps(pca_ca_filtered, indent=1))

    conf_dir_npz = np.load(conf_dir / "conf_directions.npz")
    conf_ca = profile_contributions(tk, adapter, conf_dir_npz["selected_unit_direction"], hs_ref, calib, top_k_upstream=6)
    conf_pg = mroot / "conf_guidance"
    conf_pg.mkdir(exist_ok=True)
    shutil.copy2(conf_dir / "conf_directions.npz", conf_pg / "directions.npz")
    conf_ca_filtered = dict(conf_ca, write_alignment=[r for r in conf_ca["write_alignment"] if r["param"] in set(conf_ca["allowed_params"])])
    (conf_pg / "contribution_analysis.json").write_text(json.dumps(conf_ca_filtered, indent=1))

    # E. Build baseline metrics + frozen acceptance criteria
    uni = pd.read_csv(pdir / "universe.csv").set_index("question_id")
    man = json.load(open(pdir / "partitions.json"))
    rows_fn = lambda ids: [{"question_id": q, "dataset": uni.loc[q, "dataset"], "gt": uni.loc[q, "g"], "pred": uni.loc[q, "p"]} for q in ids]
    base = {k: tk.metrics(rows_fn(man[k]["ids"])) for k in ("discovery", "dev")}
    rules = compute_acceptance_rules(base["dev"])
    crit = {
        "model_id": model_id,
        "rules": rules,
        "baseline_dev": base["dev"],
        "frozen_before_any_astra_run": True,
        "note": "Identical error-headroom-scaled acceptance formula frozen prior to any run.",
    }
    crit_path = mroot / "acceptance_criteria.json"
    if crit_path.exists():
        os.chmod(crit_path, 0o644)
    crit_path.write_text(json.dumps(crit, indent=1))
    os.chmod(crit_path, 0o444)

    rc["model_id"] = model_id
    rc["pristine_sha256"] = fp
    rc["editable_parameters_default"] = (
        f"{len(adapter.eligible_params)} eligible residual-writing tensors across {adapter.n_layers} decoder blocks ({adapter.dtype})"
        if (adapter.is_moe or adapter.is_hybrid_attention)
        else f"{adapter.layers_name}.{{0..{adapter.n_layers - 1}}}.{{{adapter.attn_out_attr},{adapter.mlp_out_attr}}}.weight ({adapter.dtype})"
    )
    (mroot / "run_config.json").write_text(json.dumps(rc, indent=1))

    # F. Assemble all condition packages
    cond_specs: list[tuple[str, list[str], str, Path | None]] = []
    # A. Unguided
    cond_specs.append(("unguided", list(adapter.eligible_params), _unguided_appendix(), None))
    # B. Random-Constrained (3 deterministic stratified replications matching PCA upstream count, module types, depth terciles)
    for r in range(REPLICATIONS):
        rnd_info = select_random_constrained(
            pca_ca["selected_upstream"],
            adapter,
            seed=SEED + 100 * r + (1 if model_id == "llava15_7b" else 2),
            pca_selected_final=pca_ca.get("selected_final_block"),
        )
        cond_specs.append((f"random_constrained_r{r}", rnd_info["allowed_params"], _random_constrained_appendix(rnd_info), None))
        (cond_root / f"random_constrained_r{r}_spec.json").write_text(json.dumps(rnd_info, indent=1))
    # C. Confidence-Constrained
    cond_specs.append((
        "confidence_constrained",
        conf_ca["allowed_params"],
        _confidence_appendix(adapter, conf_dir / "conf_summary.json", conf_ca),
        conf_pg,
    ))
    # D. PCA-Constrained (Ours)
    cond_specs.append((
        "pca_constrained",
        pca_ca["allowed_params"],
        _pca_appendix(adapter, fa_summ["selected"], pca_ca),
        pca_pg,
    ))

    for cname, allow, appendix, pg_dir in cond_specs:
        cd = cond_root / cname
        if cd.exists():
            shutil.rmtree(cd)
        cd.mkdir(parents=True)
        c_ws = [ws_by_param[p] for p in allow]
        task, api, kick = _build_task_api_kickoff(
            adapter, cname, allow, base, rules, calib, c_ws, len(man["discovery"]["ids"]), len(man["dev"]["ids"]), rc=rc
        )
        (cd / "TASK.md").write_text(task)
        (cd / "API.md").write_text(api)
        (cd / "KICKOFF.md").write_text(kick)
        (cd / "PROMPT.md").write_text(task + "\n" + api + "\n" + appendix)
        (cd / "run_config.json").write_text((mroot / "run_config.json").read_text())
        (cd / "acceptance_criteria.json").write_text(crit_path.read_text())
        (cd / "baseline_metrics.json").write_text(json.dumps(base, indent=1))
        (cd / "allowed_params.json").write_text(json.dumps({"allowed_params": allow}, indent=1))
        (cd / "weights_summary.json").write_text(json.dumps(c_ws, indent=1))
        with open(cd / "calibration_examples.jsonl", "w") as f:
            for r in calib:
                f.write(json.dumps(r) + "\n")
        if pg_dir is not None:
            shutil.copytree(pg_dir, cd / "probe_guidance")

    manifest = {
        cname: {str(p.relative_to(cond_root / cname)): sha_file(p) for p in sorted((cond_root / cname).rglob("*")) if p.is_file()}
        for cname, _, _, _ in cond_specs
    }
    (cond_root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[gpu_prep:{model_id}] DONE. PCA allowlist={pca_ca['allowed_params']}", flush=True)
    return {
        "model_id": model_id,
        "pristine_sha256": fp,
        "baseline_dev": base["dev"],
        "acceptance_rules": rules,
        "pca_allowed_params": pca_ca["allowed_params"],
        "conf_allowed_params": conf_ca["allowed_params"],
    }


def _unguided_appendix() -> str:
    return """
# ADDITIONAL INFORMATION (unguided condition)

None. No probe-derived layer ranking, direction, or contribution analysis is provided. Find where and how to edit with the toolkit,
the calibration samples, the confidence information and the numerical weights.
"""


def _random_constrained_appendix(rnd_info: dict) -> str:
    sites = "\n".join(f"  - {p}" for p in rnd_info["allowed_params"])
    return f"""
# ADDITIONAL INFORMATION (random-constrained condition)

No representation direction, probe ranking, or contribution analysis is provided.
Your inspection and editing search space is strictly restricted to the {len(rnd_info['allowed_params'])} residual-writing matrices listed below
(enforced by `tk.list_params()`, `tk.stats()`, `tk.slice()`, `tk.get_weight()`, `tk.edit.*`, and final replay):
{sites}
Find how to edit within these permitted matrices using the toolkit, calibration samples, confidence information, and numerical weights.
"""


def _confidence_appendix(adapter: ModelAdapter, conf_summ_path: Path, conf_ca: dict) -> str:
    cs = json.load(open(conf_summ_path))
    contrib_tbl = "\n".join(
        f"  block {r['layer']:>2} {r['module']:<10} ({r['param']}): FA {r['mean_proj_FA']:+.3f}  TA {r['mean_proj_TA']:+.3f}  diff {r['diff']:+.3f}  d={r['cohens_d']:.2f} [ALLOWED]"
        for r in conf_ca["selected_upstream"]
    )
    wa_map = {r["param"]: r for r in conf_ca["write_alignment"]}
    cand_tbl = "\n".join(
        f"  {p}  write_alignment={wa_map[p]['frac_fro_along_d']:.4f}  gain||W^T d||={wa_map[p]['gain_norm']:.3f}"
        + (f"  top_experts={wa_map[p]['top_experts']}" if "top_experts" in wa_map[p] else "")
        for p in conf_ca["allowed_params"]
    )
    return f"""
# ADDITIONAL INFORMATION (confidence-constrained condition)

A direction was recovered at hidden-state index {cs['hs_index']} (= output of decoder block {cs['decoder_layer_module_index']}, zero-indexed)
by regressing the model's own negative Yes-No logit margin, `-(logit_Yes - logit_No)`, against pre-generation residual states on the
prediction-controlled probe pool (cases where the model answered "Yes", excluding all development and evaluation videos; standardized Ridge regression, alpha={cs['best_ridge_alpha']}).
Higher projection along `selected_unit_direction` indicates LOWER Yes-No logit confidence margin (higher affirmation uncertainty).

Cross-dataset margin correlation (probe pool, pred=Yes): A->B r={cs['margin_corr_transfer_A2B']:.3f}, B->A r={cs['margin_corr_transfer_B2A']:.3f}, cos(w_A, w_B)={cs['cos_wA_wB']:.3f}.
Mean residual projection onto `selected_unit_direction` at block {conf_ca['decoder_block_ref']}'s output (calibration FA vs TA samples): {conf_ca['resid_proj_FA_mean']:+.3f} vs {conf_ca['resid_proj_TA_mean']:+.3f}.

In the sandbox the object `guidance` holds:
- `guidance["directions"]`: unit vector `"selected_unit_direction"` (= normalized `conf_ridge_pooled_w`), plus `"conf_ridge_*"`, `"conf_raw_*"`, and `"conf_diff_*"`
- `guidance["mean_low_margin_resid"]`, `guidance["mean_high_margin_resid"]`: mean residual states of bottom- vs top-quartile margin affirmations
- `guidance["contribution_analysis"]`: full FA-vs-TA contribution rankings along `selected_unit_direction`
- `guidance["allowed_params"]`: the exact {len(conf_ca['allowed_params'])} permitted matrices

Hard parameter allowlist ({len(conf_ca['allowed_params'])} matrices: Top-6 confidence-ranked upstream + 2 final-block matrices, strictly enforced across inspection, editing, and final replay):
{cand_tbl}

Top-6 selected upstream FA-vs-TA numerical contribution scores along the confidence direction (calibration samples):
{contrib_tbl}
"""


def _pca_appendix(adapter: ModelAdapter, fa_sel: dict, pca_ca: dict) -> str:
    contrib_tbl = "\n".join(
        f"  block {r['layer']:>2} {r['module']:<10} ({r['param']}): FA {r['mean_proj_FA']:+.3f}  TA {r['mean_proj_TA']:+.3f}  diff {r['diff']:+.3f}  d={r['cohens_d']:.2f} [ALLOWED]"
        for r in pca_ca["selected_upstream"]
    )
    wa_map = {r["param"]: r for r in pca_ca["write_alignment"]}
    cand_tbl = "\n".join(
        f"  {p}  write_alignment={wa_map[p]['frac_fro_along_d']:.4f}  gain||W^T d||={wa_map[p]['gain_norm']:.3f}"
        + (f"  top_experts={wa_map[p]['top_experts']}" if "top_experts" in wa_map[p] else "")
        for p in pca_ca["allowed_params"]
    )
    return f"""
# ADDITIONAL INFORMATION (PCA-constrained condition)

A prediction-controlled probe study on cached {MODELS[adapter.model_id]['display_name']} hidden states at the last prompt token ("pre-generation"),
restricted to cases where the model answered "Yes" (so the answer token is held fixed), separated FALSE affirmations (label 1; gt=No) from TRUE affirmations (label 0; gt=Yes).
Probe training excluded all development and evaluation videos.

Selected reference representation: hidden-state index {int(fa_sel['hs_index'])} (= output of decoder block {int(fa_sel['decoder_layer_module_index'])}, zero-indexed),
direction family `{str(fa_sel['family']).upper()}` (collapsed exactly into the {adapter.hidden_size}-d residual space).
Prediction-controlled selection metrics (5-fold video-grouped CV & zero-shot transfer; probe pool only):
  within VidHalluc AUROC={fa_sel['within_A_auroc']:.3f} (fold cos {fa_sel['foldcos_A']:.2f}); within VideoHallucer AUROC={fa_sel['within_B_auroc']:.3f} (fold cos {fa_sel['foldcos_B']:.2f});
  transfer A->B={fa_sel['transfer_A2B_auroc']:.3f}, B->A={fa_sel['transfer_B2A_auroc']:.3f}; bottleneck min_auroc={fa_sel['min_auroc']:.3f}; cos(w_A, w_B)={fa_sel['cos_wA_wB']:.3f}.
Mean residual projection onto `selected_unit_direction` at block {pca_ca['decoder_block_ref']}'s output (calibration FA vs TA samples): {pca_ca['resid_proj_FA_mean']:+.3f} vs {pca_ca['resid_proj_TA_mean']:+.3f}.

In the sandbox the object `guidance` holds:
- `guidance["directions"]`: unit vector `"selected_unit_direction"`, `"pca32_pooled_w"`, `"pca32_A_w"`, `"pca32_B_w"`, `"raw_*_w"`, `"dom_*_w"`
- `guidance["mean_FA_resid"]`, `guidance["mean_TA_resid"]`: mean residual states at block {pca_ca['decoder_block_ref']}'s output
- `guidance["contribution_analysis"]`: full FA-vs-TA contribution rankings along `selected_unit_direction`
- `guidance["allowed_params"]`: the exact {len(pca_ca['allowed_params'])} permitted matrices

Hard parameter allowlist ({len(pca_ca['allowed_params'])} matrices: Top-6 PCA contribution-ranked upstream + 2 final-block matrices, strictly enforced across inspection, editing, and final replay):
{cand_tbl}

Top-6 selected upstream FA-vs-TA numerical contribution scores along the PCA direction (calibration samples):
{contrib_tbl}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cpu_prep", "gpu_prep", "all"], default="all")
    ap.add_argument("--models", nargs="+", default=list(MODELS.keys()))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    fresh_man = build_fresh_eval_manifest(force=args.force)
    print("[fresh_eval]", json.dumps(fresh_man, indent=1), flush=True)

    if args.stage in ("cpu_prep", "all"):
        cpu_out = {}
        for mid in args.models:
            cpu_out[mid] = run_cpu_direction_stage(mid, force=args.force)
        print("[cpu_prep summary]", json.dumps(cpu_out, indent=1), flush=True)

    if args.stage in ("gpu_prep", "all"):
        gpu_out = {}
        for mid in args.models:
            gpu_out[mid] = run_gpu_prep_for_model(mid, force=args.force)
            torch.cuda.empty_cache()
        print("[gpu_prep summary]", json.dumps(gpu_out, indent=1), flush=True)


if __name__ == "__main__":
    main()
