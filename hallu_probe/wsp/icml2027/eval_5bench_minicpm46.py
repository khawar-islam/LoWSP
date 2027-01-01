#!/usr/bin/env python3
"""
Complete 5-benchmark independent held-out evaluation for MiniCPM-V-4.6 (`minicpm46`):
  1. EventHallusion   (409 items across 397 untouched videos; entire/misleading/mix)
  2. VideoHallucer    (500 strictly video-disjoint items = 250 pairs: 400 eval + 100 untouched fact_detect)
  3. VidHalluc        (1,241 strictly video-disjoint items: 400 ACH-BQA + 398 ACH-MCQ + 443 TSH)
  4. ELV-Halluc       (2,400 items = 800 official triplets across 100 untouched fresh_eval videos, 4 aspects; contains 400 balanced fresh_eval rows)
  5. VidHal           (1,000 3-way MCQA items across 1,000 untouched videos, 5 aspects)

Total = 5,550 independent held-out items with ZERO video overlap against Probe / Discovery / Dev.
Computes official metrics per benchmark + FAR, Omission, Balanced Accuracy, Correct Preservation,
category breakdowns, search-space reduction, modified parameters, API expenditure, and wall-clock time.

Usage:
  python -m hallu_probe.wsp.icml2027.eval_5bench_minicpm46 --stage baseline
  python -m hallu_probe.wsp.icml2027.eval_5bench_minicpm46 --stage eval_accepted
  python -m hallu_probe.wsp.icml2027.eval_5bench_minicpm46 --stage report
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from hallu_probe.data_vidhalluc import load_yaml_config, resolve_lmu  # noqa: E402
from hallu_probe.direction_analysis.core import build_strict_video_groups  # noqa: E402
from hallu_probe.full_results.qwen25vl32.datasets import (  # noqa: E402
    build_dataset,
    load_score_helpers,
    score_sample,
)
from hallu_probe.full_results.minicpm46.extract_all import build_model, extract_one  # noqa: E402
from hallu_probe.wsp.adapter import ModelAdapter  # noqa: E402
from hallu_probe.wsp.astra.driver_v2 import hashlib_model  # noqa: E402
from hallu_probe.wsp.icml2027.prepare_experiment import EXP_ROOT, FR, MODELS, MODELS_ROOT  # noqa: E402
from hallu_probe.wsp.toolkit import WSPToolkit  # noqa: E402

MODEL_ID = "minicpm46"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _norm_yn(x: Any) -> str:
    s = str(x or "").strip().lower().rstrip(".")
    return s


def build_minicpm46_5bench_samples() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build exact 5,550 held-out items across all 5 benchmarks and assert zero overlap with Probe/Discovery/Dev."""
    mroot = MODELS_ROOT / MODEL_ID
    cfg = load_yaml_config(MODELS[MODEL_ID]["cfg_path"])
    lmu = resolve_lmu(cfg)

    man = json.loads((mroot / "partitions" / "partitions.json").read_text())
    uni = pd.read_csv(mroot / "partitions" / "universe.csv")
    pool_ids = set(json.load(open(mroot / "partitions" / "probe_pool_qids.json")))
    dev_ids = set(man["dev"]["ids"])
    disc_ids = set(man["discovery"]["ids"])
    vh_eval_ids = set(man["eval"]["ids"])

    used_vh_bqa_vids = set(uni.loc[uni["dataset"] == "VidHalluc", "video_id"].astype(str))
    used_vhal_vids = set(
        uni.loc[
            (uni["dataset"] == "VideoHallucer") & (uni["question_id"].isin(pool_ids | dev_ids | disc_ids)),
            "video_id",
        ].astype(str)
    )
    used_vhal_grps = set(
        uni.loc[
            (uni["dataset"] == "VideoHallucer") & (uni["question_id"].isin(pool_ids | dev_ids | disc_ids)),
            "grp",
        ].astype(str)
    )

    fresh = pd.read_csv(EXP_ROOT / "fresh_eval" / "fresh_eval_rows.csv")
    fresh_vh_vids = set(fresh.loc[fresh["dataset"] == "VidHalluc_Fresh", "video_id"].astype(str))
    fresh_elv_vids = set(fresh.loc[fresh["dataset"] == "ELV-Halluc", "video_id"].astype(str))
    assert not (used_vh_bqa_vids & fresh_vh_vids), "VidHalluc_Fresh overlaps VidHalluc probe/dev pool!"

    samples: list[dict[str, Any]] = []

    # 1. EventHallusion (409 items across 397 untouched videos)
    for s in build_dataset("EventHallusion", cfg):
        s["bench"] = "EventHallusion"
        s["eval_split"] = str(s["subtask"])
        s["is_binary"] = True
        samples.append(s)

    # 2. VideoHallucer (400 video-disjoint eval items + strictly video-disjoint fact_detect items)
    vhal_all = build_dataset("VideoHallucer", cfg)
    for s in vhal_all:
        qid = s["question_id"]
        if qid in vh_eval_ids or (s["subtask"] == "fact_detect" and str(s["video_id"]) not in used_vhal_vids):
            assert qid not in pool_ids and qid not in dev_ids and qid not in disc_ids
            assert str(s["video_id"]) not in used_vhal_vids
            s["bench"] = "VideoHallucer"
            s["eval_split"] = "eval_400" if qid in vh_eval_ids else "fact_detect_disjoint"
            s["is_binary"] = True
            samples.append(s)

    # 3. VidHalluc (400 ACH-BQA Fresh + 398 ACH-MCQ Fresh + 443 disjoint TSH = 1,241 items)
    cfg_all = dict(cfg)
    cfg_all["ach_target_questions"] = 999999
    vh_all = build_dataset("VidHalluc", cfg_all)
    vh_bqa_map = {s["question_id"]: s for s in vh_all if s["subtask"] == "ACH-BQA"}
    for _, r in fresh[fresh["dataset"] == "VidHalluc_Fresh"].iterrows():
        s = dict(vh_bqa_map[r["question_id"]])
        assert str(s["video_id"]) not in used_vh_bqa_vids
        s["bench"] = "VidHalluc"
        s["eval_split"] = "ACH-BQA"
        s["is_binary"] = True
        samples.append(s)
    for s in vh_all:
        if s["subtask"] == "ACH-MCQ" and str(s["video_id"]) in fresh_vh_vids:
            assert str(s["video_id"]) not in used_vh_bqa_vids
            s["bench"] = "VidHalluc"
            s["eval_split"] = "ACH-MCQ"
            s["is_binary"] = False
            samples.append(s)
        elif s["subtask"] == "TSH" and str(s["video_id"]) not in used_vh_bqa_vids and str(s["video_id"]) not in fresh_vh_vids:
            s["bench"] = "VidHalluc"
            s["eval_split"] = "TSH"
            s["is_binary"] = False
            samples.append(s)

    # 4. ELV-Halluc (all 2,400 items = 800 official triplets on the 100 fresh_eval videos)
    raw_elv = [json.loads(l) for l in open(lmu / "ELV-Halluc" / "ELV_Halluc.jsonl", encoding="utf-8")]
    failed_elv = set()
    fp = lmu / "ELV-Halluc" / "failed_ids.txt"
    if fp.exists():
        failed_elv = {x.strip() for x in fp.read_text().splitlines() if x.strip()}
    raw_elv_valid = [r for r in raw_elv if r["id"] not in failed_elv]
    elv_ds = build_dataset("ELV-Halluc", cfg)
    assert len(raw_elv_valid) == len(elv_ds)
    fresh_elv_qids = set(fresh.loc[fresh["dataset"] == "ELV-Halluc", "question_id"])
    for idx, (s, r) in enumerate(zip(elv_ds, raw_elv_valid)):
        if str(s["video_id"]) in fresh_elv_vids:
            s["bench"] = "ELV-Halluc"
            s["aspect"] = str(r.get("aspect", "unknown"))
            s["part_nums"] = r.get("part_nums")
            s["in_fresh_400"] = s["question_id"] in fresh_elv_qids
            s["eval_split"] = str(s["subtask"])
            s["is_binary"] = True
            samples.append(s)

    # 5. VidHal (1,000 MCQA items across 1,000 untouched videos)
    for s in build_dataset("VidHal", cfg):
        s["bench"] = "VidHal"
        s["eval_split"] = str(s.get("aspect") or s.get("category") or "mcqa")
        s["is_binary"] = False
        samples.append(s)

    counts = {}
    for s in samples:
        counts[(s["bench"], s["eval_split"])] = counts.get((s["bench"], s["eval_split"]), 0) + 1
    meta_info = {
        "n_total": len(samples),
        "by_bench_split": {f"{k[0]}|{k[1]}": v for k, v in sorted(counts.items())},
        "used_vhal_groups_disjoint": len(used_vhal_grps) > 0,
    }
    return samples, meta_info


def _load_reusable_baseline(mroot: Path) -> dict[str, dict[str, Any]]:
    """Reuse already extracted valid baseline predictions for EventHallusion, VideoHallucer, VidHalluc_Fresh."""
    reused: dict[str, dict[str, Any]] = {}

    for ds in ("EventHallusion", "VideoHallucer"):
        p = FR / MODEL_ID / ds / "features" / "metadata.csv"
        if p.exists():
            df = pd.read_csv(p)
            for _, r in df.iterrows():
                reused[str(r["question_id"])] = {
                    "question_id": str(r["question_id"]),
                    "prediction": "" if pd.isna(r["prediction"]) else str(r["prediction"]),
                    "pred_norm": "" if pd.isna(r["pred_norm"]) else str(r["pred_norm"]),
                    "correct": int(r["correct"]),
                }

    fvh_p = mroot / "fresh_vidhalluc_baseline.csv"
    if fvh_p.exists():
        df = pd.read_csv(fvh_p)
        for _, r in df.iterrows():
            reused[str(r["question_id"])] = {
                "question_id": str(r["question_id"]),
                "prediction": "" if pd.isna(r["pred_text"]) else str(r["pred_text"]),
                "pred_norm": "" if pd.isna(r["pred"]) else str(r["pred"]),
                "correct": int(r["correct"]),
            }
    return reused


def _run_samples_with_resume(
    bundle: dict[str, Any],
    cfg: dict,
    samples: list[dict[str, Any]],
    out_csv: Path,
    reused_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, float]:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict[str, Any]] = {}
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        for _, r in old.iterrows():
            done[str(r["question_id"])] = dict(r)
    if reused_map:
        for s in samples:
            q = s["question_id"]
            if q not in done and q in reused_map:
                m = reused_map[q]
                done[q] = _row_record(s, m["prediction"], m["pred_norm"], m["correct"], source="reused_cache")

    pending = [s for s in samples if s["question_id"] not in done]
    t0 = time.time()
    err_path = out_csv.with_suffix(".errors.jsonl")
    if pending:
        helpers = load_score_helpers(cfg)
        by_vid: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        for s in pending:
            by_vid.setdefault(str(s["video_path"]), []).append(s)
        ordered = [s for grp in by_vid.values() for s in grp]
        log(f"Running {len(ordered)} held-out items across {len(by_vid)} unique videos -> {out_csv.name}")
        n_new = 0
        n_fail = 0
        for s in ordered:
            ok = False
            last_err = None
            for attempt in range(2):
                try:
                    if attempt == 1:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    rec = extract_one(bundle, s, cfg, helpers, capture_hs=False)
                    m = rec["meta"]
                    done[s["question_id"]] = _row_record(s, m["prediction"], m["pred_norm"], m["correct"], source="fresh_eval")
                    ok = True
                    break
                except Exception as e:
                    last_err = e
                    log(f"  [warn] {s['question_id']} attempt={attempt+1} failed: {type(e).__name__}: {e}")
                    if torch.cuda.is_available():
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
            if not ok:
                n_fail += 1
                with open(err_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"question_id": s["question_id"], "video_path": s["video_path"], "error": repr(last_err)}) + "\n")
                done[s["question_id"]] = _row_record(s, "", "", 0, source="oom_or_error")
            n_new += 1
            if n_new % 10 == 0 or not ok:
                df_cur = pd.DataFrame([done[x["question_id"]] for x in samples if x["question_id"] in done])
                df_cur.to_csv(out_csv, index=False)
                rate = (time.time() - t0) / n_new
                eta = rate * (len(ordered) - n_new) / 60.0
                log(f"  [ckpt] {len(done)}/{len(samples)} new={n_new} fail={n_fail} ({rate:.2f}s/q, eta={eta:.1f}m)")

    df = pd.DataFrame([done[s["question_id"]] for s in samples])
    df.to_csv(out_csv, index=False)
    return df, time.time() - t0


def _row_record(s: dict[str, Any], pred_text: str, pred_norm: str, correct: int, source: str) -> dict[str, Any]:
    gt_str = str(s["gt"])
    pn_str = str(pred_norm or "")
    return {
        "question_id": s["question_id"],
        "bench": s["bench"],
        "subtask": str(s["subtask"]),
        "eval_split": str(s["eval_split"]),
        "category": str(s.get("aspect") or s.get("category") or s["subtask"]),
        "video_id": str(s["video_id"]),
        "group_key": str(s.get("group_key", s["video_id"])),
        "role": str(s.get("role") or ""),
        "pair_idx": "" if s.get("pair_idx") is None else str(s.get("pair_idx")),
        "aspect": str(s.get("aspect") or ""),
        "in_fresh_400": bool(s.get("in_fresh_400", False)),
        "is_binary": bool(s.get("is_binary", False)),
        "gt": gt_str,
        "gt_norm": _norm_yn(gt_str) if s.get("is_binary") else gt_str.strip(),
        "pred_text": str(pred_text or ""),
        "pred_norm": _norm_yn(pn_str) if s.get("is_binary") else pn_str.strip(),
        "correct": int(correct),
        "source": source,
    }


def binary_metrics(df: pd.DataFrame, df_orig: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {}
    orig_map = dict(zip(df_orig["question_id"], df_orig["correct"].astype(int)))
    g = df["gt_norm"].astype(str)
    p = df["pred_norm"].astype(str)
    n_no = int((g == "no").sum())
    n_yes = int((g == "yes").sum())
    fa = float(((g == "no") & (p == "yes")).sum() / n_no) if n_no else float("nan")
    tnr = float(((g == "no") & (p == "no")).sum() / n_no) if n_no else float("nan")
    yr = float(((g == "yes") & (p == "yes")).sum() / n_yes) if n_yes else float("nan")
    om = float(((g == "yes") & (p == "no")).sum() / n_yes) if n_yes else float("nan")
    ba = 0.5 * (tnr + yr) if (n_no and n_yes) else float("nan")
    acc = float((p == g).mean())
    inv = float((~p.isin(["yes", "no"])).mean())
    was_ok = df["question_id"].map(orig_map).fillna(0).astype(int) == 1
    cp = float(df.loc[was_ok, "correct"].mean()) if was_ok.any() else float("nan")
    return {
        "n": int(len(df)),
        "FA_rate": fa,
        "omission_rate": om,
        "balanced_accuracy": ba,
        "yes_recall": yr,
        "true_no_rate": tnr,
        "accuracy": acc,
        "invalid_rate": inv,
        "correct_preservation": cp,
    }


def official_metrics(df: pd.DataFrame, df_orig: pd.DataFrame, cfg: dict) -> dict[str, Any]:
    df = df.copy()
    df_orig = df_orig.copy()
    for col in ("pred_text", "pred_norm", "gt", "gt_norm"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
        if col in df_orig.columns:
            df_orig[col] = df_orig[col].fillna("").astype(str)
    lmu = resolve_lmu(cfg)
    orig_corr = dict(zip(df_orig["question_id"], df_orig["correct"].astype(int)))

    def _cp(sub: pd.DataFrame) -> float:
        ok = sub["question_id"].map(orig_corr).fillna(0).astype(int) == 1
        return float(sub.loc[ok, "correct"].mean()) if ok.any() else float("nan")

    out: dict[str, Any] = {}

    # 1. EventHallusion official eval_binary.py
    eh = df[df["bench"] == "EventHallusion"].copy()
    spec = importlib.util.spec_from_file_location("eh_eval_bin", lmu / "EventHallusion" / "code" / "eval_binary.py")
    eh_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eh_mod)
    eh["off_pred"] = eh["pred_text"].map(lambda t: eh_mod.extract_pred("" if pd.isna(t) else str(t)))
    eh["off_ok"] = (eh["off_pred"] == eh["gt"]).astype(int)
    eh_splits = {}
    for sp, sub in eh.groupby("eval_split"):
        eh_splits[str(sp)] = {"n": int(len(sub)), "acc": float(sub["off_ok"].mean()), **binary_metrics(sub, df_orig)}
    out["EventHallusion"] = {
        "overall": {"n": int(len(eh)), "acc": float(eh["off_ok"].mean()), **binary_metrics(eh, df_orig)},
        "by_split": eh_splits,
    }

    # 2. VideoHallucer official evaluation_utils.py (paired basic_acc, halluc_acc, strict pair acc)
    vh = df[df["bench"] == "VideoHallucer"].copy()

    def _vh_eval(sub: pd.DataFrame) -> dict[str, Any]:
        pairs: dict[tuple[str, str], dict[str, dict]] = {}
        for _, r in sub.iterrows():
            pairs.setdefault((str(r["subtask"]), str(r["pair_idx"])), {})[str(r["role"])] = dict(r)
        b_hits, h_hits, p_hits = [], [], []
        for roles in pairs.values():
            if "basic" not in roles or "hallucination" not in roles:
                continue
            b_ok = int(bool(re.search(rf"\b({re.escape(roles['basic']['gt'])})\b", str(roles["basic"]["pred_text"]), re.I)))
            h_ok = int(bool(re.search(rf"\b({re.escape(roles['hallucination']['gt'])})\b", str(roles["hallucination"]["pred_text"]), re.I)))
            b_hits.append(b_ok)
            h_hits.append(h_ok)
            p_hits.append(int(b_ok and h_ok))
        return {
            "n_items": int(len(sub)),
            "n_pairs": len(p_hits),
            "basic_accuracy": float(np.mean(b_hits)) if b_hits else float("nan"),
            "halluc_accuracy": float(np.mean(h_hits)) if h_hits else float("nan"),
            "pair_accuracy": float(np.mean(p_hits)) if p_hits else float("nan"),
            **binary_metrics(sub, df_orig),
        }

    vh_by_sub = {str(st): _vh_eval(sub) for st, sub in vh.groupby("subtask")}
    out["VideoHallucer"] = {
        "eval_400": _vh_eval(vh[vh["eval_split"] == "eval_400"]),
        "fact_detect_disjoint": _vh_eval(vh[vh["eval_split"] == "fact_detect_disjoint"]),
        "all_heldout": _vh_eval(vh),
        "by_subtask": vh_by_sub,
    }

    # 3. VidHalluc official BQA / MCQ / TSH
    vhc = df[df["bench"] == "VidHalluc"].copy()
    bqa = vhc[vhc["eval_split"] == "ACH-BQA"]
    mcq = vhc[vhc["eval_split"] == "ACH-MCQ"]
    tsh = vhc[vhc["eval_split"] == "TSH"]
    out["VidHalluc"] = {
        "ACH-BQA": {"n": int(len(bqa)), "acc": float(bqa["correct"].mean()), **binary_metrics(bqa, df_orig)},
        "ACH-MCQ": {"n": int(len(mcq)), "acc": float(mcq["correct"].mean()), "correct_preservation": _cp(mcq)},
        "TSH": {"n": int(len(tsh)), "acc": float(tsh["correct"].mean()), "correct_preservation": _cp(tsh)},
        "overall": {"n": int(len(vhc)), "acc": float(vhc["correct"].mean()), "correct_preservation": _cp(vhc)},
    }

    # 4. ELV-Halluc official eval.py triplets (800 triplets across 100 unseen videos) + binary metrics
    elv = df[df["bench"] == "ELV-Halluc"].copy()
    assert len(elv) % 3 == 0
    rows_e = elv.to_dict(orient="records")
    in_hits, out_hits = [], []
    asp_stats: dict[str, dict[str, list[int]]] = {}
    for i in range(0, len(rows_e), 3):
        grp = {r["subtask"]: r for r in rows_e[i : i + 3]}
        gt_ok = grp["ground_truth"]["pred_norm"] == "yes"
        in_ok = int(gt_ok and grp["in_video"]["pred_norm"] == "no")
        out_ok = int(gt_ok and grp["out_video"]["pred_norm"] == "no")
        in_hits.append(in_ok)
        out_hits.append(out_ok)
        asp = str(rows_e[i]["aspect"])
        asp_stats.setdefault(asp, {"in": [], "out": []})
        asp_stats[asp]["in"].append(in_ok)
        asp_stats[asp]["out"].append(out_ok)

    inacc = float(np.mean(in_hits))
    outacc = float(np.mean(out_hits))
    sah = (outacc - inacc) / (1.0 - inacc) if inacc < 1.0 else float("nan")
    elv_by_asp = {}
    for asp, d in sorted(asp_stats.items()):
        ai = float(np.mean(d["in"]))
        ao = float(np.mean(d["out"]))
        sub_a = elv[elv["aspect"] == asp]
        elv_by_asp[asp] = {
            "n_triplets": len(d["in"]),
            "inacc": ai,
            "outacc": ao,
            "sah_ratio": (ao - ai) / (1.0 - ai) if ai < 1.0 else float("nan"),
            **binary_metrics(sub_a, df_orig),
        }
    elv_by_ct = {
        str(ct): {"n": int(len(sub)), "acc": float(sub["correct"].mean()), "correct_preservation": _cp(sub)}
        for ct, sub in elv.groupby("subtask")
    }
    out["ELV-Halluc"] = {
        "official_800_triplets": {"n_triplets": len(in_hits), "inacc": inacc, "outacc": outacc, "sah_ratio": sah, **binary_metrics(elv, df_orig)},
        "fresh_eval_400": binary_metrics(elv[elv["in_fresh_400"] == True], df_orig),  # noqa: E712
        "by_aspect": elv_by_asp,
        "by_caption_type": elv_by_ct,
    }

    # 5. VidHal official MCQA overall + 5 aspects
    vh5 = df[df["bench"] == "VidHal"].copy()
    out["VidHal"] = {
        "overall": {"n": int(len(vh5)), "acc": float(vh5["correct"].mean()), "correct_preservation": _cp(vh5)},
        "by_aspect": {
            str(asp): {"n": int(len(sub)), "acc": float(sub["correct"].mean()), "correct_preservation": _cp(sub)}
            for asp, sub in vh5.groupby("eval_split")
        },
    }

    # Unified binary pool across all 4 binary-compatible held-out splits (EventHallusion 409 + VideoHallucer 500 + VidHalluc ACH-BQA 400 + ELV-Halluc 2,400 = 3,709)
    bin_all = df[df["is_binary"] == True].copy()  # noqa: E712
    out["All_Binary_HeldOut"] = binary_metrics(bin_all, df_orig)
    # Shared ICML 2027 fresh_eval subset (1,209)
    fresh_ids = set(pd.read_csv(EXP_ROOT / "fresh_eval" / "fresh_eval_rows.csv")["question_id"])
    out["Shared_FreshEval_1209"] = binary_metrics(df[df["question_id"].isin(fresh_ids)], df_orig)
    return out


def generate_consolidated_report(mroot: Path, eval_dir: Path, cfg: dict) -> Path:
    df_orig = pd.read_csv(eval_dir / "preds_original.csv")
    m_orig = official_metrics(df_orig, df_orig, cfg)

    run_dir = mroot / "runs" / "pca_constrained_rep0"
    summ = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    accepted = bool(summ.get("accepted", False))

    cand_p = eval_dir / "preds_pca_constrained_rep0.csv"
    df_pca = pd.read_csv(cand_p) if cand_p.exists() else df_orig.copy()
    m_pca = official_metrics(df_pca, df_orig, cfg)

    # Search space stats
    all_ws = json.loads((mroot / "conditions" / "all_weights_summary.json").read_text())
    allow = json.loads((mroot / "conditions" / "pca_constrained" / "allowed_params.json").read_text())["allowed_params"]
    elem_map = {r["param"]: int(np.prod(r["shape"])) for r in all_ws}
    n_tot_t, n_sel_t = len(all_ws), len(allow)
    n_tot_s = sum(elem_map.values())
    n_sel_s = sum(elem_map[p] for p in allow)

    fa_s = json.loads((mroot / "fa_focus" / "selection_summary.json").read_text())
    cf_s = json.loads((mroot / "confidence" / "conf_summary.json").read_text())
    pert = summ.get("perturbation", {})
    tot = summ.get("totals", {})

    def bf(a: float, b: float, higher: bool = True, fmt: str = ".3f") -> tuple[str, str]:
        if pd.isna(a) or pd.isna(b) or abs(a - b) < 1e-12:
            sa = "—" if pd.isna(a) else format(a, fmt)
            sb = "—" if pd.isna(b) else format(b, fmt)
            return sa, sb
        a_best = (a > b) if higher else (a < b)
        sa, sb = format(a, fmt), format(b, fmt)
        return (f"**{sa}**", sb) if a_best else (sa, f"**{sb}**")

    lines = [
        f"# Consolidated Results — MiniCPM-V-4.6 (`PCA-Constrained WSP v2`)\n",
        f"- **Deployable outcome:** `{'ACCEPTED PATCH (FINAL.pt)' if accepted else 'FAILED DEV CRITERIA — ORIGINAL MODEL RETAINED'}`",
        f"- **Reference representation (`fa_focus`):** `hs_ref = {fa_s['selected']['hs_index']}` (decoder block `{fa_s['selected']['decoder_layer_module_index']}`), family `{fa_s['selected']['family'].upper()}`, bottleneck `min_auroc = {fa_s['selected']['min_auroc']:.3f}`, `cos(w_A, w_B) = {fa_s['selected']['cos_wA_wB']:.3f}`",
        f"- **Search-space reduction:** `{n_sel_t} / {n_tot_t}` tensors (`{100*(1-n_sel_t/n_tot_t):.2f}%` matrix reduction); `{n_sel_s:,} / {n_tot_s:,}` scalar entries (`{100*(1-n_sel_s/n_tot_s):.2f}%` scalar reduction)",
        f"- **Modified parameters:** `{pert.get('n_tensors_modified', 0)}` tensors, `{pert.get('total_entries_changed', 0):,}` entries (`{pert.get('frac_of_model_params_changed', 0.0):.6%}` of `{pert.get('total_model_params', 0):,}` params), aggregate rel Δ = `{pert.get('aggregate_rel_change', 0.0):.4f}`",
        f"- **API expenditure & time:** `${tot.get('cost_usd', 0.0):.3f}` ({tot.get('requests', 0)} requests, `{tot.get('input_tokens', 0):,}` in [`{tot.get('cached_tokens', 0):,}` cached], `{tot.get('output_tokens', 0):,}` out [`{tot.get('reasoning_tokens', 0):,}` reasoning]); WSP programming wall-clock = `{summ.get('wall_clock_min', 0.0):.1f}m` (`{summ.get('inspection_calls', 0)}` inspection / `{summ.get('eval_calls', 0)}` dev eval calls); CPU guidance prep = `{(fa_s['elapsed_s']+cf_s['elapsed_s'])/60:.2f}m` ($0.00)\n",
    ]

    # Overall 5-benchmark table
    lines.append("## 1. Five-Benchmark Independent Held-Out Summary (Official Metrics & Binary Hallucination Metrics)\n")
    lines.append("| Benchmark (Held-Out Set) | Metric | Original | PCA-Constrained WSP v2 |")
    lines.append("|---|---|---|---|")

    n_vhal = int(m_orig["VideoHallucer"]["all_heldout"]["n_items"])
    n_vhal_p = int(m_orig["VideoHallucer"]["all_heldout"]["n_pairs"])
    n_bin = int(m_orig["All_Binary_HeldOut"]["n"])
    vh_lbl = f"VideoHallucer ({n_vhal} = {n_vhal_p} pairs)"
    bin_lbl = f"All Binary Held-Out ({n_bin:,})"

    summary_rows = [
        ("EventHallusion (409)", "Official Accuracy ↑", m_orig["EventHallusion"]["overall"]["acc"], m_pca["EventHallusion"]["overall"]["acc"], True),
        ("EventHallusion (409)", "FAR ↓", m_orig["EventHallusion"]["overall"]["FA_rate"], m_pca["EventHallusion"]["overall"]["FA_rate"], False),
        ("EventHallusion (409)", "Omission ↓", m_orig["EventHallusion"]["overall"]["omission_rate"], m_pca["EventHallusion"]["overall"]["omission_rate"], False),
        ("EventHallusion (409)", "Balanced Accuracy ↑", m_orig["EventHallusion"]["overall"]["balanced_accuracy"], m_pca["EventHallusion"]["overall"]["balanced_accuracy"], True),
        ("EventHallusion (409)", "Correct Preservation ↑", m_orig["EventHallusion"]["overall"]["correct_preservation"], m_pca["EventHallusion"]["overall"]["correct_preservation"], True),
        (vh_lbl, "Official Strict Pair Accuracy ↑", m_orig["VideoHallucer"]["all_heldout"]["pair_accuracy"], m_pca["VideoHallucer"]["all_heldout"]["pair_accuracy"], True),
        (vh_lbl, "Basic / Halluc Acc ↑", m_orig["VideoHallucer"]["all_heldout"]["basic_accuracy"], m_pca["VideoHallucer"]["all_heldout"]["basic_accuracy"], True),
        (vh_lbl, "FAR ↓", m_orig["VideoHallucer"]["all_heldout"]["FA_rate"], m_pca["VideoHallucer"]["all_heldout"]["FA_rate"], False),
        (vh_lbl, "Omission ↓", m_orig["VideoHallucer"]["all_heldout"]["omission_rate"], m_pca["VideoHallucer"]["all_heldout"]["omission_rate"], False),
        (vh_lbl, "Balanced Accuracy ↑", m_orig["VideoHallucer"]["all_heldout"]["balanced_accuracy"], m_pca["VideoHallucer"]["all_heldout"]["balanced_accuracy"], True),
        (vh_lbl, "Correct Preservation ↑", m_orig["VideoHallucer"]["all_heldout"]["correct_preservation"], m_pca["VideoHallucer"]["all_heldout"]["correct_preservation"], True),
        ("VidHalluc ACH-BQA (400)", "Official Accuracy ↑", m_orig["VidHalluc"]["ACH-BQA"]["acc"], m_pca["VidHalluc"]["ACH-BQA"]["acc"], True),
        ("VidHalluc ACH-BQA (400)", "FAR ↓", m_orig["VidHalluc"]["ACH-BQA"]["FA_rate"], m_pca["VidHalluc"]["ACH-BQA"]["FA_rate"], False),
        ("VidHalluc ACH-BQA (400)", "Omission ↓", m_orig["VidHalluc"]["ACH-BQA"]["omission_rate"], m_pca["VidHalluc"]["ACH-BQA"]["omission_rate"], False),
        ("VidHalluc ACH-BQA (400)", "Balanced Accuracy ↑", m_orig["VidHalluc"]["ACH-BQA"]["balanced_accuracy"], m_pca["VidHalluc"]["ACH-BQA"]["balanced_accuracy"], True),
        ("VidHalluc ACH-MCQ (398)", "Official Accuracy ↑", m_orig["VidHalluc"]["ACH-MCQ"]["acc"], m_pca["VidHalluc"]["ACH-MCQ"]["acc"], True),
        ("VidHalluc TSH (443)", "Official Accuracy ↑", m_orig["VidHalluc"]["TSH"]["acc"], m_pca["VidHalluc"]["TSH"]["acc"], True),
        ("VidHalluc Overall (1,241)", "Overall Accuracy ↑", m_orig["VidHalluc"]["overall"]["acc"], m_pca["VidHalluc"]["overall"]["acc"], True),
        ("VidHalluc Overall (1,241)", "Correct Preservation ↑", m_orig["VidHalluc"]["overall"]["correct_preservation"], m_pca["VidHalluc"]["overall"]["correct_preservation"], True),
        ("ELV-Halluc (800 triplets / 2,400)", "Official In-Video Acc ↑", m_orig["ELV-Halluc"]["official_800_triplets"]["inacc"], m_pca["ELV-Halluc"]["official_800_triplets"]["inacc"], True),
        ("ELV-Halluc (800 triplets / 2,400)", "Official Out-Video Acc ↑", m_orig["ELV-Halluc"]["official_800_triplets"]["outacc"], m_pca["ELV-Halluc"]["official_800_triplets"]["outacc"], True),
        ("ELV-Halluc (800 triplets / 2,400)", "SAH Ratio ↓", m_orig["ELV-Halluc"]["official_800_triplets"]["sah_ratio"], m_pca["ELV-Halluc"]["official_800_triplets"]["sah_ratio"], False),
        ("ELV-Halluc (800 triplets / 2,400)", "FAR ↓", m_orig["ELV-Halluc"]["official_800_triplets"]["FA_rate"], m_pca["ELV-Halluc"]["official_800_triplets"]["FA_rate"], False),
        ("ELV-Halluc (800 triplets / 2,400)", "Omission ↓", m_orig["ELV-Halluc"]["official_800_triplets"]["omission_rate"], m_pca["ELV-Halluc"]["official_800_triplets"]["omission_rate"], False),
        ("ELV-Halluc (800 triplets / 2,400)", "Balanced Accuracy ↑", m_orig["ELV-Halluc"]["official_800_triplets"]["balanced_accuracy"], m_pca["ELV-Halluc"]["official_800_triplets"]["balanced_accuracy"], True),
        ("ELV-Halluc (800 triplets / 2,400)", "Correct Preservation ↑", m_orig["ELV-Halluc"]["official_800_triplets"]["correct_preservation"], m_pca["ELV-Halluc"]["official_800_triplets"]["correct_preservation"], True),
        ("VidHal (1,000)", "Official MCQA Accuracy ↑", m_orig["VidHal"]["overall"]["acc"], m_pca["VidHal"]["overall"]["acc"], True),
        ("VidHal (1,000)", "Correct Preservation ↑", m_orig["VidHal"]["overall"]["correct_preservation"], m_pca["VidHal"]["overall"]["correct_preservation"], True),
        (bin_lbl, "FAR ↓", m_orig["All_Binary_HeldOut"]["FA_rate"], m_pca["All_Binary_HeldOut"]["FA_rate"], False),
        (bin_lbl, "Omission ↓", m_orig["All_Binary_HeldOut"]["omission_rate"], m_pca["All_Binary_HeldOut"]["omission_rate"], False),
        (bin_lbl, "Balanced Accuracy ↑", m_orig["All_Binary_HeldOut"]["balanced_accuracy"], m_pca["All_Binary_HeldOut"]["balanced_accuracy"], True),
        (bin_lbl, "Correct Preservation ↑", m_orig["All_Binary_HeldOut"]["correct_preservation"], m_pca["All_Binary_HeldOut"]["correct_preservation"], True),
    ]
    for b, mname, va, vb, hi in summary_rows:
        sa, sb = bf(va, vb, higher=hi)
        lines.append(f"| {b} | {mname} | {sa} | {sb} |")

    # Category / Subtask Breakdowns
    lines.append("\n## 2. Category / Subtask Breakdown Across All 5 Benchmarks\n")

    lines.append("### EventHallusion (Categories: `entire`, `misleading`, `mix`)\n")
    lines.append("| Category (n) | Orig Acc ↑ | Patch Acc ↑ | Orig FAR ↓ | Patch FAR ↓ | Orig Omission ↓ | Patch Omission ↓ | Orig BA ↑ | Patch BA ↑ | Pres ↑ |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(m_orig["EventHallusion"]["by_split"]):
        mo, mp = m_orig["EventHallusion"]["by_split"][k], m_pca["EventHallusion"]["by_split"][k]
        a1, a2 = bf(mo["acc"], mp["acc"], True)
        f1, f2 = bf(mo["FA_rate"], mp["FA_rate"], False)
        o1, o2 = bf(mo["omission_rate"], mp["omission_rate"], False)
        b1, b2 = bf(mo["balanced_accuracy"], mp["balanced_accuracy"], True)
        lines.append(f"| {k} ({mo['n']}) | {a1} | {a2} | {f1} | {f2} | {o1} | {o2} | {b1} | {b2} | {mp['correct_preservation']:.3f} |")

    lines.append("\n### VideoHallucer (Strictly Video-Disjoint Held-Out Subtasks)\n")
    lines.append("| Subtask (pairs) | Orig Pair Acc ↑ | Patch Pair Acc ↑ | Orig Basic/Halluc ↑ | Patch Basic/Halluc ↑ | Orig FAR ↓ | Patch FAR ↓ | Orig BA ↑ | Patch BA ↑ | Pres ↑ |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(m_orig["VideoHallucer"]["by_subtask"]):
        mo, mp = m_orig["VideoHallucer"]["by_subtask"][k], m_pca["VideoHallucer"]["by_subtask"][k]
        p1, p2 = bf(mo["pair_accuracy"], mp["pair_accuracy"], True)
        f1, f2 = bf(mo["FA_rate"], mp["FA_rate"], False)
        b1, b2 = bf(mo["balanced_accuracy"], mp["balanced_accuracy"], True)
        lines.append(f"| {k} ({mo['n_pairs']}) | {p1} | {p2} | {mo['basic_accuracy']:.3f}/{mo['halluc_accuracy']:.3f} | {mp['basic_accuracy']:.3f}/{mp['halluc_accuracy']:.3f} | {f1} | {f2} | {b1} | {b2} | {mp['correct_preservation']:.3f} |")

    lines.append("\n### VidHalluc (3 Video-Disjoint Tasks: `ACH-BQA`, `ACH-MCQ`, `TSH`)\n")
    lines.append("| Task (n) | Orig Acc ↑ | Patch Acc ↑ | Orig FAR ↓ | Patch FAR ↓ | Orig Omission ↓ | Patch Omission ↓ | Orig BA ↑ | Patch BA ↑ | Pres ↑ |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for k in ("ACH-BQA", "ACH-MCQ", "TSH"):
        mo, mp = m_orig["VidHalluc"][k], m_pca["VidHalluc"][k]
        a1, a2 = bf(mo["acc"], mp["acc"], True)
        f1, f2 = bf(mo.get("FA_rate", float("nan")), mp.get("FA_rate", float("nan")), False)
        o1, o2 = bf(mo.get("omission_rate", float("nan")), mp.get("omission_rate", float("nan")), False)
        b1, b2 = bf(mo.get("balanced_accuracy", float("nan")), mp.get("balanced_accuracy", float("nan")), True)
        lines.append(f"| {k} ({mo['n']}) | {a1} | {a2} | {f1} | {f2} | {o1} | {o2} | {b1} | {b2} | {mp['correct_preservation']:.3f} |")

    lines.append("\n### ELV-Halluc (4 Aspects, 800 Official Triplets = 2,400 Items)\n")
    lines.append("| Aspect (triplets) | Orig InAcc ↑ | Patch InAcc ↑ | Orig OutAcc ↑ | Patch OutAcc ↑ | Orig FAR ↓ | Patch FAR ↓ | Orig BA ↑ | Patch BA ↑ | Pres ↑ |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(m_orig["ELV-Halluc"]["by_aspect"]):
        mo, mp = m_orig["ELV-Halluc"]["by_aspect"][k], m_pca["ELV-Halluc"]["by_aspect"][k]
        i1, i2 = bf(mo["inacc"], mp["inacc"], True)
        u1, u2 = bf(mo["outacc"], mp["outacc"], True)
        f1, f2 = bf(mo["FA_rate"], mp["FA_rate"], False)
        b1, b2 = bf(mo["balanced_accuracy"], mp["balanced_accuracy"], True)
        lines.append(f"| {k} ({mo['n_triplets']}) | {i1} | {i2} | {u1} | {u2} | {f1} | {f2} | {b1} | {b2} | {mp['correct_preservation']:.3f} |")

    lines.append("\n### VidHal (5 Aspects, 1,000 Videos)\n")
    lines.append("| Aspect (n) | Orig MCQA Acc ↑ | Patch MCQA Acc ↑ | Correct Preservation ↑ |")
    lines.append("|---|---|---|---|")
    for k in sorted(m_orig["VidHal"]["by_aspect"]):
        mo, mp = m_orig["VidHal"]["by_aspect"][k], m_pca["VidHal"]["by_aspect"][k]
        a1, a2 = bf(mo["acc"], mp["acc"], True)
        lines.append(f"| {k} ({mo['n']}) | {a1} | {a2} | {mp['correct_preservation']:.3f} |")

    out_md = eval_dir / "FINAL_RESULTS_minicpm46_5bench.md"
    out_md.write_text("\n".join(lines))
    (eval_dir / "metrics_original.json").write_text(json.dumps(m_orig, indent=1, default=str))
    (eval_dir / "metrics_pca_constrained_rep0.json").write_text(json.dumps(m_pca, indent=1, default=str))
    return out_md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["baseline", "eval_accepted", "report"], required=True)
    args = ap.parse_args()

    mroot = MODELS_ROOT / MODEL_ID
    eval_dir = mroot / "eval_5bench"
    eval_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml_config(MODELS[MODEL_ID]["cfg_path"])

    samples, man_info = build_minicpm46_5bench_samples()
    (eval_dir / "manifest_5bench.json").write_text(json.dumps(man_info, indent=1))
    log("5-bench manifest:", man_info)

    if args.stage == "baseline":
        reused = _load_reusable_baseline(mroot)
        need_gpu = any(s["question_id"] not in reused for s in samples)
        bundle = build_model(cfg) if need_gpu else None
        df_orig, dt = _run_samples_with_resume(bundle, cfg, samples, eval_dir / "preds_original.csv", reused_map=reused)
        log(f"Baseline 5-bench complete ({len(df_orig)} rows, elapsed={dt/60:.1f}m)")
        m_orig = official_metrics(df_orig, df_orig, cfg)
        (eval_dir / "metrics_original.json").write_text(json.dumps(m_orig, indent=1, default=str))
        return

    if args.stage == "eval_accepted":
        assert (eval_dir / "preds_original.csv").exists(), "Run --stage baseline first!"
        df_orig = pd.read_csv(eval_dir / "preds_original.csv")
        run_dir = mroot / "runs" / "pca_constrained_rep0"
        summ = json.loads((run_dir / "summary.json").read_text())
        accepted = bool(summ.get("accepted", False))
        patch_p = run_dir / "patches" / "FINAL.pt"

        if not accepted or not patch_p.exists():
            log("Run failed Dev criteria -> retaining original model (0 extra inference).")
            df_orig.to_csv(eval_dir / "preds_pca_constrained_rep0.csv", index=False)
            (eval_dir / "eval_timing.json").write_text(json.dumps({"retained_original": True, "eval_seconds": 0.0}, indent=1))
        else:
            adapter = ModelAdapter.from_config(MODEL_ID, cfg, load_model=True)
            expected_sha = json.loads((mroot / "pristine_model_sha.json").read_text())["pristine_sha256"]
            assert hashlib_model(adapter.bundle["model"]) == expected_sha
            tk = WSPToolkit(
                max_eval_calls=5,
                state_name="eval_5bench",
                load_model=True,
                adapter=adapter,
                partitions_dir=mroot / "partitions",
                state_dir=mroot / "state",
                criteria_path=mroot / "acceptance_criteria.json",
                features_root=FR / MODEL_ID,
                pristine_cache_dir=mroot / "pristine_cache",
            )
            tk.edit.set_allowlist(summ["allowed_params"])
            tk.edit.load_patch(patch_p)
            df_pca, dt = _run_samples_with_resume(adapter.bundle, cfg, samples, eval_dir / "preds_pca_constrained_rep0.csv")
            tk.edit.restore()
            assert hashlib_model(adapter.bundle["model"]) == expected_sha
            (eval_dir / "eval_timing.json").write_text(json.dumps({"retained_original": False, "eval_seconds": dt}, indent=1))
            log(f"Patched 5-bench complete ({len(df_pca)} rows, elapsed={dt/60:.1f}m)")

    out_md = generate_consolidated_report(mroot, eval_dir, cfg)
    log("Generated report:", out_md)


if __name__ == "__main__":
    main()
