#!/usr/bin/env python3
"""Extract+cache answer-token hidden states for EventHallusion (all HS indices)."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.numpy import save_file
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hallu_probe.data_vidhalluc import load_yaml_config, resolve_lmu  # noqa: E402
from hallu_probe.extract import (  # noqa: E402
    build_model,
    confidence_features,
    option_token_ids,
    peak_mem_gb,
    reset_peak_mem,
    set_seeds,
    stack_layer_states,
)
from hallu_probe.frames import build_message, cache_frame_paths  # noqa: E402


def load_eval_binary(lmu: Path):
    path = lmu / "EventHallusion" / "code" / "eval_binary.py"
    spec = importlib.util.spec_from_file_location("eh_eval_binary", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_eh_samples(cfg: dict) -> list[dict]:
    lmu = resolve_lmu(cfg)
    root = lmu / "EventHallusion"
    q_paths = {
        "entire": root / "code" / "questions" / "entire_questions.json",
        "misleading": root / "code" / "questions" / "misleading_questions.json",
        "mix": root / "code" / "questions" / "mix_questions.json",
    }
    video_dirs = {
        "entire": root / "videos" / "entire",
        "misleading": root / "videos" / "misleading",
        "mix": root / "videos" / "interleave",
    }
    answer_prompt = "\nPlease answer yes or no:"
    pred = {}
    pred_path = Path(cfg["pred_path"])
    if pred_path.exists() and cfg.get("reuse_predictions", True):
        pred = json.load(open(pred_path, encoding="utf-8"))

    samples = []
    for split, qf in q_paths.items():
        qs = json.load(open(qf, encoding="utf-8"))
        for video_info in qs:
            vid = video_info["id"]
            file_id = vid.replace("mix_", "interleave_") if split == "mix" else vid
            vpath = video_dirs[split] / f"{file_id}.mp4"
            cached_qa = None
            if pred.get(split) and vid in pred[split]:
                cached_qa = pred[split][vid].get("qa")
            for qi, question in enumerate(video_info["questions"]):
                cached_pred = None
                if cached_qa and qi < len(cached_qa):
                    cached_pred = cached_qa[qi].get("prediction")
                samples.append({
                    "question_id": f"eh:{split}:{vid}:q{qi}",
                    "video_id": vid,
                    "split": split,
                    "q_index": qi,
                    "video_path": str(vpath),
                    "prompt": question["question"] + answer_prompt,
                    "gt": question["answer"],
                    "cached_pred": cached_pred,
                    "category": video_info.get("category"),
                })
    return samples


def extract_one(model, sample: dict, cfg: dict, eval_bin) -> dict:
    reset_peak_mem()
    t0 = time.time()
    paths, n_frames = cache_frame_paths(sample["video_path"], int(cfg["n_frames"]))
    msg = build_message(paths, sample["prompt"])
    model.max_tokens = int(cfg.get("max_new_tokens", 32))
    model.temperature = 0.0

    if cfg.get("reuse_predictions", True) and sample.get("cached_pred") is not None:
        answer = sample["cached_pred"]
        gen_s = 0.0
    else:
        t_g = time.time()
        answer = model.generate(msg, dataset=None)
        gen_s = time.time() - t_g

    out = model.teacher_force_hidden_states(msg, answer, dataset=None)
    prompt_len = out["prompt_len"]
    answer_ids = out["answer_ids"]
    ans_idx = prompt_len  # first answer token
    pre_idx = prompt_len - 1
    with torch.no_grad():
        logits_pre = model.model.language_model.lm_head(
            out["final_hidden"][:, pre_idx: pre_idx + 1, :]
        )[0, 0, :].float()
    chosen_id = int(answer_ids[0].item()) if answer_ids.numel() else 0
    opt_ids = option_token_ids(model.processor, "yesno")
    chosen_prob, entropy, margin = confidence_features(logits_pre, chosen_id, opt_ids)

    # (n_hs, hidden) — includes embed at 0
    hs_ans = stack_layer_states(out["hidden_states"], 0, ans_idx)
    hs_pre = stack_layer_states(out["hidden_states"], 0, pre_idx)

    # Official EventHallusion rule: gt_answer == extract_pred(prediction)
    pred_norm = eval_bin.extract_pred(answer or "")
    correct = int(sample["gt"] == pred_norm)

    del out, logits_pre
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "hs_ans": hs_ans,
        "hs_pre": hs_pre,
        "meta": {
            **{k: sample[k] for k in ("question_id", "video_id", "split", "q_index",
                                      "gt", "category", "video_path")},
            "prediction": answer,
            "pred_norm": pred_norm,
            "correct": correct,
            "hallucinated": int(not correct),
            "n_frames": n_frames,
            "prompt_len": prompt_len,
            "n_hs": int(hs_ans.shape[0]),
            "hidden": int(hs_ans.shape[1]),
            "chosen_prob": chosen_prob,
            "entropy": entropy,
            "margin": margin,
            "time_s": time.time() - t0,
            "gen_s": gen_s,
            "peak_mem_gb": peak_mem_gb(),
        },
    }


def fix_correct_label(meta_rows: list[dict], eval_bin) -> list[dict]:
    """Recompute labels with official EventHallusion rule after the fact."""
    out = []
    for m in meta_rows:
        pred = eval_bin.extract_pred(m.get("prediction") or "")
        # Official eval_binary compares qa["answer"] == extract_pred(prediction)
        correct = int(m["gt"] == pred)
        m = dict(m)
        m["pred_norm"] = pred
        m["correct"] = correct
        m["hallucinated"] = int(not correct)
        out.append(m)
    return out


def run_extract(cfg_path: str | Path, limit: int | None = None):
    cfg_path = Path(cfg_path)
    cfg = load_yaml_config(cfg_path)
    set_seeds(int(cfg["seed"]))
    lmu = resolve_lmu(cfg)
    eval_bin = load_eval_binary(lmu)

    feat_dir = ROOT / cfg["feature_dir"]
    results_dir = ROOT / cfg["results_dir"]
    feat_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "config_used.yaml").write_text(cfg_path.read_text(encoding="utf-8"))

    samples = build_eh_samples(cfg)
    if limit is not None:
        samples = samples[:limit]
    print(f"[EH extract] n={len(samples)}")

    meta_path = feat_dir / "metadata.jsonl"
    done = set()
    if meta_path.exists():
        for line in open(meta_path, encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["question_id"])
        print(f"[EH extract] resume {len(done)} done")

    # Accumulate then write one safetensors (409 is small)
    cache_ans = feat_dir / "hs_ans.safetensors"
    cache_pre = feat_dir / "hs_pre.safetensors"
    # If fully done, just rebuild arrays from shards? We append to lists in memory with resume from meta.
    # For resume: load existing arrays if present
    hs_ans_list = []
    hs_pre_list = []
    meta_rows = []
    if meta_path.exists() and cache_ans.exists():
        from safetensors.numpy import load_file
        old = load_file(str(cache_ans))
        old_pre = load_file(str(cache_pre)) if cache_pre.exists() else None
        # map by metadata order
        old_meta = [json.loads(l) for l in open(meta_path, encoding="utf-8") if l.strip()]
        for i, m in enumerate(old_meta):
            hs_ans_list.append(old["hs_ans"][i])
            if old_pre is not None:
                hs_pre_list.append(old_pre["hs_pre"][i])
            meta_rows.append(m)
        print(f"[EH extract] loaded cache n={len(meta_rows)}")

    model = None
    pending = [s for s in samples if s["question_id"] not in done]
    if pending:
        model = build_model(cfg)

    for sample in tqdm(pending, desc="EH-extract"):
        try:
            rec = extract_one(model, sample, cfg, eval_bin)
        except Exception as e:
            print(f"FAIL {sample['question_id']}: {e}")
            with open(results_dir / "extract_errors.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"question_id": sample["question_id"], "error": repr(e)}) + "\n")
            continue
        hs_ans_list.append(rec["hs_ans"])
        hs_pre_list.append(rec["hs_pre"])
        meta_rows.append(rec["meta"])
        # incremental save every 25
        if len(meta_rows) % 25 == 0:
            _flush(feat_dir, hs_ans_list, hs_pre_list, meta_rows)

    # final label fix with official rule
    meta_rows = fix_correct_label(meta_rows, eval_bin)
    _flush(feat_dir, hs_ans_list, hs_pre_list, meta_rows)

    df = pd.DataFrame(meta_rows)
    df.to_csv(feat_dir / "metadata.csv", index=False)
    try:
        df.to_parquet(feat_dir / "metadata.parquet", index=False)
    except Exception:
        pass

    stats = {
        "n": len(df),
        "n_hs": int(hs_ans_list[0].shape[0]) if hs_ans_list else None,
        "hidden": int(hs_ans_list[0].shape[1]) if hs_ans_list else None,
        "error_rate": float(df["hallucinated"].mean()) if len(df) else None,
        "by_split": df.groupby("split")["hallucinated"].agg(["count", "sum", "mean"]).reset_index()
            .rename(columns={"sum": "n_halluc", "mean": "error_rate"}).to_dict(orient="records")
            if len(df) else [],
        "mean_time_s": float(df["time_s"].mean()) if len(df) else None,
        "max_peak_mem_gb": float(df["peak_mem_gb"].max()) if len(df) else None,
        "layer_index_note": (
            "hs shape (N,28,2048): index0=embed; index1..26=pre-layer activations; "
            "index27=final RMSNorm. Ablations on '27 layers' use indices 1..27."
        ),
    }
    json.dump(stats, open(results_dir / "extract_stats.json", "w"), indent=2)
    print("[EH extract] done", stats)
    return feat_dir, results_dir


def _flush(feat_dir, hs_ans_list, hs_pre_list, meta_rows):
    if not hs_ans_list:
        return
    ans = np.stack(hs_ans_list, 0)  # N, L, H
    save_file({"hs_ans": ans}, str(feat_dir / "hs_ans.safetensors"))
    if hs_pre_list and len(hs_pre_list) == len(hs_ans_list):
        pre = np.stack(hs_pre_list, 0)
        save_file({"hs_pre": pre}, str(feat_dir / "hs_pre.safetensors"))
    with open(feat_dir / "metadata.jsonl", "w", encoding="utf-8") as f:
        for m in meta_rows:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    # also confidence vectors
    conf = {
        "chosen_prob": np.asarray([m["chosen_prob"] for m in meta_rows], dtype=np.float32),
        "entropy": np.asarray([m["entropy"] for m in meta_rows], dtype=np.float32),
        "margin": np.asarray([m["margin"] for m in meta_rows], dtype=np.float32),
    }
    save_file(conf, str(feat_dir / "confidence.safetensors"))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run_extract(args.config, limit=args.limit)
