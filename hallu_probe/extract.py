"""Pass A/B hidden-state extraction for hallu_probe."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.numpy import save_file
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hallu_probe.data_vidhalluc import (  # noqa: E402
    attach_labels,
    load_yaml_config,
    select_samples,
    shuffle_seed_for_qid,
)
from hallu_probe.frames import build_message, cache_frame_paths  # noqa: E402


def set_seeds(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict):
    """Load KimiVL with flash_attn2 (same practical load as eval_halluc)."""
    from transformers import AutoModelForCausalLM
    from vlmeval.vlm.kimi_vl import KimiVL

    model_path = cfg["model_path"]
    attn = cfg.get("attn_implementation", "flash_attention_2")
    if attn:
        _orig = AutoModelForCausalLM.from_pretrained

        def _wrapped(*a, **k):
            k["attn_implementation"] = attn
            return _orig(*a, **k)

        AutoModelForCausalLM.from_pretrained = _wrapped
    model = KimiVL(
        model_path=model_path,
        temperature=float(cfg.get("temperature", 0.0)),
        max_tokens=int(cfg.get("max_new_tokens_yesno_mcq", 32)),
        extract_summary=False,
    )
    try:
        model.model.generation_config.temperature = None
        model.model.generation_config.top_p = None
    except Exception:
        pass
    # Ensure bf16 weights stay bf16
    if cfg.get("dtype") == "bfloat16":
        model.model.to(dtype=torch.bfloat16)
    return model


def peak_mem_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 3)


def reset_peak_mem():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def option_token_ids(processor, mode: str, choices: dict | None = None) -> dict[str, int]:
    """Map option labels to first tokenizer id (greedy single-token preference)."""
    tok = processor.tokenizer
    mapping = {}
    if mode == "yesno":
        keys = ["Yes", "No", "YES", "NO", "yes", "no"]
    elif mode == "mcq":
        keys = list((choices or {"A": "", "B": "", "C": "", "D": ""}).keys())
        if not keys:
            keys = ["A", "B", "C", "D"]
    else:  # tsh
        keys = ["A", "B", "AB", "BA", "a", "b"]
    for k in keys:
        ids = tok.encode(k, add_special_tokens=False)
        if ids:
            mapping[k] = ids[0]
    return mapping


def confidence_features(logits_row: torch.Tensor, chosen_id: int, opt_ids: dict[str, int]):
    """logits_row: vocab logits at pre position (predicting first answer token)."""
    probs = torch.softmax(logits_row.float(), dim=-1)
    chosen_prob = float(probs[chosen_id].item()) if 0 <= chosen_id < probs.numel() else 0.0
    # full entropy
    p = probs.clamp_min(1e-12)
    entropy = float((-(p * p.log()).sum()).item())
    # margin between top-2 *option* probs when available
    opt_probs = []
    seen = set()
    for k, tid in opt_ids.items():
        # collapse case variants: keep best prob per canonical upper key of length
        canon = k.upper()
        if canon in seen:
            continue
        # take max over case variants
        cands = [opt_ids[x] for x in opt_ids if x.upper() == canon]
        pr = max(float(probs[t].item()) for t in cands)
        opt_probs.append(pr)
        seen.add(canon)
    opt_probs.sort(reverse=True)
    if len(opt_probs) >= 2:
        margin = opt_probs[0] - opt_probs[1]
    elif len(opt_probs) == 1:
        margin = opt_probs[0]
    else:
        # fallback: top-2 vocab margin
        top2 = torch.topk(probs, k=2).values
        margin = float((top2[0] - top2[1]).item())
    return chosen_prob, entropy, float(margin)


def find_decision_ans_index(processor, answer_ids: torch.Tensor, prompt_len: int, mode: str) -> int:
    """Index of first answer token that carries the decision (TSH-aware)."""
    if answer_ids.numel() == 0:
        return prompt_len
    if mode != "tsh":
        return prompt_len
    # Prefer first token whose decode is a decision letter string
    for i in range(answer_ids.numel()):
        piece = processor.tokenizer.decode([int(answer_ids[i])], skip_special_tokens=True).strip()
        up = piece.upper()
        if up in {"A", "B", "AB", "BA"}:
            return prompt_len + i
    # Scan cumulative decode for earliest decision char
    text = processor.tokenizer.decode(answer_ids.tolist(), skip_special_tokens=True)
    for i in range(answer_ids.numel()):
        partial = processor.tokenizer.decode(answer_ids[: i + 1].tolist(), skip_special_tokens=True).upper()
        if "ACTION A" in partial or "ACTION B" in partial or partial.strip() in {"A", "B", "AB", "BA"}:
            return prompt_len + i
    return prompt_len


def stack_layer_states(hidden_states, batch_idx: int, tok_idx: int) -> np.ndarray:
    """Return (n_layers, hidden) fp16 from HF hidden_states tuple."""
    layers = []
    for hs in hidden_states:
        vec = hs[batch_idx, tok_idx, :].detach().float().cpu().numpy().astype(np.float16)
        layers.append(vec)
    return np.stack(layers, axis=0)


def load_skip_videos() -> set[str]:
    """Reuse VidHalluc eval skip list (videos that hang under 32f decode)."""
    skips: set[str] = set()
    sf = ROOT / "outputs" / "halluc" / "skip_videos.txt"
    if sf.exists():
        skips |= {ln.strip() for ln in sf.read_text().splitlines() if ln.strip()}
    # Always skip the known hang clip even if list is missing
    skips.add("KVaTsulE5Z0_clip_2.mp4")
    return skips


def extract_one(model, sample: dict, cfg: dict, reuse_pred: bool,
                skip_videos: set[str] | None = None) -> dict[str, Any]:
    t0 = time.time()
    reset_peak_mem()
    vpath = Path(sample["video_path"])
    try:
        (ROOT / "hallu_probe" / "results" / "vidhalluc_phase1" / "heartbeat.json").write_text(
            json.dumps({"ts": time.time(), "question_id": sample["question_id"],
                        "video": str(vpath)}),
            encoding="utf-8",
        )
    except Exception:
        pass
    if skip_videos and vpath.name in skip_videos:
        raise RuntimeError(f"skipped_by_list:{vpath.name}")
    paths, n_frames = cache_frame_paths(vpath, int(cfg["n_frames"]))

    # Pass A: original frame order
    msg_a = build_message(paths, sample["prompt"])
    model.max_tokens = int(sample["max_new_tokens"])
    model.temperature = 0.0

    if reuse_pred and sample.get("cached_pred") is not None:
        answer = sample["cached_pred"]
        gen_s = 0.0
    else:
        t_g = time.time()
        answer = model.generate(msg_a, dataset=None)
        gen_s = time.time() - t_g

    sample = dict(sample)
    sample["prediction"] = answer

    t_a = time.time()
    out_a = model.teacher_force_hidden_states(msg_a, answer, dataset=None)
    tf_a_s = time.time() - t_a

    prompt_len = out_a["prompt_len"]
    answer_ids = out_a["answer_ids"]
    ans_idx = find_decision_ans_index(
        model.processor, answer_ids, prompt_len, sample["option_mode"]
    )
    pre_idx = prompt_len - 1
    # Logits at position predicting the decision token (usually first answer token).
    logit_pos = ans_idx - 1 if ans_idx > 0 else 0
    chosen_off = max(0, ans_idx - prompt_len)
    chosen_id = int(answer_ids[chosen_off].item()) if answer_ids.numel() else 0
    with torch.no_grad():
        logits_pre = model.model.language_model.lm_head(
            out_a["final_hidden"][:, logit_pos: logit_pos + 1, :]
        )[0, 0, :].float()

    opt_ids = option_token_ids(
        model.processor, sample["option_mode"], sample.get("choices")
    )
    chosen_prob, entropy, margin = confidence_features(logits_pre, chosen_id, opt_ids)

    orig_pre = stack_layer_states(out_a["hidden_states"], 0, pre_idx)
    orig_ans = stack_layer_states(out_a["hidden_states"], 0, ans_idx)

    # Pass B: shuffled frames, teacher-force SAME answer
    rng = np.random.RandomState(shuffle_seed_for_qid(sample["question_id"]))
    order = rng.permutation(len(paths)).tolist()
    paths_b = [paths[i] for i in order]
    msg_b = build_message(paths_b, sample["prompt"])
    t_b = time.time()
    out_b = model.teacher_force_hidden_states(msg_b, answer, dataset=None)
    tf_b_s = time.time() - t_b
    # positions: prompt_len may differ slightly if something weird — use Pass B's prompt_len
    pl_b = out_b["prompt_len"]
    pre_b = pl_b - 1
    # map ans offset; clamp to Pass-B sequence length
    seq_b = int(out_b["final_hidden"].shape[1])
    ans_off = ans_idx - prompt_len
    ans_b = min(pl_b + ans_off, seq_b - 1)
    pre_b = min(pre_b, seq_b - 1)
    shuf_pre = stack_layer_states(out_b["hidden_states"], 0, pre_b)
    shuf_ans = stack_layer_states(out_b["hidden_states"], 0, ans_b)

    # free graphs
    del out_a, out_b, logits_pre
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    mem = peak_mem_gb()
    return {
        "sample": sample,
        "n_frames": n_frames,
        "shuffle_order": order,
        "prompt_len": prompt_len,
        "ans_idx": ans_idx,
        "orig_pre": orig_pre,
        "orig_ans": orig_ans,
        "shuf_pre": shuf_pre,
        "shuf_ans": shuf_ans,
        "chosen_prob": chosen_prob,
        "entropy": entropy,
        "margin": margin,
        "time_s": elapsed,
        "gen_s": gen_s,
        "tf_a_s": tf_a_s,
        "tf_b_s": tf_b_s,
        "peak_mem_gb": mem,
    }


def run_extract(cfg_path: str | Path, smoke: bool = False, limit: int | None = None):
    cfg_path = Path(cfg_path)
    cfg = load_yaml_config(cfg_path)
    set_seeds(int(cfg["seed"]))

    results_dir = ROOT / cfg["results_dir"]
    feat_dir = ROOT / cfg["feature_dir"]
    if smoke:
        results_dir = results_dir / "smoke"
        feat_dir = feat_dir.parent / (feat_dir.name + "_smoke")
    results_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)
    (feat_dir / "shards").mkdir(parents=True, exist_ok=True)

    # log config
    with open(results_dir / "config_used.yaml", "w", encoding="utf-8") as f:
        f.write(cfg_path.read_text(encoding="utf-8"))
        f.write(f"\n# smoke={smoke} limit={limit}\n")

    smoke_n = int(cfg.get("smoke_n", 50)) if smoke else None
    if limit is not None and smoke_n is None:
        smoke_n = limit
    elif limit is not None and smoke:
        smoke_n = limit

    samples = select_samples(cfg, smoke_n=smoke_n)
    print(f"[extract] selected {len(samples)} samples "
          f"(ACH={sum(1 for s in samples if s['subtask'].startswith('ACH'))}, "
          f"TSH={sum(1 for s in samples if s['subtask']=='TSH')})")

    # resume: skip completed question_ids
    meta_path = feat_dir / "metadata.jsonl"
    done = set()
    if meta_path.exists():
        for line in open(meta_path, encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["question_id"])
        print(f"[extract] resume: {len(done)} already done")

    model = build_model(cfg)
    reuse = bool(cfg.get("reuse_predictions", True))
    shard_size = int(cfg.get("shard_size", 50))
    skip_videos = load_skip_videos()
    print(f"[extract] skip_videos={len(skip_videos)}")

    buf = {
        "orig_pre": [], "orig_ans": [], "shuf_pre": [], "shuf_ans": [],
        "chosen_prob": [], "entropy": [], "margin": [], "ids": [],
    }
    shard_idx = len(list((feat_dir / "shards").glob("shard_*.safetensors")))
    timing_log = results_dir / "timing.jsonl"

    def flush_shard():
        nonlocal shard_idx, buf
        if not buf["ids"]:
            return
        n = len(buf["ids"])
        tensors = {
            "orig_pre": np.stack(buf["orig_pre"], 0),
            "orig_ans": np.stack(buf["orig_ans"], 0),
            "shuf_pre": np.stack(buf["shuf_pre"], 0),
            "shuf_ans": np.stack(buf["shuf_ans"], 0),
            "chosen_prob": np.asarray(buf["chosen_prob"], dtype=np.float32),
            "entropy": np.asarray(buf["entropy"], dtype=np.float32),
            "margin": np.asarray(buf["margin"], dtype=np.float32),
        }
        path = feat_dir / "shards" / f"shard_{shard_idx:04d}.safetensors"
        save_file(tensors, str(path))
        # write metadata rows
        with open(meta_path, "a", encoding="utf-8") as mf:
            for i, sid in enumerate(buf["ids"]):
                row = sid
                row = dict(row)
                row["shard"] = path.name
                row["row_in_shard"] = i
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[extract] wrote {path.name} n={n}")
        shard_idx += 1
        buf = {k: [] for k in buf}

    pending = [s for s in samples if s["question_id"] not in done]
    for sample in tqdm(pending, desc="extract"):
        try:
            rec = extract_one(model, sample, cfg, reuse_pred=reuse, skip_videos=skip_videos)
        except Exception as e:
            with open(timing_log, "a", encoding="utf-8") as tf:
                tf.write(json.dumps({
                    "question_id": sample["question_id"], "error": repr(e)
                }) + "\n")
            print(f"[extract] FAIL {sample['question_id']}: {e}")
            continue

        labeled = attach_labels([rec["sample"]], cfg)[0]
        meta_row = {
            "question_id": labeled["question_id"],
            "subtask": labeled["subtask"],
            "video_id": labeled["video_id"],
            "group_key": labeled["group_key"],
            "gt": labeled["gt"],
            "prediction": labeled["prediction"],
            "correct": labeled["correct"],
            "hallucinated": labeled["hallucinated"],
            "n_frames": rec["n_frames"],
            "prompt_len": rec["prompt_len"],
            "ans_idx": rec["ans_idx"],
            "chosen_prob": rec["chosen_prob"],
            "entropy": rec["entropy"],
            "margin": rec["margin"],
            "time_s": rec["time_s"],
            "peak_mem_gb": rec["peak_mem_gb"],
            "shuffle_order": rec["shuffle_order"],
        }
        buf["orig_pre"].append(rec["orig_pre"])
        buf["orig_ans"].append(rec["orig_ans"])
        buf["shuf_pre"].append(rec["shuf_pre"])
        buf["shuf_ans"].append(rec["shuf_ans"])
        buf["chosen_prob"].append(rec["chosen_prob"])
        buf["entropy"].append(rec["entropy"])
        buf["margin"].append(rec["margin"])
        buf["ids"].append(meta_row)
        with open(timing_log, "a", encoding="utf-8") as tf:
            tf.write(json.dumps({
                "question_id": meta_row["question_id"],
                "time_s": rec["time_s"],
                "gen_s": rec["gen_s"],
                "tf_a_s": rec["tf_a_s"],
                "tf_b_s": rec["tf_b_s"],
                "peak_mem_gb": rec["peak_mem_gb"],
            }) + "\n")
        if len(buf["ids"]) >= shard_size:
            flush_shard()

    flush_shard()

    # write parquet/csv summary of metadata
    import pandas as pd

    if not meta_path.exists():
        print("[extract] no successful samples; nothing to summarize")
        return feat_dir, results_dir
    rows = [json.loads(l) for l in open(meta_path, encoding="utf-8") if l.strip()]
    if not rows:
        print("[extract] empty metadata")
        return feat_dir, results_dir
    df = pd.DataFrame(rows)
    df.to_csv(feat_dir / "metadata.csv", index=False)
    try:
        df.to_parquet(feat_dir / "metadata.parquet", index=False)
    except Exception:
        pass
    stats = {
        "n": len(df),
        "by_subtask": df.groupby("subtask")["hallucinated"].agg(["count", "mean"]).to_dict()
        if len(df) else {},
        "error_rate": float(df["hallucinated"].mean()) if len(df) else None,
        "mean_time_s": float(df["time_s"].mean()) if len(df) else None,
        "max_peak_mem_gb": float(df["peak_mem_gb"].max()) if len(df) else None,
        "config": str(cfg_path),
        "smoke": smoke,
    }
    with open(results_dir / "extract_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("[extract] done", stats)
    return feat_dir, results_dir


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "hallu_probe" / "config.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run_extract(args.config, smoke=args.smoke, limit=args.limit)
