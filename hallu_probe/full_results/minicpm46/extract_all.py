#!/usr/bin/env python3
"""Extract MiniCPM-V-4.6 predictions + pre/ans hidden states for hallucination benchmarks."""
from __future__ import annotations

import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from safetensors.numpy import save_file
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from hallu_probe.data_vidhalluc import load_yaml_config  # noqa: E402
from hallu_probe.extract import (  # noqa: E402
    confidence_features,
    peak_mem_gb,
    reset_peak_mem,
    set_seeds,
    stack_layer_states,
)
from hallu_probe.frames import cache_frame_paths  # noqa: E402
from hallu_probe.full_results.qwen25vl32.datasets import (  # noqa: E402
    build_dataset,
    load_score_helpers,
    score_sample,
)

MODEL_TAG = "MiniCPM-V-4.6"
EH_SRC = ROOT / "hallu_probe" / "minicpm46_eh" / "features"


def build_model(cfg: dict):
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    model_path = cfg["model_path"]
    if not Path(model_path).exists():
        model_path = cfg.get("hf_id") or model_path
    print(f"[load] {model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation=cfg.get("attn_implementation", "sdpa"),
        device_map="cuda",
    )
    model.eval()
    return {"model": model, "processor": processor, "tokenizer": tokenizer}


def option_token_ids(tokenizer, mode: str) -> dict[str, int]:
    keys = {
        "yesno": ["Yes", "No", "YES", "NO", "yes", "no"],
        "abc": list("ABC") + list("abc"),
        "abcd": list("ABCD") + list("abcd"),
        "mcq": list("ABCD") + list("abcd"),
        "tsh": ["A", "B", "AB", "BA", "a", "b"],
        "sth": ["Yes", "No", "yes", "no"],
    }.get(mode, ["Yes", "No", "A", "B", "C", "D"])
    mapping = {}
    for k in keys:
        ids = tokenizer.encode(k, add_special_tokens=False)
        if ids:
            mapping[k] = ids[0]
    return mapping


def prepare_inputs(bundle, frame_paths: list[str], prompt: str, cfg: dict):
    content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in frame_paths]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    inputs = bundle["processor"].apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        downsample_mode=cfg.get("downsample_mode", "16x"),
        max_slice_nums=int(cfg.get("max_slice_nums", 1)),
        use_image_id=False,
    )
    device = next(bundle["model"].parameters()).device
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}


def generate_answer(bundle, inputs, max_new_tokens: int, cfg: dict | None = None):
    cfg = cfg or {}
    gen_kwargs = dict(
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
        num_beams=int(cfg.get("num_beams", 1)),
    )
    # downsample_mode MUST match prepare_inputs (token/feature alignment)
    ds_mode = cfg.get("gen_downsample_mode", cfg.get("downsample_mode", "16x"))
    with torch.no_grad():
        generated_ids = bundle["model"].generate(
            **inputs,
            downsample_mode=ds_mode,
            **gen_kwargs,
        )
    trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], generated_ids)]
    text = bundle["processor"].batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return (text[0] if text else "").strip(), trimmed[0]


def teacher_force_hidden_states(bundle, inputs, answer_ids: torch.Tensor):
    device = bundle["model"].device if hasattr(bundle["model"], "device") else next(bundle["model"].parameters()).device
    prompt_len = int(inputs["input_ids"].shape[1])
    if answer_ids.dim() == 1:
        answer_ids = answer_ids.unsqueeze(0)
    answer_ids = answer_ids.to(device)
    if answer_ids.numel() == 0:
        eos = bundle["tokenizer"].eos_token_id or bundle["tokenizer"].pad_token_id
        answer_ids = torch.tensor([[eos]], device=device)

    full_ids = torch.cat([inputs["input_ids"], answer_ids], dim=1)
    attn = torch.ones_like(full_ids)
    model_kwargs = {
        "input_ids": full_ids,
        "attention_mask": attn,
        "output_hidden_states": True,
        "use_cache": False,
        "return_dict": True,
    }
    for k, v in inputs.items():
        if k in ("input_ids", "attention_mask"):
            continue
        model_kwargs[k] = v

    with torch.no_grad():
        outputs = bundle["model"](**model_kwargs)
        hs = outputs.hidden_states
        if hs is None:
            raise RuntimeError("No hidden_states returned")
        final_hs = hs[-1].detach()
    return {
        "prompt_len": prompt_len,
        "answer_ids": answer_ids[0].detach(),
        "final_hidden": final_hs,
        "hidden_states": hs,
    }


def lm_head_logits_at(bundle, final_hidden, idx: int):
    h = final_hidden[:, idx: idx + 1, :]
    model = bundle["model"]
    if hasattr(model, "lm_head") and model.lm_head is not None:
        return model.lm_head(h)[0, 0, :].float()
    emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if emb is not None:
        return emb(h)[0, 0, :].float()
    raise RuntimeError("Cannot locate lm_head")


def extract_one(bundle, sample: dict, cfg: dict, helpers, capture_hs: bool = True) -> dict:
    reset_peak_mem()
    t0 = time.time()
    paths, n_frames = cache_frame_paths(sample["video_path"], int(cfg["n_frames"]))
    inputs = prepare_inputs(bundle, paths, sample["prompt"], cfg)
    max_new = int(sample.get("max_new_tokens") or cfg.get("max_new_tokens", 32))

    t_g = time.time()
    answer, answer_ids = generate_answer(bundle, inputs, max_new, cfg)
    gen_s = time.time() - t_g

    if capture_hs:
        out = teacher_force_hidden_states(bundle, inputs, answer_ids)
        prompt_len = out["prompt_len"]
        ans_idx = prompt_len
        pre_idx = max(0, prompt_len - 1)
        logits_pre = lm_head_logits_at(bundle, out["final_hidden"], pre_idx)
        chosen_id = int(out["answer_ids"][0].item()) if out["answer_ids"].numel() else 0
        opt_ids = option_token_ids(bundle["tokenizer"], sample.get("option_mode", "yesno"))
        chosen_prob, entropy, margin = confidence_features(logits_pre, chosen_id, opt_ids)
        hs_ans = stack_layer_states(out["hidden_states"], 0, ans_idx)
        hs_pre = stack_layer_states(out["hidden_states"], 0, pre_idx)
        del out, logits_pre
    else:
        prompt_len = int(inputs["input_ids"].shape[1])
        hs_ans = hs_pre = None
        chosen_prob = entropy = margin = float("nan")

    correct, pred_norm = score_sample(sample, answer, helpers)
    del inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "question_id": sample["question_id"],
        "dataset": sample.get("dataset"),
        "subtask": sample.get("subtask"),
        "split": sample.get("split", sample.get("subtask")),
        "video_id": sample.get("video_id"),
        "group_key": sample.get("group_key", sample.get("video_id")),
        "gt": sample.get("gt"),
        "prediction": answer,
        "pred_norm": pred_norm,
        "correct": int(correct),
        "hallucinated": int(not correct),
        "n_frames": n_frames,
        "prompt_len": prompt_len,
        "n_hs": int(hs_ans.shape[0]) if hs_ans is not None else None,
        "hidden": int(hs_ans.shape[1]) if hs_ans is not None else None,
        "chosen_prob": chosen_prob,
        "entropy": entropy,
        "margin": margin,
        "time_s": time.time() - t0,
        "gen_s": gen_s,
        "peak_mem_gb": peak_mem_gb(),
        "model": MODEL_TAG,
        "category": sample.get("category"),
        "video_path": sample.get("video_path"),
        "q_index": sample.get("q_index", 0),
        "role": sample.get("role"),
    }
    return {"hs_ans": hs_ans, "hs_pre": hs_pre, "meta": meta}


def _flush(feat_dir, hs_ans_list, hs_pre_list, meta_rows):
    if not hs_ans_list:
        return
    save_file({"hs_ans": np.stack(hs_ans_list, 0)}, str(feat_dir / "hs_ans.safetensors"))
    save_file({"hs_pre": np.stack(hs_pre_list, 0)}, str(feat_dir / "hs_pre.safetensors"))
    with open(feat_dir / "metadata.jsonl", "w", encoding="utf-8") as f:
        for m in meta_rows:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    conf = {
        "chosen_prob": np.asarray([m["chosen_prob"] for m in meta_rows], np.float32),
        "entropy": np.asarray([m["entropy"] for m in meta_rows], np.float32),
        "margin": np.asarray([m["margin"] for m in meta_rows], np.float32),
    }
    save_file(conf, str(feat_dir / "confidence.safetensors"))
    pd.DataFrame(meta_rows).to_csv(feat_dir / "metadata.csv", index=False)


def _reuse_eh(feat_dir: Path, results_dir: Path):
    import shutil

    feat_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    for name in [
        "hs_ans.safetensors", "hs_pre.safetensors", "confidence.safetensors",
        "metadata.csv", "metadata.jsonl", "predictions.json", "metadata.parquet",
    ]:
        src = EH_SRC / name
        dst = feat_dir / name
        if src.exists() and not dst.exists():
            try:
                dst.symlink_to(src)
            except Exception:
                shutil.copy2(src, dst)
    meta = pd.read_csv(feat_dir / "metadata.csv")
    if "dataset" not in meta.columns:
        meta["dataset"] = "EventHallusion"
    if "subtask" not in meta.columns:
        meta["subtask"] = meta["split"] if "split" in meta.columns else "eh"
    if "group_key" not in meta.columns:
        meta["group_key"] = meta["video_id"]
    if "pred_norm" not in meta.columns and "prediction" in meta.columns:
        meta["pred_norm"] = meta["prediction"]
    meta.to_csv(feat_dir / "metadata.csv", index=False)
    stats = {
        "model": MODEL_TAG,
        "dataset": "EventHallusion",
        "n": int(len(meta)),
        "reused": True,
        "error_rate": float(meta["hallucinated"].mean()) if "hallucinated" in meta.columns else None,
    }
    json.dump(stats, open(results_dir / "extract_stats.json", "w"), indent=2)
    print("[extract] EventHallusion reused", stats, flush=True)
    return feat_dir, results_dir, None


def run_extract(
    cfg_path: str | Path,
    dataset: str,
    limit: int | None = None,
    bundle=None,
    subtasks: list[str] | None = None,
):
    cfg_path = Path(cfg_path)
    cfg = load_yaml_config(cfg_path)
    set_seeds(int(cfg["seed"]))
    helpers = load_score_helpers(cfg)

    root = ROOT / cfg["root_dir"] / dataset
    feat_dir = root / "features"
    results_dir = root / "results"
    feat_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    if dataset == "EventHallusion" and (EH_SRC / "hs_pre.safetensors").exists():
        if not (feat_dir / "hs_pre.safetensors").exists():
            return _reuse_eh(feat_dir, results_dir)
        return feat_dir, results_dir, bundle

    samples = build_dataset(dataset, cfg)
    if subtasks:
        allow = set(subtasks)
        samples = [s for s in samples if str(s.get("subtask")) in allow]
    if limit is not None:
        samples = samples[:limit]
    print(f"[{MODEL_TAG} extract] {dataset} n={len(samples)} subtasks={subtasks or 'ALL'}", flush=True)

    meta_path = feat_dir / "metadata.jsonl"
    done = set()
    hs_ans_list, hs_pre_list, meta_rows = [], [], []
    if meta_path.exists() and (feat_dir / "hs_ans.safetensors").exists():
        from safetensors.numpy import load_file

        old = load_file(str(feat_dir / "hs_ans.safetensors"))
        old_pre = load_file(str(feat_dir / "hs_pre.safetensors"))
        old_meta = [json.loads(l) for l in open(meta_path) if l.strip()]
        for i, m in enumerate(old_meta):
            hs_ans_list.append(old["hs_ans"][i])
            hs_pre_list.append(old_pre["hs_pre"][i])
            meta_rows.append(m)
            done.add(m["question_id"])
        print(f"[resume] {len(done)} done", flush=True)

    pending = [s for s in samples if s["question_id"] not in done]
    if pending and bundle is None:
        bundle = build_model(cfg)

    err_path = results_dir / "extract_errors.jsonl"
    sample_timeout = int(cfg.get("sample_timeout_s", 180))

    def _timeout_handler(signum, frame):
        raise TimeoutError(f"sample exceeded {sample_timeout}s")

    for sample in tqdm(pending, desc=f"{dataset}"):
        try:
            if not Path(sample["video_path"]).exists():
                raise FileNotFoundError(sample["video_path"])
            old_h = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(sample_timeout)
            try:
                rec = extract_one(bundle, sample, cfg, helpers, capture_hs=True)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_h)
        except Exception as e:
            print(f"FAIL {sample['question_id']}: {e}", flush=True)
            with open(err_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"question_id": sample["question_id"], "error": repr(e)}) + "\n")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        hs_ans_list.append(rec["hs_ans"])
        hs_pre_list.append(rec["hs_pre"])
        meta_rows.append(rec["meta"])
        if len(meta_rows) % 10 == 0:
            _flush(feat_dir, hs_ans_list, hs_pre_list, meta_rows)
            print(
                f"[ckpt] {dataset} n={len(meta_rows)} halluc="
                f"{np.mean([m['hallucinated'] for m in meta_rows]):.3f} "
                f"mem={peak_mem_gb():.1f}GB",
                flush=True,
            )

    _flush(feat_dir, hs_ans_list, hs_pre_list, meta_rows)
    df = pd.DataFrame(meta_rows)
    stats = {
        "model": MODEL_TAG,
        "dataset": dataset,
        "n": len(df),
        "n_hs": int(hs_ans_list[0].shape[0]) if hs_ans_list else None,
        "hidden": int(hs_ans_list[0].shape[1]) if hs_ans_list else None,
        "error_rate": float(df["hallucinated"].mean()) if len(df) else None,
        "by_subtask": df.groupby("subtask")["hallucinated"].agg(["count", "sum", "mean"]).reset_index()
            .rename(columns={"sum": "n_halluc", "mean": "error_rate"}).to_dict(orient="records")
            if len(df) and "subtask" in df.columns else [],
        "mean_time_s": float(df["time_s"].mean()) if len(df) else None,
        "max_peak_mem_gb": float(df["peak_mem_gb"].max()) if len(df) else None,
        "reused": False,
    }
    json.dump(stats, open(results_dir / "extract_stats.json", "w"), indent=2)
    print(f"[extract] {dataset} done", stats, flush=True)
    return feat_dir, results_dir, bundle


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subtasks", nargs="*", default=None)
    args = ap.parse_args()
    run_extract(args.config, args.dataset, limit=args.limit, subtasks=args.subtasks)
