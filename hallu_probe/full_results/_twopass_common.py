#!/usr/bin/env python3
"""Shared 2-pass (greedy generate -> teacher-forced forward) extraction core.

Mirrors `minicpm46/extract_all.py` / `llavaov7b/extract_all.py` exactly (same metadata schema,
hs_ans/hs_pre layout, confidence features, flush + resume, per-sample SIGALRM timeout) so that the
four small-model backbones (MiniCPM-V-4.7-1B, Qwen3.5-4B, VideoChat3-4B, WeMM-Video-4B) plug into the
unchanged partition / fa_focus / profiler / WSP / eval pipeline. Each model module supplies only
`build_model`, `prepare_inputs` and `generate_answer` through a `ModelSpec`.
"""
from __future__ import annotations

import io
import json
import signal
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from safetensors.numpy import load_file, save_file
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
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

# Per-token side tensors emitted by processors that must be extended (with text=0) when the answer
# tokens are appended for teacher forcing (canvas / interleaved M-RoPE reads them).
PER_TOKEN_KEYS = ("mm_token_type_ids", "token_type_ids")


@dataclass
class ModelSpec:
    tag: str
    build_model: Callable[[dict], dict]
    prepare_inputs: Callable[..., dict]
    generate_answer: Callable[..., tuple[str, torch.Tensor]]
    forward_extra: Callable[[dict], dict] = field(default=lambda cfg: {})


def to_model_inputs(bundle: dict, inputs: Any) -> dict[str, Any]:
    """Processor output -> CPU dict with floating tensors cast to the model dtype."""
    model_dtype = next(bundle["model"].parameters()).dtype
    out: dict[str, Any] = {}
    for k, v in dict(inputs).items():
        if torch.is_tensor(v):
            if v.is_floating_point():
                v = v.to(dtype=model_dtype)
            out[k] = v.detach().cpu()
        else:
            out[k] = v
    return out


def to_device(inputs: dict[str, Any], device) -> dict[str, Any]:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}


def model_device(bundle: dict):
    return next(bundle["model"].parameters()).device


def greedy_generate(bundle: dict, inputs: dict, max_new_tokens: int, **gen_extra) -> tuple[str, torch.Tensor]:
    gpu_inp = to_device(inputs, model_device(bundle))
    with torch.no_grad():
        generated = bundle["model"].generate(
            **gpu_inp,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            num_beams=1,
            **gen_extra,
        )
    prompt_len = int(gpu_inp["input_ids"].shape[1])
    ans_ids = generated[:, prompt_len:]
    text = bundle["tokenizer"].batch_decode(ans_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return (text[0] if text else "").strip(), ans_ids[0].detach()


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


def teacher_force_hidden_states(bundle: dict, inputs_cpu: dict, answer_ids: torch.Tensor, extra: dict | None = None):
    device = model_device(bundle)
    inputs = to_device(inputs_cpu, device)
    prompt_len = int(inputs["input_ids"].shape[1])
    if answer_ids.dim() == 1:
        answer_ids = answer_ids.unsqueeze(0)
    answer_ids = answer_ids.to(device)
    if answer_ids.numel() == 0:
        eos = bundle["tokenizer"].eos_token_id or bundle["tokenizer"].pad_token_id
        answer_ids = torch.tensor([[eos]], device=device)
    n_ans = int(answer_ids.shape[1])

    full_ids = torch.cat([inputs["input_ids"], answer_ids], dim=1)
    model_kwargs: dict[str, Any] = {
        "input_ids": full_ids,
        "attention_mask": torch.ones_like(full_ids),
        "output_hidden_states": True,
        "use_cache": False,
        "return_dict": True,
    }
    for k, v in inputs.items():
        if k in ("input_ids", "attention_mask"):
            continue
        if k in PER_TOKEN_KEYS and torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == prompt_len:
            v = torch.cat([v, torch.zeros((v.shape[0], n_ans), dtype=v.dtype, device=v.device)], dim=1)
        model_kwargs[k] = v
    model_kwargs.update(extra or {})

    model = bundle["model"]
    if hasattr(model, "model") and hasattr(model.model, "rope_deltas"):
        model.model.rope_deltas = None  # stale deltas from the preceding generate() must not leak in
    with torch.no_grad():
        outputs = model(**model_kwargs)
    hs = outputs.hidden_states
    if hs is None:
        raise RuntimeError("No hidden_states returned by teacher-forced forward")
    return {
        "prompt_len": prompt_len,
        "answer_ids": answer_ids[0].detach(),
        "final_hidden": hs[-1].detach(),
        "hidden_states": hs,
    }


def lm_head_logits_at(bundle: dict, final_hidden: torch.Tensor, idx: int) -> torch.Tensor:
    h = final_hidden[:, idx: idx + 1, :]
    model = bundle["model"]
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if head is None and hasattr(model, "lm_head"):
        head = model.lm_head
    if head is None:
        raise RuntimeError("Cannot locate lm_head")
    return head(h.to(head.weight.dtype))[0, 0, :].float()


def extract_one(spec: ModelSpec, bundle: dict, sample: dict, cfg: dict, helpers, capture_hs: bool = True) -> dict:
    reset_peak_mem()
    t0 = time.time()
    paths, n_frames = cache_frame_paths(sample["video_path"], int(cfg["n_frames"]))
    inputs = spec.prepare_inputs(bundle, paths, sample["prompt"], cfg, video_path=sample["video_path"])
    max_new = int(sample.get("max_new_tokens") or cfg.get("max_new_tokens", 32))

    t_g = time.time()
    answer, answer_ids = spec.generate_answer(bundle, inputs, max_new, cfg)
    gen_s = time.time() - t_g

    if capture_hs:
        out = teacher_force_hidden_states(bundle, inputs, answer_ids, extra=spec.forward_extra(cfg))
        prompt_len = int(out["prompt_len"])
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
        "gt": sample.get("gt") if not isinstance(sample.get("gt"), dict) else json.dumps(sample.get("gt")),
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
        "model": spec.tag,
        "category": sample.get("category"),
        "video_path": sample.get("video_path"),
        "q_index": sample.get("q_index", 0),
        "role": sample.get("role"),
    }
    return {"hs_ans": hs_ans, "hs_pre": hs_pre, "meta": meta}


def _flush(feat_dir: Path, hs_ans_list, hs_pre_list, meta_rows) -> None:
    if not hs_pre_list:
        return
    save_file({"hs_pre": np.stack(hs_pre_list, 0)}, str(feat_dir / "hs_pre.safetensors"))
    if hs_ans_list and len(hs_ans_list) == len(hs_pre_list):
        save_file({"hs_ans": np.stack(hs_ans_list, 0)}, str(feat_dir / "hs_ans.safetensors"))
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


def run_extract(
    spec: ModelSpec,
    cfg_path: str | Path,
    dataset: str,
    limit: int | None = None,
    bundle=None,
    subtasks: list[str] | None = None,
):
    cfg = load_yaml_config(Path(cfg_path))
    set_seeds(int(cfg["seed"]))
    helpers = load_score_helpers(cfg)

    root = ROOT / cfg["root_dir"] / dataset
    feat_dir = root / "features"
    results_dir = root / "results"
    feat_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    samples = build_dataset(dataset, cfg)
    if subtasks:
        allow = set(subtasks)
        samples = [s for s in samples if str(s.get("subtask")) in allow]
    if limit is not None:
        samples = samples[:limit]
    print(f"[{spec.tag} extract] {dataset} n={len(samples)} subtasks={subtasks or 'ALL'}", flush=True)

    meta_path = feat_dir / "metadata.jsonl"
    done = set()
    hs_ans_list, hs_pre_list, meta_rows = [], [], []
    if meta_path.exists() and (feat_dir / "hs_pre.safetensors").exists():
        old = load_file(str(feat_dir / "hs_ans.safetensors")) if (feat_dir / "hs_ans.safetensors").exists() else None
        old_pre = load_file(str(feat_dir / "hs_pre.safetensors"))
        old_meta = [json.loads(l) for l in open(meta_path) if l.strip()]
        for i, m in enumerate(old_meta):
            hs_pre_list.append(old_pre["hs_pre"][i])
            if old is not None:
                hs_ans_list.append(old["hs_ans"][i])
            meta_rows.append(m)
            done.add(m["question_id"])
        print(f"[resume] {len(done)} done", flush=True)

    pending = [s for s in samples if s["question_id"] not in done]
    if pending and bundle is None:
        bundle = spec.build_model(cfg)

    err_path = results_dir / "extract_errors.jsonl"
    sample_timeout = int(cfg.get("sample_timeout_s", 240))

    def _timeout_handler(signum, frame):
        raise TimeoutError(f"sample exceeded {sample_timeout}s")

    for sample in tqdm(pending, desc=f"{dataset}"):
        try:
            if not Path(sample["video_path"]).exists():
                raise FileNotFoundError(sample["video_path"])
            old_h = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(sample_timeout)
            try:
                rec = extract_one(spec, bundle, sample, cfg, helpers, capture_hs=True)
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
        hs_pre_list.append(rec["hs_pre"])
        if rec["hs_ans"] is not None:
            hs_ans_list.append(rec["hs_ans"])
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
        "model": spec.tag,
        "dataset": dataset,
        "n": len(df),
        "n_hs": int(hs_pre_list[0].shape[0]) if hs_pre_list else None,
        "hidden": int(hs_pre_list[0].shape[1]) if hs_pre_list else None,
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


def cli(spec: ModelSpec, default_cfg: Path) -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(default_cfg))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subtasks", nargs="*", default=None)
    a = ap.parse_args()
    run_extract(spec, a.config, a.dataset, limit=a.limit, subtasks=a.subtasks)


# ---------------------------------------------------------------- video timing / packaging helpers
_DURATION_CACHE: dict[str, float | None] = {}


def video_duration_s(video_path: str | Path | None) -> float | None:
    """Container duration in seconds via OpenCV (metadata only, no decode); None if unknown."""
    if not video_path:
        return None
    key = str(video_path)
    if key in _DURATION_CACHE:
        return _DURATION_CACHE[key]
    dur = None
    try:
        import cv2

        cap = cv2.VideoCapture(key)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        cap.release()
        if fps > 0 and n > 0:
            dur = n / fps
    except Exception:
        dur = None
    _DURATION_CACHE[key] = dur
    return dur


def frame_sampling_fps(video_path: str | Path | None, n_frames: int, default: float = 1.0) -> float:
    """Effective fps of the uniformly sampled cached frames (n_frames / duration) for timestamped prompts."""
    dur = video_duration_s(video_path)
    if dur and dur > 0 and n_frames > 0:
        return float(min(max(n_frames / dur, 0.05), 60.0))
    return float(default)


def frames_to_zip_bytes(frame_paths: list[str]) -> bytes:
    """In-memory STORED zip of cached frame files named 00000.jpg, 00001.jpg, ... (sorted order preserved)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for i, p in enumerate(frame_paths):
            ext = Path(p).suffix.lower() or ".jpg"
            zf.write(p, arcname=f"{i:05d}{ext}")
    return buf.getvalue()
