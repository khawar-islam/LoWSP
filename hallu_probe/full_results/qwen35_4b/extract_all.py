#!/usr/bin/env python3
"""Extract Qwen3.5-4B (DENSE) predictions + pre/ans hidden states for hallucination benchmarks.

Native transformers `Qwen3_5ForConditionalGeneration` (hybrid Gated DeltaNet + full attention, dense
MLP, H=2560, 32 layers, tied embeddings). Same frame protocol as the Qwen3.5-35B-A3B backbone
(32 cached frames as multi-image content) with `enable_thinking=False` forced in the chat template,
but the simpler 2-pass generate + teacher-forced forward (no vision-embedding cache).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from hallu_probe.full_results import _twopass_common as C  # noqa: E402

MODEL_TAG = "Qwen3.5-4B"


def build_model(cfg: dict):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    model_path = cfg["model_path"]
    if not Path(model_path).exists():
        model_path = cfg.get("hf_id") or model_path
    attn = cfg.get("attn_implementation", "sdpa")
    print(f"[load] {model_path} attn={attn}", flush=True)
    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attn,
    )
    model.eval()
    return {"model": model, "processor": processor, "tokenizer": processor.tokenizer}


def prepare_inputs(bundle, frame_paths: list[str], prompt: str, cfg: dict | None = None, video_path: str | None = None):
    cfg = cfg or {}
    content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in frame_paths]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    kw = {}
    if cfg.get("image_max_pixels"):
        kw["images_kwargs"] = {"max_pixels": int(cfg["image_max_pixels"])}
    try:
        inputs = bundle["processor"].apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            **kw,
        )
    except Exception as e:
        raise RuntimeError(f"[{MODEL_TAG}] prepare_inputs failed (multi-image apply_chat_template): {type(e).__name__}: {e}") from e
    return C.to_model_inputs(bundle, inputs)


def generate_answer(bundle, inputs, max_new_tokens: int, cfg: dict | None = None):
    return C.greedy_generate(bundle, inputs, max_new_tokens)


SPEC = C.ModelSpec(tag=MODEL_TAG, build_model=build_model, prepare_inputs=prepare_inputs, generate_answer=generate_answer)
option_token_ids = C.option_token_ids


def teacher_force_hidden_states(bundle, inputs, answer_ids, cfg: dict | None = None):
    return C.teacher_force_hidden_states(bundle, inputs, answer_ids)


def extract_one(bundle, sample: dict, cfg: dict, helpers, capture_hs: bool = True) -> dict:
    return C.extract_one(SPEC, bundle, sample, cfg, helpers, capture_hs=capture_hs)


def run_extract(cfg_path, dataset: str, limit: int | None = None, bundle=None, subtasks: list[str] | None = None):
    return C.run_extract(SPEC, cfg_path, dataset, limit=limit, bundle=bundle, subtasks=subtasks)


if __name__ == "__main__":
    C.cli(SPEC, Path(__file__).parent / "config.yaml")
