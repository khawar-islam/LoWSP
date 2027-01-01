#!/usr/bin/env python3
"""Qwen3.5-0.8B input, greedy generation, and pre-generation capture."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from lowsp.runtime import REPO, bind

CFG, OUT = bind()
ROOT = REPO
MODEL_PATH = str(Path(CFG["model_path"]).expanduser())
REVISION = str(CFG.get("revision") or "")

import numpy as np
import torch
from PIL import Image

from hallu_probe import frames as _frames

_original_cache_frame_paths = _frames.cache_frame_paths


def cache_frame_paths(video_path, n_frames=32, **kwargs):
    vp = Path(video_path)
    key = f"{vp.stem}__{n_frames}f"
    old = _frames.FRAME_CACHE / vp.parent.name / key
    if (old / "_ok").exists():
        paths = sorted(old.glob("frame_*.jpg"))
        if paths:
            return [str(p) for p in paths], len(paths)
    new = OUT / "frame_cache" / vp.parent.name / key
    if (new / "_ok").exists():
        paths = sorted(new.glob("frame_*.jpg"))
        if paths:
            return [str(p) for p in paths], len(paths)
    ims, _ = _frames.extract_frames(vp, n_frames)
    return _frames._save_frames(ims, new)


def load_cfg():
    from hallu_probe.data_vidhalluc import load_yaml_config
    return load_yaml_config(OUT / "config.yaml")


def build_model(cfg: dict):
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    model_path = cfg["model_path"]
    print(f"[load] {model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation=cfg.get("attn_implementation", "sdpa"),
        device_map="cuda",
        local_files_only=True,
    )
    model.eval()
    # The released checkpoint omits generation_config.json; stop at the chat end-of-turn token.
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    if tokenizer.eos_token_id not in eos:
        eos.append(tokenizer.eos_token_id)
    model.generation_config.eos_token_id = eos
    model.generation_config.do_sample = False
    return {"model": model, "processor": processor, "tokenizer": tokenizer}


_VIDEO_META = {}


def video_metadata(video_path, n_frames, width, height):
    """Timestamps for the uniformly sampled frames."""
    from transformers.video_utils import VideoMetadata

    key = (str(video_path), int(n_frames))
    if key not in _VIDEO_META:
        fps, total = None, 0
        try:
            from decord import VideoReader, cpu
            vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
            total = len(vr)
            fps = float(vr.get_avg_fps())
            del vr
        except Exception:
            import av
            with av.open(str(video_path)) as c:
                st = c.streams.video[0]
                fps = float(st.average_rate) if st.average_rate else None
                total = int(st.frames or 0)
        if not fps or not total or not np.isfinite(fps):
            raise RuntimeError(f"Could not read video timing for {video_path}")
        _VIDEO_META[key] = (fps, total)
    fps, total = _VIDEO_META[key]
    return VideoMetadata(
        total_num_frames=total, fps=fps,
        frames_indices=_frames.sample_frame_indices(total, n_frames),
        width=width, height=height,
    )


def prepare_cpu(bundle, frame_paths, prompt, cfg, video_path):
    ims = [Image.open(p).convert("RGB") for p in frame_paths]
    arr = np.stack([np.asarray(im) for im in ims])
    messages = [{"role": "user", "content": [
        {"type": "video", "video": arr},
        {"type": "text", "text": prompt},
    ]}]
    processor = bundle["processor"]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(cfg.get("enable_thinking", False)),
    )
    meta = video_metadata(video_path, int(cfg["n_frames"]), ims[0].width, ims[0].height)
    if len(meta.frames_indices) != len(frame_paths):
        # Some containers report more frames than can actually be decoded.
        # Use the same PyAV fallback that produced the cached frames.
        import av

        with av.open(str(video_path)) as c:
            st = c.streams.video[0]
            decoded = [float(f.time) if f.time is not None else None for f in c.decode(video=0)]
        idx = _frames.sample_frame_indices(len(decoded), int(cfg["n_frames"]))
        assert len(idx) == len(frame_paths), (video_path, len(idx), len(frame_paths))
        meta.total_num_frames = len(decoded)
        meta.frames_indices = idx
    assert len(meta.frames_indices) == len(frame_paths), (video_path, len(meta.frames_indices), len(frame_paths))
    inputs = processor(
        text=[text],
        videos=[arr],
        video_metadata=[meta],
        do_sample_frames=False,
        return_tensors="pt",
    )
    limit = int(bundle["model"].config.text_config.max_position_embeddings)
    n = int(inputs["input_ids"].shape[1])
    if n + 128 > limit:
        raise RuntimeError(f"Input length {n} exceeds context limit {limit}")
    return {k: v for k, v in inputs.items()}


def prepare_inputs(bundle, frame_paths, prompt, cfg, video_path):
    device = next(bundle["model"].parameters()).device
    inputs = prepare_cpu(bundle, frame_paths, prompt, cfg, video_path)
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}


def generate_captured(bundle, inputs, max_new_tokens: int, capture_hs: bool = False):
    """Greedy generation; capture logits and hidden states from the prompt prefill."""
    model = bundle["model"]
    lm = model.model.language_model
    n = int(inputs["input_ids"].shape[1])
    cap = {"hs": {}}
    handles = []

    def head_hook(mod, inp, out):
        if "logits" not in cap:
            cap["logits"] = out[0, -1].detach().float().clone()

    def emb_hook(mod, inp, out):
        if "emb" not in cap:
            cap["emb"] = None

    def layer_hook(i):
        def h(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            if i not in cap["hs"] and o.shape[1] == n:
                cap["hs"][i] = o[0, -1].detach().float().clone()
        return h

    def layer0_pre(mod, args, kwargs):
        if "emb0" not in cap:
            x = args[0] if args else kwargs["hidden_states"]
            cap["emb0"] = x[0, -1].detach().float().clone()

    def norm_hook(mod, inp, out):
        if "final" not in cap:
            cap["final"] = out[0, -1].detach().float().clone()

    handles.append(model.lm_head.register_forward_hook(head_hook))
    if capture_hs:
        handles.append(lm.layers[0].register_forward_pre_hook(layer0_pre, with_kwargs=True))
        for i, layer in enumerate(lm.layers):
            handles.append(layer.register_forward_hook(layer_hook(i)))
        handles.append(lm.norm.register_forward_hook(norm_hook))
    try:
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                num_beams=1,
            )
    finally:
        for h in handles:
            h.remove()
    trimmed = generated[0, n:]
    text = bundle["processor"].batch_decode(
        [trimmed], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()
    logits = cap["logits"]
    hs = None
    final_raw = None
    if capture_hs:
        L = len(lm.layers)
        assert len(cap["hs"]) == L
        # Same indexing as MiniCPM: 0 = embeddings, 1..L-1 = decoder outputs, L = final norm.
        vecs = [cap["emb0"]] + [cap["hs"][i] for i in range(L - 1)] + [cap["final"]]
        hs = torch.stack(vecs).cpu().numpy().astype(np.float16)
        final_raw = cap["hs"][L - 1].cpu().numpy().astype(np.float16)
        assert np.isfinite(hs).all() and np.isfinite(final_raw).all()
    return text, trimmed, logits, hs, final_raw


def generate_answer(bundle, inputs, max_new_tokens: int, cfg=None):
    model = bundle["model"]
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            num_beams=1,
        )
    trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], generated)]
    text = bundle["processor"].batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return (text[0] if text else "").strip(), trimmed[0]


def extract_one(bundle, sample, cfg, helpers, capture_hs=True):
    from hallu_probe.extract import confidence_features
    from hallu_probe.full_results.minicpm46.extract_all import option_token_ids
    from hallu_probe.full_results.qwen25vl32.datasets import score_sample

    t0 = time.time()
    paths, n_frames = cache_frame_paths(sample["video_path"], int(cfg["n_frames"]))
    inputs = prepare_inputs(bundle, paths, sample["prompt"], cfg, sample["video_path"])
    max_new = int(sample.get("max_new_tokens") or cfg.get("max_new_tokens", 32))
    t_g = time.time()
    answer, ids, logits, hs, final_raw = generate_captured(bundle, inputs, max_new, capture_hs)
    gen_s = time.time() - t_g
    tok = bundle["tokenizer"]
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]
    yes_l, no_l = float(logits[yes_id]), float(logits[no_id])
    chosen = int(ids[0].item()) if ids.numel() else 0
    opt_ids = option_token_ids(tok, sample.get("option_mode", "yesno"))
    chosen_prob, entropy, margin = confidence_features(logits, chosen, opt_ids)
    correct, pred_norm = score_sample(sample, answer, helpers)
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
        "prompt_len": int(inputs["input_ids"].shape[1]),
        "n_hs": int(hs.shape[0]) if hs is not None else None,
        "hidden": int(hs.shape[1]) if hs is not None else None,
        "chosen_prob": chosen_prob,
        "entropy": entropy,
        "margin": margin,
        "logit_yes": yes_l,
        "logit_no": no_l,
        "logit_lowercase_yes": float(logits[tok.encode("yes", add_special_tokens=False)[0]]),
        "logit_lowercase_no": float(logits[tok.encode("no", add_special_tokens=False)[0]]),
        "first_token_id": chosen,
        "first_token": tok.decode([chosen]),
        "time_s": time.time() - t0,
        "gen_s": gen_s,
        "model": "Qwen3.5-0.8B",
        "category": sample.get("category"),
        "video_path": sample.get("video_path"),
        "q_index": sample.get("q_index", 0),
        "role": sample.get("role"),
    }
    return {"hs_pre": hs, "final_raw": final_raw, "meta": meta}


def install_adapter():
    """Route Qwen3.5-0.8B through the existing ModelAdapter without editing shared code."""
    from hallu_probe.wsp.adapter import ModelAdapter
    from hallu_probe.wsp import toolkit

    _frames.cache_frame_paths = cache_frame_paths
    if getattr(ModelAdapter, "_qwen08_installed", False):
        return
    real_load = ModelAdapter.load
    real_prepare = ModelAdapter.prepare_sample_inputs
    real_generate = ModelAdapter.generate_answer
    import hallu_probe.wsp.adapter as adapter_mod

    def load(self):
        if self.model_id != "qwen35_08b":
            return real_load(self)
        # Use the generic loader with the Qwen3.5 dense builder temporarily replaced.
        import hallu_probe.full_results.qwen35_4b.extract_all as q
        old = q.build_model
        q.build_model = build_model
        try:
            self.family = "qwen3_5"
            return real_load(self)
        finally:
            q.build_model = old

    def prepare_sample_inputs(self, sample):
        if self.model_id != "qwen35_08b":
            return real_prepare(self, sample)
        paths, _ = cache_frame_paths(sample["video_path"], int(self.cfg["n_frames"]))
        return prepare_cpu(self.bundle, paths, sample["prompt"], self.cfg, sample["video_path"])

    def gen(self, gpu_inputs, max_new_tokens):
        if self.model_id != "qwen35_08b":
            return real_generate(self, gpu_inputs, max_new_tokens)
        return generate_answer(self.bundle, gpu_inputs, max_new_tokens, self.cfg)

    ModelAdapter.load = load
    ModelAdapter.prepare_sample_inputs = prepare_sample_inputs
    ModelAdapter.generate_answer = gen
    ModelAdapter._qwen08_installed = True


def get_adapter():
    install_adapter()
    from hallu_probe.wsp.adapter import ModelAdapter
    return ModelAdapter.from_config("qwen35_08b", load_cfg(), load_model=True)


def check_gpu():
    """Use GPU 0 only if no other compute process is running on it."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    if out:
        raise RuntimeError(f"GPU is in use by another compute process:\n{out}")
    return out
