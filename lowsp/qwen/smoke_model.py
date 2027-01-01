#!/usr/bin/env python3
"""Verify Qwen3.5-0.8B video input and record model metadata."""
from __future__ import annotations

import json
import math
import pickle
import struct
import sys
import time
from pathlib import Path

from lowsp.runtime import REPO, bind

CFG, OUT = bind()
ROOT = REPO


def main():
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from safetensors import safe_open

    from lowsp.qwen.qwen_model import (
        MODEL_PATH, REVISION, cache_frame_paths, check_gpu, extract_one,
        generate_captured, get_adapter, load_cfg,
    )
    model_path = MODEL_PATH
    revision = REVISION
    from hallu_probe.extract import set_seeds
    from hallu_probe.full_results.qwen25vl32.datasets import load_score_helpers
    from hallu_probe.wsp.astra.driver import hashlib_model
    from hallu_probe.frames import sample_frame_indices

    check_gpu()
    cfg = load_cfg()
    set_seeds(0)
    adapter = get_adapter()
    b = adapter.bundle
    model = b["model"]
    helpers = load_score_helpers(cfg)
    held = pickle.load(open(OUT / "samples.pkl", "rb"))
    conf = json.loads((Path(model_path) / "config.json").read_text())

    ckpt_params = 0
    ckpt_mtp = 0
    for p in sorted(Path(model_path).glob("*.safetensors")):
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                n = math.prod(f.get_slice(k).get_shape())
                ckpt_params += n
                if k.startswith("mtp."):
                    ckpt_mtp += n

    info = {
        "hf_id": "Qwen/Qwen3.5-0.8B",
        "revision": revision,
        "local_path": model_path,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "parameter_count_loaded_unique": int(sum(p.numel() for p in model.parameters())),
        "parameter_count_checkpoint": int(ckpt_params),
        "parameter_count_checkpoint_mtp": int(ckpt_mtp),
        "num_hidden_layers": conf["text_config"]["num_hidden_layers"],
        "hidden_size": conf["text_config"]["hidden_size"],
        "max_position_embeddings": conf["text_config"]["max_position_embeddings"],
        "adapter": adapter.metadata_dict(),
        "eligible_params": adapter.eligible_params,
        "n_frames": cfg["n_frames"],
        "generation_config": model.generation_config.to_dict(),
        "yes_token_id": b["tokenizer"].encode("Yes", add_special_tokens=False),
        "no_token_id": b["tokenizer"].encode("No", add_special_tokens=False),
    }
    sha = hashlib_model(model)
    info["pristine_sha256"] = sha
    (OUT / "pristine_model_sha.json").write_text(json.dumps({"pristine_sha256": sha}, indent=2))

    chosen, seen = [], set()
    for s in held:
        key = (s["bench"], s["subtask"] if s["bench"] == "VidHalluc" else "")
        if key not in seen:
            seen.add(key)
            chosen.append(s)

    tests = []
    for s in chosen:
        rec = extract_one(b, s, cfg, helpers, capture_hs=True)
        m = rec["meta"]
        paths, n = cache_frame_paths(s["video_path"], 32)
        ims = [Image.open(p).convert("RGB") for p in paths]

        # Native video input, with timestamps corresponding to the sampled frames.
        import av
        with av.open(s["video_path"]) as c:
            st = c.streams.video[0]
            fps = float(st.average_rate) if st.average_rate else None
            total = int(st.frames or 0)
        from transformers.video_utils import VideoMetadata
        meta_v = None
        if fps and total:
            meta_v = VideoMetadata(total_num_frames=total, fps=fps,
                                   frames_indices=sample_frame_indices(total, 32),
                                   width=ims[0].width, height=ims[0].height)
        arr = np.stack([np.asarray(im) for im in ims])
        messages = [{"role": "user", "content": [
            {"type": "video", "video": arr},
            {"type": "text", "text": s["prompt"]},
        ]}]
        text = b["processor"].apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        kw = dict(text=[text], videos=[arr], do_sample_frames=False, return_tensors="pt")
        if meta_v is not None:
            kw["video_metadata"] = [meta_v]
        vin = b["processor"](**kw)
        vin = {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in vin.items()}
        t0 = time.time()
        va, _, vl, _, _ = generate_captured(b, vin, int(s.get("max_new_tokens") or 32), False)
        grid = vin["video_grid_thw"][0].tolist()
        tests.append({
            "question_id": s["question_id"],
            "bench": s["bench"],
            "subtask": str(s["subtask"]),
            "gt": str(s["gt"]),
            "n_frames": n,
            "pipeline_video": {
                "prediction": m["prediction"], "pred_norm": str(m["pred_norm"]),
                "prompt_len": m["prompt_len"], "logit_yes": m["logit_yes"],
                "logit_no": m["logit_no"], "time_s": m["time_s"],
                "hidden_shape": list(rec["hs_pre"].shape),
            },
            "native_video": {
                "prediction": va, "prompt_len": int(vin["input_ids"].shape[1]),
                "video_grid_thw": grid,
                "frames_encoded": int(grid[0] * conf["vision_config"]["temporal_patch_size"]),
                "time_s": time.time() - t0,
            },
        })
        print(json.dumps(tests[-1]), flush=True)
        del vin

    # Compare captured prefill states with a separate prompt-only forward pass.
    s = chosen[0]
    rec = extract_one(b, s, cfg, helpers, capture_hs=True)
    from lowsp.qwen.qwen_model import prepare_inputs
    paths, _ = cache_frame_paths(s["video_path"], 32)
    inp = prepare_inputs(b, paths, s["prompt"], cfg, s["video_path"])
    with torch.no_grad():
        o = model(**inp, output_hidden_states=True, use_cache=False, return_dict=True, logits_to_keep=1)
    ref = np.stack([h[0, -1].float().cpu().numpy() for h in o.hidden_states]).astype(np.float32)
    got = rec["hs_pre"].astype(np.float32)
    cos = [float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))) for x, y in zip(ref, got)]
    lg = o.logits[0, -1].float()
    info["capture_check"] = {
        "min_cosine_hidden_states": min(cos),
        "max_abs_hidden_diff": float(np.abs(ref - got).max()),
        "captured_logit_yes": rec["meta"]["logit_yes"],
        "forward_logit_yes": float(lg[info["yes_token_id"][0]]),
        "captured_logit_no": rec["meta"]["logit_no"],
        "forward_logit_no": float(lg[info["no_token_id"][0]]),
    }
    assert min(cos) > 0.99, info["capture_check"]
    info["smoke_tests"] = tests
    (OUT / "model_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info["capture_check"], indent=2))
    print("MODEL SMOKE PASSED")


if __name__ == "__main__":
    main()
