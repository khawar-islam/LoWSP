#!/usr/bin/env python3
"""Sample builders for the 5 hallucination datasets (Qwen2.5-VL full_results)."""
from __future__ import annotations

import json
import re
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Any

from hallu_probe.data_vidhalluc import (
    build_candidate_pool,
    resolve_lmu,
    select_samples,
    video_id_from_clip,
)

VH_CATS = [
    ("object_relation", "object_relation/object_relation.json", "object_relation/videos"),
    ("temporal", "temporal/temporal.json", "temporal/videos"),
    ("semantic_detail", "semantic_detail/semantic_detail.json", "semantic_detail/videos"),
    ("external_factual", "external_factual/external_factual.json", "external_factual/videos"),
    ("external_nonfactual", "external_nonfactual/external_nonfactual.json", "external_nonfactual/videos"),
    ("fact_detect", "fact_detect/fact_detect.json", "fact_detect/videos"),
]


def _load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_eventhallusion(cfg: dict) -> list[dict]:
    from hallu_probe.eh_layers.extract_eh import build_eh_samples
    samples = build_eh_samples({**cfg, "pred_path": cfg.get("pred_path", "/tmp/none.json"),
                                "reuse_predictions": False})
    for s in samples:
        s["dataset"] = "EventHallusion"
        s["subtask"] = s.get("split", "eh")
        s["group_key"] = s["video_id"]
        s["option_mode"] = "yesno"
        s["max_new_tokens"] = int(cfg.get("max_new_tokens", 32))
        s["score_kind"] = "eh_yesno"
    return samples


def build_vidhalluc(cfg: dict) -> list[dict]:
    # phase-1 style selection
    local = {
        **cfg,
        "reuse_predictions": False,
        "pred_path": str(Path("/tmp") / "vidhalluc_pred_unused.json"),
        "max_new_tokens_yesno_mcq": int(cfg.get("max_new_tokens", 32)),
        "max_new_tokens_tsh": int(cfg.get("max_new_tokens_tsh", 128)),
    }
    samples = select_samples(local)
    for s in samples:
        s["dataset"] = "VidHalluc"
        s["group_key"] = s.get("video_id") or s.get("group_key")
        s["score_kind"] = {
            "ACH-BQA": "vidhalluc_bqa",
            "ACH-MCQ": "vidhalluc_mcq",
            "TSH": "vidhalluc_tsh",
        }.get(s["subtask"], "exact")
        if s["subtask"] == "TSH":
            s["option_mode"] = "tsh"
            s["max_new_tokens"] = int(cfg.get("max_new_tokens_tsh", 128))
        elif s["subtask"] == "ACH-MCQ":
            s["option_mode"] = "abcd"
            s["max_new_tokens"] = int(cfg.get("max_new_tokens", 32))
        else:
            s["option_mode"] = "yesno"
            s["max_new_tokens"] = int(cfg.get("max_new_tokens", 32))
    return samples


def build_videohallucer(cfg: dict) -> list[dict]:
    lmu = resolve_lmu(cfg)
    root = lmu / "VideoHallucer"
    samples = []
    for cat, rel_json, rel_vid in VH_CATS:
        paired = _load_json(root / rel_json)
        vid_dir = root / rel_vid
        for i, qa_dct in enumerate(paired):
            for role in ("basic", "hallucination"):
                q = qa_dct[role]["question"]
                prompt = f"{q}\nAnswer the question using 'yes' or 'no'."
                samples.append({
                    "dataset": "VideoHallucer",
                    "subtask": cat,
                    "question_id": f"vh:{cat}:{i}:{role}",
                    "video_id": Path(qa_dct[role]["video"]).stem,
                    "group_key": f"{cat}:{i}",
                    "video_path": str(vid_dir / qa_dct[role]["video"]),
                    "prompt": prompt,
                    "gt": qa_dct[role]["answer"],
                    "role": role,
                    "pair_idx": i,
                    "option_mode": "yesno",
                    "max_new_tokens": int(cfg.get("max_new_tokens", 32)),
                    "score_kind": "vh_yesno",
                    "q_index": 0 if role == "basic" else 1,
                    "category": cat,
                    "split": cat,
                })
    return samples


def build_vidhal(cfg: dict) -> list[dict]:
    lmu = resolve_lmu(cfg)
    root = lmu / "VidHal"
    ann = _load_json(root / "code" / "vidhal" / "annotations.json")
    options = _load_json(root / "code" / "vidhal" / "options.json")
    video_root = root / "videos" / "videos"
    option_display_order = {vid: OrderedDict(opts) for vid, opts in options.items()}

    mcqa_system = (
        "You are provided with a video and a set of several captions. "
        "Your task is to watch the video provided carefully, and select the caption that best describes the video. "
        "Provide your answer only as a single letter representing the option whose caption that best describes the video, without any explanation."
    )
    mcqa_main = "Watch the video provided, and choose the option whose caption describes the video most accurately."

    samples = []
    for ex in ann:
        video_id = ex["video"]
        captions = ex["captions"]
        option_to_rank = option_display_order[video_id]
        options_prompt = "\n".join([f"{opt}. {captions[rank]}" for opt, rank in option_to_rank.items()])
        prompt = f"{mcqa_system}\n{mcqa_main}\n\n{options_prompt}"
        answer = {v: k for k, v in option_to_rank.items()}["1"]
        samples.append({
            "dataset": "VidHal",
            "subtask": "mcqa",
            "question_id": f"vidhal:mcqa:{video_id}",
            "video_id": video_id,
            "group_key": video_id,
            "video_path": str(video_root / f"{video_id}.mp4"),
            "prompt": prompt,
            "gt": answer,
            "gt_phrase": captions["1"],
            "aspect": ex.get("aspect"),
            "option_mode": "abc",
            "max_new_tokens": int(cfg.get("max_new_tokens", 32)),
            "score_kind": "vidhal_mcqa",
            "q_index": 0,
            "category": ex.get("aspect"),
            "split": "mcqa",
        })
    return samples


def build_elv(cfg: dict) -> list[dict]:
    lmu = resolve_lmu(cfg)
    root = lmu / "ELV-Halluc"
    failed = set()
    fp = root / "failed_ids.txt"
    if fp.exists():
        failed = {x.strip() for x in fp.read_text().splitlines() if x.strip()}
    rows = [json.loads(l) for l in open(root / "ELV_Halluc.jsonl", encoding="utf-8")]
    samples = []
    for i, row in enumerate(rows):
        if row["id"] in failed:
            continue
        vpath = root / "videos" / row["video"]
        if not vpath.exists():
            vpath = root / "videos" / f"{row['id']}.mp4"
        gt = "Yes" if row["caption_type"] == "ground_truth" else "No"
        samples.append({
            "dataset": "ELV-Halluc",
            "subtask": row.get("caption_type", "elv"),
            "question_id": f"elv:{i}:{row['id']}",
            "video_id": row["id"],
            "group_key": row["id"],
            "video_path": str(vpath),
            "prompt": row["question"],
            "gt": gt,
            "caption_type": row.get("caption_type"),
            "option_mode": "yesno",
            "max_new_tokens": int(cfg.get("max_new_tokens", 32)),
            "score_kind": "elv_yesno",
            "q_index": 0,
            "category": row.get("caption_type"),
            "split": row.get("caption_type", "elv"),
            "row_index": i,
        })
    return samples


BUILDERS = {
    "EventHallusion": build_eventhallusion,
    "VidHalluc": build_vidhalluc,
    "VideoHallucer": build_videohallucer,
    "VidHal": build_vidhal,
    "ELV-Halluc": build_elv,
}


def build_dataset(name: str, cfg: dict) -> list[dict]:
    if name not in BUILDERS:
        raise KeyError(name)
    return BUILDERS[name](cfg)


# -------------------- scoring --------------------

def _norm_yesno(s: str) -> str:
    s = (s or "").strip().lower()
    if re.search(r"\byes\b", s):
        return "yes"
    if re.search(r"\bno\b", s):
        return "no"
    return s.split()[0] if s.split() else ""


def score_sample(sample: dict, prediction: str, helpers: dict | None = None) -> tuple[int, str]:
    """Return (correct:0/1, pred_norm)."""
    kind = sample.get("score_kind", "exact")
    pred = prediction or ""
    gt = sample.get("gt")

    if kind == "eh_yesno":
        eval_bin = helpers["eh_eval"]
        pred_norm = eval_bin.extract_pred(pred)
        return int(gt == pred_norm), pred_norm

    if kind == "vh_yesno":
        hit = 1 if re.search(rf"\b({re.escape(str(gt))})\b", pred, re.IGNORECASE) else 0
        return hit, _norm_yesno(pred)

    if kind == "elv_yesno":
        yn = _norm_yesno(pred)
        gtn = str(gt).strip().lower()
        return int(yn == gtn and yn in ("yes", "no")), yn

    if kind == "vidhal_mcqa":
        m = re.search(r"\b[a-cA-C]\b", pred)
        parsed = m.group(0).upper() if m else pred.strip().upper()[:1]
        phrase = (sample.get("gt_phrase") or "").lower().strip(".")
        ok = int(parsed == gt) or int(phrase in pred.lower()) if phrase else int(parsed == gt)
        return ok, parsed

    if kind == "vidhalluc_bqa":
        from hallu_probe.data_vidhalluc import score_bqa_clip, normalize_bqa_pred
        return int(score_bqa_clip(pred, gt)), normalize_bqa_pred(pred)

    if kind == "vidhalluc_mcq":
        eval_mcq = helpers["vh_mcq"]
        item = {
            "Question": sample.get("prompt", ""),
            "Choices": sample.get("choices") or {},
            "Correct Answer": gt,
            "Model Answer": pred,
        }
        ok = helpers["score_mcq"](item, eval_mcq)
        return int(ok), pred.strip()[:8]

    if kind == "vidhalluc_tsh":
        eval_tsh = helpers["vh_tsh"]
        ok = helpers["score_tsh"](pred, gt, eval_tsh)
        matched = eval_tsh.model_answer_to_correct_answer(pred or "")
        return int(ok), matched or pred.strip()[:8]

    # fallback exact
    return int(str(pred).strip().upper() == str(gt).strip().upper()), str(pred).strip()


def load_score_helpers(cfg: dict) -> dict:
    import importlib.util
    lmu = resolve_lmu(cfg)
    helpers: dict[str, Any] = {}

    # EH
    path = lmu / "EventHallusion" / "code" / "eval_binary.py"
    spec = importlib.util.spec_from_file_location("eh_eval_binary", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    helpers["eh_eval"] = mod

    # VidHalluc scorers
    from hallu_probe.data_vidhalluc import score_mcq_item, score_tsh_item, vidhalluc_paths
    P = vidhalluc_paths(lmu)
    code = P["code"]
    def _load(name):
        p = code / "eval" / "evaluation" / name
        sp = importlib.util.spec_from_file_location(name.replace(".py", ""), p)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        return m
    try:
        helpers["vh_mcq"] = _load("eval_mcq.py")
        helpers["vh_tsh"] = _load("eval_tsh.py")
        helpers["score_mcq"] = score_mcq_item
        helpers["score_tsh"] = score_tsh_item
    except Exception as e:
        helpers["vh_mcq_err"] = repr(e)
    return helpers
