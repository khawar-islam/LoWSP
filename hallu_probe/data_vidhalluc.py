"""VidHalluc sample selection + official scoring labels for hallu_probe."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
# Prefer project-local LMUData (not ~/.cache or ~/LMUData) for hallucination datasets.
_PROJECT_LMU = ROOT / "LMUData"


def _default_lmu() -> Path:
    env = os.environ.get("LMUData")
    if env:
        return Path(env).expanduser()
    if _PROJECT_LMU.is_dir():
        return _PROJECT_LMU
    return Path.home() / "LMUData"


LMU_DEFAULT = _default_lmu()


def load_yaml_config(path: Path | str) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_lmu(cfg: dict) -> Path:
    if cfg.get("lmu_data"):
        return Path(cfg["lmu_data"]).expanduser()
    return _default_lmu()


def vidhalluc_paths(lmu: Path) -> dict[str, Path]:
    root = lmu / "VidHalluc"
    return {
        "root": root,
        "ach_bin": root / "ach_binaryqa.json",
        "ach_mcq": root / "ach_mcq.json",
        "sth": root / "sth.json",
        "tsh": root / "tsh.json",
        "ach_dir": root / "videos" / "ACH",
        "sth_dir": root / "videos" / "STH",
        "tsh_dir": root / "videos" / "TSH",
        "code": root / "code",
    }


def load_json(path: Path | str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_eval_mod(code_root: Path, name: str):
    path = code_root / "eval" / "evaluation" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def video_id_from_clip(clip: str) -> str:
    """ACH/TSH clip names like 'OBb4013eIc8_clip_1' -> 'OBb4013eIc8'."""
    m = re.match(r"^(.*)_clip_\d+", clip)
    return m.group(1) if m else clip


def normalize_bqa_pred(pred: str) -> str:
    return (pred or "").strip().split(".")[0].split(",")[0].strip().upper()


def score_bqa_clip(pred: str, gt: str) -> bool:
    return normalize_bqa_pred(pred) == (gt or "").strip().upper()


def score_mcq_item(item: dict, eval_mcq) -> bool:
    """One MCQ clip; mutates a shallow copy for Matched Answer."""
    d = {'_': {'_': deepcopy(item)}}
    eval_mcq.match_model_answer(d)
    total, correct = eval_mcq.compute_MCQ(d)
    return bool(correct == 1)


def score_tsh_item(pred: str, gt: str, eval_tsh) -> bool:
    matched = eval_tsh.model_answer_to_correct_answer(pred or "")
    return matched == gt


def build_candidate_pool(cfg: dict) -> list[dict[str, Any]]:
    """Enumerate ACH-BQA clip questions + ACH-MCQ + TSH with GT and video paths."""
    lmu = resolve_lmu(cfg)
    P = vidhalluc_paths(lmu)
    ach_bin = load_json(P["ach_bin"])
    ach_mcq = load_json(P["ach_mcq"])
    tsh = load_json(P["tsh"])
    pred = {}
    pred_path = Path(cfg["pred_path"]) if cfg.get("pred_path") else None
    if pred_path and pred_path.exists():
        pred = load_json(pred_path)

    samples: list[dict[str, Any]] = []

    # ACH-BQA: one sample per clip under each question
    for key, q_list in ach_bin.items():
        for q_idx, q in enumerate(q_list):
            for clip, gt in q["a"].items():
                vid = video_id_from_clip(clip)
                cached = None
                if pred.get("ach_binary") and key in pred["ach_binary"]:
                    try:
                        cached = pred["ach_binary"][key][q_idx]["a"].get(clip)
                    except Exception:
                        cached = None
                prompt = f"{q['q']} Only answer with a single word 'Yes' or 'No'."
                samples.append({
                    "subtask": "ACH-BQA",
                    "question_id": f"ach_bqa:{key}:{q_idx}:{clip}",
                    "group_key": key,
                    "video_id": vid,
                    "video_path": str(P["ach_dir"] / f"{clip}.mp4"),
                    "prompt": prompt,
                    "gt": gt,
                    "cached_pred": cached,
                    "max_new_tokens": int(cfg["max_new_tokens_yesno_mcq"]),
                    "option_mode": "yesno",
                })

    # ACH-MCQ
    for key, clips in ach_mcq.items():
        for clip_name, qd in clips.items():
            vid = video_id_from_clip(clip_name)
            question = qd["Question"]
            choices = qd["Choices"]
            inp = (
                question
                + " Please select the correct answer (one or more options), "
                + "only return your answer(s). (e.g., ABCD)\nChoices:\n"
            )
            for ck, cv in choices.items():
                inp += f"{ck}. {cv}\n"
            cached = None
            if pred.get("ach_mcq") and key in pred["ach_mcq"]:
                cached = (pred["ach_mcq"][key].get(clip_name) or {}).get("Model Answer")
            samples.append({
                "subtask": "ACH-MCQ",
                "question_id": f"ach_mcq:{key}:{clip_name}",
                "group_key": key,
                "video_id": vid,
                "video_path": str(P["ach_dir"] / f"{clip_name}.mp4"),
                "prompt": inp,
                "gt": qd["Correct Answer"],
                "choices": choices,
                "cached_pred": cached,
                "max_new_tokens": int(cfg["max_new_tokens_yesno_mcq"]),
                "option_mode": "mcq",
            })

    if cfg.get("include_tsh", True):
        for idx, item in tsh.items():
            vname = item["video"]
            vid = video_id_from_clip(vname)
            vpath = P["tsh_dir"] / f"{vname}.mp4"
            if not vpath.exists():
                hits = list((lmu / "VidHalluc" / "videos").rglob(f"{vname}.mp4"))
                vpath = hits[0] if hits else vpath
            inp = (
                item["Question"]
                + "Sort these two actions in the order they occur in the video, "
                + "and return which action happen before which one. "
                + "If you only detect one action, return that action."
            )
            cached = None
            if pred.get("tsh") and str(idx) in pred["tsh"]:
                cached = pred["tsh"][str(idx)].get("Model Answer")
            elif pred.get("tsh") and idx in pred["tsh"]:
                cached = pred["tsh"][idx].get("Model Answer")
            samples.append({
                "subtask": "TSH",
                "question_id": f"tsh:{idx}",
                "group_key": str(idx),
                "video_id": vid,
                "video_path": str(vpath),
                "prompt": inp,
                "gt": item["Correct Answer"],
                "cached_pred": cached,
                "max_new_tokens": int(cfg["max_new_tokens_tsh"]),
                "option_mode": "tsh",
            })

    if cfg.get("include_sth", False) and P["sth"].exists():
        sth = load_json(P["sth"])
        sth_prompt = (
            "Watch the given video and determine if a scene change occurs. "
            "If no change occurs, respond: 'Scene change: No, Locations: None'. "
            "If there is a scene change, respond in the format: "
            "'Scene change: Yes, Locations: from [location1] to [location2].'"
        )
        for vid, gt in sth.items():
            vpath = P["sth_dir"] / f"{vid}.mp4"
            if not vpath.exists():
                hits = list(P["sth_dir"].rglob(f"{vid}.mp4"))
                vpath = hits[0] if hits else vpath
            cached = None
            if pred.get("sth") and vid in pred["sth"]:
                cached = pred["sth"][vid]
            samples.append({
                "subtask": "STH",
                "question_id": f"sth:{vid}",
                "group_key": vid,
                "video_id": video_id_from_clip(vid),
                "video_path": str(vpath),
                "prompt": sth_prompt,
                "gt": gt.get("Scene change", gt) if isinstance(gt, dict) else gt,
                "gt_locations": gt.get("Locations", "") if isinstance(gt, dict) else "",
                "gt_sth": gt,
                "cached_pred": cached,
                "max_new_tokens": int(cfg.get("max_new_tokens_sth", cfg.get("max_new_tokens_tsh", 128))),
                "option_mode": "sth",
            })

    return samples


def sample_by_video(ach_samples: list[dict], n_target: int, seed: int) -> list[dict]:
    """Sample ACH questions by video_id until >= n_target; keep all Qs of a video."""
    by_vid: dict[str, list[dict]] = {}
    for s in ach_samples:
        by_vid.setdefault(s["video_id"], []).append(s)
    vids = sorted(by_vid.keys())
    rng = random.Random(seed)
    rng.shuffle(vids)
    out: list[dict] = []
    for v in vids:
        out.extend(by_vid[v])
        if len(out) >= n_target:
            break
    return out


def select_samples(cfg: dict, smoke_n: int | None = None) -> list[dict]:
    pool = build_candidate_pool(cfg)
    ach = [s for s in pool if s["subtask"].startswith("ACH")]
    tsh = [s for s in pool if s["subtask"] == "TSH"]
    sth = [s for s in pool if s["subtask"] == "STH"]
    ach_target = cfg.get("ach_target_questions", None)
    if ach_target is None or int(ach_target) <= 0 or int(ach_target) >= len(ach):
        ach_sel = ach
    else:
        ach_sel = sample_by_video(ach, int(ach_target), int(cfg["seed"]))
    selected = ach_sel + (tsh if cfg.get("include_tsh", True) else []) + (
        sth if cfg.get("include_sth", False) else []
    )
    if smoke_n is not None:
        # Stratify smoke: ~80% ACH + ~20% TSH (capped), video-grouped within each.
        if cfg.get("include_tsh", True) and tsh:
            n_tsh = min(len(tsh), max(1, smoke_n // 5))
            n_tsh = min(n_tsh, smoke_n - 1)  # leave at least one ACH slot when possible
        else:
            n_tsh = 0
        n_ach = max(0, smoke_n - n_tsh)
        ach_smoke = sample_by_video(ach_sel, max(n_ach, 1), int(cfg["seed"]))[:n_ach]
        tsh_by: dict[str, list[dict]] = {}
        for s in tsh:
            tsh_by.setdefault(s["video_id"], []).append(s)
        rng = random.Random(int(cfg["seed"]) + 1)
        tvids = list(tsh_by.keys())
        rng.shuffle(tvids)
        tsh_smoke: list[dict] = []
        for v in tvids:
            tsh_smoke.extend(tsh_by[v])
            if len(tsh_smoke) >= n_tsh:
                break
        tsh_smoke = tsh_smoke[:n_tsh]
        selected = ach_smoke + tsh_smoke
    return selected


def attach_labels(samples: list[dict], cfg: dict) -> list[dict]:
    """Set prediction + hallucinated using official VidHalluc scorers."""
    lmu = resolve_lmu(cfg)
    P = vidhalluc_paths(lmu)
    eval_mcq = _load_eval_mod(P["code"], "eval_mcq.py")
    eval_tsh = _load_eval_mod(P["code"], "eval_tsh.py")
    out = []
    for s in samples:
        pred = s.get("prediction")
        if pred is None:
            pred = s.get("cached_pred")
        s = dict(s)
        s["prediction"] = pred if pred is not None else ""
        if s["subtask"] == "ACH-BQA":
            correct = score_bqa_clip(s["prediction"], s["gt"])
        elif s["subtask"] == "ACH-MCQ":
            item = {
                "Question": s["prompt"],
                "Choices": s.get("choices") or {},
                "Correct Answer": s["gt"],
                "Model Answer": s["prediction"],
            }
            correct = score_mcq_item(item, eval_mcq)
        else:
            correct = score_tsh_item(s["prediction"], s["gt"], eval_tsh)
        s["correct"] = int(correct)
        s["hallucinated"] = int(not correct)
        out.append(s)
    return out


def shuffle_seed_for_qid(question_id: str) -> int:
    h = hashlib.md5(question_id.encode("utf-8")).hexdigest()
    return int(h[:8], 16)
