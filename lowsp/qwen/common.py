from __future__ import annotations

import json
import os
import pickle
import re
import sys
from pathlib import Path

from lowsp.runtime import PROTOCOL, REPO, bind

CFG, OUT = bind()
ROOT = REPO
M = PROTOCOL
BENCHES = ["EventHallusion", "VideoHallucer", "VidHal", "VidHalluc", "ELV-Halluc"]
EXTRA = ["logit_yes", "logit_no", "logit_lowercase_yes", "logit_lowercase_no",
         "first_token_id", "first_token", "n_frames", "prompt_len"]


def norm(x):
    return str(x).strip().lower().rstrip(".")


def outcome(g, p):
    if p not in ("yes", "no"):
        return "INV"
    if p == "yes":
        return "FA" if g == "no" else "TA"
    return "TN" if g == "no" else "FR"


def prediction_row(s, m, source="fresh_eval"):
    from hallu_probe.wsp.icml2027.eval_5bench_minicpm46 import _row_record

    if "bench" not in s:
        s = dict(s, bench=s["dataset"], eval_split=str(s["subtask"]), is_binary=True)
    r = _row_record(s, m["prediction"], m["pred_norm"], m["correct"], source)
    for k in EXTRA:
        r[k] = m[k]
    return r


def read_csv(p):
    import pandas as pd

    df = pd.read_csv(p, keep_default_na=False, dtype={"question_id": str})
    if "is_binary" in df:
        df["is_binary"] = df["is_binary"].astype(str).str.lower().isin(["true", "1"])
    if "correct" in df:
        df["correct"] = df["correct"].astype(int)
    return df


_TSH = None


def invalid_counts(df, samples):
    """Count parsed answers outside the valid answer set for each question type."""
    n = 0
    total = 0
    for r in df.to_dict("records"):
        s = samples[r["question_id"]]
        p = str(r["pred_norm"]).strip()
        total += 1
        if r["is_binary"]:
            ok = p.lower() in ("yes", "no")
        elif s.get("score_kind") == "vidhal_mcqa":
            raw = str(r["pred_text"])
            phrase = (s.get("gt_phrase") or "").lower().strip(".")
            ok = bool(re.search(r"\b[a-cA-C]\b", raw)) or bool(phrase and phrase in raw.lower())
        elif s.get("score_kind") == "vidhalluc_mcq":
            raw = str(r["pred_text"])
            choices = s.get("choices") or {}
            ok = bool(re.findall(r"\b[A-D]\b", raw)) or any(str(v).lower() in raw.lower() for v in choices.values())
        elif s.get("score_kind") == "vidhalluc_tsh":
            global _TSH
            if _TSH is None:
                from hallu_probe.data_vidhalluc import load_yaml_config
                from hallu_probe.full_results.qwen25vl32.datasets import load_score_helpers
                _TSH = load_score_helpers(load_yaml_config(OUT / "config.yaml"))["vh_tsh"]
            ok = _TSH.model_answer_to_correct_answer(str(r["pred_text"]) or "") not in (None, "", "None")
        else:
            raise ValueError(s.get("score_kind"))
        n += int(not ok)
    return n, total


def fmt(x, nd=3):
    import math
    if x is None:
        return "not found"
    if isinstance(x, str):
        return x
    if isinstance(x, (bool,)):
        return str(x)
    try:
        if math.isnan(float(x)):
            return "not found"
    except (TypeError, ValueError):
        return str(x)
    if isinstance(x, int):
        return str(x)
    return f"{float(x):.{nd}f}"


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in row) + " |")
    return "\n".join(lines)


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    os.replace(tmp, p)
