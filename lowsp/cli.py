#!/usr/bin/env python3
"""Command-line runner for LoWSP with PCA-64."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from lowsp.runtime import RELEASE, REPO, PROTOCOL, TEMPLATES, config_path, load_config, work_dir


STAGES = (
    "check",
    "prepare-data",
    "model-check",
    "extract",
    "pca",
    "package",
    "smoke",
    "program",
    "eval",
    "metrics",
    "all",
)


def write_work_config(cfg: dict, work: Path) -> None:
    import yaml

    model_cfg = {
        "seed": int(cfg.get("seed", 0)),
        "n_frames": int(cfg.get("n_frames", 32)),
        "model_name": "Qwen3.5-0.8B",
        "model_family": "qwen3_5",
        "model_path": str(Path(cfg["model_path"]).expanduser()),
        "hf_id": "Qwen/Qwen3.5-0.8B",
        "dtype": "bfloat16",
        "temperature": 0.0,
        "max_new_tokens": int(cfg.get("max_new_tokens", 32)),
        "max_new_tokens_tsh": int(cfg.get("max_new_tokens_tsh", 128)),
        "max_new_tokens_sth": int(cfg.get("max_new_tokens_sth", 128)),
        "attn_implementation": cfg.get("attn_implementation", "sdpa"),
        "sample_timeout_s": 180,
        "lmu_data": os.environ["LMUData"],
        "ach_target_questions": int(cfg.get("ach_target_questions", 3000)),
        "include_tsh": bool(cfg.get("include_tsh", True)),
        "include_sth": bool(cfg.get("include_sth", False)),
        "enable_thinking": False,
        "root_dir": str(work / "features"),
        "datasets": ["EventHallusion", "VideoHallucer", "VidHalluc", "VidHal", "ELV-Halluc"],
    }
    work.mkdir(parents=True, exist_ok=True)
    (work / "logs").mkdir(exist_ok=True)
    (work / "config.yaml").write_text(yaml.safe_dump(model_cfg, sort_keys=False))


def env_for(cfg: dict) -> dict:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.get("gpu", "0"))
    env["LOWSP_CONFIG"] = str(config_path())
    env["LOWSP_SHARDS"] = str(int(cfg.get("shards", 1)))
    env["LMUData"] = os.environ["LMUData"]
    paths = [str(RELEASE), str(REPO)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def run_module(module: str, args: list[str], cfg: dict, log_name: str | None = None) -> None:
    cmd = [sys.executable, "-B", "-u", "-m", module, *args]
    work = work_dir(cfg)
    if log_name:
        log_path = work / "logs" / log_name
        with log_path.open("a") as log:
            rc = subprocess.call(cmd, cwd=REPO, env=env_for(cfg), stdout=log, stderr=subprocess.STDOUT)
        if rc:
            raise SystemExit(f"{module} failed with exit code {rc}; see {log_path}")
    else:
        rc = subprocess.call(cmd, cwd=REPO, env=env_for(cfg))
        if rc:
            raise SystemExit(rc)


def check(cfg: dict) -> None:
    problems = []
    model = Path(cfg["model_path"]).expanduser()
    lmu = Path(os.environ["LMUData"])
    if config_path().name == "config.example.yaml":
        problems.append("Copy config.example.yaml to config.yaml and set model_path and lmu_data.")
    if not model.exists():
        problems.append(f"Model directory not found: {model}")
    elif not (model / "config.json").exists():
        problems.append(f"Model config.json not found in {model}")
    for name in ("EventHallusion", "VideoHallucer", "VidHal", "VidHalluc", "ELV-Halluc"):
        if not (lmu / name).exists():
            problems.append(f"Dataset folder not found: {lmu / name}")
    for rel in (
        "partitions/partitions.json",
        "partitions/probe_pool_qids.json",
        "partitions/universe.csv",
        "fresh_eval/fresh_eval_rows.csv",
    ):
        if not (PROTOCOL / rel).exists():
            problems.append(f"Protocol file missing: {PROTOCOL / rel}")
    for name in ("PROMPT.md", "TASK.md", "API.md", "KICKOFF.md", "run_config.json", "acceptance_criteria.json"):
        if not (TEMPLATES / name).exists():
            problems.append(f"Template missing: {TEMPLATES / name}")
    try:
        import numpy, pandas, sklearn, torch, transformers, yaml  # noqa: F401
    except Exception as exc:
        problems.append(f"Python dependency import failed: {exc}")
    key_file = Path(cfg.get("api_key_file") or "llm_key.txt")
    if not key_file.is_absolute():
        key_file = RELEASE / key_file
    if not os.environ.get("OPENAI_API_KEY") and not key_file.exists():
        problems.append("No programmer API key. Set OPENAI_API_KEY or create llm_key.txt before smoke/program.")
    if shutil.which("nvidia-smi") is None:
        problems.append("nvidia-smi was not found. A CUDA GPU is required for model stages.")
    if problems:
        print("CHECK FAILED")
        for item in problems:
            print("-", item)
        raise SystemExit(1)
    print("CHECK PASSED")
    print(f"config: {config_path()}")
    print(f"model: {model}")
    print(f"datasets: {lmu}")
    print(f"work: {work_dir(cfg)}")


def metrics(cfg: dict) -> None:
    import pandas as pd
    from lowsp.qwen.run_experiment import condition_predictions, dataset_order, metrics as score, original

    work = work_dir(cfg)
    orig = original()
    rows = []
    edited = []
    for bench in dataset_order():
        frame = condition_predictions("lowsp_k8", bench)
        if len(frame):
            edited.append(frame)
    if not edited:
        raise SystemExit("No LoWSP predictions found. Run the eval stage first.")
    pred = pd.concat(edited, ignore_index=True)
    pred.to_csv(work / "eval" / "preds_lowsp_k8.csv", index=False)
    for bench in dataset_order():
        base = orig[orig.bench == bench]
        cur = pred[pred.bench == bench]
        if not len(cur):
            continue
        scored = score(cur, base)
        rows.append({"dataset": bench, "n": int(len(cur)), **scored})
    out = {"original_n": int(len(orig)), "lowsp_n": int(len(pred)), "by_dataset": rows}
    (work / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def run_stage(stage: str, cfg: dict) -> None:
    write_work_config(cfg, work_dir(cfg))
    if stage == "check":
        check(cfg)
    elif stage == "prepare-data":
        run_module("lowsp.qwen.prepare_data", [], cfg)
    elif stage == "model-check":
        run_module("lowsp.qwen.smoke_model", [], cfg, "model_check.log")
    elif stage == "extract":
        run_module("lowsp.qwen.stage1_extract", [], cfg, "extract.log")
    elif stage == "pca":
        run_module("lowsp.qwen.stage1_analyze", ["fit"], cfg, "pca_fit.log")
        run_module("lowsp.qwen.stage1_analyze", ["report"], cfg, "pca_report.log")
    elif stage == "package":
        run_module("lowsp.qwen.prepare_stage2", [], cfg, "package.log")
    elif stage == "smoke":
        run_module("lowsp.qwen.run_experiment", ["smoke"], cfg, "smoke.log")
    elif stage == "program":
        if not cfg.get("approve_spend"):
            raise SystemExit("Set approve_spend: true in config.yaml before the program stage.")
        run_module("lowsp.qwen.run_experiment", ["program", "--name", "lowsp_k8"], cfg, "program.log")
    elif stage == "eval":
        shards = int(cfg.get("shards", 1))
        procs = []
        work = work_dir(cfg)
        for shard in range(shards):
            log = open(work / "logs" / f"eval_{shard}.log", "a")
            procs.append((
                subprocess.Popen(
                    [sys.executable, "-B", "-u", "-m", "lowsp.qwen.run_experiment",
                     "eval", "--name", "lowsp_k8", "--shard", str(shard), "--shards", str(shards)],
                    cwd=REPO, env=env_for(cfg), stdout=log, stderr=subprocess.STDOUT,
                ),
                log,
            ))
        codes = []
        for proc, log in procs:
            codes.append(proc.wait())
            log.close()
        if any(codes):
            raise SystemExit(f"Evaluation failed: {codes}")
    elif stage == "metrics":
        metrics(cfg)
    elif stage == "all":
        for item in ("check", "prepare-data", "model-check", "extract", "pca", "package", "smoke"):
            print(f"== {item} ==", flush=True)
            run_stage(item, cfg)
        if not cfg.get("approve_spend"):
            print("Stopped before program. Set approve_spend: true in config.yaml to continue.")
            return
        for item in ("program", "eval", "metrics"):
            print(f"== {item} ==", flush=True)
            run_stage(item, cfg)
    else:
        raise SystemExit(f"Unknown stage: {stage}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run LoWSP with PCA-64 on Qwen3.5-0.8B.")
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args(argv)
    if str(RELEASE) not in sys.path:
        sys.path.insert(0, str(RELEASE))
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    cfg = load_config()
    from lowsp.runtime import activate
    activate()
    run_stage(args.stage, cfg)


if __name__ == "__main__":
    main()
