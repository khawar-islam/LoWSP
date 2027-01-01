#!/usr/bin/env python3
"""
Architecture-agnostic, condition-parity Weight-Space Programming loop for GPT Astra (ICML 2027).

  python -m hallu_probe.wsp.astra.driver_v2 \
      --model llava15_7b|qwen25vl32 \
      --condition unguided|random_constrained|confidence_constrained|pca_constrained \
      --rep 0 [--dry-run] [--cost-cap 8.0]

Hard guarantees:
  * Identical model, reasoning effort, budgets (<=5 eval calls, <=40 inspection calls, <=60 min),
    calibration examples, confidence info, and acceptance criteria across conditions within each model.
  * Hard parameter allowlist enforced in inspection (`list_params`, `stats`, `slice`, `get_weight`,
    `write_alignment`), editing (`tk.edit.*`), and final program replay (`submit_final_program`).
  * Zero access to held-out evaluation sets, other conditions/replications, or API credentials.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from hallu_probe.data_vidhalluc import load_yaml_config  # noqa: E402
from hallu_probe.wsp.adapter import ModelAdapter  # noqa: E402
from hallu_probe.wsp.astra.apikey import load_key, redact  # noqa: E402
from hallu_probe.wsp.astra.driver import OpenAIClient, ScriptedClient, _round, compact, cost_of, est_tokens, hashlib_model  # noqa: E402
from hallu_probe.wsp.astra.sandbox import Sandbox  # noqa: E402
from hallu_probe.wsp.toolkit import WSPToolkit  # noqa: E402

WSP = ROOT / "hallu_probe" / "wsp"
EXP_ROOT = WSP / "icml2027"
MODELS_ROOT = EXP_ROOT / "models"
FR = ROOT / "hallu_probe" / "full_results"
PRICE = {"in": 8e-6, "cached": 0.4e-6, "write": 10e-6, "out": 40e-6}


def build_tools(cfg: dict) -> list[dict]:
    max_insp = int(cfg["max_inspection_calls"])
    max_eval = int(cfg["max_eval_calls"])
    return [
        {
            "type": "function",
            "name": "run_python",
            "description": (
                f"Execute Python locally in the persistent sandbox (variables persist). Use `tk` (see API) for numerical weight "
                f"inspection, activation capture and reversible edits. Counts as one inspection call (budget {max_insp}). "
                f"Output is truncated to ~{cfg['max_tool_output_chars']} chars: print summaries/slices, not whole tensors."
            ),
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": False},
        },
        {
            "type": "function",
            "name": "evaluate_patch",
            "description": (
                f"Behavioural evaluation of the CURRENT edited model by local greedy generation. Counts as one of {max_eval} evaluation calls. "
                "partitions: ['dev'] or ['discovery','dev']. Returns aggregate metrics and the frozen acceptance test on dev."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "partitions": {"type": "array", "items": {"type": "string", "enum": ["dev", "discovery"]}},
                    "hypothesis": {"type": "string", "description": "what you expect this patch to do and why"},
                },
                "required": ["partitions", "hypothesis"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "restore_original",
            "description": "Restore ALL weights to the pristine original (bit-exact, verified). Free of charge.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "type": "function",
            "name": "submit_final_program",
            "description": (
                "Submit the ONE final weight program: code defining edit(tk) that, applied by the harness to PRISTINE weights "
                "using only tk.edit primitives within the permitted allowlist, reproduces the patch you want frozen. Ends the session."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}, "rationale": {"type": "string"}},
                "required": ["code", "rationale"],
                "additionalProperties": False,
            },
        },
    ]


class Log:
    def __init__(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        self.d = d
        self.f = {n: open(d / f"{n}.jsonl", "a", buffering=1) for n in ("trajectory", "api_usage", "edits", "evaluations")}

    def w(self, kind: str, obj: dict):
        rec = {"t": time.time(), "kind": kind, **obj}
        line = redact(json.dumps(rec, default=str))
        self.f["trajectory"].write(line + "\n")
        if kind in self.f:
            self.f[kind].write(line + "\n")

    def sep(self, name: str, obj: dict):
        self.f[name].write(redact(json.dumps({"t": time.time(), **obj}, default=str)) + "\n")

    def close(self):
        for fh in self.f.values():
            fh.close()


def resolve_condition_dir(model_id: str, cond: str, rep: int) -> Path:
    croot = MODELS_ROOT / model_id / "conditions"
    if cond == "random_constrained":
        return croot / f"random_constrained_r{rep}"
    return croot / cond


def run(
    model_id: str,
    cond: str,
    rep: int,
    dry_run: bool,
    cost_cap: float,
    script=None,
    adapter: ModelAdapter | None = None,
    cond_dir: Path | None = None,
    out_dir: Path | None = None,
    state_dir: Path | None = None,
    max_edited_matrices: int | None = None,
) -> dict:
    mroot = MODELS_ROOT / model_id
    if cond_dir is None:
        cond_dir = resolve_condition_dir(model_id, cond, rep)
    else:
        cond_dir = Path(cond_dir)
    assert cond_dir.exists(), f"Missing condition package {cond_dir}"

    cfg = json.loads((cond_dir / "run_config.json").read_text())
    if not dry_run and not cfg.get("spend_approved_by_user", False):
        raise SystemExit(
            f"Spend not approved for {model_id}/{cond} rep={rep}: run_config.json spend_approved_by_user must be true."
        )

    if out_dir is None:
        out_dir = mroot / "runs" / (("dryrun_" if dry_run else "") + f"{cond}_rep{rep}")
    else:
        out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"{out_dir} not empty; refuse to overwrite previous trajectory")

    log = Log(out_dir)
    (out_dir / "patches").mkdir(exist_ok=True)
    t_start = time.time()
    allowed_params = json.loads((cond_dir / "allowed_params.json").read_text())["allowed_params"]

    log.w("event", {
        "event": "start",
        "model_id": model_id,
        "condition": cond,
        "rep": rep,
        "dry_run": dry_run,
        "n_allowed_params": len(allowed_params),
        "max_edited_matrices": max_edited_matrices,
        "config_sha": hashlib.sha256((cond_dir / "run_config.json").read_bytes()).hexdigest(),
        "criteria_sha": hashlib.sha256((cond_dir / "acceptance_criteria.json").read_bytes()).hexdigest(),
        "cost_cap_usd": cost_cap,
    })

    if state_dir is None:
        state_dir = mroot / "state"
    else:
        state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_name = out_dir.name
    sp = state_dir / f"{state_name}_calls.json"
    if sp.exists():
        sp.unlink()

    if adapter is None:
        mcfg = load_yaml_config(FR / model_id / "config.yaml")
        adapter = ModelAdapter.from_config(model_id, mcfg, load_model=True)

    tk = WSPToolkit(
        max_eval_calls=int(cfg["max_eval_calls"]),
        state_name=state_name,
        load_model=True,
        adapter=adapter,
        partitions_dir=mroot / "partitions",
        state_dir=state_dir,
        criteria_path=cond_dir / "acceptance_criteria.json",
        features_root=FR / model_id,
        allowed_params=allowed_params,
        pristine_cache_dir=mroot / "pristine_cache",
    )
    tk.patch_dir = out_dir / "patches"
    tk.base_dev = json.loads((cond_dir / "baseline_metrics.json").read_text())["dev"]
    tk.edit.max_rel_delta = float(cfg["max_cumulative_relative_weight_change_per_tensor"])
    if max_edited_matrices is not None:
        tk.edit.max_edited_matrices = int(max_edited_matrices)

    pristine_sha_expected = json.loads((mroot / "pristine_model_sha.json").read_text())["pristine_sha256"]
    t_fp = time.time()
    fp = hashlib_model(tk.model)
    log.w("event", {
        "event": "model_fingerprint_start",
        "sha256": fp,
        "pristine_expected": pristine_sha_expected,
        "match": fp == pristine_sha_expected,
        "s": time.time() - t_fp,
    })
    assert fp == pristine_sha_expected, "Model weights are not the pristine original!"

    extra: dict = {}
    if cond in ("confidence_constrained", "pca_constrained"):
        pg = cond_dir / "probe_guidance"
        d = np.load(pg / "directions.npz")
        ca = json.loads((pg / "contribution_analysis.json").read_text())
        dirs = {k: d[k] for k in d.files if k.endswith("_w") or k.startswith("selected")}
        guidance = {
            "directions": dirs,
            "hs_index": int(ca["hs_index"]),
            "decoder_block": int(ca["decoder_block_ref"]),
            "contribution_analysis": ca,
            "allowed_params": allowed_params,
        }
        if cond == "pca_constrained":
            guidance["mean_FA_resid"] = d["mean_FA_pooled"]
            guidance["mean_TA_resid"] = d["mean_TA_pooled"]
        else:
            guidance["mean_low_margin_resid"] = d["mean_low_margin_pooled"]
            guidance["mean_high_margin_resid"] = d["mean_high_margin_pooled"]
        extra["guidance"] = guidance

    sb = Sandbox(tk, extra=extra, max_out_chars=int(cfg["max_tool_output_chars"]), exec_timeout_s=int(cfg["sandbox_exec_timeout_s"]))
    client = ScriptedClient(script) if dry_run else OpenAIClient()
    first_msg = "\n\n".join([(cond_dir / "PROMPT.md").read_text(), (cond_dir / "KICKOFF.md").read_text()])
    history: list = [{"role": "user", "content": first_msg}]
    tools = build_tools(cfg)

    totals = {"requests": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "cost_usd": 0.0}
    n_insp, n_final_attempts, final = 0, 0, None
    final_prog_log = []
    warned = False
    last_edit_log_len = 0
    max_req, wall = int(cfg["max_requests"]), float(cfg["max_wall_clock_minutes"]) * 60
    last_resp_t = t_start
    compacted_since_last = False

    def estimate_worst_next_cost() -> float:
        in_est = int(1.6 * est_tokens(history)) + 4500
        mult_in, mult_out = (2.0, 1.5) if in_est > 272_000 else (1.0, 1.0)
        out_worst = int(cfg["max_output_tokens_per_request"]) * PRICE["out"] * mult_out
        if totals["requests"] == 0 or compacted_since_last or (time.time() - last_resp_t) > 1200:
            in_worst = in_est * PRICE["write"] * mult_in
        else:
            # Conservative cache-miss reserve (35% uncached write + 65% cached; empirical Phase-1 min cache hit was 87.6%)
            in_worst = (0.35 * in_est * PRICE["write"] + 0.65 * in_est * PRICE["cached"]) * mult_in
        return float(in_worst + out_worst)

    def stop_reason():
        if totals["requests"] >= max_req:
            return "max_requests"
        if time.time() - t_start > wall:
            return "wall_clock"
        if totals["cost_usd"] + estimate_worst_next_cost() > cost_cap:
            return "cost_cap"
        return None

    cost_warned = False
    why_stopped = None
    try:
        while final is None:
            why_stopped = stop_reason()
            if why_stopped:
                break
            if est_tokens(history) > int(cfg["history_compact_tokens"]):
                compact(history)
                compacted_since_last = True
            if not warned and time.time() - t_start > float(cfg["wrapup_warning_minutes"]) * 60:
                history.append({"role": "user", "content": "TIME WARNING: little wall-clock time remains. Finish any last evaluation and call submit_final_program now."})
                warned = True
            if not cost_warned and (totals["cost_usd"] + estimate_worst_next_cost() >= cost_cap - 0.45):
                history.append({"role": "user", "content": "BUDGET WARNING: little API cost headroom remains before the hard spending cap. Finish any final check and call submit_final_program now."})
                cost_warned = True

            body = {
                "model": cfg["model"],
                "instructions": cfg["system_instructions"],
                "input": history,
                "tools": tools,
                "parallel_tool_calls": False,
                "reasoning": {"effort": cfg["reasoning_effort"], "summary": "auto"},
                "max_output_tokens": int(cfg["max_output_tokens_per_request"]),
                "store": False,
            }
            t0 = time.time()
            resp = client.create(body)
            dt = time.time() - t0
            last_resp_t = time.time()
            compacted_since_last = False
            u = resp.get("usage", {})
            c = cost_of(u)
            totals["requests"] += 1
            totals["input_tokens"] += u.get("input_tokens", 0)
            totals["cached_tokens"] += (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
            totals["output_tokens"] += u.get("output_tokens", 0)
            totals["reasoning_tokens"] += (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
            totals["cost_usd"] += c
            log.sep("api_usage", {
                "request": totals["requests"],
                "model": resp.get("model"),
                "status": resp.get("status"),
                "usage": u,
                "cost_usd": c,
                "cum_cost_usd": totals["cost_usd"],
                "latency_s": dt,
                "elapsed_min": (time.time() - t_start) / 60,
                "history_tokens_est": est_tokens(history),
            })

            calls = []
            for o in resp.get("output", []):
                if o["type"] == "reasoning":
                    summ = " ".join(x.get("text", "") for x in (o.get("summary") or []))
                    log.w("reasoning_summary", {"request": totals["requests"], "text": summ})
                elif o["type"] == "message":
                    txt = " ".join(x.get("text", "") for x in o.get("content", []) if x.get("type") == "output_text")
                    log.w("assistant_text", {"request": totals["requests"], "text": txt})
                    history.append({"role": "assistant", "content": o["content"], "type": "message"})
                elif o["type"] == "function_call":
                    calls.append(o)
                    log.w("tool_call", {"request": totals["requests"], "name": o["name"], "arguments": o["arguments"]})
                    history.append({"type": "function_call", "name": o["name"], "arguments": o["arguments"], "call_id": o["call_id"]})

            if resp.get("status") == "incomplete" and not calls:
                history.append({"role": "user", "content": "Your previous response hit the output-token limit and was truncated. Be more concise and continue."})
                log.w("event", {"event": "incomplete_response"})
                continue
            if not calls:
                history.append({"role": "user", "content": "Continue: use the tools (run_python / evaluate_patch / restore_original) or call submit_final_program when ready."})
                continue

            for fc in calls:
                name = fc["name"]
                try:
                    args = json.loads(fc["arguments"])
                except Exception:
                    args = {}
                res: dict
                if name == "run_python":
                    if n_insp >= int(cfg["max_inspection_calls"]):
                        res = {"error": f"inspection budget exhausted ({n_insp}/{cfg['max_inspection_calls']}); use evaluate_patch / submit_final_program"}
                    else:
                        n_insp += 1
                        r = sb.run(args.get("code", ""))
                        new = tk.edit.log[last_edit_log_len:]
                        last_edit_log_len = len(tk.edit.log)
                        for e in new:
                            log.w("edits", {"request": totals["requests"], "edit": e})
                        log.w("tool_result", {"name": name, "inspection_call": n_insp, "status": r["status"], "stdout": r["stdout"], "error": r["error"]})
                        res = {
                            "status": r["status"],
                            "stdout": r["stdout"],
                            "error": r["error"],
                            "inspection_calls_remaining": int(cfg["max_inspection_calls"]) - n_insp,
                            "edits_applied_this_call": [
                                {k: e.get(k) for k in ("param", "rel_change_this_op", "cumulative_rel_change", "n_entries_changed", "frac_of_model_params_changed")}
                                for e in new
                                if "param" in e
                            ],
                        }
                elif name == "evaluate_patch":
                    parts = tuple(p for p in args.get("partitions", ["dev"]) if p in ("dev", "discovery")) or ("dev",)
                    try:
                        ev = tk.evaluate(parts, note=args.get("hypothesis", ""))
                        log.w("evaluations", {
                            "request": totals["requests"],
                            "hypothesis": args.get("hypothesis"),
                            "partitions": parts,
                            "result": ev,
                            "edit_state": tk.edit.summary(),
                            "calls_used": tk.calls_used(),
                        })
                        res = _round(ev)
                    except RuntimeError as e:
                        res = {"error": str(e)}
                        log.w("tool_result", {"name": name, "error": str(e)})
                elif name == "restore_original":
                    v = tk.edit.restore()
                    log.w("tool_result", {"name": name, "verify": v})
                    res = v
                elif name == "submit_final_program":
                    n_final_attempts += 1
                    code = args.get("code", "")
                    log.w("event", {"event": "final_program_submitted", "attempt": n_final_attempts, "code": code, "rationale": args.get("rationale")})
                    tk.edit.restore()
                    fresh = Sandbox(tk, extra=extra, max_out_chars=int(cfg["max_tool_output_chars"]), exec_timeout_s=int(cfg["sandbox_exec_timeout_s"]))
                    n_log0 = len(tk.edit.log)
                    r = fresh.run_final_program(code)
                    final_prog_log = [e for e in tk.edit.log[n_log0:] if "param" in e]
                    for e in tk.edit.log[n_log0:]:
                        log.w("edits", {"request": totals["requests"], "edit": e, "final_program": True})
                    last_edit_log_len = len(tk.edit.log)
                    if r["status"] != "ok" and n_final_attempts < int(cfg["max_final_program_attempts"]):
                        tk.edit.restore()
                        res = {"status": r["status"], "error": r["error"], "note": "final program failed to execute; model restored to pristine; you may resubmit"}
                    else:
                        final = {"code": code, "rationale": args.get("rationale"), "exec": r, "attempts": n_final_attempts}
                        res = {"status": r["status"], "message": "final program recorded; session ended"}
                else:
                    res = {"error": f"unknown tool {name}"}

                out_s = json.dumps(res)
                max_out_len = int(cfg["max_tool_output_chars"]) + 1500
                if len(out_s) > max_out_len:
                    out_s = out_s[:max_out_len] + "...[truncated]"
                history.append({"type": "function_call_output", "call_id": fc["call_id"], "output": out_s})
                if final is not None:
                    break
    except BaseException as exc:
        log.w("event", {"event": "error_abort", "error": redact(repr(exc))})
        tk.edit.restore()
        log.close()
        raise

    # ------------------------------------------------------------------ finalisation
    summary = {
        "model_id": model_id,
        "condition": cond,
        "rep": rep,
        "dry_run": dry_run,
        "stopped": why_stopped or "final_program_submitted",
        "totals": totals,
        "inspection_calls": n_insp,
        "eval_calls": tk.calls_used(),
        "max_edited_matrices": max_edited_matrices,
        "wall_clock_min": (time.time() - t_start) / 60,
        "allowed_params": allowed_params,
    }

    total_model_params = sum(p.numel() for p in tk.model.parameters())

    def _measure_perturbation() -> tuple[dict, list[dict]]:
        mod_tensors = [s["param"] for s in tk.edit.summary() if not s["pristine"]]
        assert set(mod_tensors) <= set(allowed_params), f"Allowlist violation in final patch: {set(mod_tensors) - set(allowed_params)}"
        changed_scalars = 0
        delta_l2_sq = 0.0
        orig_l2_sq = 0.0
        per_t = []
        for pname in mod_tensors:
            p = tk.edit.params[pname].detach().float()
            w0 = tk.edit.orig[pname].to(p.device, torch.float32)
            d = p - w0
            n_nz = int((d != 0).sum().item())
            changed_scalars += n_nz
            d_sq = float((d * d).sum().item())
            w_sq = float((w0 * w0).sum().item())
            delta_l2_sq += d_sq
            orig_l2_sq += w_sq
            per_t.append({
                "param": pname,
                "n_entries_changed": n_nz,
                "tensor_numel": int(p.numel()),
                "delta_fro": float(np.sqrt(d_sq)),
                "rel_change": float(np.sqrt(d_sq / max(w_sq, 1e-30))),
            })
        pert = {
            "n_tensors_modified": len(mod_tensors),
            "modified_tensors": mod_tensors,
            "total_entries_changed": int(changed_scalars),
            "frac_of_model_params_changed": float(changed_scalars / total_model_params),
            "total_model_params": int(total_model_params),
            "aggregate_delta_fro": float(np.sqrt(delta_l2_sq)),
            "aggregate_rel_change": float(np.sqrt(delta_l2_sq / max(orig_l2_sq, 1e-30))) if orig_l2_sq > 0 else 0.0,
            "per_tensor": per_t,
        }
        return pert, tk.edit.summary()

    st = json.loads(sp.read_text()) if sp.exists() else {"history": []}
    dev_cands = [h for h in st.get("history", []) if h.get("patch") and "dev" in h.get("metrics", {})]
    dev_cands.sort(
        key=lambda h: (
            bool((h.get("acceptance_dev") or {}).get("passed")),
            h["metrics"]["dev"]["balanced_accuracy"],
            -h["metrics"]["dev"]["false_affirmation_rate"],
        ),
        reverse=True,
    )

    final_patch_path = out_dir / "patches" / "FINAL.pt"
    submitted_ok = final is not None and final["exec"]["status"] == "ok"
    if submitted_ok:
        cand_source = "submitted_program"
        cand_log = list(final_prog_log)
    else:
        tk.edit.restore()
        if dev_cands:
            tk.edit.load_patch(dev_cands[0]["patch"]["path"])
            cand_source = f"fallback_candidate_call{dev_cands[0]['call']:02d}"
            cand_log = [e for e in tk.edit.log if "param" in e]
        else:
            cand_source = "none_pristine"
            cand_log = []

    cand_pert, cand_state = _measure_perturbation()
    if tk.edit.is_edited():
        cand_dev = tk.metrics(tk._run_eval(tk.ids["dev"]))
    else:
        cand_dev = dict(tk.base_dev)
    cand_acc = tk.acceptance(cand_dev, tk.base_dev)

    if cand_acc["passed"]:
        summary["accepted"] = True
        summary["deployable_outcome"] = "accepted_patch"
        summary["final_source"] = cand_source
        summary["perturbation"] = cand_pert
        summary["final_edit_state"] = cand_state
        summary["final_edit_log"] = cand_log
        if tk.edit.is_edited():
            summary["final_patch"] = tk.edit.save_patch(final_patch_path)
        summary["final_dev_metrics_harness_replay"] = cand_dev
        summary["final_dev_acceptance"] = cand_acc
        summary["best_unsuccessful_candidate"] = None
    else:
        # Save submitted failed patch (if any) and best unsuccessful candidate separately
        if submitted_ok and tk.edit.is_edited():
            tk.edit.save_patch(out_dir / "patches" / "SUBMITTED_FAILED.pt")

        best_u_source = cand_source
        best_u_dev = cand_dev
        best_u_acc = cand_acc
        if submitted_ok and dev_cands and (
            dev_cands[0]["metrics"]["dev"]["balanced_accuracy"] > cand_dev["balanced_accuracy"]
        ):
            tk.edit.restore()
            tk.edit.load_patch(dev_cands[0]["patch"]["path"])
            best_u_source = f"candidate_call{dev_cands[0]['call']:02d}"
            best_u_dev = tk.metrics(tk._run_eval(tk.ids["dev"]))
            best_u_acc = tk.acceptance(best_u_dev, tk.base_dev)

        best_u_pert, _ = _measure_perturbation()
        best_u_patch_info = None
        if tk.edit.is_edited():
            best_u_patch_info = tk.edit.save_patch(out_dir / "patches" / "BEST_UNSUCCESSFUL.pt")

        summary["best_unsuccessful_candidate"] = {
            "source": best_u_source,
            "patch": best_u_patch_info,
            "dev_metrics": best_u_dev,
            "dev_acceptance": best_u_acc,
            "perturbation": best_u_pert,
            "submitted_dev_metrics": cand_dev if submitted_ok else None,
            "submitted_dev_acceptance": cand_acc if submitted_ok else None,
        }

        # Retain original model as deployable outcome
        tk.edit.restore()
        summary["accepted"] = False
        summary["deployable_outcome"] = "original_model_retained"
        summary["final_source"] = f"{cand_source}__rejected_original_retained"
        summary["perturbation"] = {
            "n_tensors_modified": 0,
            "modified_tensors": [],
            "total_entries_changed": 0,
            "frac_of_model_params_changed": 0.0,
            "total_model_params": int(total_model_params),
            "aggregate_delta_fro": 0.0,
            "aggregate_rel_change": 0.0,
            "per_tensor": [],
        }
        summary["final_edit_state"] = []
        summary["final_edit_log"] = []
        summary["final_patch"] = None
        summary["final_dev_metrics_harness_replay"] = dict(tk.base_dev)
        summary["final_dev_acceptance"] = tk.acceptance(tk.base_dev, tk.base_dev)

    summary["final_program"] = final

    tk.edit.restore()
    fp2 = hashlib_model(tk.model)
    summary["model_restored_pristine_after"] = fp2 == pristine_sha_expected
    assert fp2 == pristine_sha_expected, "Model failed bit-exact restoration after run!"

    (out_dir / "summary.json").write_text(redact(json.dumps(summary, indent=1, default=str)))
    log.w("event", {"event": "finished", "summary_path": str(out_dir / "summary.json")})
    log.close()
    print(json.dumps({
        k: summary[k]
        for k in ("model_id", "condition", "rep", "stopped", "accepted", "deployable_outcome", "totals", "inspection_calls", "eval_calls", "final_source", "perturbation", "final_dev_acceptance")
    }, indent=1, default=str))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=[
        "llava15_7b", "qwen25vl32", "qwen35", "minicpm46", "kimivl", "llavaov7b",
        "minicpm47_1b", "minicpm47_1b_search25_budget10", "qwen35_4b",
        "videochat3_4b", "videochat3_4b_eval10", "wemm_video_4b", "wemm_video_4b_eval10",
    ])
    ap.add_argument("--condition", required=True, choices=["unguided", "random_constrained", "confidence_constrained", "pca_constrained"])
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cost-cap", type=float, default=6.0)
    a = ap.parse_args()

    script = None
    if a.dry_run:
        cond_dir = resolve_condition_dir(a.model, a.condition, a.rep)
        allowed = json.loads((cond_dir / "allowed_params.json").read_text())["allowed_params"]
        p0 = allowed[-1]
        script = [
            {"text": "Hypothesis: inspect permitted parameter stats and calibration examples.", "tool": "run_python",
             "args": {"code": f"print(len(tk.allowed_params), tk.hidden_size, tk.n_layers)\nprint(tk.stats({p0!r}, svd_k=2)['fro'])\nprint(len(tk.calibration_examples()))"}},
            {"text": "Hypothesis: test sandbox isolation and allowlist enforcement.", "tool": "run_python",
             "args": {"code": "import os\nprint(os.listdir('.'))"}},
            {"text": "Hypothesis: apply a tiny rank-1 perturbation to a permitted matrix.", "tool": "run_python",
             "args": {"code": f"import torch\np = {p0!r}\nw = tk.get_weight(p)\nu = torch.ones(w.shape[-2]) * 1e-3\nv = torch.ones(w.shape[-1]) * 1e-3\nprint(tk.edit.rank1(p, u, v, alpha=0.1, note='dryrun'))"}},
            {"text": "Hypothesis: evaluate candidate patch on dev.", "tool": "evaluate_patch", "args": {"partitions": ["dev"], "hypothesis": "dry run check"}},
            {"text": "Restore pristine weights before submitting final program.", "tool": "restore_original", "args": {}},
            {"text": "Submit clean final program.", "tool": "submit_final_program",
             "args": {"code": f"import torch\ndef edit(tk):\n    p = {p0!r}\n    w = tk.get_weight(p)\n    u = torch.ones(w.shape[-2]) * 1e-3\n    v = torch.ones(w.shape[-1]) * 1e-3\n    tk.edit.rank1(p, u, v, alpha=0.1, note='dryrun final')\n", "rationale": "dry run"}},
        ]
    run(a.model, a.condition, a.rep, a.dry_run, a.cost_cap, script=script)


if __name__ == "__main__":
    main()
