#!/usr/bin/env python3
"""
Autonomous Weight-Space-Programming loop for GPT Astra (OpenAI Responses API, function calling, stateless history).

  python -m hallu_probe.wsp.astra.driver --condition unguided|guided [--dry-run]

Everything numerical (tensor inspection, edits, capture, model inference) runs locally; the API only receives the prompt,
the Python tool outputs (truncated, numerical summaries / slices), and aggregate evaluation feedback.
The condition code path is IDENTICAL; `guided` only switches the prompt appendix and the sandbox `guidance` object.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import requests
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hallu_probe.wsp.astra.apikey import load_key, redact  # noqa: E402
from hallu_probe.wsp.astra.sandbox import Sandbox  # noqa: E402
from hallu_probe.wsp.toolkit import WSPToolkit, sha256_tensor  # noqa: E402

WSP = ROOT / "hallu_probe" / "wsp"
ASTRA = WSP / "astra"
COND = WSP / "conditions"
RUNS = WSP / "runs"
PRISTINE_SHA = "da77fba640d87548bcad00647e84567886eb1750ee110e76dd72509063c492ed"   # full-model sha256 from selftest
PRICE = {"in": 8e-6, "cached": 0.4e-6, "write": 10e-6, "out": 40e-6}

TOOLS = [
    {"type": "function", "name": "run_python",
     "description": "Execute Python locally in the persistent sandbox (variables persist). Use `tk` (see API) for numerical weight inspection, activation capture and reversible edits. "
                    "Counts as one inspection call (budget 80). Output is truncated to ~5000 chars: print summaries/slices, not whole tensors.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": False}},
    {"type": "function", "name": "evaluate_patch",
     "description": "Behavioural evaluation of the CURRENT edited model by local greedy generation. Counts as one of 10 evaluation calls. "
                    "partitions: ['dev'] (96 samples, ~2.5 min) or ['discovery','dev'] (~6 min). Returns aggregate metrics and the frozen acceptance test on dev.",
     "parameters": {"type": "object", "properties": {"partitions": {"type": "array", "items": {"type": "string", "enum": ["dev", "discovery"]}},
                                                     "hypothesis": {"type": "string", "description": "what you expect this patch to do and why"}},
                    "required": ["partitions", "hypothesis"], "additionalProperties": False}},
    {"type": "function", "name": "restore_original",
     "description": "Restore ALL weights to the pristine original (bit-exact, verified). Free of charge.",
     "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"type": "function", "name": "submit_final_program",
     "description": "Submit the ONE final weight program: code defining edit(tk) that, applied by the harness to PRISTINE weights using only tk.edit primitives, "
                    "reproduces the patch you want frozen. Ends the session.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "rationale": {"type": "string"}}, "required": ["code", "rationale"], "additionalProperties": False}},
]


# ---------------------------------------------------------------------------------------- LLM clients
class OpenAIClient:
    def __init__(self):
        self.h = {"Authorization": "Bearer " + load_key(), "Content-Type": "application/json"}

    def create(self, body: dict, timeout: int = 1500) -> dict:
        last = None
        for attempt in range(12):
            try:
                r = requests.post("https://api.openai.com/v1/responses", headers=self.h, json=body, timeout=timeout)
                if r.status_code == 200:
                    return r.json()
                last = f"HTTP {r.status_code}: {redact(r.text)[:300]}"
                if (r.status_code not in (408, 409, 429) and r.status_code < 500) or "insufficient_quota" in r.text:
                    raise RuntimeError(last)
            except requests.exceptions.RequestException as e:
                last = f"{type(e).__name__}: {redact(str(e))[:200]}"
            time.sleep(min(120, 5 * 3 ** attempt))
        raise RuntimeError("API failed after retries: " + str(last))


class ScriptedClient:
    """Zero-cost deterministic stand-in used only for --dry-run harness tests."""

    def __init__(self, script):
        self.script, self.i = script, 0

    def create(self, body: dict, timeout: int = 0) -> dict:
        step = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        out = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": step.get("text", "scripted"), "annotations": [], "logprobs": []}]}]
        if "tool" in step:
            out.append({"type": "function_call", "name": step["tool"], "arguments": json.dumps(step["args"]), "call_id": f"call_{self.i}"})
        usage = {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}, "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 0}}
        return {"id": f"resp_{self.i}", "status": "completed", "output": out, "usage": usage, "model": "scripted"}


# ---------------------------------------------------------------------------------------- helpers
def cost_of(usage: dict) -> float:
    d = usage.get("input_tokens_details", {}) or {}
    cached, write = d.get("cached_tokens", 0), d.get("cache_write_tokens", 0)
    plain = usage.get("input_tokens", 0) - cached - write
    mult_in, mult_out = (2.0, 1.5) if usage.get("input_tokens", 0) > 272_000 else (1.0, 1.0)
    return (plain * PRICE["in"] + write * PRICE["write"] + cached * PRICE["cached"]) * mult_in + usage.get("output_tokens", 0) * PRICE["out"] * mult_out


class Log:
    def __init__(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        self.d = d
        self.f = {n: open(d / f"{n}.jsonl", "a", buffering=1) for n in ("trajectory", "api_usage", "edits", "evaluations")}

    def w(self, kind: str, obj: dict, t0: float | None = None):
        rec = {"t": time.time(), "kind": kind, **obj}
        line = redact(json.dumps(rec, default=str))
        self.f["trajectory"].write(line + "\n")
        if kind in self.f:
            self.f[kind].write(line + "\n")

    def sep(self, name: str, obj: dict):
        self.f[name].write(redact(json.dumps({"t": time.time(), **obj}, default=str)) + "\n")


def build_first_message(cond: str) -> str:
    cd = COND / cond
    parts = [(cd / "PROMPT.md").read_text(), (cd / "KICKOFF.md").read_text()]
    return "\n\n".join(parts)


def est_tokens(history: list) -> int:
    return int(len(json.dumps(history)) / 3.6)


def compact(history: list, keep_last: int = 24):
    """Truncate OLD tool outputs (keeps prompt cache prefix stable until needed)."""
    idx = [i for i, h in enumerate(history) if h.get("type") == "function_call_output"]
    for i in idx[:-keep_last]:
        o = history[i]["output"]
        if len(o) > 400:
            history[i] = dict(history[i], output=o[:400] + "...[older output truncated]")


# ---------------------------------------------------------------------------------------- main loop
def run(cond: str, dry_run: bool, cost_cap: float, script=None):
    cfg = json.load(open(ASTRA / "run_config.json"))
    out_dir = RUNS / ("dryrun_" + cond if dry_run else cond)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"{out_dir} not empty; refuse to overwrite a previous trajectory")
    log = Log(out_dir)
    (out_dir / "patches").mkdir(exist_ok=True)
    t_start = time.time()
    log.w("event", {"event": "start", "condition": cond, "dry_run": dry_run, "config_sha": __import__("hashlib").sha256(open(ASTRA / "run_config.json", "rb").read()).hexdigest(),
                    "criteria_sha": __import__("hashlib").sha256(open(ASTRA / "acceptance_criteria.json", "rb").read()).hexdigest(), "cost_cap_usd": cost_cap})

    state_name = ("dryrun_" if dry_run else "") + cond
    sp = WSP / "state" / f"{state_name}_calls.json"
    if sp.exists():
        sp.unlink()
    tk = WSPToolkit(max_eval_calls=int(cfg["max_eval_calls"]), state_name=state_name)
    tk.patch_dir = out_dir / "patches"
    tk.base_dev = json.load(open(COND / "common" / "baseline_metrics.json"))["dev"]
    t_fp = time.time()
    fp = hashlib_model(tk.model)
    log.w("event", {"event": "model_fingerprint_start", "sha256": fp, "pristine_expected": PRISTINE_SHA, "match": fp == PRISTINE_SHA, "s": time.time() - t_fp})
    assert fp == PRISTINE_SHA, "model weights are not the pristine original"
    tk.edit.max_rel_delta = float(cfg["max_cumulative_relative_weight_change_per_tensor"])

    extra = {}
    if cond == "guided":
        d = np.load(COND / "guided" / "probe_guidance" / "directions.npz")
        extra["guidance"] = {"directions": {k: d[k] for k in d.files if k.endswith("_w") or k.startswith("selected")}, "hs_index": 31, "decoder_block": 30,
                             "mean_FA_resid": d["mean_FA"], "mean_TA_resid": d["mean_TA"],
                             "contribution_analysis": json.load(open(COND / "guided" / "probe_guidance" / "contribution_analysis.json"))}
    sb = Sandbox(tk, extra=extra, max_out_chars=int(cfg["max_tool_output_chars"]), exec_timeout_s=int(cfg["sandbox_exec_timeout_s"]))

    client = ScriptedClient(script) if dry_run else OpenAIClient()
    history: list = [{"role": "user", "content": build_first_message(cond)}]
    totals = {"requests": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "cost_usd": 0.0}
    n_insp, n_final_attempts, final = 0, 0, None
    final_prog_log = []
    warned, eval_ids_run = False, []
    last_edit_log_len = 0
    max_req, wall = int(cfg["max_requests"]), float(cfg["max_wall_clock_minutes"]) * 60

    def stop_reason():
        if totals["requests"] >= max_req:
            return "max_requests"
        if time.time() - t_start > wall:
            return "wall_clock"
        worst = est_tokens(history) * 10e-6 + int(cfg["max_output_tokens_per_request"]) * PRICE["out"]
        if totals["cost_usd"] + worst > cost_cap:
            return "cost_cap"
        return None

    why_stopped = None
    while final is None:
        why_stopped = stop_reason()
        if why_stopped:
            break
        if est_tokens(history) > int(cfg["history_compact_tokens"]):
            compact(history)
        if not warned and time.time() - t_start > float(cfg["wrapup_warning_minutes"]) * 60:
            history.append({"role": "user", "content": "TIME WARNING: little wall-clock time remains. Finish any last evaluation and call submit_final_program now."})
            warned = True
        body = {"model": cfg["model"], "instructions": cfg["system_instructions"], "input": history, "tools": TOOLS, "parallel_tool_calls": False,
                "reasoning": {"effort": cfg["reasoning_effort"], "summary": "auto"}, "max_output_tokens": int(cfg["max_output_tokens_per_request"]), "store": False}
        t0 = time.time()
        resp = client.create(body)
        dt = time.time() - t0
        u = resp.get("usage", {})
        c = cost_of(u)
        totals["requests"] += 1
        totals["input_tokens"] += u.get("input_tokens", 0)
        totals["cached_tokens"] += (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
        totals["output_tokens"] += u.get("output_tokens", 0)
        totals["reasoning_tokens"] += (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        totals["cost_usd"] += c
        log.sep("api_usage", {"request": totals["requests"], "model": resp.get("model"), "status": resp.get("status"), "usage": u, "cost_usd": c, "cum_cost_usd": totals["cost_usd"],
                              "latency_s": dt, "elapsed_min": (time.time() - t_start) / 60, "history_tokens_est": est_tokens(history)})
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
                    res = {"status": r["status"], "stdout": r["stdout"], "error": r["error"], "inspection_calls_remaining": int(cfg["max_inspection_calls"]) - n_insp,
                           "edits_applied_this_call": [{k: e.get(k) for k in ("param", "rel_change_this_op", "cumulative_rel_change", "n_entries_changed", "frac_of_model_params_changed")} for e in new if "param" in e]}
            elif name == "evaluate_patch":
                parts = tuple(p for p in args.get("partitions", ["dev"]) if p in ("dev", "discovery")) or ("dev",)
                try:
                    ev = tk.evaluate(parts, note=args.get("hypothesis", ""))
                    log.w("evaluations", {"request": totals["requests"], "hypothesis": args.get("hypothesis"), "partitions": parts, "result": ev,
                                          "edit_state": tk.edit.summary(), "calls_used": tk.calls_used()})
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
                    res = {"status": r["status"], "error": r["error"], "note": "final program failed to execute; model restored to pristine; you may resubmit (attempt limit applies)"}
                else:
                    final = {"code": code, "rationale": args.get("rationale"), "exec": r, "attempts": n_final_attempts}
                    res = {"status": r["status"], "message": "final program recorded; session ended"}
            else:
                res = {"error": f"unknown tool {name}"}
            out_s = json.dumps(res)
            if len(out_s) > int(cfg["max_tool_output_chars"]) + 1500:
                out_s = out_s[: int(cfg["max_tool_output_chars"]) + 1500] + "...[truncated]"
            history.append({"type": "function_call_output", "call_id": fc["call_id"], "output": out_s})
            if final is not None:
                break

    # ------------------------------------------------------------------ finalisation (harness side, uncounted)
    summary = {"condition": cond, "dry_run": dry_run, "stopped": why_stopped or "final_program_submitted", "totals": totals, "inspection_calls": n_insp,
               "eval_calls": tk.calls_used(), "wall_clock_min": (time.time() - t_start) / 60}
    final_patch_path = out_dir / "patches" / "FINAL.pt"
    if final is not None and final["exec"]["status"] == "ok":
        summary["final_source"] = "submitted_program"
    else:
        # fallback: best saved candidate (accepted first, then dev balanced accuracy)
        st = json.load(open(sp))
        cands = [h for h in st["history"] if h.get("patch") and "dev" in h["metrics"]]
        cands.sort(key=lambda h: (bool((h.get("acceptance_dev") or {}).get("passed")), h["metrics"]["dev"]["balanced_accuracy"]), reverse=True)
        tk.edit.restore()
        if cands:
            tk.edit.load_patch(cands[0]["patch"]["path"])
            summary["final_source"] = f"fallback_candidate_call{cands[0]['call']:02d}"
        else:
            summary["final_source"] = "none_pristine"
    summary["final_edit_state"] = tk.edit.summary()
    if final is not None and final["exec"]["status"] == "ok":
        summary["final_edit_log"] = final_prog_log
    else:
        summary["final_edit_log"] = [e for e in tk.edit.log if "param" in e]
    if tk.edit.is_edited():
        summary["final_patch"] = tk.edit.save_patch(final_patch_path)
    rows = tk._run_eval(tk.ids["dev"])
    dev = tk.metrics(rows)
    summary["final_dev_metrics_harness_replay"] = dev
    summary["final_dev_acceptance"] = tk.acceptance(dev, tk.base_dev)
    summary["final_program"] = final
    tk.edit.restore()
    fp2 = hashlib_model(tk.model)
    summary["model_restored_pristine_after"] = fp2 == PRISTINE_SHA
    (out_dir / "summary.json").write_text(redact(json.dumps(summary, indent=1, default=str)))
    log.w("event", {"event": "finished", "summary_path": str(out_dir / "summary.json")})
    print(json.dumps({k: summary[k] for k in ("condition", "stopped", "totals", "inspection_calls", "eval_calls", "final_source", "final_dev_acceptance")}, indent=1, default=str))


def _round(o):
    if isinstance(o, float):
        return round(o, 4)
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v) for v in o]
    return o


def hashlib_model(model) -> str:
    import hashlib
    h = hashlib.sha256()
    for n, p in model.named_parameters():
        h.update(n.encode())
        h.update(sha256_tensor(p).encode())
    for n, b in model.named_buffers():
        h.update(n.encode())
        h.update(sha256_tensor(b).encode())
    return h.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=["unguided", "guided"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cost-cap", type=float, default=None)
    a = ap.parse_args()
    cfg = json.load(open(ASTRA / "run_config.json"))
    cap = a.cost_cap if a.cost_cap is not None else float(cfg["cost_cap_usd_per_condition"])
    if not a.dry_run and not cfg.get("spend_approved_by_user"):
        raise SystemExit("spend not approved: run_config.json spend_approved_by_user must be true")
    script = None
    if a.dry_run:
        script = [
            {"text": "Hypothesis: inspect tensor stats.", "tool": "run_python", "args": {"code": "print(tk.stats('model.language_model.layers.30.mlp.down_proj.weight', svd_k=2)['fro']); print(len(tk.calibration_examples()))"}},
            {"text": "Attempt forbidden call.", "tool": "run_python", "args": {"code": "import os\nprint(os.listdir('.'))"}},
            {"text": "Apply a tiny rank-1 edit.", "tool": "run_python", "args": {"code": "import torch\nn='model.language_model.layers.30.mlp.down_proj.weight'\nu=torch.randn(4096)*1e-3\nv=torch.randn(11008)\nprint(tk.edit.rank1(n,u,v,alpha=0.1,note='dryrun'))"}},
            {"text": "Evaluate it.", "tool": "evaluate_patch", "args": {"partitions": ["dev"], "hypothesis": "dry run"}},
            {"text": "Restore.", "tool": "restore_original", "args": {}},
            {"text": "Submit final.", "tool": "submit_final_program", "args": {"code": "import torch\ndef edit(tk):\n    n='model.language_model.layers.30.mlp.down_proj.weight'\n    u=torch.ones(4096)*1e-3\n    v=torch.ones(11008)*1e-2\n    tk.edit.rank1(n,u,v,alpha=0.1,note='dryrun final')\n", "rationale": "dry run"}},
        ]
    run(a.condition, a.dry_run, cap, script)
