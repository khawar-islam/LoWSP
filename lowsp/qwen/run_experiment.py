#!/usr/bin/env python3
"""Qwen3.5-0.8B repeated runs: unlocalized WSP vs LoWSP K=8."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import pickle
import shutil
import signal
import subprocess
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

from lowsp.runtime import PROTOCOL, REPO, bind

CFG, OUT = bind()
ROOT = REPO
SRC = OUT
M = PROTOCOL
RUNS = {"lowsp_k8": ("lowsp_k8", 1)}
CONDS = {n: "pca_constrained" for n in RUNS}
ORDER = ["VideoHallucer", "VidHalluc", "EventHallusion", "ELV-Halluc", "VidHal"]


def condition(name):
    return RUNS[name][0]


def cond_dir_of(name):
    return OUT / "conditions" / condition(name)
LABELS = {"original": "Original model", "lowsp_k8": "LoWSP K=8 with PCA-64"}
COST_CAP = float(CFG.get("cost_cap_usd", 6.0))
SHARDS = int(CFG.get("shards", 1))


def jread(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def jlines(p):
    p = Path(p)
    if not p.exists():
        return []
    out = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def atomic_text(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def read_csv(p):
    import pandas as pd

    df = pd.read_csv(p, keep_default_na=False, dtype={"question_id": str})
    if "is_binary" in df:
        df["is_binary"] = df["is_binary"].astype(str).str.lower().isin(["true", "1"])
    if "correct" in df:
        df["correct"] = df["correct"].astype(int)
    return df


def original():
    return read_csv(OUT / "eval/preds_original.csv")


def dataset_order():
    return list(ORDER)


def get_samples():
    p = OUT / "samples.pkl"
    if not p.exists():
        raise FileNotFoundError("samples.pkl is missing; run the prepare-data stage first")
    with p.open("rb") as f:
        samples = pickle.load(f)
    missing = [s["video_path"] for s in samples if not Path(s["video_path"]).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} evaluation videos missing, e.g. {missing[:3]}")
    return samples


def install_speedups():
    import torch
    from hallu_probe.full_results.qwen25vl32 import datasets
    from hallu_probe.wsp.toolkit import WSPToolkit, sha256_tensor

    torch.set_num_threads(2)
    real_empty = torch.cuda.empty_cache
    calls = [0]

    def throttled_empty():
        calls[0] += 1
        if calls[0] % 100 == 0 or (torch.cuda.is_initialized() and torch.cuda.memory_reserved() > 20 * 1024**3):
            real_empty()

    torch.cuda.empty_cache = throttled_empty

    real_helpers = datasets.load_score_helpers
    helper_cache = {}

    def cached_helpers(cfg):
        if "h" not in helper_cache:
            helper_cache["h"] = real_helpers(cfg)
        return helper_cache["h"]

    datasets.load_score_helpers = cached_helpers

    real_eval = WSPToolkit._run_eval

    def cached_eval(self, qids, max_new_tokens=None):
        cache = getattr(self, "_fast_eval_cache", None)
        if cache is None:
            cache = {}
            self._fast_eval_cache = cache
        h = hashlib.sha256()
        for n in sorted(self.edit._modified_names()):
            h.update(n.encode())
            h.update(sha256_tensor(self.edit.params[n]).encode())
        key = (h.hexdigest(), tuple(qids), max_new_tokens)
        if key not in cache:
            cache[key] = real_eval(self, qids, max_new_tokens)
        else:
            log("Reused identical development/calibration evaluation")
        return [dict(r) for r in cache[key]]

    WSPToolkit._run_eval = cached_eval
    return real_empty


def prepare_state(state: Path):
    state.mkdir(parents=True, exist_ok=True)
    dst = state / "_samples_private.pkl"
    if not dst.exists():
        shutil.copy(OUT / "model_state/_samples_private.pkl", dst)


def verify_fixed():
    fixed = jread(OUT / "packaged_protocol.json")
    assert fixed, "Packaged LoWSP condition is missing; run the package stage first"
    for rel, h in fixed["files_sha256"].items():
        assert hashlib.sha256((OUT / rel).read_bytes()).hexdigest() == h, f"Packaged file changed: {rel}"


def redirect_driver():
    from hallu_probe.wsp.astra import driver_v2

    mr = OUT / "model_state/_models"
    fr = OUT / "model_state/_features"
    mr.mkdir(parents=True, exist_ok=True)
    fr.mkdir(parents=True, exist_ok=True)
    for link, target in ((mr / "qwen35_08b", OUT / "model_state"), (fr / "qwen35_08b", OUT / "features")):
        try:
            link.symlink_to(target, target_is_directory=True)
        except FileExistsError:
            pass
    driver_v2.MODELS_ROOT = mr
    driver_v2.FR = fr


def get_qwen_adapter():
    from lowsp.qwen import qwen_model

    # Keep any newly created frame cache in this experiment's directory.
    qwen_model.OUT = OUT
    qwen_model.load_cfg = lambda: __import__(
        "hallu_probe.data_vidhalluc", fromlist=["load_yaml_config"]
    ).load_yaml_config(OUT / "config.yaml")
    return qwen_model.get_adapter()


def program(name: str, smoke: bool = False):
    from hallu_probe.wsp.astra import driver_v2
    from hallu_probe.wsp.toolkit import WSPToolkit

    install_speedups()
    verify_fixed()
    cond = condition(name)
    cond_dir = cond_dir_of(name)
    base = OUT / ("smoke" if smoke else "") / "runs" / name
    state = OUT / ("smoke" if smoke else "") / "state" / name
    if smoke:
        shutil.rmtree(base, ignore_errors=True)
        shutil.rmtree(state, ignore_errors=True)
    elif base.exists() and any(base.iterdir()):
        raise RuntimeError(f"Refusing to restart existing run {base}")
    prepare_state(state)

    script = None
    if smoke:
        allowed = jread(cond_dir / "allowed_params.json")["allowed_params"]
        allp = jread(OUT / "conditions/inspectable_params.json")["allowed_params"]
        forbidden = [p for p in allp if p not in allowed]
        p0 = allowed[0]
        edit_list = "tk.allowed_params" if cond == "unlocalized" else repr([p0])
        edit = (
            "import torch\n"
            f"for p in {edit_list}:\n"
            "    w = tk.get_weight(p)\n"
            "    u = torch.ones(w.shape[-2]) * 1e-3\n"
            "    v = torch.ones(w.shape[-1]) * 1e-3\n"
            "    tk.edit.rank1(p, u, v, alpha=0.1, note='smoke')\n"
        )
        inspect = f"assert len(tk.allowed_params) == {len(allowed)}\nprint('allowed', len(tk.allowed_params))\n"
        if cond == "lowsp_k8":
            inspect += (
                "assert 'pca64_pooled_w' in guidance['directions']\n"
                "assert isinstance(guidance['hs_index'], int)\n"
                f"assert set(guidance['allowed_params']) == set({allowed!r})\n"
                f"assert set(tk.allowed_params) == set({allowed!r})\n"
                "assert len(tk.list_params()) == 48\n"
                f"ro = {forbidden[0]!r}\n"
                "rw = tk.get_weight(ro)\n"
                "assert rw.numel() > 0\n"
                "blocked_edit = False\n"
                "try:\n    tk.edit.scale_rows(ro, [0], 0.9)\n"
                "except Exception:\n    blocked_edit = True\n"
                "assert blocked_edit\n"
                "print('pca64 guidance and read-only enforcement ok')\n"
            )
        else:
            assert not (cond_dir / "probe_guidance").exists()
        if forbidden and cond == "unlocalized":
            inspect += (
                "blocked = False\ntry:\n"
                f"    tk.get_weight({forbidden[0]!r})\n"
                "except Exception:\n    blocked = True\n"
                "assert blocked\n"
            )
        script = [
            {"tool": "run_python", "args": {"code": inspect}},
            {"tool": "run_python", "args": {"code": edit}},
            {"tool": "evaluate_patch", "args": {"partitions": ["dev"], "hypothesis": "smoke"}},
            {"tool": "restore_original", "args": {}},
            {
                "tool": "submit_final_program",
                "args": {
                    "code": "def edit(tk):\n" + "".join("    " + l + "\n" for l in edit.splitlines()),
                    "rationale": "smoke",
                },
            },
        ]
        if cond == "unlocalized":
            script.insert(1, {"tool": "evaluate_patch", "args": {"partitions": ["dev"], "hypothesis": "smoke incomplete edit"}})
        cached = WSPToolkit._run_eval

        def small_eval(self, qids, max_new_tokens=None):
            S = self.samples()
            chosen = []
            for gt in ("yes", "no"):
                chosen += [q for q in qids if str(S[q]["gt"]).strip().lower().rstrip(".") == gt][:1]
            return cached(self, chosen or list(qids)[:2], max_new_tokens)

        WSPToolkit._run_eval = small_eval

    from hallu_probe.wsp.astra.sandbox import Sandbox, SafeTK

    required = set(jread(cond_dir / "allowed_params.json")["allowed_params"])
    assert len(required) == (48 if cond == "unlocalized" else 8)

    def check_complete(tk):
        missing = required - set(tk.edit._modified_names())
        if missing:
            return (
                f"This experiment requires all 48 matrices to be edited. "
                f"{len(required) - len(missing)}/48 are currently changed. "
                f"Unchanged matrices: {sorted(missing)}"
            )
        return None

    real_evaluate = WSPToolkit.evaluate

    def evaluate_all48(self, partitions=("dev",), note=""):
        err = check_complete(self)
        if err:
            raise RuntimeError(err + " This evaluation was not counted.")
        return real_evaluate(self, partitions, note=note)

    if cond == "unlocalized":
        WSPToolkit.evaluate = evaluate_all48

    real_final = Sandbox.run_final_program

    def final_all48(self, code):
        r = real_final(self, code)
        if r["status"] == "ok":
            err = check_complete(self.tk)
            if err:
                r = dict(r)
                r["status"] = "error"
                r["error"] = err
        return r

    if cond == "unlocalized":
        Sandbox.run_final_program = final_all48

    real_acceptance = WSPToolkit.acceptance

    def acceptance_all48(self, dev, base_dev):
        result = real_acceptance(self, dev, base_dev)
        complete = check_complete(self) is None
        result = dict(result)
        result["checks"] = {**result.get("checks", {}), "all_48_matrices_edited": complete}
        result["passed"] = bool(result.get("passed")) and complete
        return result

    if cond == "unlocalized":
        WSPToolkit.acceptance = acceptance_all48
    else:
        readable = set(jread(OUT / "conditions/inspectable_params.json")["allowed_params"])
        WSPToolkit._is_inspectable = lambda self, n: n in self.edit.params and n in readable
        inner_safe_init = SafeTK.__init__

        def safe_init(self, tk):
            inner_safe_init(self, tk)
            self.allowed_params = [p for p in self.allowed_params if p in required]

        SafeTK.__init__ = safe_init

    install_recording(base, smoke)
    from hallu_probe.wsp.astra import driver_v2
    redirect_driver()
    adapter = get_qwen_adapter()
    started = time.time()
    try:
        summary = driver_v2.run(
            "qwen35_08b",
            CONDS[name],
            RUNS[name][1],
            smoke,
            COST_CAP,
            script=script,
            cond_dir=cond_dir,
            out_dir=base,
            state_dir=state,
            max_edited_matrices=len(required),
            adapter=adapter,
        )
    finally:
        if base.exists():
            atomic_text(base / "timing.json", json.dumps({
                "started": started, "ended": time.time(),
                "wall_clock_min": (time.time() - started) / 60}, indent=2))
    if smoke:
        traj = jlines(base / "trajectory.jsonl")
        errors = [
            r for r in traj
            if r.get("kind") == "tool_result" and (r.get("error") or r.get("status") not in (None, "ok"))
        ]
        expected = [r for r in errors if "requires all 48 matrices" in str(r.get("error"))]
        assert len(expected) == (1 if cond == "unlocalized" else 0), f"Unexpected smoke errors: {errors}"
        errors = [r for r in errors if r not in expected]
        if errors:
            raise RuntimeError(f"Smoke tool errors: {errors}")
        evals = jlines(base / "evaluations.jsonl")
        assert len(evals) == 1 and evals[0]["result"]["metrics"]["dev"]["n"] == 2
        assert summary["model_restored_pristine_after"]
        import torch

        saved = torch.load(base / "patches/candidate_call01.pt", map_location="cpu", weights_only=False)
        assert len(saved["tensors"]) == (48 if cond == "unlocalized" else 1)
        assert set(saved["tensors"]) <= required
        log(f"Smoke programming passed: {name}")

PROGRAMMER_SEED = 0


def install_recording(base: Path, smoke: bool):
    """Save every candidate's development predictions and patch, and try a programmer seed."""
    import pandas as pd
    from hallu_probe.wsp.astra import driver_v2
    from hallu_probe.wsp.astra.driver import OpenAIClient
    from hallu_probe.wsp.astra.sandbox import Sandbox
    from hallu_probe.wsp.toolkit import WSPToolkit

    dev_dir = base / "candidate_predictions"
    captured = {}
    active = {"on": False}

    inner_eval = WSPToolkit._run_eval

    def recording_eval(self, qids, max_new_tokens=None):
        rows = inner_eval(self, qids, max_new_tokens)
        if active["on"]:
            captured[tuple(qids)] = [dict(r) for r in rows]
        return rows

    WSPToolkit._run_eval = recording_eval
    inner_evaluate = WSPToolkit.evaluate

    def save_rows(self, label, rows_by_part):
        dev_dir.mkdir(parents=True, exist_ok=True)
        for part, rows in rows_by_part.items():
            pd.DataFrame(rows).to_csv(dev_dir / f"{label}_{part}.csv", index=False)

    def recording_evaluate(self, partitions=("dev",), note=""):
        captured.clear()
        active["on"] = True
        try:
            res = inner_evaluate(self, partitions, note=note)
        finally:
            active["on"] = False
        call = int(res["call"])
        label = f"candidate_call{call:02d}"
        by_part = {}
        for p in partitions:
            for key, rows in captured.items():
                if set(key) <= set(self.ids[p]):
                    by_part[p] = rows
        # If the programmer evaluates only discovery, still save development predictions
        # without returning them to the programmer or consuming another evaluation call.
        if "dev" not in by_part:
            by_part["dev"] = inner_eval(self, self.ids["dev"])
        save_rows(self, label, by_part)
        patch = base / "patches" / f"{label}.pt"
        if not patch.exists():
            self.edit.save_patch(patch)
        per = {}
        for ds in ("VidHalluc", "VideoHallucer"):
            sub = [r for r in by_part["dev"] if r["dataset"] == ds]
            if sub:
                per[ds] = self.metrics(sub, include_per_dataset=False)
        atomic_text(dev_dir / f"{label}_metrics.json", json.dumps({
            "call": call, "pooled": self.metrics(by_part["dev"], include_per_dataset=False),
            "per_dataset": per, "acceptance_dev": res.get("acceptance_dev"),
            "patch": str(patch),
        }, indent=2))
        return res

    WSPToolkit.evaluate = recording_evaluate

    # Save every submitted final program's resulting patch, including rejected attempts.
    inner_final = Sandbox.run_final_program
    attempts = [0]

    def recording_final(self, code):
        r = inner_final(self, code)
        attempts[0] += 1
        label = f"final_attempt{attempts[0]:02d}"
        tk = self.tk
        if tk.edit.is_edited():
            patch = base / "patches" / f"{label}.pt"
            tk.edit.save_patch(patch)
            if r["status"] == "ok":
                rows = inner_eval(tk, tk.ids["dev"])
                save_rows(tk, label, {"dev": rows})
                per = {}
                for ds in ("VidHalluc", "VideoHallucer"):
                    sub = [x for x in rows if x["dataset"] == ds]
                    if sub:
                        per[ds] = tk.metrics(sub, include_per_dataset=False)
                pooled = tk.metrics(rows, include_per_dataset=False)
                atomic_text(dev_dir / f"{label}_metrics.json", json.dumps({
                    "call": label, "pooled": pooled, "per_dataset": per,
                    "acceptance_dev": tk.acceptance(tk.metrics(rows), tk.base_dev),
                    "patch": str(patch),
                }, indent=2))
        return r

    Sandbox.run_final_program = recording_final

    if not smoke:
        real_create = OpenAIClient.create
        seed_state = {"api": "OpenAI Responses API", "requested_seed": PROGRAMMER_SEED,
                      "accepted": None, "requests_with_seed": 0, "error": None}

        def seeded_create(self, body, *args, **kwargs):
            if seed_state["accepted"] is False:
                return real_create(self, body, *args, **kwargs)
            b = dict(body)
            b["seed"] = PROGRAMMER_SEED
            try:
                resp = real_create(self, b, *args, **kwargs)
            except RuntimeError as e:
                msg = str(e)
                if "HTTP 400" in msg and "seed" in msg.lower():
                    seed_state["accepted"] = False
                    seed_state["error"] = msg
                    atomic_text(base / "programmer_seed.json", json.dumps(seed_state, indent=2))
                    return real_create(self, body, *args, **kwargs)
                raise
            seed_state["accepted"] = True
            seed_state["requests_with_seed"] += 1
            atomic_text(base / "programmer_seed.json", json.dumps(seed_state, indent=2))
            return resp

        OpenAIClient.create = seeded_create


def choose_patch(name: str):
    allowed = set(jread(cond_dir_of(name) / "allowed_params.json")["allowed_params"])

    def valid(p):
        if not p or not p.get("tensors"):
            return False
        ts = set(p["tensors"])
        if condition(name) == "unlocalized":
            return ts == allowed
        return ts <= allowed

    s = jread(OUT / "runs" / name / "summary.json")
    if s:
        if s.get("accepted") and valid(s.get("final_patch")):
            return {"path": s["final_patch"]["path"], "kind": "accepted", "tensors": s["final_patch"]["tensors"]}
        best = (s.get("best_unsuccessful_candidate") or {}).get("patch")
        if valid(best):
            return {"path": best["path"], "kind": "rejected", "tensors": best["tensors"]}
    st = jread(OUT / "state" / name / f"{name}_calls.json", {}) or {}
    cands = [h for h in st.get("history", []) if valid(h.get("patch")) and "dev" in h.get("metrics", {})]
    if cands:
        cands.sort(key=lambda h: (
            bool((h.get("acceptance_dev") or {}).get("passed")),
            h["metrics"]["dev"]["balanced_accuracy"],
            -h["metrics"]["dev"]["false_affirmation_rate"],
        ), reverse=True)
        p = cands[0]["patch"]
        return {"path": p["path"], "kind": "rejected", "tensors": p["tensors"]}
    # A run may have submitted a final program without any development evaluation.
    rd = OUT / "runs" / name / "candidate_predictions"
    finals = []
    for f in sorted(rd.glob("final_attempt*_metrics.json")):
        c = jread(f)
        pp = Path(c["patch"])
        if pp.exists():
            import torch
            ts = list(torch.load(pp, map_location="cpu", weights_only=False)["tensors"])
            p = {"path": str(pp), "tensors": ts}
            if valid(p):
                finals.append((c["pooled"]["balanced_accuracy"], -c["pooled"]["false_affirmation_rate"], p))
    if finals:
        finals.sort(key=lambda x: x[:2], reverse=True)
        p = finals[0][2]
        return {"path": p["path"], "kind": "rejected", "tensors": p["tensors"]}
    return None


def load_eval_model():
    from hallu_probe.data_vidhalluc import load_yaml_config
    from hallu_probe.wsp.astra.driver import hashlib_model
    from hallu_probe.wsp.toolkit import EditSession

    cfg = load_yaml_config(OUT / "config.yaml")
    adapter = get_qwen_adapter()
    expected = jread(OUT / "pristine_model_sha.json")["pristine_sha256"]
    assert hashlib_model(adapter.bundle["model"]) == expected, "Pristine model hash mismatch"
    es = EditSession(adapter.bundle["model"], adapter.layers_name)
    return cfg, adapter.bundle, es


def predict(bundle, cfg, s, helpers, real_empty):
    from lowsp.qwen.common import prediction_row
    from lowsp.qwen.qwen_model import extract_one

    last = None
    for attempt in range(2):
        try:
            rec = extract_one(bundle, s, cfg, helpers, capture_hs=False)
            return prediction_row(s, rec["meta"], "fresh_eval")
        except Exception as e:
            last = e
            log(f"Prediction failed {s['question_id']} attempt {attempt + 1}: {type(e).__name__}: {e}")
            real_empty()
    raise RuntimeError(f"Failed to evaluate {s['question_id']}: {last}")


def shard_samples(samples, bench, shard, shards):
    groups = OrderedDict()
    for s in samples:
        if s["bench"] == bench and (bench != "VidHalluc" or s.get("is_binary")):
            groups.setdefault(str(s["video_path"]), []).append(s)
    out = []
    # Assign whole videos to shards, balancing by number of questions.
    buckets = [[] for _ in range(shards)]
    for g in groups.values():
        k = min(range(shards), key=lambda i: len(buckets[i]))
        buckets[k].extend(g)
    out = buckets[shard]
    return out


def eval_worker(name: str, shard: int, shards: int, phase: str = "all"):
    real_empty = install_speedups()
    from hallu_probe.full_results.qwen25vl32.datasets import load_score_helpers

    choice = choose_patch(name)
    assert choice and choice["path"]
    samples = get_samples()
    cfg, bundle, es = load_eval_model()
    allowed = jread(cond_dir_of(name) / "allowed_params.json")["allowed_params"]
    es.set_allowlist(allowed)
    es.load_patch(choice["path"])
    assert set(es._modified_names()) == set(choice["tensors"]) <= set(allowed)
    helpers = load_score_helpers(cfg)

    for bench in dataset_order():
        if phase == "first" and bench not in ORDER[:2]:
            break
        if phase == "rest" and bench in ORDER[:2]:
            continue
        d = OUT / "eval" / bench
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}.shard{shard}.jsonl"
        done = {r["question_id"] for r in jlines(p)}
        # Repair a possible partial final line before appending.
        if p.exists() and p.stat().st_size:
            raw = p.read_bytes()
            if not raw.endswith(b"\n"):
                atomic_text(p, "".join(json.dumps(r) + "\n" for r in jlines(p)))
        todo = [s for s in shard_samples(samples, bench, shard, shards) if s["question_id"] not in done]
        t0 = time.time()
        with p.open("a", encoding="utf-8", buffering=1) as f:
            for i, s in enumerate(todo, 1):
                f.write(json.dumps(predict(bundle, cfg, s, helpers, real_empty)) + "\n")
                if i % 50 == 0:
                    log(f"{name} shard {shard} {bench}: {len(done) + i} ({(time.time() - t0) / i:.3f}s/q)")
        (d / f"{name}.shard{shard}.done").write_text("done\n")
        # Finish the current (smaller) dataset before any shard starts the next one.
        while not all((d / f"{name}.shard{k}.done").exists() for k in range(shards)):
            time.sleep(2)
    es.restore()


def condition_predictions(name, bench):
    import pandas as pd

    rows = {}
    d = OUT / "eval" / bench
    if d.exists():
        for p in sorted(d.glob(f"{name}.shard*.jsonl")):
            for r in jlines(p):
                rows[r["question_id"]] = r
    return pd.DataFrame(list(rows.values()))


def metrics(df, orig):
    from hallu_probe.wsp.icml2027.eval_5bench_minicpm46 import binary_metrics

    b = df[df["is_binary"]]
    out = {"FAR": None, "OR": None, "BA": None, "Pres.": None}
    if len(b):
        m = binary_metrics(b, orig)
        out.update({"FAR": m["FA_rate"], "OR": m["omission_rate"], "BA": m["balanced_accuracy"], "Pres.": m["correct_preservation"]})
    else:
        ok = set(orig.loc[orig["correct"] == 1, "question_id"])
        was = df[df["question_id"].isin(ok)]
        out["Pres."] = float(was["correct"].mean()) if len(was) else None
    out["Accuracy"] = float(df["correct"].mean())
    return out


def fmt(x):
    import pandas as pd

    if x is None:
        return "--"
    if isinstance(x, float):
        return "--" if pd.isna(x) else f"{x:.3f}"
    return str(x)


CHILDREN = []


def spawn(args, logname):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    f = open(OUT / "logs" / logname, "a", buffering=1)
    p = subprocess.Popen(
        [sys.executable, "-B", "-u", str(Path(__file__).resolve()), *args],
        cwd=ROOT,
        stdout=f,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
    )
    f.close()
    CHILDREN.append(p)
    return p


def stop_children(*_):
    for p in CHILDREN:
        if p.poll() is None:
            p.terminate()
    if _:
        raise SystemExit(143)


def check_api():
    import requests
    from hallu_probe.wsp.astra.apikey import load_key, redact

    r = requests.get(
        "https://api.openai.com/v1/models/" + str(CFG.get("programmer_model", "gpt-6.3-astra")),
        headers={"Authorization": "Bearer " + load_key()},
        timeout=30,
    )
    if r.status_code != 200:
        raise RuntimeError(f"Programmer model check failed: HTTP {r.status_code}: {redact(r.text)[:300]}")


def progress(stage, failures=None):
    lines = ["# Progress", "", f"Updated: {time.strftime('%Y-%m-%d %H:%M:%S')}", f"Stage: {stage}", ""]
    total = 0.0
    for n in RUNS:
        rd = OUT / "runs" / n
        s = jread(rd / "summary.json")
        usage = jlines(rd / "api_usage.jsonl")
        cost = sum(float(u.get("cost_usd", 0)) for u in usage)
        total += cost
        if s:
            status = f"finished, accepted={s['accepted']}, stopped={s['stopped']}"
        elif rd.exists():
            status = "programming started"
        else:
            status = "not started"
        counts = []
        for b in ORDER:
            d = OUT / "eval" / b
            c = sum(len(jlines(p)) for p in d.glob(f"{n}.shard*.jsonl")) if d.exists() else 0
            counts.append(f"{b}={c}")
        lines.append(f"- {n}: {status}; requests={len(usage)}, dev evaluations={len(jlines(rd / 'evaluations.jsonl'))}, "
                     f"cost=${cost:.3f}; " + ", ".join(counts))
    lines += ["", f"Total API cost: ${total:.3f}"]
    if failures:
        lines += ["", "Failures: " + json.dumps(failures)]
    atomic_text(OUT / "progress.md", "\n".join(lines) + "\n")


def smoke():
    from lowsp.qwen.qwen_model import check_gpu

    verify_fixed()
    check_gpu()
    check_api()
    (OUT / "smoke/passed.json").unlink(missing_ok=True)
    ps = {n: spawn(["program", "--name", n, "--smoke"], f"smoke_{n}.log")
          for n in RUNS}
    codes = {n: p.wait() for n, p in ps.items()}
    if any(codes.values()):
        raise RuntimeError(f"Programming smoke test failed: {codes}")
    atomic_text(OUT / "smoke/passed.json", json.dumps({"passed": True, "time": time.time()}))
    log("SMOKE TEST PASSED")


def full():
    from lowsp.qwen.qwen_model import check_gpu

    verify_fixed()
    if not (jread(OUT / "smoke/passed.json") or {}).get("passed"):
        raise RuntimeError("Run the smoke test before the full experiment")
    check_gpu()
    check_api()
    failures = {}
    prog = {}
    ready = []
    for n in RUNS:
        rd = OUT / "runs" / n
        if (rd / "summary.json").exists():
            ready.append(n)
            continue
        if rd.exists() and any(rd.iterdir()):
            failures[n] = f"Incomplete previous programming run in {rd}; not restarting automatically"
            ready.append(n)
            continue
        prog[n] = spawn(["program", "--name", n], f"program_{n}.log")
        log(f"Started programming: {n}, pid={prog[n].pid}")

    # Phase 1: evaluate VideoHallucer and the 400 binary VidHalluc questions for every run.
    # Phase 2 starts only after every run has finished phase 1 or has no candidate.
    for phase in ("first", "rest"):
        queue = []
        active = {}
        seen = set()
        last = 0
        while True:
            for n in list(prog):
                rc = prog[n].poll()
                if rc is not None:
                    del prog[n]
                    ready.append(n)
                    if rc != 0 or not (OUT / "runs" / n / "summary.json").exists():
                        failures[n] = f"Programming failed with exit code {rc}"
                    log(f"Programming finished: {n}, exit={rc}")
            for n in ready:
                if n not in seen:
                    seen.add(n)
                    if choose_patch(n):
                        queue.append(n)
                    else:
                        failures.setdefault(n, "No candidate available for held-out evaluation")
            while queue and len(active) < 2:
                n = queue.pop(0)
                benches = ORDER[:2] if phase == "first" else ORDER[2:]
                for b in benches:
                    for marker in (OUT / "eval" / b).glob(f"{n}.shard*.done"):
                        marker.unlink()
                active[n] = [
                    spawn(["eval", "--name", n, "--shard", str(k), "--shards", str(SHARDS), "--phase", phase],
                          f"eval_{n}_{k}.log")
                    for k in range(SHARDS)
                ]
                log(f"Started evaluation ({phase}): {n}")
            for n in list(active):
                codes = [p.poll() for p in active[n]]
                if any(rc not in (None, 0) for rc in codes):
                    for p in active[n]:
                        if p.poll() is None:
                            p.terminate()
                    for p in active[n]:
                        p.wait()
                    failures[n] = f"Evaluation ({phase}) failed: {codes}"
                    log(f"{n}: {failures[n]}")
                    del active[n]
                elif all(rc == 0 for rc in codes):
                    log(f"Evaluation ({phase}) finished: {n}")
                    del active[n]
            done = not prog and not queue and not active and len(seen) == len(RUNS)
            if done or time.time() - last > 20:
                progress(f"evaluation phase: {phase}", failures)
                last = time.time()
            if done:
                break
            time.sleep(3)

    import pandas as pd

    for n in RUNS:
        frames = [condition_predictions(n, b) for b in ORDER]
        frames = [f for f in frames if len(f)]
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(OUT / "eval" / f"preds_{n}.csv", index=False)
    atomic_text(OUT / "failures.json", json.dumps(failures, indent=2))
    progress("finished" if not failures else "finished with errors", failures)
    log("Full experiment ended" + (f" with errors: {failures}" if failures else " successfully"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "full", "program", "eval"])
    ap.add_argument("--name", choices=list(CONDS))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=SHARDS)
    ap.add_argument("--phase", choices=["first", "rest", "all"], default="all")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    if a.mode in ("smoke", "full"):
        OUT.mkdir(exist_ok=True)
        lock = open(OUT / ".lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, stop_children)
        try:
            smoke() if a.mode == "smoke" else full()
        except BaseException:
            stop_children()
            raise
    elif a.mode == "program":
        program(a.name, a.smoke)
    elif a.mode == "eval":
        eval_worker(a.name, a.shard, a.shards, a.phase)


if __name__ == "__main__":
    main()
