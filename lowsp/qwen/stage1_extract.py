#!/usr/bin/env python3
"""Stage 1: original Qwen3.5-0.8B predictions, logits, and hidden states."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

from lowsp.runtime import PROTOCOL, REPO, bind

CFG, OUT = bind()
ROOT = REPO
M = PROTOCOL
SHARDS = int(os.environ.get("LOWSP_SHARDS", "1"))


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def load_data():
    held = pickle.load(open(OUT / "samples.pkl", "rb"))
    train = pickle.load(open(OUT / "train_samples.pkl", "rb"))
    return held, train


def shard_of(samples, shard, shards):
    groups = OrderedDict()
    for s in samples:
        groups.setdefault(str(s["video_path"]), []).append(s)
    buckets = [[] for _ in range(shards)]
    for g in groups.values():
        k = min(range(shards), key=lambda i: len(buckets[i]))
        buckets[k].extend(g)
    return buckets[shard]


def worker(shard, shards):
    import numpy as np
    import torch
    from lowsp.qwen.qwen_model import extract_one, get_adapter, load_cfg
    from hallu_probe.extract import set_seeds
    from hallu_probe.full_results.qwen25vl32.datasets import load_score_helpers

    torch.set_num_threads(2)
    cfg = load_cfg()
    set_seeds(int(cfg["seed"]))
    held, train = load_data()
    adapter = get_adapter()
    bundle = adapter.bundle
    helpers = load_score_helpers(cfg)

    # Probe pool first so PCA can run while held-out extraction continues.
    pool = set(json.loads((M / "partitions/probe_pool_qids.json").read_text()))
    man = json.loads((M / "partitions/partitions.json").read_text())
    phases = [
        ("probe", [train[q] for q in train if q in pool]),
        ("dev", [train[q] for q in man["dev"]["ids"]]),
    ]
    counts = {}
    for s in held:
        counts[s["bench"]] = counts.get(s["bench"], 0) + 1
    for b in sorted(counts, key=lambda b: (counts[b], b)):
        phases.append((f"heldout_{b}", [s for s in held if s["bench"] == b]))

    for phase, samples in phases:
        d = OUT / "stage1" / phase
        d.mkdir(parents=True, exist_ok=True)
        done = set()
        for p in d.glob("*.json"):
            done.update(r["question_id"] for r in json.loads(p.read_text()))
        todo = [s for s in shard_of(samples, shard, shards) if s["question_id"] not in done]
        t0 = time.time()
        buf_m, buf_h, buf_f = [], [], []

        def flush():
            if not buf_m:
                return
            idx = len(list(d.glob(f"s{shard}_*.json")))
            stem = f"s{shard}_{idx:05d}"
            npz = d / f"{stem}.npz"
            tmp = d / f"{stem}.tmp.npz"
            np.savez(tmp, qids=np.array([m["question_id"] for m in buf_m]),
                     hs_pre=np.stack(buf_h), final_raw=np.stack(buf_f))
            os.replace(tmp, npz)
            js = d / f"{stem}.json"
            jt = d / f"{stem}.json.tmp"
            jt.write_text(json.dumps(buf_m, ensure_ascii=False, default=str))
            os.replace(jt, js)
            buf_m.clear(); buf_h.clear(); buf_f.clear()

        for i, s in enumerate(todo, 1):
            last = None
            for attempt in range(2):
                try:
                    rec = extract_one(bundle, s, cfg, helpers, capture_hs=True)
                    break
                except Exception as e:
                    last = e
                    log(f"Failed {s['question_id']} attempt {attempt + 1}: {type(e).__name__}: {e}")
                    torch.cuda.empty_cache()
            else:
                flush()
                raise RuntimeError(f"Failed to evaluate {s['question_id']}: {last}")
            buf_m.append(rec["meta"])
            buf_h.append(rec["hs_pre"])
            buf_f.append(rec["final_raw"])
            if len(buf_m) >= 32:
                flush()
            if i % 100 == 0:
                log(f"shard {shard} {phase}: {len(done) + i}/{len(samples)} total; {(time.time() - t0) / i:.3f}s/q")
        flush()
        (d / f"s{shard}.done").write_text("done\n")
        log(f"shard {shard} finished {phase}")


def read_phase(phase, layers=None, load_hs=True):
    import numpy as np

    d = OUT / "stage1" / phase
    meta, hs, fr = [], [], []
    for p in sorted(d.glob("*.json")):
        rows = json.loads(p.read_text())
        meta.extend(rows)
        if load_hs:
            with np.load(p.with_suffix(".npz")) as z:
                assert z["qids"].tolist() == [r["question_id"] for r in rows]
                h = z["hs_pre"]
                hs.append(h if layers is None else h[:, layers, :])
                fr.append(z["final_raw"])
    ids = [r["question_id"] for r in meta]
    assert len(ids) == len(set(ids)), f"duplicate questions in {phase}"
    if not load_hs:
        return meta, None, None
    return meta, np.concatenate(hs), np.concatenate(fr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int)
    ap.add_argument("--shards", type=int, default=SHARDS)
    a = ap.parse_args()
    if a.shard is not None:
        worker(a.shard, a.shards)
        return
    from lowsp.qwen.qwen_model import check_gpu
    check_gpu()
    ps = []
    for k in range(a.shards):
        f = open(OUT / "logs" / f"stage1_{k}.log", "a")
        ps.append(subprocess.Popen(
            [sys.executable, "-B", "-u", __file__, "--shard", str(k), "--shards", str(a.shards)],
            cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=os.environ.copy()))
    codes = [p.wait() for p in ps]
    log(f"Stage 1 extraction exit codes: {codes}")
    if any(codes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
