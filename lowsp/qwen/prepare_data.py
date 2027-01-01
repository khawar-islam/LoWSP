#!/usr/bin/env python3
"""Build the fixed probe, discovery, development, and held-out splits."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from collections import Counter
from pathlib import Path

from lowsp.qwen.common import CFG, M, OUT, ROOT


def dataset_cfg():
    return {
        "seed": int(CFG.get("seed", 0)),
        "n_frames": int(CFG.get("n_frames", 32)),
        "lmu_data": os.environ["LMUData"],
        "ach_target_questions": int(CFG.get("ach_target_questions", 3000)),
        "include_tsh": bool(CFG.get("include_tsh", True)),
        "include_sth": bool(CFG.get("include_sth", False)),
        "max_new_tokens": int(CFG.get("max_new_tokens", 32)),
        "max_new_tokens_tsh": int(CFG.get("max_new_tokens_tsh", 128)),
        "max_new_tokens_sth": int(CFG.get("max_new_tokens_sth", 128)),
    }


def build_heldout(cfg):
    import pandas as pd
    from hallu_probe.data_vidhalluc import resolve_lmu
    from hallu_probe.full_results.qwen25vl32.datasets import build_dataset

    pdir = M / "partitions"
    man = json.loads((pdir / "partitions.json").read_text())
    uni = pd.read_csv(pdir / "universe.csv", dtype=str, keep_default_na=False)
    pool_ids = set(json.loads((pdir / "probe_pool_qids.json").read_text()))
    dev_ids = set(man["dev"]["ids"])
    disc_ids = set(man["discovery"]["ids"])
    vh_eval_ids = set(man["eval"]["ids"])

    used_vh_bqa_vids = set(uni.loc[uni["dataset"] == "VidHalluc", "video_id"].astype(str))
    used_vhal_vids = set(
        uni.loc[
            (uni["dataset"] == "VideoHallucer") & (uni["question_id"].isin(pool_ids | dev_ids | disc_ids)),
            "video_id",
        ].astype(str)
    )

    fresh = pd.read_csv(M / "fresh_eval" / "fresh_eval_rows.csv", dtype=str, keep_default_na=False)
    fresh_vh_vids = set(fresh.loc[fresh["dataset"] == "VidHalluc_Fresh", "video_id"].astype(str))
    fresh_elv_vids = set(fresh.loc[fresh["dataset"] == "ELV-Halluc", "video_id"].astype(str))
    assert not (used_vh_bqa_vids & fresh_vh_vids), "VidHalluc fresh split overlaps the probe/dev pool"

    samples = []
    for s in build_dataset("EventHallusion", cfg):
        s["bench"] = "EventHallusion"
        s["eval_split"] = str(s["subtask"])
        s["is_binary"] = True
        samples.append(s)

    for s in build_dataset("VideoHallucer", cfg):
        qid = s["question_id"]
        if qid in vh_eval_ids or (s["subtask"] == "fact_detect" and str(s["video_id"]) not in used_vhal_vids):
            assert qid not in pool_ids and qid not in dev_ids and qid not in disc_ids
            assert str(s["video_id"]) not in used_vhal_vids
            s["bench"] = "VideoHallucer"
            s["eval_split"] = "eval_400" if qid in vh_eval_ids else "fact_detect_disjoint"
            s["is_binary"] = True
            samples.append(s)

    cfg_all = dict(cfg, ach_target_questions=999999)
    vh_all = build_dataset("VidHalluc", cfg_all)
    vh_bqa_map = {s["question_id"]: s for s in vh_all if s["subtask"] == "ACH-BQA"}
    for _, r in fresh[fresh["dataset"] == "VidHalluc_Fresh"].iterrows():
        s = dict(vh_bqa_map[r["question_id"]])
        assert str(s["video_id"]) not in used_vh_bqa_vids
        s["bench"] = "VidHalluc"
        s["eval_split"] = "ACH-BQA"
        s["is_binary"] = True
        samples.append(s)
    for s in vh_all:
        if s["subtask"] == "ACH-MCQ" and str(s["video_id"]) in fresh_vh_vids:
            assert str(s["video_id"]) not in used_vh_bqa_vids
            s["bench"] = "VidHalluc"
            s["eval_split"] = "ACH-MCQ"
            s["is_binary"] = False
            samples.append(s)
        elif s["subtask"] == "TSH" and str(s["video_id"]) not in used_vh_bqa_vids and str(s["video_id"]) not in fresh_vh_vids:
            s["bench"] = "VidHalluc"
            s["eval_split"] = "TSH"
            s["is_binary"] = False
            samples.append(s)

    lmu = resolve_lmu(cfg)
    raw_elv = [json.loads(l) for l in open(lmu / "ELV-Halluc" / "ELV_Halluc.jsonl", encoding="utf-8")]
    failed_elv = set()
    fp = lmu / "ELV-Halluc" / "failed_ids.txt"
    if fp.exists():
        failed_elv = {x.strip() for x in fp.read_text().splitlines() if x.strip()}
    raw_elv_valid = [r for r in raw_elv if r["id"] not in failed_elv]
    elv_ds = build_dataset("ELV-Halluc", cfg)
    assert len(raw_elv_valid) == len(elv_ds)
    fresh_elv_qids = set(fresh.loc[fresh["dataset"] == "ELV-Halluc", "question_id"])
    for s, r in zip(elv_ds, raw_elv_valid):
        if str(s["video_id"]) in fresh_elv_vids:
            s["bench"] = "ELV-Halluc"
            s["aspect"] = str(r.get("aspect", "unknown"))
            s["part_nums"] = r.get("part_nums")
            s["in_fresh_400"] = s["question_id"] in fresh_elv_qids
            s["eval_split"] = str(s["subtask"])
            s["is_binary"] = True
            samples.append(s)

    for s in build_dataset("VidHal", cfg):
        s["bench"] = "VidHal"
        s["eval_split"] = str(s.get("aspect") or s.get("category") or "mcqa")
        s["is_binary"] = False
        samples.append(s)
    return samples


def main():
    import pandas as pd
    from hallu_probe.full_results.qwen25vl32.datasets import build_dataset

    pdir = M / "partitions"
    man = json.loads((pdir / "partitions.json").read_text())
    assert man["seed"] == 20261235
    pool = json.loads((pdir / "probe_pool_qids.json").read_text())
    disc, dev = man["discovery"]["ids"], man["dev"]["ids"]
    cfg = dataset_cfg()

    held = build_heldout(cfg)
    want = set(pool) | set(disc) | set(dev)
    found = {}
    for ds in ("VidHalluc", "VideoHallucer"):
        for s in build_dataset(ds, cfg):
            if s["question_id"] in want:
                found[s["question_id"]] = s
    missing = want - set(found)
    if missing:
        cfg_all = dict(cfg, ach_target_questions=999999)
        for ds in ("VidHalluc", "VideoHallucer"):
            for s in build_dataset(ds, cfg_all):
                if s["question_id"] in missing:
                    found[s["question_id"]] = s
    missing = want - set(found)
    assert not missing, f"{len(missing)} samples missing: {sorted(missing)[:5]}"

    uni = pd.read_csv(pdir / "universe.csv", dtype=str, keep_default_na=False).set_index("question_id")
    for q in pool:
        assert str(found[q]["gt"]).strip().lower().rstrip(".") == uni.loc[q, "g"], q

    counts = Counter(s["bench"] for s in held)
    assert counts == {"EventHallusion": 409, "VideoHallucer": 422, "VidHal": 1000, "VidHalluc": 1241, "ELV-Halluc": 2400}, counts
    assert sum(s["bench"] == "VidHalluc" and s["is_binary"] for s in held) == 400
    assert Counter(found[q]["dataset"] for q in dev) == {"VidHalluc": 48, "VideoHallucer": 48}
    assert len({s["question_id"] for s in held}) == 5472

    splits = {
        "probe_pool": [found[q] for q in pool],
        "discovery": [found[q] for q in disc],
        "dev": [found[q] for q in dev],
    }

    def keys(ss):
        return {
            "question_id": {str(s["question_id"]) for s in ss},
            "video_path": {str(Path(s["video_path"]).resolve()) for s in ss},
            "video_id": {str(s["video_id"]) for s in ss},
            "video_stem": {Path(s["video_path"]).stem for s in ss},
        }

    hk = keys(held)
    report = {
        "seed": man["seed"],
        "source": str(pdir),
        "heldout_n": len(held),
        "heldout_by_dataset": dict(counts),
        "overlap": {},
        "partition_sha256": {},
    }
    for name, ss in splits.items():
        k = keys(ss)
        report["overlap"][name] = {"n": len(ss)}
        for f in hk:
            inter = sorted(hk[f] & k[f])
            report["overlap"][name][f] = len(inter)
            if inter:
                report["overlap"][name][f + "_examples"] = inter[:10]
    for fn in ("partitions.json", "probe_pool_qids.json", "universe.csv"):
        report["partition_sha256"][fn] = hashlib.sha256((pdir / fn).read_bytes()).hexdigest()

    all_s = held + [found[q] for q in sorted(want)]
    miss_v = sorted({s["video_path"] for s in all_s if not Path(s["video_path"]).exists()})
    report["missing_videos"] = len(miss_v)
    (OUT / "data_overlap.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert not miss_v, miss_v[:5]
    with open(OUT / "samples.pkl", "wb") as f:
        pickle.dump(held, f)
    with open(OUT / "train_samples.pkl", "wb") as f:
        pickle.dump({q: found[q] for q in list(dict.fromkeys(pool + disc + dev))}, f)
    for name, ov in report["overlap"].items():
        for f in ("question_id", "video_path"):
            assert ov[f] == 0, (name, f, ov)


if __name__ == "__main__":
    main()
