#!/usr/bin/env python3
"""Stage 1 PCA-64 analysis and report."""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path

from lowsp.runtime import REPO, bind

CFG, _OUT = bind()
ROOT = REPO

import numpy as np
import pandas as pd

from lowsp.qwen.common import *
from lowsp.qwen.stage1_extract import read_phase


def fit64(family, X, y, layer, seed=0):
    from hallu_probe.direction_analysis.core import fit_pca_logreg_probe

    art = fit_pca_logreg_probe([X], y, [layer], pca_dim=64, seed=seed)
    return art["w_per_layer"][0], art["b_orig"]


def layer_worker64(layer, per_ds, seed):
    from hallu_probe.wsp import profiler

    profiler.FAMILIES = ("pca64",)
    profiler._fit_fa_dir = fit64
    return ORIGINAL_WORKER(layer, per_ds, seed)


from hallu_probe.wsp.profiler import _fa_layer_worker as ORIGINAL_WORKER  # noqa: E402


def fit_probes():
    from hallu_probe.wsp import profiler

    pdir = M / "partitions"
    man = json.loads((pdir / "partitions.json").read_text())
    uni = pd.read_csv(pdir / "universe.csv", dtype={"question_id": str}, keep_default_na=False)
    pool = json.loads((pdir / "probe_pool_qids.json").read_text())
    meta, H, F = read_phase("probe")
    mp = {r["question_id"]: i for i, r in enumerate(meta)}
    assert set(mp) == set(pool)

    held = pickle.load(open(OUT / "samples.pkl", "rb"))
    holdout = set(man["dev"]["ids"]) | set(man["eval"]["ids"]) | {s["question_id"] for s in held}
    assert not set(pool) & holdout

    data = {}
    for ds in ("VidHalluc", "VideoHallucer"):
        u = uni[(uni["dataset"] == ds) & uni["question_id"].isin(set(pool))].copy()
        preds = [norm(meta[mp[q]]["pred_norm"]) for q in u["question_id"]]
        u["p"] = preds
        u = u[u["p"] == "yes"].copy()
        idx = [mp[q] for q in u["question_id"]]
        y = (u["g"].values == "no").astype(np.int64)
        X = H[idx].astype(np.float32)
        # Append the raw output of the final decoder layer for descriptive analysis only.
        X = np.concatenate([X, F[idx, None, :].astype(np.float32)], axis=1)
        data[ds] = {
            "X": X[:, :-1, :],
            "final_raw": X[:, -1, :],
            "y": y,
            "g": u["grp"].values,
            "qid": u["question_id"].values,
            "meta": pd.DataFrame([meta[i] for i in idx]),
            "sub": u["subtask"].values,
        }
    del H, F

    fa_dir = OUT / "pca64"
    fa_dir.mkdir(exist_ok=True)
    for ds, d in data.items():
        if len(np.unique(d["y"])) < 2:
            raise RuntimeError(f"PCA-64 failed: {ds} probe pool has fewer than two affirmation classes")
    profiler.FAMILIES = ("pca64",)
    profiler._fit_fa_dir = fit64
    profiler._fa_layer_worker = layer_worker64
    n_layers = json.loads((OUT / "model_info.json").read_text())["num_hidden_layers"]
    profiler.select_reference_representation(data, fa_dir, n_layers=n_layers, n_jobs=8, seed=0)
    s = json.loads((fa_dir / "selection_summary.json").read_text())
    s["selection_rule"] = s["selection_rule"].replace("raw/pca32/dom", "pca64")
    (fa_dir / "selection_summary.json").write_text(json.dumps(s, indent=1))

    # Final decoder layer: reported, but excluded from reference selection as in MiniCPM.
    final = layer_worker64(
        n_layers,
        [(tag, ds, data[ds]["final_raw"], data[ds]["y"], data[ds]["g"])
         for tag, ds in (("A", "VidHalluc"), ("B", "VideoHallucer"))],
        0,
    )
    df = pd.read_csv(fa_dir / "per_layer_family.csv")
    df = pd.concat([df, pd.DataFrame(final)], ignore_index=True).sort_values("layer")
    df.insert(0, "decoder_layer", df["layer"].astype(int) - 1)
    df["reference_candidate"] = df["layer"].astype(int) < n_layers
    df.to_csv(fa_dir / "all_layers.csv", index=False)

    # Save fitted probes for every layer to report held-out transfer per layer.
    arts = {}
    for _, row in df.iterrows():
        L = int(row["layer"])
        def get(ds):
            return data[ds]["final_raw"] if L == n_layers else data[ds]["X"][:, L, :]
        Xp = np.concatenate([get(ds) for ds in data])
        yp = np.concatenate([data[ds]["y"] for ds in data])
        w, b = fit64("pca64", Xp, yp, L, 0)
        arts[f"w_{L}"] = w
        arts[f"b_{L}"] = np.array(b)
    np.savez(fa_dir / "all_layer_pooled_probes.npz", **arts)
    print("PCA fitting finished", flush=True)


def dev_rows(meta):
    return [{
        "question_id": m["question_id"],
        "dataset": m["dataset"],
        "subtask": m.get("subtask"),
        "gt": norm(m["gt"]),
        "pred_text": m["prediction"],
        "pred": norm(m["pred_norm"]),
        "correct": int(m["correct"]),
    } for m in meta]


def prepare_labels():
    """Write Qwen-specific partitions and feature metadata for the WSP toolkit."""
    man = json.loads((M / "partitions/partitions.json").read_text())
    uni = pd.read_csv(M / "partitions/universe.csv", dtype=str, keep_default_na=False)
    probe, _, _ = read_phase("probe", load_hs=False)
    dev, _, _ = read_phase("dev", load_hs=False)
    mp = {r["question_id"]: r for r in probe + dev}
    assert set(mp) == set(json.loads((M / "partitions/probe_pool_qids.json").read_text())) | set(man["dev"]["ids"])

    # Keep only non-held-out rows; held-out labels are not needed by the programmer.
    uni = uni[uni["question_id"].isin(set(mp))].copy().reset_index(drop=True)
    uni["p"] = [norm(mp[q]["pred_norm"]) for q in uni["question_id"]]
    uni["outcome"] = [outcome(g, p) for g, p in zip(uni["g"], uni["p"])]

    pdir = OUT / "model_state/partitions"
    pdir.mkdir(parents=True, exist_ok=True)
    for ds in ("VidHalluc", "VideoHallucer"):
        d = OUT / "features" / ds / "features"
        d.mkdir(parents=True, exist_ok=True)
        mask = uni["dataset"] == ds
        qs = uni.loc[mask, "question_id"].tolist()
        uni.loc[mask, "row_in_cache"] = [str(i) for i in range(len(qs))]
        pd.DataFrame([mp[q] for q in qs]).to_csv(d / "metadata.csv", index=False)
    uni.to_csv(pdir / "universe.csv", index=False)
    shutil.copyfile(M / "partitions/probe_pool_qids.json", pdir / "probe_pool_qids.json")

    u = uni.set_index("question_id")
    for k in ("discovery", "dev"):
        sub = u.loc[man[k]["ids"]]
        man[k]["by_baseline_outcome"] = {str(a): int(b) for a, b in sub["outcome"].value_counts().items()}
    man["model_id"] = "qwen35_08b"
    write_json(pdir / "partitions.json", man)
    shutil.copyfile(OUT / "pristine_model_sha.json", OUT / "model_state/pristine_model_sha.json")
    return uni


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hallu_probe.direction_analysis.core import safe_auroc, unit_normalize
    from hallu_probe.wsp.icml2027.eval_5bench_minicpm46 import binary_metrics
    from hallu_probe.wsp.toolkit import WSPToolkit

    held = pickle.load(open(OUT / "samples.pkl", "rb"))
    train = pickle.load(open(OUT / "train_samples.pkl", "rb"))
    samples = {s["question_id"]: s for s in held}
    samples.update(train)
    info = json.loads((OUT / "model_info.json").read_text())
    overlap = json.loads((OUT / "data_overlap.json").read_text())
    (OUT / "eval").mkdir(exist_ok=True)

    rows = []
    for b in BENCHES:
        meta, _, _ = read_phase(f"heldout_{b}", load_hs=False)
        mp = {m["question_id"]: m for m in meta}
        ss = [s for s in held if s["bench"] == b]
        assert set(mp) == {s["question_id"] for s in ss}, b
        rows += [prediction_row(s, mp[s["question_id"]]) for s in ss]
    orig = pd.DataFrame(rows)
    orig.to_csv(OUT / "eval/preds_original.csv", index=False)
    orig = read_csv(OUT / "eval/preds_original.csv")

    dev_meta, _, _ = read_phase("dev", load_hs=False)
    man = json.loads((M / "partitions/partitions.json").read_text())
    dm = {m["question_id"]: m for m in dev_meta}
    dev_meta = [dm[q] for q in man["dev"]["ids"]]
    pd.DataFrame([prediction_row(train[m["question_id"]], m) for m in dev_meta]).to_csv(
        OUT / "eval/preds_original_dev.csv", index=False)
    uni = prepare_labels()
    probe_meta, _, _ = read_phase("probe", load_hs=False)
    pd.DataFrame([prediction_row(train[m["question_id"]], m) for m in probe_meta]).to_csv(
        OUT / "eval/preds_original_probe.csv", index=False)

    tk = WSPToolkit(load_model=False, partitions_dir=OUT / "model_state/partitions",
                    state_dir=OUT / "model_state/metrics_state", features_root=OUT / "features")
    pm = {m["question_id"]: m for m in probe_meta}
    disc = [pm[q] for q in man["discovery"]["ids"]]
    base = {"discovery": tk.metrics(dev_rows(disc)), "dev": tk.metrics(dev_rows(dev_meta))}
    write_json(OUT / "baseline_metrics.json", base)

    lines = ["# Qwen3.5-0.8B — Stage 1: original model and PCA-64 layer analysis", ""]
    all_meta = []
    for b in BENCHES:
        all_meta += read_phase(f"heldout_{b}", load_hs=False)[0]
    all_meta += probe_meta + dev_meta
    lens = [m["prompt_len"] for m in all_meta]
    frame_counts = pd.Series([m["n_frames"] for m in all_meta]).value_counts().sort_index().to_dict()
    native_ok = sum(t["native_video"]["frames_encoded"] == 32 for t in info["smoke_tests"])

    lines += [
        "## Model", "",
        f"- Model: `Qwen/Qwen3.5-0.8B`, revision `{info['revision']}`",
        f"- Parameters: {info['parameter_count_loaded_unique']:,} in the loaded model; "
        f"{info['parameter_count_checkpoint']:,} in the checkpoint, including {info['parameter_count_checkpoint_mtp']:,} multi-token-prediction parameters",
        f"- Decoder layers: {info['num_hidden_layers']}; hidden size: {info['hidden_size']}; context length: {info['max_position_embeddings']:,} tokens",
        f"- Transformers: {info['transformers_version']}; PyTorch: {info['torch_version']}",
        f"- Input: 32 uniformly sampled frames (the same frames as MiniCPM-V-4.6), passed as native Qwen video input; thinking disabled; greedy decoding",
        f"- Frame counts across {len(all_meta)} questions: " + ", ".join(f"{k} frames: {v}" for k, v in frame_counts.items()),
        f"- Videos with fewer than 32 decodable frames use all of their decodable frames, as in MiniCPM-V-4.6 "
        f"({sum(v for k, v in frame_counts.items() if k < 32)} of {len(all_meta):,} questions).",
        f"- Prompt length: minimum {min(lens):,}, maximum {max(lens):,} tokens; all inputs fit within the context length",
        f"- Native video input verified separately on {native_ok}/{len(info['smoke_tests'])} smoke-test questions with 32 frames",
        f"- First-token logits: `Yes` token {info['yes_token_id'][0]}, `No` token {info['no_token_id'][0]}",
        f"- Eligible matrices: {len(info['eligible_params'])} = 2 × {info['num_hidden_layers']}",
        "", "Source: `WSP_QWEN35_08B/model_info.json`, `WSP_QWEN35_08B/stage1/`.", "",
        "## Data overlap", "",
    ]
    ov = []
    for name, v in overlap["overlap"].items():
        ov.append({"Split": name, "Questions": v["n"], "Overlapping question IDs": v["question_id"],
                   "Overlapping video paths": v["video_path"], "Overlapping video IDs": v["video_id"]})
    lines += [md_table(pd.DataFrame(ov)), "", "Source: `WSP_QWEN35_08B/data_overlap.json`.", "",
              "## Original model: held-out questions", ""]
    res = []
    for b in BENCHES:
        d = orig[orig.bench == b]
        bb = d[d.is_binary]
        inv, n = invalid_counts(d, samples)
        r = {"Dataset": b, "N": len(d), "Binary N": len(bb)}
        if len(bb):
            m = binary_metrics(bb, bb)
            r.update({"FAR": fmt(m["FA_rate"]), "OR": fmt(m["omission_rate"]), "BA": fmt(m["balanced_accuracy"])})
        else:
            r.update({"FAR": "--", "OR": "--", "BA": "--"})
        r.update({"Accuracy": fmt(float(d.correct.mean())), "Invalid": f"{inv}/{n}", "Invalid rate": fmt(inv / n)})
        res.append(r)
    pd.DataFrame(res).to_csv(OUT / "stage1_original_metrics.csv", index=False)
    lines += [md_table(pd.DataFrame(res)), "",
              "VidHalluc FAR, OR, and BA use the 400 binary questions. Invalid answers are those the answer parser does not map to a valid answer.",
              "", "Source: `WSP_QWEN35_08B/eval/preds_original.csv`.", "",
              "## Original model: development set", ""]
    dr = []
    devdf = read_csv(OUT / "eval/preds_original_dev.csv")
    for name in ("pooled", "VidHalluc", "VideoHallucer"):
        sub = dev_meta if name == "pooled" else [m for m in dev_meta if m["dataset"] == name]
        m = tk.metrics(dev_rows(sub), include_per_dataset=False)
        dr.append({"Development set": name, "N": len(sub), "FAR": fmt(m["false_affirmation_rate"]),
                   "OR": fmt(m["omission_rate"]), "BA": fmt(m["balanced_accuracy"]),
                   "Yes recall": fmt(m["yes_recall"]), "Predicted No": fmt(m["pred_no_rate"]),
                   "Invalid rate": fmt(m["invalid_rate"]), "Accuracy": fmt(m["accuracy"])})
    pd.DataFrame(dr).to_csv(OUT / "stage1_dev_metrics.csv", index=False)
    lines += [md_table(pd.DataFrame(dr)), "", "Source: `WSP_QWEN35_08B/eval/preds_original_dev.csv`.", ""]

    s = json.loads((OUT / "pca64/selection_summary.json").read_text())
    sel = s["selected"]
    hs = int(sel["hs_index"])
    df = pd.read_csv(OUT / "pca64/all_layers.csv")
    # Single-layer AUROC: mean of the two within-dataset and two cross-dataset AUROCs.
    cand = df.sort_values(["mean_auroc", "layer"], ascending=[False, True])
    top = cand.head(5)
    Lstar = [int(x) for x in top.decoder_layer]

    lines += ["## Probe training data", ""]
    pop = []
    for ds in ("VidHalluc", "VideoHallucer"):
        p = s["population"][ds]
        pool = set(json.loads((M / "partitions/probe_pool_qids.json").read_text()))
        n = int(((uni.dataset == ds) & uni.question_id.isin(pool)).sum())
        pop.append({"Dataset": ds, "Probe pool": n, "Answered Yes": p["n"],
                    "False affirmations": p["n_false_affirmation"], "True affirmations": p["n_true_affirmation"]})
    lines += [md_table(pd.DataFrame(pop)), "", "Source: `WSP_QWEN35_08B/model_state/partitions/universe.csv`.", "",
              "## Per-layer AUROC", "",
              "Each probe uses the MiniCPM implementation: PCA with 64 components, standard scaling of the PCA features, and logistic regression; seed 0; 5 video-grouped folds.",
              ""]
    tab = []
    for _, r in df.iterrows():
        tab.append({
            "Decoder layer": int(r.decoder_layer), "Hidden-state index": int(r.layer),
            "Within VidHalluc": fmt(float(r.within_A_auroc)),
            "Within VideoHallucer": fmt(float(r.within_B_auroc)),
            "VidHalluc → VideoHallucer": fmt(float(r.transfer_A2B_auroc)),
            "VideoHallucer → VidHalluc": fmt(float(r.transfer_B2A_auroc)),
            "Minimum": fmt(float(r.min_auroc)), "Mean": fmt(float(r.mean_auroc)),
            "Cosine": fmt(float(r.cos_wA_wB)),
        })
    lines += [md_table(pd.DataFrame(tab)), "",
              f"Decoder layer {info['num_hidden_layers'] - 1} is the raw output of the final decoder layer. As in MiniCPM, the final decoder layer is excluded from reference-layer selection.",
              "", "Source: `WSP_QWEN35_08B/pca64/all_layers.csv`.", ""]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = df.decoder_layer
    for c, lab in [("within_A_auroc", "Within VidHalluc"), ("within_B_auroc", "Within VideoHallucer"),
                   ("transfer_A2B_auroc", "VidHalluc → VideoHallucer"),
                   ("transfer_B2A_auroc", "VideoHallucer → VidHalluc"),
                   ("min_auroc", "Minimum"), ("mean_auroc", "Mean")]:
        ax.plot(x, df[c], marker="o", markersize=3, label=lab,
                linestyle="--" if c in ("min_auroc", "mean_auroc") else "-")
    for i, l in enumerate(sorted(Lstar)):
        ax.axvspan(l - 0.25, l + 0.25, color="gray", alpha=0.18, label="L*" if i == 0 else None)
    ax.axvline(hs - 1, color="black", linestyle=":", label=f"Reference layer {hs - 1}")
    ax.set_xlabel("Decoder layer (zero-indexed)")
    ax.set_ylabel("AUROC")
    ax.set_xticks(list(x))
    ax.set_title("Qwen3.5-0.8B PCA-64 probe AUROC by layer")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "pca64/layerwise_auroc.png", dpi=160)
    plt.close(fig)
    lines += ["![Layer-wise AUROC](pca64/layerwise_auroc.png)", "",
              "## Selected layers", "",
              "L* (five highest mean single-layer AUROCs): " +
              ", ".join(f"{int(r.decoder_layer)} ({r.mean_auroc:.3f})" for _, r in top.iterrows()) + ".",
              "",
              f"Reference layer: decoder layer {hs - 1} (hidden-state index {hs}); minimum AUROC {sel['min_auroc']:.3f}, mean AUROC {sel['mean_auroc']:.3f}.",
              "", "## Reference direction on held-out questions", ""]

    z = np.load(OUT / "pca64/selected_directions.npz")
    w, bias = z["pca64_pooled_w"].astype(np.float64), float(z["pca64_pooled_b"])
    allp = np.load(OUT / "pca64/all_layer_pooled_probes.npz")
    hr = []
    per_layer = {int(l): {"Decoder layer": int(l) - 1} for l in df.layer}
    scores = []
    held_auc = {}
    for b in BENCHES:
        if b == "VidHal":
            hr.append({"Dataset": b, "False affirmations": "--", "True affirmations": "--",
                       "Reference probe AUROC": "-- (multiple choice)"})
            continue
        meta, H, F = read_phase(f"heldout_{b}")
        o = orig[orig.bench == b].set_index("question_id")
        idx = [i for i, m in enumerate(meta)
               if bool(o.loc[m["question_id"], "is_binary"]) and o.loc[m["question_id"], "pred_norm"] == "yes"]
        y = np.array([int(o.loc[meta[i]["question_id"], "gt_norm"] == "no") for i in idx], dtype=int)
        X = H[idx, hs, :].astype(np.float64)
        sc = X @ w + bias
        a = float(safe_auroc(y, sc)) if len(y) else float("nan")
        held_auc[b] = a
        for j, i in enumerate(idx):
            scores.append({"question_id": meta[i]["question_id"], "bench": b, "false_affirmation": int(y[j]),
                           "probe_score": float(sc[j])})
        hr.append({"Dataset": b, "False affirmations": int((y == 1).sum()), "True affirmations": int((y == 0).sum()),
                   "Reference probe AUROC": fmt(a) if np.isfinite(a) else "not found (both classes are required)"})
        for L in per_layer:
            XX = (F[idx] if L == info["num_hidden_layers"] else H[idx, L, :]).astype(np.float64)
            aa = float(safe_auroc(y, XX @ allp[f"w_{L}"] + float(allp[f"b_{L}"]))) if len(y) else float("nan")
            per_layer[L][b] = fmt(aa) if np.isfinite(aa) else "not found"
        del H, F
    pd.DataFrame(scores).to_csv(OUT / "pca64/heldout_reference_scores.csv", index=False)
    pd.DataFrame(hr).to_csv(OUT / "pca64/heldout_reference_auroc.csv", index=False)
    lines += [md_table(pd.DataFrame(hr)), "", "Source: `WSP_QWEN35_08B/pca64/heldout_reference_auroc.csv`.", ""]

    cos = float(unit_normalize(z["pca64_A_w"]) @ unit_normalize(z["pca64_B_w"]))
    lines += ["## Cosine similarity", "",
              f"Cosine similarity between the VidHalluc and VideoHallucer directions at the reference layer: {cos:.3f}.",
              "", "Source: `WSP_QWEN35_08B/pca64/selected_directions.npz`.", "",
              "## Per-layer pooled probe AUROC on held-out questions", "",
              "These values were not used for layer selection.", ""]
    pl = pd.DataFrame(list(per_layer.values()))
    pl.to_csv(OUT / "pca64/heldout_per_layer_auroc.csv", index=False)
    lines += [md_table(pl), "", "Source: `WSP_QWEN35_08B/pca64/heldout_per_layer_auroc.csv`.", ""]

    a, b = held_auc["VidHalluc"], held_auc["VideoHallucer"]
    stop = bool(np.isfinite(a) and np.isfinite(b) and a < 0.60 and b < 0.60)
    lines += ["## Stop condition", "",
              f"Held-out reference-layer AUROC: VidHalluc {fmt(a)}, VideoHallucer {fmt(b)}. "
              + ("Both are below 0.60; the experiment stops after Stage 1." if stop
                 else "The condition of AUROC below 0.60 on both datasets is not met; Stage 2 proceeds."), ""]
    write_json(OUT / "stage1_decision.json", {
        "stop": stop, "reference_hs_index": hs, "reference_decoder_layer": hs - 1,
        "L_star_decoder_layers": Lstar, "heldout_auroc": held_auc, "cosine": cos})
    (OUT / "STAGE1.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "report", "all"])
    a = ap.parse_args()
    if a.mode in ("fit", "all"):
        fit_probes()
    if a.mode in ("report", "all"):
        report()
