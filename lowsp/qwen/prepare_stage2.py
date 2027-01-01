#!/usr/bin/env python3
"""Build both WSP conditions from the MiniCPM-V-4.6 condition packages."""
from __future__ import annotations

import json
import pickle
import re
import shutil
import sys
from pathlib import Path

from lowsp.runtime import REPO, TEMPLATES, bind

CFG, _OUT = bind()
ROOT = REPO

import numpy as np

from lowsp.qwen.common import *


def redirect_driver():
    from hallu_probe.wsp.astra import driver_v2

    mr = OUT / "model_state/_models"
    fr = OUT / "model_state/_features"
    mr.mkdir(parents=True, exist_ok=True)
    fr.mkdir(parents=True, exist_ok=True)
    for link, target in ((mr / "qwen35_08b", OUT / "model_state"), (fr / "qwen35_08b", OUT / "features")):
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
    driver_v2.MODELS_ROOT = mr
    driver_v2.FR = fr
    return driver_v2


def replace_section(text, heading, new_body):
    start = text.index(heading)
    nxt = text.find("\n## ", start + len(heading))
    if nxt < 0:
        return text[:start] + new_body
    return text[:start] + new_body.rstrip("\n") + "\n" + text[nxt:]


def main():
    import torch
    from lowsp.qwen.qwen_model import check_gpu, get_adapter
    from hallu_probe.direction_analysis.core import unit_normalize
    from hallu_probe.wsp.astra.driver import hashlib_model
    from hallu_probe.wsp.icml2027.prepare_experiment import _compute_weights_summary
    from hallu_probe.wsp.toolkit import WSPToolkit

    decision = json.loads((OUT / "stage1_decision.json").read_text())
    if decision["stop"]:
        raise SystemExit("Stage 1 stop condition met; Stage 2 will not run")
    if (OUT / "prepared.json").exists():
        print("Already prepared")
        return
    check_gpu()
    ms = OUT / "model_state"
    man = json.loads((ms / "partitions/partitions.json").read_text())
    train = pickle.load(open(OUT / "train_samples.pkl", "rb"))
    private = {q: train[q] for q in man["discovery"]["ids"] + man["dev"]["ids"]}
    with open(ms / "_samples_private.pkl", "wb") as f:
        pickle.dump(private, f)

    adapter = get_adapter()
    sha = hashlib_model(adapter.bundle["model"])
    assert sha == json.loads((OUT / "pristine_model_sha.json").read_text())["pristine_sha256"]
    allowed = list(adapter.eligible_params)
    assert len(allowed) == 2 * adapter.n_layers
    for p in allowed:
        assert re.fullmatch(r"model\.language_model\.layers\.\d+\.(self_attn\.o_proj|linear_attn\.out_proj|mlp\.down_proj)\.weight", p), p

    cache = ms / "pristine_cache"
    cache.mkdir(exist_ok=True)
    tk = WSPToolkit(
        max_eval_calls=5, state_name="prep", load_model=True, adapter=adapter,
        partitions_dir=ms / "partitions", state_dir=ms / "state",
        features_root=OUT / "features", pristine_cache_dir=cache, allowed_params=allowed,
    )
    disc = tk.ids["discovery"]
    cap_path = cache / "pristine_discovery_capture.npz"
    nts_path = cache / "pristine_discovery_next_token_stats.json"
    if not (cap_path.exists() and nts_path.exists()):
        store, hooks, nts = {}, [], []

        def mk(part, l):
            def h(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                store.setdefault(f"{part}_{l}", []).append(o[0, -1].detach().float().cpu().numpy().astype(np.float16))
            return h

        for l in range(adapter.n_layers):
            hooks.append(adapter.layers[l].register_forward_hook(mk("resid", l)))
            hooks.append(adapter.attn_module(l).register_forward_hook(mk("attn", l)))
            hooks.append(adapter.mlp_module(l).register_forward_hook(mk("mlp", l)))
        tok = adapter.bundle["tokenizer"]
        yes_id = tok.encode("Yes", add_special_tokens=False)[0]
        no_id = tok.encode("No", add_special_tokens=False)[0]
        try:
            with torch.no_grad():
                for i, q in enumerate(disc):
                    lg = adapter.bundle["model"](**tk._get_inputs(q), **tk._forward_kwargs()).logits[0, -1].float()
                    p = torch.softmax(lg, -1)
                    ent = float(-(p * torch.log(p.clamp_min(1e-30))).sum())
                    nts.append({"question_id": q, "logit_yes": float(lg[yes_id]), "logit_no": float(lg[no_id]),
                                "p_yes": float(p[yes_id]), "p_no": float(p[no_id]), "entropy": ent,
                                "argmax_token": tok.decode([int(lg.argmax())])})
                    if (i + 1) % 32 == 0:
                        print(f"discovery capture {i + 1}/{len(disc)}", flush=True)
        finally:
            for h in hooks:
                h.remove()
        np.savez(cap_path, qids=np.array(disc), **{k: np.stack(v) for k, v in store.items()})
        nts_path.write_text(json.dumps(nts, indent=1))

    blob = np.load(cap_path)
    qmap = {q: i for i, q in enumerate(blob["qids"].tolist())}
    calib = tk.calibration_examples_cached()
    assert [r["question_id"] for r in calib] == disc
    idx = [qmap[r["question_id"]] for r in calib]
    fa = np.array([r["baseline_outcome"] == "FA" for r in calib])
    ta = np.array([r["baseline_outcome"] == "TA" for r in calib])
    if fa.sum() < 2 or ta.sum() < 2:
        raise RuntimeError(f"Discovery contribution analysis failed: FA={int(fa.sum())}, TA={int(ta.sum())}")

    s = json.loads((OUT / "pca64/selection_summary.json").read_text())
    sel = s["selected"]
    hs = int(sel["hs_index"])
    dirs = dict(np.load(OUT / "pca64/selected_directions.npz"))
    d = unit_normalize(dirs["selected_unit_direction"]).astype(np.float32)

    rows = []
    for wi in adapter.eligible_writers:
        l, p = int(wi["layer"]), wi["param"]
        mod = "mlp" if "mlp.down_proj" in p else "attn"
        arr = blob[f"{mod}_{l}"][idx].astype(np.float32) @ d
        a, b = arr[fa], arr[ta]
        diff = float(a.mean() - b.mean())
        W = tk.edit.params[p].detach().float().cpu().numpy()
        gain = float(np.linalg.norm(W.T @ d))
        rows.append({
            "layer": l, "module": mod, "attr": wi["attr"], "param": p,
            "mean_proj_FA": float(a.mean()), "mean_proj_TA": float(b.mean()),
            "diff": diff, "abs_diff": abs(diff),
            "cohens_d": float(diff / np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)) + 1e-12)),
            "frac_fro_along_d": gain / max(float(np.linalg.norm(W)), 1e-30),
            "gain_norm": gain,
        })
    final_block = adapter.n_layers - 1
    final = sorted([r for r in rows if r["layer"] == final_block], key=lambda r: r["module"])
    upstream = sorted([r for r in rows if r["layer"] < final_block],
                      key=lambda r: (-abs(r["cohens_d"]), -r["abs_diff"]))
    resid = blob[f"resid_{hs - 1}"][idx].astype(np.float32) @ d
    ca = {
        "hs_index": hs, "decoder_block_ref": hs - 1, "final_decoder_block": final_block,
        "family": "pca64", "writer_roles": ["attn", "mlp"],
        "n_FA_discovery": int(fa.sum()), "n_TA_discovery": int(ta.sum()),
        "resid_proj_FA_mean": float(resid[fa].mean()), "resid_proj_TA_mean": float(resid[ta].mean()),
        "per_layer_contributions": upstream, "final_block_candidates": final,
        "selected_upstream": upstream, "selected_final_block": final, "allowed_params": allowed,
    }

    with torch.no_grad():
        ws = _compute_weights_summary(tk, allowed)
    base = json.loads((OUT / "baseline_metrics.json").read_text())
    N = len(allowed)

    for name in ("localized",):
        src = TEMPLATES
        dst = OUT / "conditions" / name
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)

        def sub(t):
            return t.replace("MiniCPM-V-4.6", "Qwen3.5-0.8B").replace(
                "MiniCPMV4_6ForConditionalGeneration", adapter.model_class)

        for fn in ("PROMPT.md", "TASK.md", "API.md", "KICKOFF.md"):
            (dst / fn).write_text(sub((src / fn).read_text()))

        cfg = json.loads((src / "run_config.json").read_text())
        cfg["model_id"] = "qwen35_08b"
        cfg["model"] = CFG.get("programmer_model", cfg.get("model", "gpt-6.3-astra"))
        cfg["pristine_sha256"] = sha
        cfg["spend_approved_by_user"] = bool(CFG.get("approve_spend", False))
        cfg["editable_parameters_default"] = f"{N} eligible residual-writing tensors across {adapter.n_layers} decoder blocks (bfloat16)"
        (dst / "run_config.json").write_text(json.dumps(cfg, indent=1))

        acc = json.loads((src / "acceptance_criteria.json").read_text())
        acc["model_id"] = "qwen35_08b"
        acc["baseline_dev"] = base["dev"]
        (dst / "acceptance_criteria.json").write_text(json.dumps(acc, indent=1))
        (dst / "baseline_metrics.json").write_text(json.dumps(base, indent=1))
        (dst / "allowed_params.json").write_text(json.dumps({"allowed_params": allowed}, indent=1))
        (dst / "weights_summary.json").write_text(json.dumps(ws, indent=1))
        (dst / "calibration_examples.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in calib))

        kick = (dst / "KICKOFF.md").read_text()
        bhead = "## Baseline (unedited model) metrics from cached predictions"
        bnew = (
            bhead + "\n"
            f"calibration ({len(disc)}): {json.dumps({k: round(v, 4) for k, v in base['discovery'].items() if isinstance(v, float)})}\n"
            f"development ({len(man['dev']['ids'])}): {json.dumps({k: round(v, 4) for k, v in base['dev'].items() if isinstance(v, float)})}\n"
        )
        kick = replace_section(kick, bhead, bnew)

        # Preserve the original row order and question text; replace model-dependent values.
        cm = {r["question_id"]: r for r in calib}
        out_lines = []
        changed = 0
        for line in kick.splitlines(keepends=True):
            if line.startswith("| ") and not line.startswith("| id |") and not line.startswith("| block |"):
                parts = line.split(" | ")
                q = parts[0][2:]
                if q in cm and len(parts) >= 8:
                    r = cm[q]
                    parts[2] = str(r["gt"])
                    parts[3] = str(r["baseline_pred"])
                    parts[4] = str(r["baseline_outcome"])
                    parts[5] = f"{r['baseline_chosen_prob']:.2f}"
                    parts[6] = f"{r['baseline_entropy']:.2f}"
                    line = " | ".join(parts)
                    changed += 1
            out_lines.append(line)
        assert changed == len(calib), (changed, len(calib))
        kick = "".join(out_lines)

        wl = ["| block | module | param | shape | fro | absmax | std | top3 singular values |",
              "|---|---|---|---|---|---|---|---|"]
        for w in sorted(ws, key=lambda x: (x["layer"], x["module"])):
            sv = ", ".join(f"{x:.2f}" for x in w["top3_sv"])
            wl.append(f"| {w['layer']} | {w['module']} | {w['param']} | {w['shape']} | {w['fro']:.2f} | {w['absmax']:.3f} | {w['std']:.5f} | {sv} |")
        marker = "## Permitted editable weight summary"
        kick = replace_section(
            kick, marker,
            f"{marker} ({len(ws)} tensors; full tensors via tk.get_weight / tk.slice)\n" + "\n".join(wl) + "\n")
        (dst / "KICKOFF.md").write_text(kick)

        if name == "localized":
            pg = dst / "probe_guidance"
            pg.mkdir()
            shutil.copyfile(OUT / "pca64/selected_directions.npz", pg / "directions.npz")
            (pg / "contribution_analysis.json").write_text(json.dumps(ca, indent=1))
            prompt = (dst / "PROMPT.md").read_text()
            head, rest = prompt.split("# ADDITIONAL INFORMATION", 1)
            appendix, tail = rest.split("## REQUIRED:", 1)
            appendix = re.sub(
                r"Selected reference representation: hidden-state index (?:\d+|INDEX) \(= output of decoder block (?:\d+|BLOCK), zero-indexed\)",
                f"Selected reference representation: hidden-state index {hs} (= output of decoder block {hs - 1}, zero-indexed)",
                appendix)
            appendix = re.sub(
                r"within VidHalluc AUROC=[^;]+; within VideoHallucer AUROC=[^;]+;",
                f"within VidHalluc AUROC={sel['within_A_auroc']:.3f}; within VideoHallucer AUROC={sel['within_B_auroc']:.3f};",
                appendix)
            appendix = re.sub(
                r"transfer A->B=[^,]+, B->A=[^;]+; bottleneck min_auroc=[^\n]+",
                f"transfer A->B={sel['transfer_A2B_auroc']:.3f}, B->A={sel['transfer_B2A_auroc']:.3f}; bottleneck min_auroc={sel['min_auroc']:.3f}.",
                appendix)
            appendix = re.sub(
                r"Mean residual projection onto `selected_unit_direction` at block (?:\d+|BLOCK)'s output \(calibration FA vs TA samples\): [^\n]+",
                f"Mean residual projection onto `selected_unit_direction` at block {hs - 1}'s output (calibration FA vs TA samples): {resid[fa].mean():.3f} vs {resid[ta].mean():.3f}.",
                appendix)
            appendix = re.sub(r"at block (?:\d+|BLOCK)'s output\n", f"at block {hs - 1}'s output\n", appendix)
            listing = ""
            for r in upstream + final:
                listing += (
                    f"  block {r['layer']:2d} {r['module']:4s} {r['param']}: FA {r['mean_proj_FA']:+.3f}  TA {r['mean_proj_TA']:+.3f}"
                    f"  diff {r['diff']:+.3f}  d={r['cohens_d']:.2f}  write_alignment={r['frac_fro_along_d']:.4f}\n"
                )
            old = re.findall(r"  block +\d+ .*write_alignment=[^\n]+\n", appendix)
            assert len(old) == N
            first = appendix.index(old[0])
            last = appendix.index(old[-1]) + len(old[-1])
            appendix = appendix[:first] + listing + appendix[last:]
            (dst / "PROMPT.md").write_text(head + "# ADDITIONAL INFORMATION" + appendix + "## REQUIRED:" + tail)

    localize_k8(allowed, ca)
    redirect_driver()
    write_json(OUT / "prepared.json", {
        "programmer": CFG.get("programmer_model", "gpt-6.3-astra"), "pca_dim": 64,
        "editable_matrices": 8, "hs_index": hs,
        "allowed_params": json.loads((OUT / "conditions/lowsp_k8/allowed_params.json").read_text())["allowed_params"]})
    print("Prepared LoWSP K=8 condition", flush=True)


def localize_k8(all48, ca):
    """Keep the 6 top-scored non-final matrices and both final-block output matrices editable."""
    upstream = sorted(ca["per_layer_contributions"], key=lambda r: (-abs(r["cohens_d"]), -r["abs_diff"]))
    top = upstream[:6]
    final = sorted(ca["final_block_candidates"], key=lambda r: r["module"])
    assert len(final) == 2
    selected = top + final
    allowed = [r["param"] for r in selected]
    assert len(set(allowed)) == 8
    assert set(allowed) <= set(all48)

    src = OUT / "conditions/localized"
    dst = OUT / "conditions/lowsp_k8"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    (OUT / "conditions/inspectable_params.json").write_text(json.dumps({"allowed_params": all48}, indent=1))
    (dst / "allowed_params.json").write_text(json.dumps({"allowed_params": allowed}, indent=1))

    cfg = json.loads((dst / "run_config.json").read_text())
    cfg["editable_parameters_default"] = (
        "8 eligible residual-writing tensors (6 top-scored + 2 final-block); other matrices are read-only (bfloat16)"
    )
    (dst / "run_config.json").write_text(json.dumps(cfg, indent=1))

    ca2 = dict(ca)
    ca2["selected_upstream"] = top
    ca2["selected_final_block"] = final
    ca2["allowed_params"] = allowed
    (dst / "probe_guidance/contribution_analysis.json").write_text(json.dumps(ca2, indent=1))

    listing = "".join(f"- `{p}`\n" for p in allowed)
    required = (
        "## REQUIRED: EDIT ONLY THE 8 PERMITTED MATRICES\n"
        "Only the following 8 matrices are editable: the 6 top-scored non-final matrices ranked by absolute standardized "
        "FA-vs-TA separation along the PCA-64 direction, plus the 2 output matrices of the final decoder block.\n"
        + listing
        + "All other matrices are read-only. The other 40 residual-writing language-model matrices can still be inspected "
        "with `tk.list_params()`, `tk.stats()`, `tk.slice()`, `tk.get_weight()`, and `tk.write_alignment()`.\n"
        "You may edit any number of these 8 matrices, from zero to eight. There is no minimum number of edited matrices.\n"
    )
    for fn in ("PROMPT.md", "TASK.md", "API.md", "KICKOFF.md"):
        p = dst / fn
        t = p.read_text()
        t = t.replace(
            "* Editable & inspectable tensors are restricted to the 48 permitted residual-writing matrices (all eligible matrices, listed by `tk.list_params()`).",
            "* Editable tensors are restricted to the 8 permitted residual-writing matrices (`tk.allowed_params`). "
            "All other matrices are read-only; all 48 residual-writing language-model matrices remain inspectable (listed by `tk.list_params()`).",
        )
        t = t.replace("tk.allowed_params (48 tensors)", "tk.allowed_params (8 tensors)")
        if "## REQUIRED: EDIT ALL 48 MATRICES" in t:
            t = t[:t.index("## REQUIRED: EDIT ALL 48 MATRICES")] + required
        if fn == "PROMPT.md":
            t = t.replace("# ADDITIONAL INFORMATION (PCA-64 guided condition, all 48 matrices)",
                          "# ADDITIONAL INFORMATION (PCA-64 guided condition, LoWSP K=8)")
            t = t.replace('- `guidance["allowed_params"]`: the exact 48 permitted matrices',
                          '- `guidance["allowed_params"]`: the exact 8 permitted matrices')
            t = t.replace(
                "Permitted matrices (all 48; ranked by absolute standardized FA-vs-TA separation along the PCA-64 direction, followed by the final block):",
                "Contribution scores (all 48; ranked by absolute standardized FA-vs-TA separation along the PCA-64 direction, followed by the final block; "
                "only matrices marked [EDITABLE] may be edited, all others are read-only):")
            out = []
            n = 0
            for line in t.splitlines(keepends=True):
                m = re.match(r"  block +\d+ .*?(model\.language_model\.layers\.\d+\.\S+): .*write_alignment=", line)
                if m:
                    n += 1
                    line = line.rstrip("\n") + (" [EDITABLE]\n" if m.group(1) in allowed else " [READ-ONLY]\n")
                out.append(line)
            assert n == 48
            t = "".join(out)
        if fn == "KICKOFF.md":
            t = t.replace(
                "## Permitted editable weight summary (48 tensors; full tensors via tk.get_weight / tk.slice)",
                "## Weight summary (48 tensors; 8 editable and 40 read-only, as listed in the required section below; full tensors via tk.get_weight / tk.slice)",
            )
        p.write_text(t)

    files = {}
    for p in sorted(dst.rglob("*")):
        if p.is_file():
            files[str(p.relative_to(OUT))] = hashlib_file(p)
    write_json(OUT / "packaged_protocol.json", {"files_sha256": files, "allowed_params": allowed})
    write_json(OUT / "k8_matrices.json", {
        "rule": "6 non-final matrices with largest absolute Cohen-like score, plus both final-block output matrices",
        "allowed_params": allowed,
        "matrices": selected,
    })


def hashlib_file(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
