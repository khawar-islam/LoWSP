#!/usr/bin/env python3
"""
Architecture-agnostic representation profiler for Weight-Space Programming (WSP).

Implements:
  1. Prediction-controlled reference representation selection (fa_focus on probe_pool only,
     supporting 2 or more source datasets, e.g. VidHalluc + VideoHallucer + ELV-Halluc)
  2. Model confidence (Yes-No logit margin) direction recovery at the same site/pool
  3. Architecture-aware FA-vs-TA contribution profiling over all eligible residual-writing
     structures across upstream blocks (including hybrid Gated DeltaNet / full-attention
     projections and MoE shared_expert + routed experts projections), selecting Top-6 upstream
     + 2 final-block matrices (= 8 eligible weight structures)
  4. Depth- & module-type-matched random constrained matrix selection
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from hallu_probe.direction_analysis.core import (
    fit_pca_logreg_probe,
    load_cached_dataset,
    make_grouped_splits,
    pairwise_cosine_stats,
    safe_auprc,
    safe_auroc,
    unit_normalize,
)
from hallu_probe.wsp.adapter import ModelAdapter


FAMILIES = ("raw", "pca32", "dom")


def _fit_fa_dir(family: str, X: np.ndarray, y: np.ndarray, layer: int, seed: int = 0) -> tuple[np.ndarray, float]:
    if family == "dom":
        w = X[y == 1].mean(0) - X[y == 0].mean(0)
        mid = 0.5 * (X[y == 1].mean(0) + X[y == 0].mean(0))
        return w.astype(np.float64), float(-w @ mid)
    art = fit_pca_logreg_probe([X], y, [layer], pca_dim=None if family == "raw" else 32, seed=seed)
    return art["w_per_layer"][0], art["b_orig"]


def _fa_layer_worker(
    layer: int,
    per_ds: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]],
    seed: int,
) -> list[dict]:
    """
    per_ds: list of (tag, ds_name, X_L, y, g)
    Tags are 'A', 'B', ('C', ...) for backward compatibility with 2-dataset column names.
    """
    rows = []
    for fam in FAMILIES:
        rec: dict[str, Any] = {"layer": layer, "family": fam}
        full_w: dict[str, tuple[np.ndarray, float]] = {}
        auroc_pool: list[float] = []
        for tag, ds_name, X, y, g in per_ds:
            aus, aps, ws = [], [], []
            for tr, te in make_grouped_splits(y, g, n_splits=5, seed=seed):
                w, b = _fit_fa_dir(fam, X[tr], y[tr], layer, seed)
                s = X[te] @ w + b
                aus.append(safe_auroc(y[te], s))
                aps.append(safe_auprc(y[te], s))
                ws.append(unit_normalize(w))
            cs = pairwise_cosine_stats(np.stack(ws)) if len(ws) > 1 else {"mean": float("nan")}
            w_au = float(np.nanmean(aus))
            rec[f"within_{tag}_auroc"] = w_au
            rec[f"within_{tag}_auroc_std"] = float(np.nanstd(aus))
            rec[f"within_{tag}_auprc"] = float(np.nanmean(aps))
            rec[f"foldcos_{tag}"] = float(cs.get("mean", float("nan")))
            rec[f"within_{ds_name}_auroc"] = w_au
            auroc_pool.append(w_au)
            wfull, bfull = _fit_fa_dir(fam, X, y, layer, seed)
            full_w[tag] = (wfull, bfull)

        for i, (tag_s, ds_s, _, _, _) in enumerate(per_ds):
            for j, (tag_t, ds_t, Xt, yt, _) in enumerate(per_ds):
                if i == j:
                    continue
                w, b = full_w[tag_s]
                s = Xt @ w + b
                tau = safe_auroc(yt, s)
                tap = safe_auprc(yt, s)
                rec[f"transfer_{tag_s}2{tag_t}_auroc"] = tau
                rec[f"transfer_{tag_s}2{tag_t}_auprc"] = tap
                rec[f"transfer_{ds_s}2{ds_t}_auroc"] = tau
                auroc_pool.append(tau)
                if i < j:
                    cos_ij = float(unit_normalize(full_w[tag_s][0]) @ unit_normalize(full_w[tag_t][0]))
                    rec[f"cos_w{tag_s}_w{tag_t}"] = cos_ij

        rec["min_auroc"] = float(np.nanmin(auroc_pool))
        rec["mean_auroc"] = float(np.nanmean(auroc_pool))
        rows.append(rec)
    return rows


def load_probe_yes_pool(
    feat_root: Path,
    uni: pd.DataFrame,
    pool_qids: set[str],
    holdout_qids: set[str],
    row_col: str = "row_in_cache",
    datasets: Iterable[str] = ("VidHalluc", "VideoHallucer"),
) -> dict[str, dict[str, Any]]:
    """Load cached hs_pre for pred=='yes' probe_pool samples only, enforcing zero overlap with holdouts."""
    assert not (pool_qids & holdout_qids), "probe pool overlaps dev/eval!"
    data: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        d = load_cached_dataset(feat_root / ds / "features", "pre")
        meta = d["meta"]
        u = uni[(uni["dataset"] == ds) & (uni["question_id"].isin(pool_qids)) & (uni["p"] == "yes")].copy()
        assert not (set(u["question_id"]) & holdout_qids), f"{ds} probe selection touches holdout"
        idx = u[row_col].values.astype(np.int64)
        assert (meta.loc[idx, "question_id"].values == u["question_id"].values).all(), f"row index mismatch in {ds}"
        X = d["hs"][idx].astype(np.float32)  # (N_yes, n_hs, D)
        y = (u["g"].values == "no").astype(np.int64)  # 1 = false affirmation, 0 = true affirmation
        data[ds] = {
            "X": X,
            "y": y,
            "g": u["grp"].values,
            "qid": u["question_id"].values,
            "meta": meta.iloc[idx].reset_index(drop=True),
            "sub": u["subtask"].values,
        }
    return data


def select_reference_representation(
    data: dict[str, dict[str, Any]],
    out_dir: Path,
    n_layers: int,
    datasets: Iterable[str] = ("VidHalluc", "VideoHallucer"),
    n_jobs: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    """Run prediction-controlled selection across hidden_states 1..n_layers-1 and {raw, pca32, dom}."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_list = tuple(datasets)
    tags = [chr(ord("A") + i) for i in range(len(ds_list))]
    n_hs = int(data[ds_list[0]]["X"].shape[1])
    # Layer index 0 is embeddings; n_hs-1 is post-final-norm;
    # decoder block n_layers-1 output is n_hs-2, excluded so upstream writers stay strictly before final block n_layers-1.
    candidate_hs = list(range(1, n_hs - 1))
    assert max(candidate_hs) - 1 < n_layers - 1

    res = Parallel(n_jobs=n_jobs, verbose=1)(
        delayed(_fa_layer_worker)(
            L,
            [(tags[i], ds, data[ds]["X"][:, L, :], data[ds]["y"], data[ds]["g"]) for i, ds in enumerate(ds_list)],
            seed,
        )
        for L in candidate_hs
    )
    df = pd.DataFrame([r for rr in res for r in rr]).sort_values(["family", "layer"])
    df.to_csv(out_dir / "per_layer_family.csv", index=False)

    # Confidence / prior baselines on the same probe population
    base = []
    for ds in ds_list:
        m, y = data[ds]["meta"], data[ds]["y"]
        for c in ("chosen_prob", "margin", "entropy"):
            if c in m.columns:
                a = safe_auroc(y, m[c].values)
                base.append({"dataset": ds, "baseline": c, "auroc_signed": a, "auroc_best_sign": max(a, 1 - a)})
    pd.DataFrame(base).to_csv(out_dir / "confidence_baselines.csv", index=False)

    best = df.sort_values(["min_auroc", "mean_auroc"], ascending=False).iloc[0]
    fam_best = df.loc[df.groupby("family")["min_auroc"].idxmax()].sort_values("min_auroc", ascending=False)
    top = df.sort_values(["min_auroc", "mean_auroc"], ascending=False).head(10)
    sel_hs, sel_fam = int(best["layer"]), str(best["family"])

    arts: dict[str, np.ndarray] = {}
    Xp = np.concatenate([data[ds]["X"][:, sel_hs, :] for ds in ds_list], axis=0)
    yp = np.concatenate([data[ds]["y"] for ds in ds_list], axis=0)
    for fam in FAMILIES:
        wp, bp = _fit_fa_dir(fam, Xp, yp, sel_hs, seed)
        arts[f"{fam}_pooled_w"], arts[f"{fam}_pooled_b"] = wp, np.array(bp)
        arts[f"{fam}_pooled_unit_w"] = unit_normalize(wp)
        for tag, ds in zip(tags, ds_list):
            wd, bd = _fit_fa_dir(fam, data[ds]["X"][:, sel_hs, :], data[ds]["y"], sel_hs, seed)
            arts[f"{fam}_{tag}_w"], arts[f"{fam}_{tag}_b"] = wd, np.array(bd)
    arts["selected_unit_direction"] = unit_normalize(arts[f"{sel_fam}_pooled_w"]).astype(np.float64)
    arts["mean_FA_pooled"] = Xp[yp == 1].mean(0).astype(np.float64)
    arts["mean_TA_pooled"] = Xp[yp == 0].mean(0).astype(np.float64)
    arts["layer_hs_index"] = np.array(sel_hs)
    arts["decoder_block_index"] = np.array(sel_hs - 1)
    np.savez(out_dir / "selected_directions.npz", **arts)

    summ = {
        "datasets": list(ds_list),
        "dataset_tags": {tag: ds for tag, ds in zip(tags, ds_list)},
        "selection_rule": f"argmax over (hs_index in 1..{n_hs - 2}, family in raw/pca32/dom) of min(within_dataset, cross_dataset_transfer) AUROC; probe pool only",
        "selected": {
            "hs_index": sel_hs,
            "decoder_layer_module_index": sel_hs - 1,
            "family": sel_fam,
            **{k: float(best[k]) for k in df.columns if k not in ("layer", "family")},
        },
        "best_per_family": fam_best.to_dict(orient="records"),
        "top10": top.to_dict(orient="records"),
        "population": {
            ds: {"n": int(len(data[ds]["y"])), "n_false_affirmation": int(data[ds]["y"].sum()), "n_true_affirmation": int((1 - data[ds]["y"]).sum())}
            for ds in ds_list
        },
        "confidence_baselines": base,
        "elapsed_s": time.time() - t0,
    }
    (out_dir / "selection_summary.json").write_text(json.dumps(summ, indent=1))
    return {"summary": summ, "directions_path": out_dir / "selected_directions.npz"}


# ------------------------------------------------------------------------------------------------
# Confidence-direction recovery (Yes-No logit margins on the exact same hs_ref and probe_pool)
# ------------------------------------------------------------------------------------------------
def compute_yes_no_logit_margins(
    h_last_postnorm: np.ndarray,
    lm_head_weight: torch.Tensor,
    yes_ids: list[int],
    no_ids: list[int],
    chunk_size: int = 512,
) -> np.ndarray:
    """Compute exact logit(Yes) - logit(No) from post-final-norm last-prompt hidden states."""
    W_yes = lm_head_weight[yes_ids].float()  # (|yes|, D)
    W_no = lm_head_weight[no_ids].float()    # (|no|, D)
    margins = np.empty(len(h_last_postnorm), dtype=np.float64)
    for i0 in range(0, len(h_last_postnorm), chunk_size):
        H = torch.from_numpy(np.asarray(h_last_postnorm[i0: i0 + chunk_size], dtype=np.float32))
        l_yes = (H @ W_yes.T).max(dim=1).values
        l_no = (H @ W_no.T).max(dim=1).values
        margins[i0: i0 + len(H)] = (l_yes - l_no).numpy().astype(np.float64)
    return margins


def _fit_ridge_direction(X: np.ndarray, target: np.ndarray, alpha: float, standardize: bool = True) -> tuple[np.ndarray, float]:
    X64 = X.astype(np.float64)
    if standardize:
        sc = StandardScaler()
        Xs = sc.fit_transform(X64)
        reg = Ridge(alpha=alpha)
        reg.fit(Xs, target)
        scale = np.where(sc.scale_ > 1e-12, sc.scale_, 1.0)
        w = reg.coef_ / scale
        b = float(reg.intercept_ - np.dot(w, sc.mean_))
    else:
        reg = Ridge(alpha=alpha)
        reg.fit(X64, target)
        w = reg.coef_.astype(np.float64)
        b = float(reg.intercept_)
    return w.astype(np.float64), b


def recover_confidence_direction(
    data: dict[str, dict[str, Any]],
    adapter: ModelAdapter,
    hs_ref: int,
    out_dir: Path,
    pca_directions_path: Path | None = None,
    datasets: Iterable[str] = ("VidHalluc", "VideoHallucer"),
    seed: int = 0,
) -> dict[str, Any]:
    """
    Recover directions from the model's own Yes-No logit margins at the exact same hs_ref and probe_pool
    (pred == 'yes'). Target = -(logit_Yes - logit_No), so positive projection corresponds to LOWER Yes-No
    confidence margin (matching polarity with the PCA direction without touching ground-truth labels!).
    """
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    Wlm = adapter.load_lm_head_weight()
    ds_list = tuple(datasets)
    tags = [chr(ord("A") + i) for i in range(len(ds_list))]

    margins: dict[str, np.ndarray] = {}
    for ds in ds_list:
        h_last = data[ds]["X"][:, -1, :]
        margins[ds] = compute_yes_no_logit_margins(h_last, Wlm, adapter.yes_ids, adapter.no_ids)

    X_by_ds = {ds: data[ds]["X"][:, hs_ref, :] for ds in ds_list}
    Xp = np.concatenate([X_by_ds[ds] for ds in ds_list], axis=0)
    mp = np.concatenate([margins[ds] for ds in ds_list], axis=0)
    gp = np.concatenate([data[ds]["g"] for ds in ds_list], axis=0)
    target_p = -mp  # lower margin -> higher value

    alphas = (10.0, 100.0, 1000.0, 10000.0)
    q_bin = (mp <= np.median(mp)).astype(np.int64)
    cv_splits = list(make_grouped_splits(q_bin, gp, n_splits=5, seed=seed))
    alpha_scores = {}
    for a in alphas:
        rs = []
        for tr, te in cv_splits:
            w, b = _fit_ridge_direction(Xp[tr], target_p[tr], alpha=a, standardize=True)
            pred = Xp[te] @ w + b
            rs.append(float(np.corrcoef(pred, target_p[te])[0, 1]))
        alpha_scores[str(a)] = float(np.nanmean(rs))
    best_alpha = float(max(alphas, key=lambda a: alpha_scores[str(a)]))

    wp, bp = _fit_ridge_direction(Xp, target_p, alpha=best_alpha, standardize=True)
    rwp, rbp = _fit_ridge_direction(Xp, target_p, alpha=best_alpha, standardize=False)

    def _qdiff(X: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, float]:
        q25, q75 = np.percentile(m, [25, 75])
        lo = X[m <= q25].mean(0)
        hi = X[m >= q75].mean(0)
        w = (lo - hi).astype(np.float64)
        return w, float(-0.5 * w @ (lo + hi))

    dwp, dbp = _qdiff(Xp, mp)
    q25_p, q75_p = np.percentile(mp, [25, 75])
    mean_low_margin = Xp[mp <= q25_p].mean(0).astype(np.float64)
    mean_high_margin = Xp[mp >= q75_p].mean(0).astype(np.float64)

    unit_pooled = unit_normalize(wp).astype(np.float64)
    arts: dict[str, np.ndarray] = {
        "selected_unit_direction": unit_pooled,
        "conf_ridge_pooled_w": wp,
        "conf_ridge_pooled_b": np.array(bp),
        "conf_raw_pooled_w": rwp,
        "conf_raw_pooled_b": np.array(rbp),
        "conf_diff_pooled_w": dwp,
        "conf_diff_pooled_b": np.array(dbp),
        "mean_low_margin_pooled": mean_low_margin,
        "mean_high_margin_pooled": mean_high_margin,
        "layer_hs_index": np.array(hs_ref),
        "decoder_block_index": np.array(hs_ref - 1),
    }
    per_ds_w: dict[str, tuple[np.ndarray, float]] = {}
    for tag, ds in zip(tags, ds_list):
        wd, bd = _fit_ridge_direction(X_by_ds[ds], -margins[ds], alpha=best_alpha, standardize=True)
        rwd, rbd = _fit_ridge_direction(X_by_ds[ds], -margins[ds], alpha=best_alpha, standardize=False)
        dwd, dbd = _qdiff(X_by_ds[ds], margins[ds])
        arts[f"conf_ridge_{tag}_w"], arts[f"conf_ridge_{tag}_b"] = wd, np.array(bd)
        arts[f"conf_raw_{tag}_w"], arts[f"conf_raw_{tag}_b"] = rwd, np.array(rbd)
        arts[f"conf_diff_{tag}_w"], arts[f"conf_diff_{tag}_b"] = dwd, np.array(dbd)
        per_ds_w[tag] = (wd, bd)
    np.savez(out_dir / "conf_directions.npz", **arts)

    cos_ab = float(unit_normalize(per_ds_w["A"][0]) @ unit_normalize(per_ds_w["B"][0]))
    r_a2b = float(np.corrcoef(X_by_ds[ds_list[1]] @ per_ds_w["A"][0] + per_ds_w["A"][1], -margins[ds_list[1]])[0, 1])
    r_b2a = float(np.corrcoef(X_by_ds[ds_list[0]] @ per_ds_w["B"][0] + per_ds_w["B"][1], -margins[ds_list[0]])[0, 1])
    cos_pca = None
    if pca_directions_path is not None and Path(pca_directions_path).exists():
        d_pca = np.load(pca_directions_path)["selected_unit_direction"]
        cos_pca = float(unit_pooled @ unit_normalize(d_pca))

    summ = {
        "datasets": list(ds_list),
        "hs_index": int(hs_ref),
        "decoder_layer_module_index": int(hs_ref - 1),
        "best_ridge_alpha": best_alpha,
        "alpha_cv_pearson_r": alpha_scores,
        "cos_wA_wB": cos_ab,
        "margin_corr_transfer_A2B": r_a2b,
        "margin_corr_transfer_B2A": r_b2a,
        "margin_stats": {
            ds: {
                "n": int(len(margins[ds])),
                "mean": float(margins[ds].mean()),
                "std": float(margins[ds].std()),
                "q25": float(np.percentile(margins[ds], 25)),
                "q75": float(np.percentile(margins[ds], 75)),
            }
            for ds in ds_list
        },
        "experimenter_only_diag": {
            "cos_with_pca_selected_direction": cos_pca,
            **{f"auroc_FA_vs_TA_{tag}": safe_auroc(data[ds]["y"], X_by_ds[ds] @ unit_pooled) for tag, ds in zip(tags, ds_list)},
        },
        "elapsed_s": time.time() - t0,
    }
    (out_dir / "conf_summary.json").write_text(json.dumps(summ, indent=1))
    return {"summary": summ, "directions_path": out_dir / "conf_directions.npz"}


# ------------------------------------------------------------------------------------------------
# Architecture-Aware Contribution Profiler & Hard Parameter Allowlist Selection
# ------------------------------------------------------------------------------------------------
def profile_contributions(
    tk,
    adapter: ModelAdapter,
    unit_direction: np.ndarray,
    hs_ref: int,
    calib_rows: list[dict],
    top_k_upstream: int = 6,
) -> dict[str, Any]:
    """
    Capture discovery-set (FA vs TA) residual-writer projections along `unit_direction` across all
    upstream blocks 0..hs_ref-1 (and final block for MoE tie-breaking/ranking), rank by |mean_FA - mean_TA|,
    and select:
      - `top_k_upstream` (6) contribution-ranked upstream matrices
      - 2 residual-writing matrices in the final decoder block (n_layers - 1):
          * dense models: final attn + final mlp
          * MoE models: final attn + top-ranked final MoE writer (between shared_mlp and experts)
    """
    d = unit_normalize(np.asarray(unit_direction, dtype=np.float64)).astype(np.float32)
    upstream_layers = list(range(hs_ref))  # 0 .. decoder_block_ref (strictly < n_layers - 1)
    final_block = adapter.n_layers - 1
    assert max(upstream_layers) < final_block, "upstream layers must stay strictly before final decoder block"

    qids = [r["question_id"] for r in calib_rows]
    fa_idx = [i for i, r in enumerate(calib_rows) if r["baseline_outcome"] == "FA"]
    ta_idx = [i for i, r in enumerate(calib_rows) if r["baseline_outcome"] == "TA"]
    assert fa_idx and ta_idx, "discovery calibration examples must contain both FA and TA"

    roles = tuple(adapter.writer_roles_for_layer(0))  # ("attn", "shared_mlp", "experts") or ("attn", "mlp")
    all_layers_needed = sorted(set(upstream_layers + [final_block]))
    acts = tk.capture(qids, layers=all_layers_needed, parts=roles, pos=-1, allow_internal_private=True)
    resid_ref = tk.capture(qids, layers=[hs_ref - 1], parts=("resid",), pos=-1, allow_internal_private=True)[f"resid_{hs_ref - 1}"]
    resid_proj = resid_ref @ d

    wa_all = tk.write_alignment(d, layers=range(adapter.n_layers), topk=5)
    wa_map = {r["param"]: r for r in wa_all}

    def _score_row(l: int, mod: str) -> dict:
        arr = acts[f"{mod}_{l}"] @ d
        fa = arr[fa_idx]
        ta = arr[ta_idx]
        diff = float(fa.mean() - ta.mean())
        fa_var = float(fa.var(ddof=1)) if len(fa) > 1 else 0.0
        ta_var = float(ta.var(ddof=1)) if len(ta) > 1 else 0.0
        pooled_std = float(np.sqrt(0.5 * (fa_var + ta_var) + 1e-12))
        cohens_d = diff / pooled_std
        pname = adapter.param_name(l, mod)
        wmeta = adapter.writer_info(pname) or {}
        return {
            "layer": int(l),
            "module": mod,
            "attr": str(wmeta.get("attr", mod)),
            "block_type": str(wmeta.get("block_type", "dense")),
            "param": pname,
            "mean_proj_FA": float(fa.mean()),
            "mean_proj_TA": float(ta.mean()),
            "diff": diff,
            "abs_diff": abs(diff),
            "cohens_d": float(cohens_d),
            "frac_fro_along_d": float(wa_map.get(pname, {}).get("frac_fro_along_d", 0.0)),
        }

    per_layer: list[dict] = []
    for l in upstream_layers:
        for mod in adapter.writer_roles_for_layer(l):
            per_layer.append(_score_row(l, mod))

    ranked = sorted(per_layer, key=lambda r: (-r["abs_diff"], -r["frac_fro_along_d"]))
    selected_upstream = ranked[:top_k_upstream]

    # Final-block selection: always 1 attention writer + 1 MLP/MoE writer (ranked by abs_diff if MoE has >1)
    final_attn = _score_row(final_block, "attn")
    final_mlp_roles = [r for r in adapter.writer_roles_for_layer(final_block) if r != "attn"]
    final_mlp_cands = [_score_row(final_block, mod) for mod in final_mlp_roles]
    final_mlp_ranked = sorted(final_mlp_cands, key=lambda r: (-r["abs_diff"], -r["frac_fro_along_d"]))
    final_block_rows = [final_attn, final_mlp_ranked[0]]

    allowed_params = [r["param"] for r in selected_upstream] + [r["param"] for r in final_block_rows]
    assert len(set(allowed_params)) == top_k_upstream + 2

    return {
        "hs_index": int(hs_ref),
        "decoder_block_ref": int(hs_ref - 1),
        "final_decoder_block": int(final_block),
        "writer_roles": list(roles),
        "n_FA_discovery": len(fa_idx),
        "n_TA_discovery": len(ta_idx),
        "resid_proj_FA_mean": float(resid_proj[fa_idx].mean()),
        "resid_proj_TA_mean": float(resid_proj[ta_idx].mean()),
        "per_layer_contributions": ranked,
        "final_block_candidates": [final_attn] + final_mlp_ranked,
        "selected_upstream": selected_upstream,
        "selected_final_block": final_block_rows,
        "allowed_params": allowed_params,
        "write_alignment": wa_all,
    }


def select_random_constrained(
    pca_selected_upstream: list[dict],
    adapter: ModelAdapter,
    seed: int = 0,
    pca_selected_final: list[dict] | None = None,
) -> dict[str, Any]:
    """
    Select 6 random upstream matrices + 2 final-block matrices matching the PCA condition's:
      - exact upstream count (6)
      - exact module-type/role counts (e.g. attn, shared_mlp, experts or attn, mlp)
      - approximate depth distribution (matched across 3 equal depth terciles over blocks 0..n_layers-2)
    """
    rng = np.random.default_rng(seed)
    n_up_blocks = adapter.n_layers - 1
    final_block = adapter.n_layers - 1
    edges = np.linspace(0, n_up_blocks, 4, dtype=int)

    def tercile(layer: int) -> int:
        for t in range(3):
            if edges[t] <= layer < edges[t + 1]:
                return t
        return 2

    slot_counts: dict[tuple[int, str], int] = {}
    for r in pca_selected_upstream:
        key = (tercile(int(r["layer"])), str(r["module"]))
        slot_counts[key] = slot_counts.get(key, 0) + 1

    pca_set = {(int(r["layer"]), str(r["module"])) for r in pca_selected_upstream}
    chosen_upstream: list[dict] = []
    for (t_idx, mod), count in sorted(slot_counts.items()):
        lo, hi = int(edges[t_idx]), int(edges[t_idx + 1])
        cands = [(l, mod) for l in range(lo, hi) if mod in adapter.writer_roles_for_layer(l) and (l, mod) not in pca_set]
        if len(cands) < count:
            cands = [(l, mod) for l in range(lo, hi) if mod in adapter.writer_roles_for_layer(l)]
        rng.shuffle(cands)
        for l, m in cands[:count]:
            chosen_upstream.append({
                "layer": int(l),
                "module": m,
                "tercile": int(t_idx),
                "param": adapter.param_name(int(l), m),
            })

    chosen_upstream = sorted(chosen_upstream, key=lambda r: (r["layer"], r["module"]))
    if pca_selected_final is not None:
        final_block_rows = [{"layer": final_block, "module": str(r["module"]), "param": str(r["param"])} for r in pca_selected_final]
    else:
        roles = adapter.writer_roles_for_layer(final_block)
        mlp_role = "mlp" if "mlp" in roles else roles[1]
        final_block_rows = [
            {"layer": final_block, "module": "attn", "param": adapter.param_name(final_block, "attn")},
            {"layer": final_block, "module": mlp_role, "param": adapter.param_name(final_block, mlp_role)},
        ]
    allowed_params = [r["param"] for r in chosen_upstream] + [r["param"] for r in final_block_rows]
    assert len(allowed_params) == len(pca_selected_upstream) + 2
    assert len(set(allowed_params)) == len(allowed_params)

    return {
        "seed": int(seed),
        "tercile_edges": edges.tolist(),
        "matched_slot_counts": {f"T{k[0]}_{k[1]}": v for k, v in slot_counts.items()},
        "selected_upstream": chosen_upstream,
        "selected_final_block": final_block_rows,
        "allowed_params": allowed_params,
    }
