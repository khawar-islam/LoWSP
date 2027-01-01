#!/usr/bin/env python3
"""
Core model-agnostic utilities for:
  1. Loading cached hidden states and deriving strict video-grouped splits
     (connected components of video_id & group_key so zero video or pair leakage).
  2. Fitting per-layer PCA -> concat -> StandardScaler -> LogisticRegression
     strictly on training splits.
  3. Exact recovery of original hidden-space classification directions (w_orig, b_orig)
     and machine-precision numerical verification against the sklearn pipeline.
  4. Nested video-grouped cross-validation for leak-free top-1 and top-k layer selection.
  5. Within-dataset (across-fold) and cross-dataset cosine similarity & transfer analysis.
"""
from __future__ import annotations

import itertools
import json
import os
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from safetensors import safe_open
from safetensors.numpy import save_file
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Strict video grouping & feature loading (model-agnostic)
# ---------------------------------------------------------------------------

def build_strict_video_groups(meta: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Build strict non-overlapping group labels via union-find connected components
    over all available video/pair identity columns (`video_id`, `group_key`).

    Guarantees:
      - No `video_id` ever spans train and test folds.
      - No `group_key` (e.g. VideoHallucer basic/hallucination pair) ever spans train and test folds.
    Falls back gracefully if only one of (`video_id`, `group_key`, `video_path`) exists.
    """
    n = len(meta)
    has_vid = "video_id" in meta.columns and meta["video_id"].notna().any()
    has_gk = "group_key" in meta.columns and meta["group_key"].notna().any()
    has_vp = "video_path" in meta.columns and meta["video_path"].notna().any()

    if not (has_vid or has_gk or has_vp):
        groups = np.arange(n).astype(str)
        return groups, {"method": "row_index_fallback", "n_groups": n}

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    vid_vals = meta["video_id"].astype(str).tolist() if has_vid else None
    gk_vals = meta["group_key"].astype(str).tolist() if has_gk else None
    vp_vals = meta["video_path"].astype(str).tolist() if has_vp else None

    row_keys: list[str] = []
    for i in range(n):
        nodes = []
        if vid_vals is not None:
            nodes.append(f"v:{vid_vals[i]}")
        if gk_vals is not None:
            nodes.append(f"g:{gk_vals[i]}")
        if not nodes and vp_vals is not None:
            nodes.append(f"p:{vp_vals[i]}")
        for a, b in zip(nodes, nodes[1:]):
            union(a, b)
        row_keys.append(nodes[0])

    groups = np.array([find(k) for k in row_keys], dtype=object)
    info = {
        "method": "connected_components(video_id, group_key)" if (has_vid and has_gk)
                  else ("video_id" if has_vid else ("group_key" if has_gk else "video_path")),
        "n_samples": int(n),
        "n_groups": int(len(np.unique(groups))),
        "n_video_id": int(meta["video_id"].astype(str).nunique()) if has_vid else None,
        "n_group_key": int(meta["group_key"].astype(str).nunique()) if has_gk else None,
    }
    return groups, info


def load_cached_dataset(feat_dir: Path, position: str = "pre") -> dict[str, Any]:
    """
    Model-agnostic loader for a dataset's cached features directory.
    Auto-discovers tensor key and shape `(N, n_hs, D)`.
    """
    feat_dir = Path(feat_dir)
    meta = pd.read_csv(feat_dir / "metadata.csv")
    hs_path = feat_dir / f"hs_{position}.safetensors"
    if not hs_path.exists():
        raise FileNotFoundError(f"Missing hidden states file: {hs_path}")

    with safe_open(str(hs_path), framework="numpy") as f:
        keys = list(f.keys())
        key = f"hs_{position}" if f"hs_{position}" in keys else keys[0]
        hs = f.get_tensor(key)  # (N, n_hs, D), typically fp16

    conf: dict[str, np.ndarray] = {}
    conf_path = feat_dir / "confidence.safetensors"
    if conf_path.exists():
        with safe_open(str(conf_path), framework="numpy") as f:
            for k in f.keys():
                conf[k] = f.get_tensor(k)

    y = meta["hallucinated"].to_numpy(dtype=np.int64)
    groups, group_info = build_strict_video_groups(meta)

    if len(hs) != len(meta):
        raise ValueError(f"Row mismatch in {feat_dir}: hs={len(hs)} vs meta={len(meta)}")

    return {
        "meta": meta,
        "hs": hs,
        "conf": conf,
        "y": y,
        "groups": groups,
        "group_info": group_info,
        "n_samples": int(hs.shape[0]),
        "n_hs": int(hs.shape[1]),
        "hidden_dim": int(hs.shape[2]),
        "dtype": str(hs.dtype),
        "position": position,
        "feat_dir": str(feat_dir),
    }


def make_grouped_splits(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic video-grouped stratified splits with strict leakage assertion."""
    n_groups = len(np.unique(groups))
    k = min(int(n_splits), n_groups)
    dummy = np.zeros((len(y), 1), dtype=np.int8)
    try:
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        raw_splits = list(splitter.split(dummy, y, groups))
    except Exception:
        splitter = GroupKFold(n_splits=k)
        raw_splits = list(splitter.split(dummy, y, groups))

    valid_splits = []
    for tr, te in raw_splits:
        assert len(set(groups[tr]).intersection(set(groups[te]))) == 0, "Group leakage detected!"
        if len(np.unique(y[tr])) >= 2 and len(np.unique(y[te])) >= 2:
            valid_splits.append((np.asarray(tr, dtype=np.int64), np.asarray(te, dtype=np.int64)))
    return valid_splits


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


# ---------------------------------------------------------------------------
# PCA + StandardScaler + LogReg fitting & exact hidden-space direction recovery
# ---------------------------------------------------------------------------

def fit_pca_logreg_probe(
    X_list_tr: list[np.ndarray],
    y_tr: np.ndarray,
    layers: list[int],
    pca_dim: int | None = 32,
    seed: int = 0,
    dtype: Any = np.float64,
    svd_solver: str = "randomized",
) -> dict[str, Any]:
    """
    Fit per-layer PCA (optional) -> concat -> StandardScaler -> LogisticRegression.

    Returns a serializable artifact dict containing fitted sklearn objects AND
    the exact recovered original hidden-space parameters (`w_per_layer`, `b_orig`).
    """
    pcas: list[PCA | None] = []
    z_parts: list[np.ndarray] = []
    actual_dims: list[int] = []

    for X_tr_raw in X_list_tr:
        X_tr = np.asarray(X_tr_raw, dtype=dtype)
        if pca_dim is None:
            pcas.append(None)
            z_parts.append(X_tr)
            actual_dims.append(X_tr.shape[1])
        else:
            d = min(int(pca_dim), X_tr.shape[0] - 1, X_tr.shape[1])
            solver = svd_solver if d < min(X_tr.shape) * 0.8 else "full"
            pca = PCA(n_components=d, svd_solver=solver, random_state=seed)
            Z_tr = pca.fit_transform(X_tr)
            pcas.append(pca)
            z_parts.append(Z_tr)
            actual_dims.append(d)

    Z_cat = np.concatenate(z_parts, axis=1)
    scaler = StandardScaler()
    Z_scaled = scaler.fit_transform(Z_cat)

    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        solver="lbfgs",
        tol=1e-4,
        random_state=seed,
    )
    clf.fit(Z_scaled, y_tr)

    w_per_layer, b_orig = recover_linear_direction(pcas, scaler, clf, actual_dims)

    return {
        "layers": [int(L) for L in layers],
        "pca_dim_requested": pca_dim,
        "pca_dims_actual": actual_dims,
        "pcas": pcas,
        "scaler": scaler,
        "clf": clf,
        "w_per_layer": w_per_layer,  # list[np.ndarray float64 of shape (D,)]
        "b_orig": float(b_orig),
        "dtype": np.dtype(dtype).name,
    }


def recover_linear_direction(
    pcas: list[PCA | None],
    scaler: StandardScaler,
    clf: LogisticRegression,
    dims: list[int] | None = None,
) -> tuple[list[np.ndarray], float]:
    """
    Exact algebraic collapse of:
        h_j -> z_j = (h_j - mu_j) @ P_j.T   [per-layer PCA]
        z   -> z_tilde = (z - m) / s        [StandardScaler on concat(z_1..z_K)]
        f   = z_tilde @ c + b_clf           [LogisticRegression decision_function]
    into original hidden-state space:
        f(h_1, ..., h_K) = sum_j (h_j @ w_j) + b_orig.

    All arithmetic is performed in float64 for machine-precision accuracy.
    """
    c = np.asarray(clf.coef_[0], dtype=np.float64)
    b_clf = float(clf.intercept_[0])
    m = np.asarray(scaler.mean_, dtype=np.float64)
    s = np.asarray(scaler.scale_, dtype=np.float64)

    c_tilde = c / s  # shape (sum(dims),)
    b_orig = b_clf - float(np.dot(c_tilde, m))

    w_per_layer: list[np.ndarray] = []
    offset = 0
    for idx, pca in enumerate(pcas):
        if pca is None:
            d = dims[idx] if dims is not None else len(c_tilde) // len(pcas)
            w_j = c_tilde[offset: offset + d].copy()
            offset += d
        else:
            P_j = np.asarray(pca.components_, dtype=np.float64)  # (d_j, D)
            mu_j = np.asarray(pca.mean_, dtype=np.float64)       # (D,)
            d_j = P_j.shape[0]
            c_j = c_tilde[offset: offset + d_j]
            offset += d_j
            w_j = P_j.T @ c_j                                    # (D,)
            b_orig -= float(np.dot(w_j, mu_j))
        w_per_layer.append(w_j)

    assert offset == len(c_tilde), f"Dimension mismatch: offset={offset} vs len(c)={len(c_tilde)}"
    return w_per_layer, float(b_orig)


def score_pipeline(artifact: dict[str, Any], X_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate sklearn PCA -> concat -> StandardScaler -> LogReg pipeline."""
    dtype = np.dtype(artifact.get("dtype", "float64"))
    z_parts = []
    for pca, X_raw in zip(artifact["pcas"], X_list):
        X = np.asarray(X_raw, dtype=dtype)
        z_parts.append(X if pca is None else pca.transform(X))
    Z_scaled = artifact["scaler"].transform(np.concatenate(z_parts, axis=1))
    logits = np.asarray(artifact["clf"].decision_function(Z_scaled), dtype=np.float64)
    probs = np.asarray(artifact["clf"].predict_proba(Z_scaled)[:, 1], dtype=np.float64)
    return logits, probs


def score_recovered(artifact: dict[str, Any], X_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate recovered original-space linear rule: sum_j (h_j @ w_j) + b_orig."""
    logits = np.full(len(X_list[0]), float(artifact["b_orig"]), dtype=np.float64)
    for w_j, X_raw in zip(artifact["w_per_layer"], X_list):
        logits += np.asarray(X_raw, dtype=np.float64) @ np.asarray(w_j, dtype=np.float64)
    probs = expit(logits)
    return logits, probs


def verify_direction_recovery(
    artifact: dict[str, Any],
    X_list: list[np.ndarray],
    y: np.ndarray | None = None,
    logit_tol: float = 1e-8,
) -> dict[str, float | bool]:
    """Numerically verify exact equivalence between pipeline and recovered hidden-space direction."""
    p_logits, p_probs = score_pipeline(artifact, X_list)
    r_logits, r_probs = score_recovered(artifact, X_list)

    max_logit_diff = float(np.max(np.abs(p_logits - r_logits)))
    mean_logit_diff = float(np.mean(np.abs(p_logits - r_logits)))
    max_prob_diff = float(np.max(np.abs(p_probs - r_probs)))
    auroc_diff = (
        abs(safe_auroc(y, p_logits) - safe_auroc(y, r_logits))
        if y is not None else 0.0
    )
    passed = bool(max_logit_diff < logit_tol and auroc_diff < 1e-12)
    return {
        "max_abs_logit_diff": max_logit_diff,
        "mean_abs_logit_diff": mean_logit_diff,
        "max_abs_prob_diff": max_prob_diff,
        "auroc_diff": float(auroc_diff),
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Fast single-layer worker for nested CV (runs all outer & inner folds for 1 layer)
# ---------------------------------------------------------------------------

def _eval_single_layer_worker(
    layer_idx: int,
    X_layer_fp16: np.ndarray,
    y: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    inner_splits_per_outer: list[list[tuple[np.ndarray, np.ndarray]]],
    pca_dim: int | None,
    seed: int,
) -> dict[str, Any]:
    """
    Worker executed per transformer layer in parallel:
      1. For each outer fold f:
         - Compute inner-CV mean AUROC strictly inside outer_tr[f] (for leak-free selection).
         - Fit float64 outer model on outer_tr[f], evaluate on outer_te[f],
           recover exact hidden-space direction (w_orig, b_orig), and verify equivalence.
      2. Fit float64 full-dataset model on all N samples, recover & verify (w_full, b_full).
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    n_outer = len(outer_splits)
    D = X_layer_fp16.shape[1]
    # float32 copy for fast inner ranking; float64 cast for outer/full saved artifacts
    X32 = np.asarray(X_layer_fp16, dtype=np.float32)
    X64 = np.asarray(X_layer_fp16, dtype=np.float64)

    inner_auroc_means = np.full(n_outer, np.nan, dtype=np.float64)
    inner_auroc_stds = np.full(n_outer, np.nan, dtype=np.float64)
    outer_aurocs = np.full(n_outer, np.nan, dtype=np.float64)
    outer_auprcs = np.full(n_outer, np.nan, dtype=np.float64)
    w_folds = np.zeros((n_outer, D), dtype=np.float64)
    b_folds = np.zeros(n_outer, dtype=np.float64)
    fold_verify_max_diff = 0.0
    fold_verify_all_passed = True

    for f, (tr_idx, te_idx) in enumerate(outer_splits):
        # --- Inner CV strictly inside tr_idx ---
        inner_scores = []
        for itr_rel, ite_rel in inner_splits_per_outer[f]:
            itr = tr_idx[itr_rel]
            ite = tr_idx[ite_rel]
            Xtr_in = X32[itr]
            Xte_in = X32[ite]
            if pca_dim is not None:
                d = min(int(pca_dim), Xtr_in.shape[0] - 1, Xtr_in.shape[1])
                solver = "randomized" if d < min(Xtr_in.shape) * 0.8 else "full"
                pca = PCA(n_components=d, svd_solver=solver, random_state=seed)
                Ztr = pca.fit_transform(Xtr_in)
                Zte = pca.transform(Xte_in)
            else:
                Ztr, Zte = Xtr_in, Xte_in
            sc = StandardScaler()
            Ztr_s = sc.fit_transform(Ztr)
            Zte_s = sc.transform(Zte)
            clf = LogisticRegression(
                class_weight="balanced", max_iter=2000, solver="lbfgs", tol=1e-3, random_state=seed
            )
            clf.fit(Ztr_s, y[itr])
            inner_scores.append(safe_auroc(y[ite], clf.decision_function(Zte_s)))
        inner_auroc_means[f] = float(np.nanmean(inner_scores))
        inner_auroc_stds[f] = float(np.nanstd(inner_scores))

        # --- Outer fold fit (float64) + exact direction recovery + verification ---
        art = fit_pca_logreg_probe(
            [X64[tr_idx]], y[tr_idx], [layer_idx], pca_dim=pca_dim, seed=seed, dtype=np.float64
        )
        ver = verify_direction_recovery(art, [X64[te_idx]], y=y[te_idx])
        fold_verify_max_diff = max(fold_verify_max_diff, float(ver["max_abs_logit_diff"]))
        fold_verify_all_passed = fold_verify_all_passed and bool(ver["passed"])

        logits_te, _ = score_recovered(art, [X64[te_idx]])
        outer_aurocs[f] = safe_auroc(y[te_idx], logits_te)
        outer_auprcs[f] = safe_auprc(y[te_idx], logits_te)
        w_folds[f] = art["w_per_layer"][0]
        b_folds[f] = art["b_orig"]

    # --- Full-dataset refit (for cross-dataset stability & saved parameters) ---
    full_art = fit_pca_logreg_probe(
        [X64], y, [layer_idx], pca_dim=pca_dim, seed=seed, dtype=np.float64
    )
    full_ver = verify_direction_recovery(full_art, [X64], y=y)
    fold_verify_max_diff = max(fold_verify_max_diff, float(full_ver["max_abs_logit_diff"]))
    fold_verify_all_passed = fold_verify_all_passed and bool(full_ver["passed"])

    return {
        "layer": int(layer_idx),
        "inner_auroc_means": inner_auroc_means,
        "inner_auroc_stds": inner_auroc_stds,
        "outer_aurocs": outer_aurocs,
        "outer_auprcs": outer_auprcs,
        "w_folds": w_folds,
        "b_folds": b_folds,
        "full_artifact": full_art,
        "full_verify": full_ver,
        "max_abs_logit_diff": fold_verify_max_diff,
        "all_verified": fold_verify_all_passed,
    }


# ---------------------------------------------------------------------------
# Cosine similarity & stability helpers
# ---------------------------------------------------------------------------

def unit_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v)
    return v / n


def pairwise_cosine_stats(vectors: np.ndarray) -> dict[str, float]:
    """
    Given vectors of shape (M, D), compute mean/std/min/max pairwise cosine similarity
    over all M*(M-1)/2 off-diagonal pairs.
    """
    V = np.asarray(vectors, dtype=np.float64)
    M = V.shape[0]
    if M < 2:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan"), "n_pairs": 0}
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    Vn = np.divide(V, np.maximum(norms, 1e-12))
    sim = Vn @ Vn.T
    iu = np.triu_indices(M, k=1)
    vals = sim[iu]
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "n_pairs": int(len(vals)),
    }


def jaccard_stats(layer_sets: list[list[int]]) -> dict[str, float]:
    M = len(layer_sets)
    if M < 2:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    vals = []
    for a, b in itertools.combinations(layer_sets, 2):
        sa, sb = set(a), set(b)
        vals.append(len(sa & sb) / max(len(sa | sb), 1))
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


# ---------------------------------------------------------------------------
# Full per-dataset nested CV + artifact saving
# ---------------------------------------------------------------------------

def eval_confidence_on_splits(
    conf: dict[str, np.ndarray],
    y: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 0,
) -> pd.DataFrame:
    rows = []
    for name in ["chosen_prob", "entropy", "margin"]:
        if name not in conf:
            continue
        vec = np.asarray(conf[name], dtype=np.float64).reshape(-1, 1)
        if not np.isfinite(vec).all():
            continue
        aurocs, auprcs = [], []
        for tr, te in outer_splits:
            sc = StandardScaler()
            Xtr = sc.fit_transform(vec[tr])
            Xte = sc.transform(vec[te])
            clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
            clf.fit(Xtr, y[tr])
            logits = clf.decision_function(Xte)
            aurocs.append(safe_auroc(y[te], logits))
            auprcs.append(safe_auprc(y[te], logits))
        rows.append({
            "baseline": name,
            "auroc_mean": float(np.nanmean(aurocs)),
            "auroc_std": float(np.nanstd(aurocs)),
            "auprc_mean": float(np.nanmean(auprcs)),
            "auprc_std": float(np.nanstd(auprcs)),
        })
    return pd.DataFrame(rows)


def run_dataset_nested_analysis(
    model_name: str,
    dataset: str,
    feat_dir: Path,
    out_dir: Path,
    position: str = "pre",
    pca_dim: int = 32,
    top_k: int = 5,
    n_outer_folds: int = 5,
    n_inner_folds: int = 5,
    seed: int = 0,
    n_jobs: int = 10,
    exclude_final_norm: bool = False,
    also_raw: bool = True,
) -> dict[str, Any]:
    """
    Model-agnostic end-to-end nested video-grouped CV + direction recovery + artifact saving
    for one (model, position, dataset).
    """
    out_dir = Path(out_dir)
    art_dir = out_dir / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    data = load_cached_dataset(feat_dir, position=position)
    hs = data["hs"]          # (N, n_hs, D)
    y = data["y"]
    groups = data["groups"]
    n_hs = data["n_hs"]
    D = data["hidden_dim"]

    # Candidate layers: exclude embedding index 0; optionally exclude index n_hs-1 (post-final-RMSNorm)
    max_layer = (n_hs - 2) if exclude_final_norm else (n_hs - 1)
    candidate_layers = list(range(1, max_layer + 1))

    outer_splits = make_grouped_splits(y, groups, n_splits=n_outer_folds, seed=seed)
    n_outer = len(outer_splits)
    inner_splits_per_outer = [
        make_grouped_splits(y[tr], groups[tr], n_splits=n_inner_folds, seed=seed + 100 + f)
        for f, (tr, _) in enumerate(outer_splits)
    ]

    print(
        f"[nested] {model_name} | {position} | {dataset}: N={len(y)} pos={y.mean():.3f} "
        f"groups={data['group_info']['n_groups']} n_hs={n_hs} D={D} "
        f"layers={candidate_layers[0]}..{candidate_layers[-1]} folds={n_outer}x{n_inner_folds}",
        flush=True,
    )

    # 1. Confidence baselines on the exact same strict video-grouped outer splits
    conf_df = eval_confidence_on_splits(data["conf"], y, outer_splits, seed=seed)
    conf_df.to_csv(out_dir / "confidence_baselines.csv", index=False)
    best_conf = float(conf_df["auroc_mean"].max()) if len(conf_df) else float("nan")
    best_conf_name = str(conf_df.sort_values("auroc_mean", ascending=False).iloc[0]["baseline"]) if len(conf_df) else ""

    # 2. Parallel per-layer nested CV + outer-fold direction recovery + full-dataset fit
    layer_results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_eval_single_layer_worker)(
            L,
            hs[:, L, :],
            y,
            outer_splits,
            inner_splits_per_outer,
            pca_dim,
            seed,
        )
        for L in candidate_layers
    )
    layer_results.sort(key=lambda r: r["layer"])
    res_by_layer = {r["layer"]: r for r in layer_results}

    # Build per-layer summary table + fold-stability cosine table
    n_cand = len(candidate_layers)
    w_folds_all = np.zeros((n_outer, n_cand, D), dtype=np.float64)
    b_folds_all = np.zeros((n_outer, n_cand), dtype=np.float64)
    w_full_all = np.zeros((n_cand, D), dtype=np.float64)
    b_full_all = np.zeros(n_cand, dtype=np.float64)
    per_layer_full_artifacts: dict[int, dict[str, Any]] = {}

    per_layer_rows = []
    worst_logit_diff = 0.0
    all_verified = True

    for idx_pos, r in enumerate(layer_results):
        L = r["layer"]
        w_folds_all[:, idx_pos, :] = r["w_folds"]
        b_folds_all[:, idx_pos] = r["b_folds"]
        w_full_all[idx_pos, :] = r["full_artifact"]["w_per_layer"][0]
        b_full_all[idx_pos] = r["full_artifact"]["b_orig"]
        per_layer_full_artifacts[L] = r["full_artifact"]

        cos_stats = pairwise_cosine_stats(r["w_folds"])
        worst_logit_diff = max(worst_logit_diff, float(r["max_abs_logit_diff"]))
        all_verified = all_verified and bool(r["all_verified"])

        per_layer_rows.append({
            "model": model_name,
            "dataset": dataset,
            "position": position,
            "layer": L,
            "is_final_norm_index": bool(L == n_hs - 1),
            "outer_auroc_mean": float(np.nanmean(r["outer_aurocs"])),
            "outer_auroc_std": float(np.nanstd(r["outer_aurocs"])),
            "outer_auprc_mean": float(np.nanmean(r["outer_auprcs"])),
            "inner_auroc_mean_avg": float(np.nanmean(r["inner_auroc_means"])),
            "fold_cos_mean": cos_stats["mean"],
            "fold_cos_std": cos_stats["std"],
            "fold_cos_min": cos_stats["min"],
            "fold_cos_max": cos_stats["max"],
            "w_full_norm": float(np.linalg.norm(w_full_all[idx_pos])),
            "max_abs_logit_diff": float(r["max_abs_logit_diff"]),
            "verified": bool(r["all_verified"]),
        })

    per_layer_df = pd.DataFrame(per_layer_rows)
    per_layer_df.to_csv(out_dir / "per_layer_outer_cv_and_stability.csv", index=False)

    # Save per-layer directions (safetensors, fp32 + fp64) and full-fit sklearn artifacts
    save_file(
        {
            "layer_indices": np.asarray(candidate_layers, dtype=np.int64),
            "w_folds": w_folds_all.astype(np.float64),
            "b_folds": b_folds_all.astype(np.float64),
            "w_full": w_full_all.astype(np.float64),
            "b_full": b_full_all.astype(np.float64),
        },
        str(art_dir / "per_layer_directions.safetensors"),
    )
    joblib.dump(
        {
            "model": model_name,
            "dataset": dataset,
            "position": position,
            "pca_dim": pca_dim,
            "n_hs": n_hs,
            "hidden_dim": D,
            "layers": per_layer_full_artifacts,
        },
        art_dir / "per_layer_full_fit.joblib",
        compress=3,
    )

    # 3. Leak-free NESTED top-1 and nested top-K selection inside each outer fold
    nested_fold_rows = []
    top1_selected_layers: list[int] = []
    topk_selected_layers: list[list[int]] = []
    topk_full_stack_vecs = np.zeros((n_outer, n_cand * D), dtype=np.float64)
    topk_w_by_layer_across_folds: dict[int, list[np.ndarray]] = {}
    layer_to_pos = {L: i for i, L in enumerate(candidate_layers)}

    for f, (tr_idx, te_idx) in enumerate(outer_splits):
        # Rank candidate layers STRICTLY by inner-CV AUROC on tr_idx
        ranked = sorted(
            candidate_layers,
            key=lambda L: (
                -1.0 if np.isnan(res_by_layer[L]["inner_auroc_means"][f])
                else res_by_layer[L]["inner_auroc_means"][f]
            ),
            reverse=True,
        )
        best1_L = ranked[0]
        bestK_Ls = ranked[:top_k]
        top1_selected_layers.append(best1_L)
        topk_selected_layers.append(bestK_Ls)

        # --- Fit & save outer_fold_{f}_top1 ---
        Xtr_1 = [hs[tr_idx, best1_L, :].astype(np.float64)]
        Xte_1 = [hs[te_idx, best1_L, :].astype(np.float64)]
        art1 = fit_pca_logreg_probe(Xtr_1, y[tr_idx], [best1_L], pca_dim=pca_dim, seed=seed, dtype=np.float64)
        ver1 = verify_direction_recovery(art1, Xte_1, y=y[te_idx])
        logits1, _ = score_recovered(art1, Xte_1)
        au1 = safe_auroc(y[te_idx], logits1)
        ap1 = safe_auprc(y[te_idx], logits1)
        worst_logit_diff = max(worst_logit_diff, float(ver1["max_abs_logit_diff"]))
        all_verified = all_verified and bool(ver1["passed"])

        art1_save = dict(art1)
        art1_save.update({
            "model": model_name, "dataset": dataset, "position": position,
            "outer_fold": f, "selection_kind": "nested_top1",
            "inner_auroc": float(res_by_layer[best1_L]["inner_auroc_means"][f]),
            "outer_auroc": au1, "outer_auprc": ap1, "verify": ver1,
            "train_indices": tr_idx, "test_indices": te_idx,
        })
        joblib.dump(art1_save, art_dir / f"outer_fold_{f}_top1.joblib", compress=3)

        # --- Fit & save outer_fold_{f}_topK ---
        Xtr_K = [hs[tr_idx, L, :].astype(np.float64) for L in bestK_Ls]
        Xte_K = [hs[te_idx, L, :].astype(np.float64) for L in bestK_Ls]
        artK = fit_pca_logreg_probe(Xtr_K, y[tr_idx], bestK_Ls, pca_dim=pca_dim, seed=seed, dtype=np.float64)
        verK = verify_direction_recovery(artK, Xte_K, y=y[te_idx])
        logitsK, _ = score_recovered(artK, Xte_K)
        auK = safe_auroc(y[te_idx], logitsK)
        apK = safe_auprc(y[te_idx], logitsK)
        worst_logit_diff = max(worst_logit_diff, float(verK["max_abs_logit_diff"]))
        all_verified = all_verified and bool(verK["passed"])

        artK_save = dict(artK)
        artK_save.update({
            "model": model_name, "dataset": dataset, "position": position,
            "outer_fold": f, "selection_kind": f"nested_top{top_k}_concat",
            "inner_aurocs": [float(res_by_layer[L]["inner_auroc_means"][f]) for L in bestK_Ls],
            "outer_auroc": auK, "outer_auprc": apK, "verify": verK,
            "train_indices": tr_idx, "test_indices": te_idx,
        })
        joblib.dump(artK_save, art_dir / f"outer_fold_{f}_top{top_k}.joblib", compress=3)

        # Populate full-stack multi-layer direction vector & per-layer shared blocks
        for L, w_j in zip(bestK_Ls, artK["w_per_layer"]):
            p = layer_to_pos[L]
            topk_full_stack_vecs[f, p * D: (p + 1) * D] = w_j
            topk_w_by_layer_across_folds.setdefault(L, []).append(w_j)

        nested_fold_rows.append({
            "outer_fold": f,
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "top1_layer": int(best1_L),
            "top1_inner_auroc": float(res_by_layer[best1_L]["inner_auroc_means"][f]),
            "top1_outer_auroc": au1,
            "top1_outer_auprc": ap1,
            "top1_max_logit_diff": float(ver1["max_abs_logit_diff"]),
            f"top{top_k}_layers": str(bestK_Ls),
            f"top{top_k}_outer_auroc": auK,
            f"top{top_k}_outer_auprc": apK,
            f"top{top_k}_max_logit_diff": float(verK["max_abs_logit_diff"]),
        })

    nested_folds_df = pd.DataFrame(nested_fold_rows)
    nested_folds_df.to_csv(out_dir / "nested_outer_folds.csv", index=False)

    # 4. Full-dataset reference top-1 & top-K models (using outer-CV mean AUROC ranking)
    consensus_ranked = per_layer_df.sort_values("outer_auroc_mean", ascending=False)["layer"].astype(int).tolist()
    cons_top1_L = consensus_ranked[0]
    cons_topK_Ls = consensus_ranked[:top_k]

    full_top1 = fit_pca_logreg_probe(
        [hs[:, cons_top1_L, :].astype(np.float64)], y, [cons_top1_L], pca_dim=pca_dim, seed=seed, dtype=np.float64
    )
    ver_ft1 = verify_direction_recovery(full_top1, [hs[:, cons_top1_L, :].astype(np.float64)], y=y)
    full_top1["verify"] = ver_ft1
    joblib.dump(full_top1, art_dir / "full_fit_top1.joblib", compress=3)

    full_topK = fit_pca_logreg_probe(
        [hs[:, L, :].astype(np.float64) for L in cons_topK_Ls], y, cons_topK_Ls, pca_dim=pca_dim, seed=seed, dtype=np.float64
    )
    ver_ftK = verify_direction_recovery(
        full_topK, [hs[:, L, :].astype(np.float64) for L in cons_topK_Ls], y=y
    )
    full_topK["verify"] = ver_ftK
    joblib.dump(full_topK, art_dir / f"full_fit_top{top_k}.joblib", compress=3)

    worst_logit_diff = max(
        worst_logit_diff, float(ver_ft1["max_abs_logit_diff"]), float(ver_ftK["max_abs_logit_diff"])
    )
    all_verified = all_verified and bool(ver_ft1["passed"]) and bool(ver_ftK["passed"])

    # 5. Stability summaries
    best_fixed_row = per_layer_df.sort_values("outer_auroc_mean", ascending=False).iloc[0]
    best_fixed_L = int(best_fixed_row["layer"])
    best_fixed_fold_cos = {
        "mean": float(best_fixed_row["fold_cos_mean"]),
        "std": float(best_fixed_row["fold_cos_std"]),
        "min": float(best_fixed_row["fold_cos_min"]),
        "max": float(best_fixed_row["fold_cos_max"]),
    }

    topk_jaccard = jaccard_stats(topk_selected_layers)
    topk_fullstack_cos = pairwise_cosine_stats(topk_full_stack_vecs)
    shared_layer_block_cos = {
        int(L): pairwise_cosine_stats(np.stack(ws, axis=0))
        for L, ws in sorted(topk_w_by_layer_across_folds.items())
        if len(ws) >= 2
    }

    summary = {
        "model": model_name,
        "dataset": dataset,
        "position": position,
        "pca_dim": int(pca_dim),
        "top_k": int(top_k),
        "n_samples": int(len(y)),
        "halluc_rate": float(y.mean()),
        "n_hs": int(n_hs),
        "hidden_dim": int(D),
        "candidate_layers": [int(candidate_layers[0]), int(candidate_layers[-1])],
        "group_info": data["group_info"],
        "n_outer_folds": int(n_outer),
        "n_inner_folds": int(n_inner_folds),
        "best_conf_name": best_conf_name,
        "best_conf_auroc": best_conf,
        "nested_top1_auroc_mean": float(nested_folds_df["top1_outer_auroc"].mean()),
        "nested_top1_auroc_std": float(nested_folds_df["top1_outer_auroc"].std(ddof=0)),
        "nested_top1_auprc_mean": float(nested_folds_df["top1_outer_auprc"].mean()),
        "nested_top1_selected_layers": top1_selected_layers,
        f"nested_top{top_k}_auroc_mean": float(nested_folds_df[f"top{top_k}_outer_auroc"].mean()),
        f"nested_top{top_k}_auroc_std": float(nested_folds_df[f"top{top_k}_outer_auroc"].std(ddof=0)),
        f"nested_top{top_k}_auprc_mean": float(nested_folds_df[f"top{top_k}_outer_auprc"].mean()),
        f"nested_top{top_k}_selected_layers": topk_selected_layers,
        "best_fixed_single_layer": best_fixed_L,
        "best_fixed_single_auroc_mean": float(best_fixed_row["outer_auroc_mean"]),
        "best_fixed_single_auroc_std": float(best_fixed_row["outer_auroc_std"]),
        "consensus_top_k_layers": cons_topK_Ls,
        "stability_best_fixed_layer_fold_cos": best_fixed_fold_cos,
        "stability_median_all_layers_fold_cos": float(per_layer_df["fold_cos_mean"].median()),
        "stability_mean_all_layers_fold_cos": float(per_layer_df["fold_cos_mean"].mean()),
        f"stability_nested_top{top_k}_jaccard": topk_jaccard,
        f"stability_nested_top{top_k}_fullstack_cos": topk_fullstack_cos,
        f"stability_nested_top{top_k}_shared_layer_cos": shared_layer_block_cos,
        "direction_recovery_worst_abs_logit_diff": float(worst_logit_diff),
        "direction_recovery_all_verified": bool(all_verified),
    }

    # 6. Optional raw (no-PCA) nested top-1 / top-k on the same outer/inner folds
    if also_raw:
        print(f"[nested-raw] {dataset}: evaluating raw hidden states (pca_dim=None)...", flush=True)
        raw_layer_results = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_eval_single_layer_worker)(
                L,
                hs[:, L, :],
                y,
                outer_splits,
                inner_splits_per_outer,
                None,
                seed,
            )
            for L in candidate_layers
        )
        raw_layer_results.sort(key=lambda r: r["layer"])
        raw_by_layer = {r["layer"]: r for r in raw_layer_results}
        raw_per_layer_rows = []
        for r in raw_layer_results:
            cos_stats = pairwise_cosine_stats(r["w_folds"])
            raw_per_layer_rows.append({
                "model": model_name,
                "dataset": dataset,
                "position": position,
                "layer": r["layer"],
                "outer_auroc_mean": float(np.nanmean(r["outer_aurocs"])),
                "outer_auroc_std": float(np.nanstd(r["outer_aurocs"])),
                "outer_auprc_mean": float(np.nanmean(r["outer_auprcs"])),
                "inner_auroc_mean_avg": float(np.nanmean(r["inner_auroc_means"])),
                "fold_cos_mean": cos_stats["mean"],
                "max_abs_logit_diff": float(r["max_abs_logit_diff"]),
                "verified": bool(r["all_verified"]),
            })
        raw_per_layer_df = pd.DataFrame(raw_per_layer_rows)
        raw_per_layer_df.to_csv(out_dir / "per_layer_outer_cv_raw.csv", index=False)

        raw_fold_rows = []
        raw_top1_layers: list[int] = []
        for f, (tr_idx, te_idx) in enumerate(outer_splits):
            ranked = sorted(
                candidate_layers,
                key=lambda L: (
                    -1.0 if np.isnan(raw_by_layer[L]["inner_auroc_means"][f])
                    else raw_by_layer[L]["inner_auroc_means"][f]
                ),
                reverse=True,
            )
            best1_L = ranked[0]
            bestK_Ls = ranked[:top_k]
            raw_top1_layers.append(best1_L)

            art1 = fit_pca_logreg_probe(
                [hs[tr_idx, best1_L, :].astype(np.float64)], y[tr_idx], [best1_L],
                pca_dim=None, seed=seed, dtype=np.float64,
            )
            logits1, _ = score_recovered(art1, [hs[te_idx, best1_L, :].astype(np.float64)])
            au1 = safe_auroc(y[te_idx], logits1)
            ap1 = safe_auprc(y[te_idx], logits1)

            artK = fit_pca_logreg_probe(
                [hs[tr_idx, L, :].astype(np.float64) for L in bestK_Ls], y[tr_idx], bestK_Ls,
                pca_dim=None, seed=seed, dtype=np.float64,
            )
            logitsK, _ = score_recovered(
                artK, [hs[te_idx, L, :].astype(np.float64) for L in bestK_Ls]
            )
            auK = safe_auroc(y[te_idx], logitsK)
            apK = safe_auprc(y[te_idx], logitsK)
            raw_fold_rows.append({
                "outer_fold": f,
                "top1_layer": int(best1_L),
                "top1_outer_auroc": au1,
                "top1_outer_auprc": ap1,
                f"top{top_k}_layers": str(bestK_Ls),
                f"top{top_k}_outer_auroc": auK,
                f"top{top_k}_outer_auprc": apK,
            })
        raw_folds_df = pd.DataFrame(raw_fold_rows)
        raw_folds_df.to_csv(out_dir / "nested_outer_folds_raw.csv", index=False)
        best_raw_row = raw_per_layer_df.sort_values("outer_auroc_mean", ascending=False).iloc[0]
        summary.update({
            "nested_raw_top1_auroc_mean": float(raw_folds_df["top1_outer_auroc"].mean()),
            "nested_raw_top1_auroc_std": float(raw_folds_df["top1_outer_auroc"].std(ddof=0)),
            "nested_raw_top1_auprc_mean": float(raw_folds_df["top1_outer_auprc"].mean()),
            "nested_raw_top1_selected_layers": raw_top1_layers,
            f"nested_raw_top{top_k}_auroc_mean": float(raw_folds_df[f"top{top_k}_outer_auroc"].mean()),
            f"nested_raw_top{top_k}_auroc_std": float(raw_folds_df[f"top{top_k}_outer_auroc"].std(ddof=0)),
            f"nested_raw_top{top_k}_auprc_mean": float(raw_folds_df[f"top{top_k}_outer_auprc"].mean()),
            "best_fixed_raw_layer": int(best_raw_row["layer"]),
            "best_fixed_raw_auroc_mean": float(best_raw_row["outer_auroc_mean"]),
            "best_fixed_raw_auprc_mean": float(best_raw_row["outer_auprc_mean"]),
        })

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[done] {dataset:15s} | conf={best_conf:.3f} | "
        f"nested_top1={summary['nested_top1_auroc_mean']:.4f}±{summary['nested_top1_auroc_std']:.4f} "
        f"| nested_top{top_k}={summary[f'nested_top{top_k}_auroc_mean']:.4f}±{summary[f'nested_top{top_k}_auroc_std']:.4f} "
        f"| best_fixed(L{best_fixed_L})={summary['best_fixed_single_auroc_mean']:.4f} "
        f"| fold_cos@L{best_fixed_L}={best_fixed_fold_cos['mean']:.3f} "
        f"| max_diff={worst_logit_diff:.2e} (ok={all_verified})",
        flush=True,
    )
    if also_raw and "nested_raw_top1_auroc_mean" in summary:
        print(
            f"       raw_top1={summary['nested_raw_top1_auroc_mean']:.4f}±{summary['nested_raw_top1_auroc_std']:.4f} "
            f"| raw_top{top_k}={summary[f'nested_raw_top{top_k}_auroc_mean']:.4f}±{summary[f'nested_raw_top{top_k}_auroc_std']:.4f}",
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# Cross-dataset direction stability & transfer analysis
# ---------------------------------------------------------------------------

def compute_cross_dataset_stability(
    model_name: str,
    datasets: list[str],
    features_root: Path,
    analysis_root: Path,
    position: str = "pre",
) -> dict[str, Any]:
    """
    Compute cross-dataset cosine similarity of recovered per-layer full-fit directions
    for every layer L, plus cross-dataset zero-shot linear transfer AUROC.
    """
    analysis_root = Path(analysis_root)
    features_root = Path(features_root)
    avail = []
    w_by_ds: dict[str, np.ndarray] = {}
    b_by_ds: dict[str, np.ndarray] = {}
    layer_indices_ref: np.ndarray | None = None

    for ds in datasets:
        p = analysis_root / ds / "artifacts" / "per_layer_directions.safetensors"
        if not p.exists():
            continue
        with safe_open(str(p), framework="numpy") as f:
            li = f.get_tensor("layer_indices")
            w_full = f.get_tensor("w_full").astype(np.float64)  # (n_cand, D)
            b_full = f.get_tensor("b_full").astype(np.float64)
        if layer_indices_ref is None:
            layer_indices_ref = li
        else:
            assert np.array_equal(layer_indices_ref, li), f"Layer index mismatch for {ds}"
        avail.append(ds)
        w_by_ds[ds] = w_full
        b_by_ds[ds] = b_full

    if len(avail) < 2 or layer_indices_ref is None:
        return {"datasets": avail, "note": "Need >= 2 datasets for cross-dataset stability"}

    n_ds = len(avail)
    n_cand = len(layer_indices_ref)

    # Layer-wise pairwise cosine matrices (n_cand, n_ds, n_ds)
    cos_tensor = np.zeros((n_cand, n_ds, n_ds), dtype=np.float64)
    layer_summary_rows = []
    iu = np.triu_indices(n_ds, k=1)

    for idx_pos, L in enumerate(layer_indices_ref):
        V = np.stack([unit_normalize(w_by_ds[ds][idx_pos]) for ds in avail], axis=0)  # (n_ds, D)
        M = V @ V.T
        cos_tensor[idx_pos] = M
        off = M[iu]
        layer_summary_rows.append({
            "layer": int(L),
            "cross_ds_cos_mean": float(np.mean(off)),
            "cross_ds_cos_std": float(np.std(off)),
            "cross_ds_cos_min": float(np.min(off)),
            "cross_ds_cos_max": float(np.max(off)),
            "cross_ds_abs_cos_mean": float(np.mean(np.abs(off))),
        })

    cross_layer_df = pd.DataFrame(layer_summary_rows)
    cross_layer_df.to_csv(analysis_root / "cross_dataset_cosine_by_layer.csv", index=False)

    # Pairwise dataset summary averaged over all layers, middle-late layers, and best shared layer
    # Also find the layer maximizing mean cross-dataset cosine AND the layer maximizing mean outer AUROC
    per_ds_dfs = [pd.read_csv(analysis_root / ds / "per_layer_outer_cv_and_stability.csv") for ds in avail]
    merged_auroc = pd.concat(per_ds_dfs, ignore_index=True).groupby("layer")["outer_auroc_mean"].mean()
    best_avg_auroc_layer = int(merged_auroc.idxmax())
    best_cross_cos_layer = int(cross_layer_df.sort_values("cross_ds_cos_mean", ascending=False).iloc[0]["layer"])

    # Also compute mean outer AUROC excluding EventHallusion if EH is saturated
    non_eh = [d for d in per_ds_dfs if d["dataset"].iloc[0] != "EventHallusion"]
    if non_eh:
        merged_non_eh = pd.concat(non_eh, ignore_index=True).groupby("layer")["outer_auroc_mean"].mean()
        best_non_eh_auroc_layer = int(merged_non_eh.idxmax())
    else:
        best_non_eh_auroc_layer = best_avg_auroc_layer

    layer_to_pos = {int(L): i for i, L in enumerate(layer_indices_ref)}

    # Save 5x5 cosine matrices for key layers & mean across layers
    key_matrices: dict[str, pd.DataFrame] = {
        "mean_all_layers": pd.DataFrame(cos_tensor.mean(axis=0), index=avail, columns=avail),
        f"layer_{best_avg_auroc_layer}_best_mean_auroc": pd.DataFrame(
            cos_tensor[layer_to_pos[best_avg_auroc_layer]], index=avail, columns=avail
        ),
        f"layer_{best_non_eh_auroc_layer}_best_non_eh_auroc": pd.DataFrame(
            cos_tensor[layer_to_pos[best_non_eh_auroc_layer]], index=avail, columns=avail
        ),
        f"layer_{best_cross_cos_layer}_max_cross_cos": pd.DataFrame(
            cos_tensor[layer_to_pos[best_cross_cos_layer]], index=avail, columns=avail
        ),
    }
    for name, df_m in key_matrices.items():
        df_m.to_csv(analysis_root / f"cross_dataset_cos_matrix_{name}.csv")

    # Zero-shot cross-dataset linear transfer AUROC at key layers (fast: single dot product per pair!)
    key_layers_transfer = sorted(set([best_avg_auroc_layer, best_non_eh_auroc_layer, best_cross_cos_layer]))
    transfer_matrices: dict[str, dict[str, Any]] = {}
    cached_eval: dict[str, tuple[np.ndarray, dict[int, np.ndarray]]] = {}
    for ds in avail:
        d = load_cached_dataset(features_root / ds / "features", position=position)
        cached_eval[ds] = (d["y"], {L: d["hs"][:, L, :].astype(np.float64) for L in key_layers_transfer})

    for L in key_layers_transfer:
        pos = layer_to_pos[L]
        mat = np.zeros((n_ds, n_ds), dtype=np.float64)
        for i, src in enumerate(avail):
            w_src = w_by_ds[src][pos]
            b_src = b_by_ds[src][pos]
            for j, tgt in enumerate(avail):
                y_tgt, X_dict = cached_eval[tgt]
                scores = X_dict[L] @ w_src + b_src
                mat[i, j] = safe_auroc(y_tgt, scores)
        df_t = pd.DataFrame(mat, index=avail, columns=avail)
        df_t.to_csv(analysis_root / f"cross_dataset_transfer_auroc_layer_{L}.csv")
        off_diag = mat[~np.eye(n_ds, dtype=bool)]
        transfer_matrices[str(L)] = {
            "matrix": df_t.to_dict(),
            "off_diag_mean": float(np.mean(off_diag)),
            "off_diag_min": float(np.min(off_diag)),
            "off_diag_max": float(np.max(off_diag)),
        }

    # Save full cosine tensor
    save_file(
        {"layer_indices": layer_indices_ref, "cross_ds_cosine": cos_tensor},
        str(analysis_root / "cross_dataset_cosine_tensor.safetensors"),
    )

    out = {
        "model": model_name,
        "position": position,
        "datasets": avail,
        "best_mean_auroc_layer": best_avg_auroc_layer,
        "best_non_eh_auroc_layer": best_non_eh_auroc_layer,
        "best_cross_cos_layer": best_cross_cos_layer,
        "mean_all_layers_offdiag_cos": float(cos_tensor.mean(axis=0)[iu].mean()),
        "best_mean_auroc_layer_offdiag_cos": float(cos_tensor[layer_to_pos[best_avg_auroc_layer]][iu].mean()),
        "best_non_eh_auroc_layer_offdiag_cos": float(cos_tensor[layer_to_pos[best_non_eh_auroc_layer]][iu].mean()),
        "best_cross_cos_layer_offdiag_cos": float(cos_tensor[layer_to_pos[best_cross_cos_layer]][iu].mean()),
        "transfer_auroc": transfer_matrices,
    }
    with open(analysis_root / "cross_dataset_stability.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out
