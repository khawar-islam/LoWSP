#!/usr/bin/env python3
"""
Architecture-agnostic Weight-Space Programming (WSP) toolkit.

Everything Astra may touch is routed through `WSPToolkit`:
  1. Numerical tensor inspection  : list/stats/slice/get_weight/write-alignment (hard-enforced allowlist)
  2. Reversible weight editing    : EditSession (snapshot-on-first-touch, sha256 audit, exact restore, rounding report)
  3. Module activation capture    : residual stream / attention output / MLP & MoE writers at the last prompt token
  4. Behavioural evaluation       : budgeted (<= max_calls, persisted) greedy-generation scoring on discovery / dev ONLY

The eval partition is NOT reachable through this API (only through `final_eval_private` / `harness_eval`, used by the experimenter).
"""
from __future__ import annotations

import hashlib
import inspect
import json
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

WSP = ROOT / "hallu_probe" / "wsp"
PART = WSP / "partitions"
STATE = WSP / "state"
CFG_PATH = ROOT / "hallu_probe" / "full_results" / "llava15_7b" / "config.yaml"
ALLOWED_PARAM = re.compile(
    r"layers\.(\d+)\.(?:(self_attn\.o_proj|linear_attn\.out_proj|attn\.o_proj|self_attn\.out_proj|mlp\.down_proj|mlp\.shared_expert\.down_proj|mlp\.shared_experts\.down_proj|mlp\.c_proj|mlp\.w2)\.weight|mlp\.experts\.down_proj)$"
)
CRITERIA_PATH = WSP / "astra" / "acceptance_criteria.json"


def sha256_tensor(t: torch.Tensor) -> str:
    b = t.detach().contiguous()
    return hashlib.sha256(b.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def _find_layers(model) -> tuple[str, torch.nn.ModuleList]:
    for name, mod in model.named_modules():
        if (
            isinstance(mod, torch.nn.ModuleList)
            and len(mod) > 8
            and any(hasattr(mod[0], a) for a in ("self_attn", "linear_attn", "attn", "attention"))
            and hasattr(mod[0], "mlp")
        ):
            low = name.lower()
            if "vision" in low or "visual" in low or "mtp" in low:
                continue
            return name, mod
    raise RuntimeError("decoder layer list not found")


def _extract_token_pos(tensor: torch.Tensor, pos: int) -> torch.Tensor:
    if tensor.ndim == 3:
        return tensor[0, pos]
    if tensor.ndim == 2:
        return tensor[pos]
    raise RuntimeError(f"Expected 2D or 3D activation tensor, got shape {tuple(tensor.shape)}")


# ----------------------------------------------------------------------------------------------
class EditSession:
    """Reversible low-level weight edits with exact restoration guarantees and optional hard allowlist."""

    def __init__(
        self,
        model,
        layers_prefix: str,
        max_rel_delta: float = 0.25,
        allowed_params: Iterable[str] | None = None,
    ):
        self.model, self.prefix = model, layers_prefix
        self.params = dict(model.named_parameters())
        self.orig: dict[str, torch.Tensor] = {}
        self.orig_sha: dict[str, str] = {}
        self.log: list[dict] = []
        self.max_rel_delta = max_rel_delta
        self.max_edited_matrices: int | None = None
        self.allowed = ALLOWED_PARAM
        self.allowed_set: frozenset[str] | None = frozenset(allowed_params) if allowed_params is not None else None

    def set_allowlist(self, allowed_params: Iterable[str] | None) -> None:
        self.allowed_set = frozenset(allowed_params) if allowed_params is not None else None

    def _check(self, name: str):
        if name not in self.params:
            raise KeyError(f"unknown parameter {name}")
        if self.allowed_set is not None:
            if name not in self.allowed_set:
                raise PermissionError(
                    f"{name} is outside the hard parameter allowlist ({len(self.allowed_set)} permitted matrices)"
                )
        elif not self.allowed.search(name):
            raise PermissionError(
                f"{name} is not editable (allowed: language-model decoder-layer attention/token-mixer output / MLP & MoE down projections)"
            )

    def _modified_names(self) -> set[str]:
        return {n for n in self.orig if sha256_tensor(self.params[n]) != self.orig_sha[n]}

    def _ensure_capacity(self, name: str) -> None:
        cap = self.max_edited_matrices
        if cap is None:
            return
        modified = self._modified_names()
        if name not in modified and len(modified) >= int(cap):
            raise PermissionError(
                f"editing {name} would exceed the hard capacity of {cap} edited matrices "
                f"(currently edited: {sorted(modified)})"
            )

    def _touch(self, name: str):
        if name not in self.orig:
            p = self.params[name]
            self.orig[name] = p.detach().cpu().clone()
            self.orig_sha[name] = sha256_tensor(p)

    @torch.no_grad()
    def add_delta(self, name: str, delta: torch.Tensor, note: str = "") -> dict:
        """W <- cast_dtype(W_fp32 + delta). Supports 2D (out, in) and 3D (E, out, in) parameters."""
        self._check(name)
        self._ensure_capacity(name)
        self._touch(name)
        p = self.params[name]
        d = delta.to(device=p.device, dtype=torch.float32)
        if d.shape != p.shape:
            raise ValueError(f"delta shape {tuple(d.shape)} != param {tuple(p.shape)}")
        if not torch.isfinite(d).all():
            raise ValueError("delta contains NaN/Inf")

        intended_fro = float(d.norm())
        before_norm = float(p.float().norm())
        w0 = self.orig[name].to(p.device, dtype=torch.float32)
        w0_norm = float(w0.norm())

        new = p.float()
        new.add_(d)
        del d

        cum_diff = new - w0
        rel_total = float(cum_diff.norm() / max(w0_norm, 1e-30))
        del w0, cum_diff
        if rel_total > self.max_rel_delta:
            del new
            raise ValueError(f"cumulative relative change {rel_total:.4f} exceeds budget {self.max_rel_delta}")

        before = p.detach().clone()
        p.copy_(new.to(p.dtype))
        del new

        diff = p.float()
        diff.sub_(before.float())
        nz = diff != 0
        n_changed = int(nz.sum())
        realised_fro = float(diff.norm())

        summarise = lambda ix: ix if len(ix) <= 64 else {"count": len(ix), "min": ix[0], "max": ix[-1]}  # noqa: E731
        experts_changed = None
        if p.ndim == 2:
            rows = torch.nonzero(nz.any(1)).flatten().cpu().tolist()
            cols = torch.nonzero(nz.any(0)).flatten().cpu().tolist()
        elif p.ndim == 3:
            experts_changed = summarise(torch.nonzero(nz.any(dim=(1, 2))).flatten().cpu().tolist())
            rows = torch.nonzero(nz.any(dim=(0, 2))).flatten().cpu().tolist()
            cols = torch.nonzero(nz.any(dim=(0, 1))).flatten().cpu().tolist()
        else:
            rows, cols = [], []

        k = min(8, n_changed)
        samples = []
        if k:
            _, topi = torch.topk(diff.abs().flatten(), k)
            if p.ndim == 2:
                ncol = p.shape[1]
                for i in topi.cpu().tolist():
                    r_, c_ = divmod(i, ncol)
                    samples.append({"row": r_, "col": c_, "orig": float(before[r_, c_]), "new": float(p[r_, c_])})
            elif p.ndim == 3:
                nrow, ncol = p.shape[1], p.shape[2]
                stride = nrow * ncol
                for i in topi.cpu().tolist():
                    e_, rem = divmod(i, stride)
                    r_, c_ = divmod(rem, ncol)
                    samples.append({"expert": e_, "row": r_, "col": c_, "orig": float(before[e_, r_, c_]), "new": float(p[e_, r_, c_])})

        del before, diff, nz
        total_params = sum(q.numel() for q in self.params.values())
        rec = {
            "param": name,
            "note": note,
            "intended_fro": intended_fro,
            "realised_fro": realised_fro,
            "rounding_loss_frac": float(1 - realised_fro / max(intended_fro, 1e-30)),
            "rel_change_this_op": float(realised_fro / max(before_norm, 1e-30)),
            "cumulative_rel_change": rel_total,
            "n_entries_changed": n_changed,
            "frac_of_tensor_changed": n_changed / p.numel(),
            "frac_of_model_params_changed": n_changed / total_params,
            "rows_changed": summarise(rows),
            "cols_changed": summarise(cols),
            "largest_changes_orig_to_new": samples,
            "sha_after": sha256_tensor(p),
            "t": time.time(),
        }
        if experts_changed is not None:
            rec["experts_changed"] = experts_changed
        self.log.append(rec)
        return rec

    def save_patch(self, path) -> dict:
        """Reversible candidate patch: modified tensors + sha256 of the pristine originals they replace."""
        mod = {n: self.params[n].detach().cpu().clone() for n in self.orig if sha256_tensor(self.params[n]) != self.orig_sha[n]}
        torch.save({"tensors": mod, "orig_sha": {n: self.orig_sha[n] for n in mod}, "log": self.log}, path)
        return {
            "path": str(path),
            "tensors": list(mod),
            "bytes": int(sum(t.numel() * t.element_size() for t in mod.values())),
        }

    @torch.no_grad()
    def load_patch(self, path) -> dict:
        """Apply a saved patch on top of PRISTINE weights (hash-checked) - reversible via restore()."""
        blob = torch.load(path, map_location="cpu", weights_only=False)
        for n, t in blob["tensors"].items():
            self._check(n)
            self._ensure_capacity(n)
            self._touch(n)
            if self.orig_sha[n] != blob["orig_sha"][n]:
                raise ValueError(f"{n}: model is not pristine / patch built on different base")
            self.params[n].copy_(t.to(self.params[n].device, self.params[n].dtype))
        return {"applied": list(blob["tensors"])}

    def rank1(self, name: str, u, v, alpha: float = 1.0, note: str = "") -> dict:
        """
        W += alpha * u v^T.
        For 2D (out, in): u in R^out, v in R^in.
        For 3D (E, out, in): supports broadcast u in R^out, v in R^in, OR per-expert (E, out)/(E, in).
        """
        self._check(name)
        p = self.params[name]
        ut = u.detach().to(device=p.device, dtype=torch.float32) if torch.is_tensor(u) else torch.as_tensor(np.asarray(u), dtype=torch.float32, device=p.device)
        vt = v.detach().to(device=p.device, dtype=torch.float32) if torch.is_tensor(v) else torch.as_tensor(np.asarray(v), dtype=torch.float32, device=p.device)
        if p.ndim == 2:
            if ut.shape != (p.shape[0],) or vt.shape != (p.shape[1],):
                raise ValueError(f"2D rank1 expects u={p.shape[0]}, v={p.shape[1]}; got {tuple(ut.shape)}, {tuple(vt.shape)}")
            delta = float(alpha) * torch.outer(ut, vt)
        elif p.ndim == 3:
            E, D_out, D_in = p.shape
            if ut.ndim == 1 and ut.shape[0] == D_out:
                ut_b = ut.view(1, D_out, 1)
            elif ut.ndim == 2 and ut.shape == (E, D_out):
                ut_b = ut.view(E, D_out, 1)
            else:
                raise ValueError(f"3D rank1 invalid u shape {tuple(ut.shape)} for param {tuple(p.shape)}")
            if vt.ndim == 1 and vt.shape[0] == D_in:
                vt_b = vt.view(1, 1, D_in)
            elif vt.ndim == 2 and vt.shape == (E, D_in):
                vt_b = vt.view(E, 1, D_in)
            else:
                raise ValueError(f"3D rank1 invalid v shape {tuple(vt.shape)} for param {tuple(p.shape)}")
            delta = (float(alpha) * ut_b * vt_b).expand(E, D_out, D_in)
        else:
            raise ValueError(f"Unsupported tensor ndim={p.ndim} for rank1")
        return self.add_delta(name, delta, note or f"rank1 alpha={alpha}")

    def scale_rows(self, name: str, rows: Iterable[int], factor: float, note: str = "") -> dict:
        self._check(name)
        p = self.params[name]
        d = torch.zeros_like(p, dtype=torch.float32)
        idx = torch.as_tensor(list(rows), device=p.device, dtype=torch.long)
        if p.ndim == 2:
            d[idx] = p.float()[idx] * (float(factor) - 1.0)
        elif p.ndim == 3:
            d[:, idx, :] = p.float()[:, idx, :] * (float(factor) - 1.0)
        else:
            raise ValueError(f"Unsupported tensor ndim={p.ndim} for scale_rows")
        return self.add_delta(name, d, note or f"scale_rows x{factor}")

    @torch.no_grad()
    def restore(self) -> dict:
        for name, w in self.orig.items():
            self.params[name].copy_(w.to(self.params[name].device))
        self.log.append({"event": "restore", "n_params": len(self.orig), "t": time.time()})
        return self.verify()

    def verify(self) -> dict:
        """Bit-exact comparison (sha256) of every touched tensor against its pristine snapshot hash."""
        bad = [n for n in self.orig if sha256_tensor(self.params[n]) != self.orig_sha[n]]
        return {"touched": len(self.orig), "mismatching": bad, "is_pristine": len(bad) == 0}

    def is_edited(self) -> bool:
        return not self.verify()["is_pristine"]

    def summary(self) -> list[dict]:
        out = []
        for n in self.orig:
            p = self.params[n]
            w0 = self.orig[n].to(p.device, torch.float32)
            out.append({
                "param": n,
                "rel_change": float((p.float() - w0).norm() / max(w0.norm(), 1e-30)),
                "pristine": sha256_tensor(p) == self.orig_sha[n],
            })
        return out


# ----------------------------------------------------------------------------------------------
class WSPToolkit:
    def __init__(
        self,
        max_eval_calls: int = 10,
        state_name: str = "default",
        load_model: bool = True,
        device_map: str = "auto",
        adapter=None,
        partitions_dir: Path | None = None,
        state_dir: Path | None = None,
        criteria_path: Path | None = None,
        features_root: Path | None = None,
        allowed_params: Iterable[str] | None = None,
        pristine_cache_dir: Path | None = None,
        max_input_cache: int | None = None,
        anonymize_discovery: bool = False,
        include_per_dataset_metrics: bool = True,
    ):
        from hallu_probe.data_vidhalluc import load_yaml_config

        self.part_dir = Path(partitions_dir) if partitions_dir is not None else PART
        self.state_dir = Path(state_dir) if state_dir is not None else STATE
        self.criteria_path = Path(criteria_path) if criteria_path is not None else CRITERIA_PATH
        self.features_root = Path(features_root) if features_root is not None else (ROOT / "hallu_probe" / "full_results" / "llava15_7b")
        self.pristine_cache_dir = Path(pristine_cache_dir) if pristine_cache_dir is not None else None
        self.anonymize_discovery = bool(anonymize_discovery)
        self.include_per_dataset_metrics = bool(include_per_dataset_metrics)

        self.adapter = adapter
        if self.adapter is not None:
            self.cfg = dict(self.adapter.cfg)
        else:
            self.cfg = load_yaml_config(CFG_PATH)

        self.man = json.load(open(self.part_dir / "partitions.json"))
        self.ids = {k: self.man[k]["ids"] for k in ("discovery", "dev")}
        self._eval_ids = self.man["eval"]["ids"] if "eval" in self.man else []

        # Deterministic anonymized discovery mapping (for WSP v2)
        self._pub_to_priv: dict[str, str] = {}
        self._priv_to_pub: dict[str, str] = {}
        self._pub_ids: list[str] = []
        if self.anonymize_discovery:
            rng = np.random.default_rng(20261204)
            shuffled = list(self.ids["discovery"])
            rng.shuffle(shuffled)
            for idx, priv in enumerate(shuffled):
                pub = f"cal_{idx:03d}"
                self._pub_ids.append(pub)
                self._pub_to_priv[pub] = priv
                self._priv_to_pub[priv] = pub

        self.max_eval_calls = max_eval_calls
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.state_dir / f"{state_name}_calls.json"
        if not self.state_path.exists():
            self.state_path.write_text(json.dumps({"calls_used": 0, "history": []}))

        self.bundle = None
        self.model = None
        self.layers_name = ""
        self.layers = None
        self.n_layers = 0
        self.hidden_size = 4096
        self.edit: EditSession | None = None
        self.allowed_params_list: list[str] | None = list(allowed_params) if allowed_params is not None else None
        self.allowed_set: frozenset[str] | None = frozenset(self.allowed_params_list) if self.allowed_params_list is not None else None
        self._inputs: OrderedDict[str, dict] = OrderedDict()
        self.max_input_cache = max_input_cache
        self._samples = None
        self._uni_df = None
        self._pristine_capture_blob = None
        self._pristine_stats_blob = None
        self._supports_logits_to_keep: bool | None = None

        if load_model:
            self._load_model(device_map)
        elif self.adapter is not None:
            self.layers_name = self.adapter.layers_name
            self.n_layers = self.adapter.n_layers
            self.hidden_size = self.adapter.hidden_size
            if self.allowed_set is None:
                self.allowed_params_list = list(self.adapter.eligible_params)
                self.allowed_set = frozenset(self.allowed_params_list)

    # ------------------------------------------------------------ model / data
    def _load_model(self, device_map="auto"):
        if self.adapter is not None:
            if self.adapter.bundle is None:
                self.adapter.load()
            self.bundle = self.adapter.bundle
            self.model = self.bundle["model"]
            self.layers_name = self.adapter.layers_name
            self.layers = self.adapter.layers
            self.n_layers = self.adapter.n_layers
            self.hidden_size = self.adapter.hidden_size
            if self.max_input_cache is None:
                if self.adapter.family in ("qwen3_5_moe", "qwen3_5"):
                    self.max_input_cache = 24
                elif self.adapter.family in ("wemm_video", "videochat3"):
                    self.max_input_cache = 64
                elif self.adapter.family == "qwen2_5_vl":
                    self.max_input_cache = 144
                else:
                    self.max_input_cache = 300
            if self.allowed_set is None:
                self.allowed_params_list = list(self.adapter.eligible_params)
                self.allowed_set = frozenset(self.allowed_params_list)
            self.edit = EditSession(self.model, self.layers_name, allowed_params=self.allowed_set)
        else:
            from hallu_probe.full_results.llava15_7b.extract_all import build_model

            self.bundle = build_model(self.cfg)
            self.model = self.bundle["model"]
            self.layers_name, self.layers = _find_layers(self.model)
            self.n_layers = len(self.layers)
            self.hidden_size = int(self.layers[0].self_attn.o_proj.weight.shape[0])
            if self.max_input_cache is None:
                self.max_input_cache = 300
            self.edit = EditSession(self.model, self.layers_name, allowed_params=self.allowed_set)
        self.device = next(self.model.parameters()).device
        try:
            self._supports_logits_to_keep = "logits_to_keep" in inspect.signature(self.model.forward).parameters
        except Exception:
            self._supports_logits_to_keep = False

    def _forward_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {"use_cache": False, "return_dict": True}
        if self._supports_logits_to_keep:
            kw["logits_to_keep"] = 1
        return kw

    def set_allowed_params(self, allowed_params: Iterable[str] | None) -> None:
        self.allowed_params_list = list(allowed_params) if allowed_params is not None else None
        self.allowed_set = frozenset(self.allowed_params_list) if self.allowed_params_list is not None else None
        if self.edit is not None:
            self.edit.set_allowlist(self.allowed_set)

    def _universe_df(self):
        import pandas as pd

        if self._uni_df is None:
            self._uni_df = pd.read_csv(self.part_dir / "universe.csv").set_index("question_id")
        return self._uni_df

    def samples(self) -> dict[str, dict]:
        """question_id -> sample dict (prompt, video_path, gt, ...) for partitions (private cache)."""
        if self._samples is None:
            import pickle

            cache = self.state_dir / "_samples_private.pkl"
            if cache.exists():
                self._samples = pickle.load(open(cache, "rb"))
            else:
                from hallu_probe.full_results.qwen25vl32.datasets import build_dataset

                want = set(self.ids["discovery"]) | set(self.ids["dev"]) | set(self._eval_ids)
                out = {}
                for ds in ("VidHalluc", "VideoHallucer", "EventHallusion", "ELV-Halluc"):
                    try:
                        for s in build_dataset(ds, self.cfg):
                            if s["question_id"] in want:
                                out[s["question_id"]] = s
                    except Exception:
                        pass
                missing = want - set(out)
                if missing:
                    cfg_all = dict(self.cfg)
                    cfg_all["ach_target_questions"] = 999999
                    for ds in ("VidHalluc", "VideoHallucer", "EventHallusion", "ELV-Halluc"):
                        try:
                            for s in build_dataset(ds, cfg_all):
                                if s["question_id"] in missing:
                                    out[s["question_id"]] = s
                        except Exception:
                            pass
                    missing = want - set(out)
                assert not missing, f"{len(missing)} partition ids not rebuilt: {sorted(missing)[:5]}"
                pickle.dump(out, open(cache, "wb"))
                self._samples = out
        return self._samples

    def _resolve_discovery_qids(self, qids: Iterable[str], allow_internal_private: bool = False) -> list[str]:
        qlist = list(qids)
        if self.anonymize_discovery and not allow_internal_private:
            bad = [q for q in qlist if q not in self._pub_to_priv]
            if bad:
                raise PermissionError(
                    f"discovery query restricted to anonymized calibration IDs (cal_000..); unknown/forbidden IDs: {bad[:3]}"
                )
            return [self._pub_to_priv[q] for q in qlist]
        disc_set = set(self.ids["discovery"])
        resolved = []
        for q in qlist:
            if q in self._pub_to_priv:
                resolved.append(self._pub_to_priv[q])
            elif q in disc_set:
                resolved.append(q)
            else:
                raise PermissionError("query restricted to discovery (calibration) samples")
        return resolved

    def calibration_examples(self, private: bool = False) -> list[dict]:
        """What Astra is allowed to see per discovery sample (anonymized if anonymize_discovery=True)."""
        uni = self._universe_df()
        S = self.samples()
        rows = []
        ordered_ids = self._pub_ids if (self.anonymize_discovery and not private) else self.ids["discovery"]
        for q in ordered_ids:
            priv_q = self._pub_to_priv[q] if (self.anonymize_discovery and not private) else q
            s = S[priv_q]
            if self.anonymize_discovery and not private:
                rows.append({
                    "question_id": q,
                    "prompt": s["prompt"],
                    "gt": uni.loc[priv_q, "g"],
                    "baseline_pred": uni.loc[priv_q, "p"],
                    "baseline_outcome": uni.loc[priv_q, "outcome"],
                })
            else:
                rows.append({
                    "question_id": priv_q,
                    "dataset": s["dataset"],
                    "subtask": s["subtask"],
                    "prompt": s["prompt"],
                    "gt": uni.loc[priv_q, "g"],
                    "baseline_pred": uni.loc[priv_q, "p"],
                    "baseline_outcome": uni.loc[priv_q, "outcome"],
                    "video_id": str(s["video_id"]),
                })
        return rows

    def calibration_examples_cached(self, private: bool = False) -> list[dict]:
        """Calibration examples incl. cached baseline confidence info from extraction run."""
        import pandas as pd

        cache_attr = "_calib_cache_private" if private else "_calib_cache"
        if getattr(self, cache_attr, None) is None:
            uni = self._universe_df()
            ds_needed = sorted(set(uni.loc[self.ids["discovery"], "dataset"].astype(str)))
            frames = []
            for ds in ds_needed:
                mp = self.features_root / ds / "features" / "metadata.csv"
                if mp.exists():
                    frames.append(pd.read_csv(mp))
            meta = pd.concat(frames, ignore_index=True).set_index("question_id") if frames else pd.DataFrame()
            rows = self.calibration_examples(private=private)
            for r in rows:
                priv_q = self._pub_to_priv[r["question_id"]] if (self.anonymize_discovery and not private) else r["question_id"]
                m = meta.loc[priv_q]
                r.update({
                    "baseline_chosen_prob": float(m["chosen_prob"]),
                    "baseline_entropy": float(m["entropy"]),
                    "baseline_margin": float(m["margin"]),
                    "baseline_answer_text": str(m["prediction"]),
                })
            setattr(self, cache_attr, rows)
        return getattr(self, cache_attr)

    def _get_inputs(self, qid: str) -> dict:
        if qid in self._inputs:
            self._inputs.move_to_end(qid)
        else:
            s = self.samples()[qid]
            if self.adapter is not None:
                cpu_inp = self.adapter.prepare_sample_inputs(s)
            else:
                from hallu_probe.frames import cache_frame_paths
                from hallu_probe.full_results.llava15_7b.extract_all import prepare_inputs

                paths, _ = cache_frame_paths(s["video_path"], int(self.cfg["n_frames"]))
                inp, _, _ = prepare_inputs(self.bundle, paths, s["prompt"])
                cpu_inp = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in inp.items()}
            self._inputs[qid] = cpu_inp
            if self.max_input_cache and len(self._inputs) > self.max_input_cache:
                # For small input caches (e.g. Qwen3.5 on 61 GiB host RAM), simple LRU eviction prevents host RAM blowup
                if self.max_input_cache >= len(self.ids["discovery"]) + 16:
                    disc_set = set(self.ids["discovery"])
                    for k in list(self._inputs.keys()):
                        if k not in disc_set:
                            self._inputs.pop(k)
                            break
                    else:
                        self._inputs.popitem(last=False)
                else:
                    self._inputs.popitem(last=False)
        return {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in self._inputs[qid].items()}

    # ------------------------------------------------------------ 1. numerical tensor inspection
    def _is_inspectable(self, name: str) -> bool:
        if name not in self.edit.params:
            return False
        if self.allowed_set is not None:
            return name in self.allowed_set
        return bool(ALLOWED_PARAM.search(name))

    def _check_inspect(self, name: str) -> None:
        if name not in self.edit.params:
            raise KeyError(f"unknown parameter {name}")
        if not self._is_inspectable(name):
            raise PermissionError(f"{name} is outside the hard parameter allowlist")

    def list_params(self, layer: int | None = None, pattern: str | None = None) -> list[dict]:
        out = []
        for n, p in self.model.named_parameters():
            if not self._is_inspectable(n):
                continue
            m = re.search(r"layers\.(\d+)\.", n)
            if layer is not None and (not m or int(m.group(1)) != layer):
                continue
            if pattern and not re.search(pattern, n):
                continue
            out.append({"param": n, "shape": list(p.shape), "dtype": str(p.dtype).replace("torch.", "")})
        return out

    def stats(self, name: str, svd_k: int = 8) -> dict:
        self._check_inspect(name)
        p = self.edit.params[name].detach().float()
        q_idx = max(1, p.numel() // 1_000_000)
        s = {
            "param": name,
            "shape": list(p.shape),
            "dtype": str(self.edit.params[name].dtype),
            "fro": float(p.norm()),
            "mean": float(p.mean()),
            "std": float(p.std()),
            "absmax": float(p.abs().max()),
            "quantiles_abs": {q: float(torch.quantile(p.abs().flatten()[::q_idx], q)) for q in (0.5, 0.9, 0.99, 0.999)},
        }
        if p.ndim == 2:
            rn = p.norm(dim=1)
            cn = p.norm(dim=0)
            s["row_norm"] = {"mean": float(rn.mean()), "max": float(rn.max()), "argmax": int(rn.argmax())}
            s["col_norm"] = {"mean": float(cn.mean()), "max": float(cn.max()), "argmax": int(cn.argmax())}
            if svd_k:
                sv = torch.linalg.svdvals(p)[:svd_k]
                s["top_singular_values"] = [float(x) for x in sv]
        elif p.ndim == 3:
            en = p.norm(dim=(1, 2))
            rn = p.norm(dim=(0, 2))
            cn = p.norm(dim=(0, 1))
            s["expert_norm"] = {"mean": float(en.mean()), "min": float(en.min()), "max": float(en.max()), "argmax": int(en.argmax())}
            s["row_norm"] = {"mean": float(rn.mean()), "max": float(rn.max()), "argmax": int(rn.argmax())}
            s["col_norm"] = {"mean": float(cn.mean()), "max": float(cn.max()), "argmax": int(cn.argmax())}
            if svd_k:
                sv_mean = torch.linalg.svdvals(p.mean(dim=0))[:svd_k]
                s["top_singular_values_mean_expert"] = [float(x) for x in sv_mean]
        del p
        return s

    def slice(self, name: str, r0: int, r1: int, c0: int, c1: int, e0: int | None = None, e1: int | None = None):
        self._check_inspect(name)
        p = self.edit.params[name].detach()
        if p.ndim == 2:
            if (r1 - r0) * (c1 - c0) > 4096:
                raise ValueError("slice too large (max 4096 entries)")
            return p[r0:r1, c0:c1].float().cpu().tolist()
        if p.ndim == 3:
            e0 = 0 if e0 is None else int(e0)
            e1 = e0 + 1 if e1 is None else int(e1)
            if (e1 - e0) * (r1 - r0) * (c1 - c0) > 4096:
                raise ValueError("3D slice too large (max 4096 entries)")
            return p[e0:e1, r0:r1, c0:c1].float().cpu().tolist()
        raise ValueError(f"Unsupported ndim={p.ndim} for slice")

    def write_alignment(self, direction, layers: Iterable[int] | None = None, topk: int = 5) -> list[dict]:
        """How strongly each permitted residual-writing matrix writes along a unit residual direction."""
        d = direction.detach().to(device=self.device, dtype=torch.float32) if torch.is_tensor(direction) else torch.as_tensor(np.asarray(direction), dtype=torch.float32, device=self.device)
        d = d / d.norm()
        rows = []
        target_layers = set(int(x) for x in layers) if layers is not None else None
        for item in self.list_params():
            pname = item["param"]
            m = re.search(r"layers\.(\d+)\.(.+?)(?:\.weight)?$", pname)
            if not m:
                continue
            l, mod_attr = int(m.group(1)), m.group(2)
            if target_layers is not None and l not in target_layers:
                continue
            W = self.edit.params[pname].detach().float()
            wnorm = float(W.norm())
            if W.ndim == 2:
                g = W.T @ d
                gnorm = float(g.norm())
                rows.append({
                    "layer": l,
                    "module": mod_attr,
                    "param": pname,
                    "frac_fro_along_d": float(gnorm / max(wnorm, 1e-30)),
                    "gain_norm": gnorm,
                    "top_in_idx": torch.topk(g.abs(), min(topk, g.numel())).indices.cpu().tolist(),
                })
                del g
            elif W.ndim == 3:
                G = torch.einsum("eoi,o->ei", W, d)  # (E, D_in)
                gnorm = float(G.norm())
                exp_gain = G.norm(dim=1)
                in_gain = G.norm(dim=0)
                rows.append({
                    "layer": l,
                    "module": mod_attr,
                    "param": pname,
                    "frac_fro_along_d": float(gnorm / max(wnorm, 1e-30)),
                    "gain_norm": gnorm,
                    "top_in_idx": torch.topk(in_gain, min(topk, in_gain.numel())).indices.cpu().tolist(),
                    "top_experts": torch.topk(exp_gain, min(topk, exp_gain.numel())).indices.cpu().tolist(),
                })
                del G, exp_gain, in_gain
            del W
        return rows

    # ------------------------------------------------------------ 3. activation capture
    @torch.no_grad()
    def capture(
        self,
        qids: list[str],
        layers: Iterable[int],
        parts=("resid", "attn", "mlp"),
        pos: int = -1,
        allow_internal_private: bool = False,
    ) -> dict[str, np.ndarray]:
        """
        Activations at token `pos` (default last prompt token), discovery samples only.
        Supported parts: 'resid', 'attn', 'mlp', 'shared_mlp' (gated shared expert), 'experts' (routed MoE).
        """
        layers = [int(l) for l in layers]
        parts = tuple(parts)
        priv_qids = self._resolve_discovery_qids(qids, allow_internal_private=allow_internal_private)

        # Fast deterministic path: when weights are PRISTINE and a precomputed discovery capture cache exists, slice it directly
        if pos == -1 and self.pristine_cache_dir is not None and self.edit is not None and not self.edit.is_edited():
            cp = self.pristine_cache_dir / "pristine_discovery_capture.npz"
            if cp.exists():
                if self._pristine_capture_blob is None:
                    self._pristine_capture_blob = np.load(cp)
                blob = self._pristine_capture_blob
                qid_map = {q: i for i, q in enumerate(blob["qids"].tolist())}
                if all(q in qid_map for q in priv_qids) and all(f"{part}_{l}" in blob for l in layers for part in parts):
                    idx = [qid_map[q] for q in priv_qids]
                    return {f"{part}_{l}": blob[f"{part}_{l}"][idx].astype(np.float32) for l in layers for part in parts}

        store: dict[tuple[str, int], list[np.ndarray]] = {}
        hooks = []
        shared_buf: dict[int, dict[str, torch.Tensor]] = {}

        def mk(part: str, l: int):
            def h(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                store.setdefault((part, l), []).append(_extract_token_pos(o, pos).detach().float().cpu().numpy())

            return h

        def mk_shared_down(l: int):
            def h(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                buf = shared_buf.setdefault(l, {})
                buf["down"] = _extract_token_pos(o, pos).detach().float()
                if "gate" in buf:
                    val = F.sigmoid(buf["gate"]) * buf["down"]
                    store.setdefault(("shared_mlp", l), []).append(val.cpu().numpy())
                    shared_buf.pop(l, None)

            return h

        def mk_shared_gate(l: int):
            def h(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                buf = shared_buf.setdefault(l, {})
                buf["gate"] = _extract_token_pos(o, pos).detach().float()
                if "down" in buf:
                    val = F.sigmoid(buf["gate"]) * buf["down"]
                    store.setdefault(("shared_mlp", l), []).append(val.cpu().numpy())
                    shared_buf.pop(l, None)

            return h

        for l in layers:
            if "resid" in parts:
                hooks.append(self.layers[l].register_forward_hook(mk("resid", l)))
            if "attn" in parts:
                attn_mod = self.adapter.attn_module(l) if self.adapter is not None else self.layers[l].self_attn.o_proj
                hooks.append(attn_mod.register_forward_hook(mk("attn", l)))
            if "mlp" in parts:
                mlp_mod = self.adapter.mlp_module(l) if self.adapter is not None else self.layers[l].mlp.down_proj
                hooks.append(mlp_mod.register_forward_hook(mk("mlp", l)))
            if "shared_mlp" in parts:
                sm = self.adapter.shared_mlp_modules(l) if self.adapter is not None else None
                if sm is None:
                    raise RuntimeError(f"Layer {l} has no shared_mlp modules")
                down_mod, gate_mod = sm
                hooks.append(down_mod.register_forward_hook(mk_shared_down(l)))
                hooks.append(gate_mod.register_forward_hook(mk_shared_gate(l)))
            if "experts" in parts:
                exp_mod = self.adapter.experts_module(l) if self.adapter is not None else None
                if exp_mod is None:
                    raise RuntimeError(f"Layer {l} has no routed experts module")
                hooks.append(exp_mod.register_forward_hook(mk("experts", l)))

        fkw = self._forward_kwargs()
        try:
            for q in priv_qids:
                shared_buf.clear()
                inp = self._get_inputs(q)
                self.model(**inp, **fkw)
        finally:
            for h in hooks:
                h.remove()
        return {f"{part}_{l}": np.stack(v) for (part, l), v in store.items()}

    # ------------------------------------------------------------ extra read-only inspection
    def get_weight(self, name: str, dtype: str = "float32") -> torch.Tensor:
        """Detached CLONE of a permitted editable weight."""
        self._check_inspect(name)
        return self.edit.params[name].detach().clone().to(getattr(torch, dtype))

    @torch.no_grad()
    def next_token_stats(self, qids: list[str], allow_internal_private: bool = False) -> list[dict]:
        """Yes/No logits, probabilities, entropy and margin of the first answer token (discovery samples only)."""
        orig_qids = list(qids)
        priv_qids = self._resolve_discovery_qids(orig_qids, allow_internal_private=allow_internal_private)

        if self.pristine_cache_dir is not None and self.edit is not None and not self.edit.is_edited():
            sp = self.pristine_cache_dir / "pristine_discovery_next_token_stats.json"
            if sp.exists():
                if self._pristine_stats_blob is None:
                    self._pristine_stats_blob = {r["question_id"]: r for r in json.loads(sp.read_text())}
                if all(pq in self._pristine_stats_blob for pq in priv_qids):
                    out = []
                    for pub_q, priv_q in zip(orig_qids, priv_qids):
                        rec = dict(self._pristine_stats_blob[priv_q])
                        rec["question_id"] = pub_q if (self.anonymize_discovery and not allow_internal_private) else priv_q
                        out.append(rec)
                    return out

        tok = self.bundle["tokenizer"]
        yes_id = tok.encode("Yes", add_special_tokens=False)[0]
        no_id = tok.encode("No", add_special_tokens=False)[0]
        fkw = self._forward_kwargs()
        out = []
        for pub_q, priv_q in zip(orig_qids, priv_qids):
            lg = self.model(**self._get_inputs(priv_q), **fkw).logits[0, -1].float()
            p = torch.softmax(lg, -1)
            ent = float(-(p * torch.log(p.clamp_min(1e-30))).sum())
            out.append({
                "question_id": pub_q if (self.anonymize_discovery and not allow_internal_private) else priv_q,
                "logit_yes": float(lg[yes_id]),
                "logit_no": float(lg[no_id]),
                "p_yes": float(p[yes_id]),
                "p_no": float(p[no_id]),
                "entropy": ent,
                "argmax_token": tok.decode([int(lg.argmax())]),
            })
        return out

    # ------------------------------------------------------------ 4. behavioural evaluation
    @torch.no_grad()
    def _run_eval(self, qids: list[str], max_new_tokens: int | None = None) -> list[dict]:
        from hallu_probe.full_results.qwen25vl32.datasets import load_score_helpers, score_sample

        helpers = load_score_helpers(self.cfg)
        S = self.samples()
        out = []
        for q in qids:
            s = S[q]
            inp = self._get_inputs(q)
            mnt = int(max_new_tokens or s.get("max_new_tokens") or self.cfg.get("max_new_tokens", 32))
            if self.adapter is not None:
                ans, _ = self.adapter.generate_answer(inp, mnt)
            else:
                from hallu_probe.full_results.llava15_7b.extract_all import generate_answer

                ans, _ = generate_answer(self.bundle, inp, mnt)
            correct, pn = score_sample(s, ans, helpers)
            pn = str(pn).strip().lower().rstrip(".")
            out.append({
                "question_id": q,
                "dataset": s["dataset"],
                "subtask": s.get("subtask"),
                "gt": str(s["gt"]).strip().lower().rstrip("."),
                "pred_text": ans,
                "pred": pn,
                "correct": int(correct),
            })
        return out

    def _baseline_pred(self) -> dict[str, str]:
        u = self._universe_df().reset_index()
        return dict(zip(u["question_id"], u["p"]))

    def metrics(self, rows: list[dict], include_per_dataset: bool | None = None) -> dict:
        if include_per_dataset is None:
            include_per_dataset = self.include_per_dataset_metrics
        base = self._baseline_pred()
        frac = lambda num, den: (num / den) if den else float("nan")  # noqa: E731
        n_no = sum(r["gt"] == "no" for r in rows)
        n_yes = sum(r["gt"] == "yes" for r in rows)
        fa = frac(sum(r["gt"] == "no" and r["pred"] == "yes" for r in rows), n_no)
        tnr = frac(sum(r["gt"] == "no" and r["pred"] == "no" for r in rows), n_no)
        yr = frac(sum(r["gt"] == "yes" and r["pred"] == "yes" for r in rows), n_yes)
        om = frac(sum(r["gt"] == "yes" and r["pred"] == "no" for r in rows), n_yes)
        was_ok = [r for r in rows if base.get(r["question_id"]) == r["gt"]]
        was_bad = [r for r in rows if base.get(r["question_id"]) != r["gt"]]
        m = {
            "false_affirmation_rate": fa,
            "omission_rate": om,
            "yes_recall": yr,
            "true_no_rate": tnr,
            "balanced_accuracy": 0.5 * (tnr + yr),
            "accuracy": frac(sum(r["pred"] == r["gt"] for r in rows), len(rows)),
            "invalid_rate": frac(sum(r["pred"] not in ("yes", "no") for r in rows), len(rows)),
            "pred_no_rate": frac(sum(r["pred"] == "no" for r in rows), len(rows)),
            "pred_yes_rate": frac(sum(r["pred"] == "yes" for r in rows), len(rows)),
            "correct_preservation": frac(sum(r["pred"] == r["gt"] for r in was_ok), len(was_ok)),
            "fix_rate": frac(sum(r["pred"] == r["gt"] for r in was_bad), len(was_bad)),
            "n": len(rows),
            "n_gt_no": n_no,
            "n_gt_yes": n_yes,
        }
        if include_per_dataset:
            for ds in sorted({r["dataset"] for r in rows}):
                sub = [r for r in rows if r["dataset"] == ds]
                nn = sum(r["gt"] == "no" for r in sub)
                ny = sum(r["gt"] == "yes" for r in sub)
                m[f"{ds}_false_affirmation_rate"] = frac(sum(r["gt"] == "no" and r["pred"] == "yes" for r in sub), nn)
                m[f"{ds}_yes_recall"] = frac(sum(r["gt"] == "yes" and r["pred"] == "yes" for r in sub), ny)
        return m

    def criteria(self) -> dict:
        return json.load(open(self.criteria_path))

    def acceptance(self, dev: dict, base_dev: dict) -> dict:
        """Frozen development acceptance test."""
        c = self.criteria()["rules"]
        checks = {
            "false_affirmation_reduced": dev["false_affirmation_rate"] <= base_dev["false_affirmation_rate"] - c["min_fa_reduction"],
            "yes_recall_preserved": dev["yes_recall"] >= base_dev["yes_recall"] - c["max_yes_recall_drop"],
            "invalid_rate_ok": dev["invalid_rate"] <= c["max_invalid_rate"],
            "no_bias_cap": dev["pred_no_rate"] <= c["max_pred_no_rate"],
            "balanced_accuracy_gain": dev["balanced_accuracy"] >= base_dev["balanced_accuracy"] + c["min_balanced_accuracy_gain"],
            "correct_preservation": dev["correct_preservation"] >= c["min_correct_preservation"],
        }
        return {"passed": all(checks.values()), "checks": checks}

    def calls_used(self) -> int:
        return json.load(open(self.state_path))["calls_used"]

    def evaluate(self, partitions=("dev",), note: str = "") -> dict:
        """Budgeted behavioural evaluation of the CURRENT (possibly edited) model. Counts ONE call. Only 'discovery'/'dev'."""
        for p in partitions:
            if p not in ("discovery", "dev"):
                raise PermissionError("only 'discovery' and 'dev' are evaluable through the programming interface")
        st = json.load(open(self.state_path))
        if st["calls_used"] >= self.max_eval_calls:
            raise RuntimeError(f"evaluation budget exhausted ({self.max_eval_calls}/{self.max_eval_calls})")
        st["calls_used"] += 1
        json.dump(st, open(self.state_path, "w"))
        call_no = st["calls_used"]
        t0 = time.time()
        res = {}
        for p in partitions:
            res[p] = self.metrics(self._run_eval(self.ids[p]))
        patch = None
        if getattr(self, "patch_dir", None) is not None and self.edit.is_edited():
            patch = self.edit.save_patch(Path(self.patch_dir) / f"candidate_call{call_no:02d}.pt")
        acc = None
        if "dev" in res and getattr(self, "base_dev", None):
            acc = self.acceptance(res["dev"], self.base_dev)
        rec = {
            "call": call_no,
            "note": note,
            "metrics": res,
            "acceptance_dev": acc,
            "edit_state": self.edit.summary(),
            "edit_log": self.edit.log,
            "patch": patch,
            "elapsed_s": time.time() - t0,
            "t": time.time(),
        }
        st = json.load(open(self.state_path))
        st["history"].append(rec)
        json.dump(st, open(self.state_path, "w"), indent=1)
        out = {k: rec[k] for k in ("call", "metrics", "acceptance_dev", "elapsed_s")}
        out["calls_remaining"] = self.max_eval_calls - call_no
        return out

    def baseline_uncounted(self, partitions=("discovery", "dev")) -> dict:
        """Harness-side baseline on the unedited model (experimenter use; does not consume the programming budget)."""
        assert not self.edit.is_edited(), "model is edited; restore first"
        return {p: self.metrics(self._run_eval(self.ids[p])) for p in partitions}

    def harness_eval(self, partition: str) -> dict:
        """Experimenter-only evaluation of any partition incl. 'eval' (never exposed to Astra)."""
        ids = self._eval_ids if partition == "eval" else self.ids[partition]
        rows = self._run_eval(ids)
        return {"metrics": self.metrics(rows), "rows": rows}

    def final_eval_private(self) -> dict:
        return self.harness_eval("eval")
