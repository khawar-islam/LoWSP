#!/usr/bin/env python3
"""
Architecture-agnostic ModelAdapter for Weight-Space Programming (WSP).

Automatically discovers from a loaded HuggingFace causal-VLM / LLM:
  - Decoder layer ModuleList (excluding vision/visual encoders)
  - Number of decoder blocks, hidden dimension, MLP / MoE intermediate dimensions, dtype
  - Per-block residual-writing projection modules & weight parameter names, including:
      * Homogeneous full-attention + dense MLP (`self_attn.o_proj`, `mlp.down_proj`)
      * Hybrid attention (`linear_attn.out_proj` Gated DeltaNet + `self_attn.o_proj` full attention)
      * Sparse MoE MLP (`mlp.shared_expert.down_proj` [gated] + 3D `mlp.experts.down_proj`)
  - Final RMSNorm / LayerNorm and LM head weight name
  - Tokenizer single-token Yes/No IDs
  - Model-family input preparation and greedy answer generation
    (LLaVA / Qwen2.5-VL / Qwen3.5-MoE / MiniCPM-V-4.6 / Kimi-VL / LLaVA-OneVision /
     MiniCPM-V-4.7 / Qwen3.5 dense / VideoChat3 / WeMM-Video)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from PIL import Image


# Non-language submodules; "audio"/"whisper"/"qformer" keep WeMM's Whisper encoder
# (`model.audio.layers.N.self_attn.out_proj`) out of decoder/writer discovery.
_VISION_TOKENS = ("vision", "visual", "image_tower", "vision_tower", "mtp", "audio", "whisper", "qformer")

# family -> full_results package providing build_model / prepare_inputs / generate_answer
_TWOPASS_FAMILY_PKG = {
    "minicpmv4_7": "minicpm47_1b",
    "qwen3_5": "qwen35_4b",
    "videochat3": "videochat3_4b",
    "wemm_video": "wemm_video_4b",
}


def _twopass_module(family: str):
    import importlib

    return importlib.import_module(f"hallu_probe.full_results.{_TWOPASS_FAMILY_PKG[family]}.extract_all")
_ATTN_CANDIDATES = (
    "self_attn.o_proj",
    "linear_attn.out_proj",
    "attn.o_proj",
    "self_attn.out_proj",
    "self_attn.dense",
    "attention.o_proj",
    "attention.wo",
)
_MLP_CANDIDATES = (
    "mlp.down_proj",
    "mlp.shared_experts.down_proj",  # DeepseekV3 / Kimi ungated shared experts
    "mlp.c_proj",
    "mlp.w2",
    "feed_forward.w2",
    "ffn.down_proj",
)


def _resolve_attr(obj: Any, path: str) -> Any | None:
    cur = obj
    for part in path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _discover_block_writers(
    block: torch.nn.Module,
    layers_name: str,
    layer_idx: int,
    param_names: set[str],
    param_map: dict[str, torch.nn.Parameter],
) -> list[dict[str, Any]]:
    writers: list[dict[str, Any]] = []
    block_type = str(getattr(block, "layer_type", getattr(block, "block_type", "dense")))

    # 1. Token mixer output projection (supports homogeneous self_attn OR hybrid linear_attn / self_attn)
    attn_attr = None
    for cand in _ATTN_CANDIDATES:
        m = _resolve_attr(block, cand)
        if isinstance(m, torch.nn.Linear):
            attn_attr = cand
            break
    if attn_attr is None:
        raise RuntimeError(f"Could not auto-discover attention/token-mixer output projection in {layers_name}[{layer_idx}]")
    attn_pname = f"{layers_name}.{layer_idx}.{attn_attr}.weight"
    if attn_pname not in param_names:
        raise RuntimeError(f"Expected parameter {attn_pname} not found")
    ap = param_map[attn_pname]
    writers.append({
        "layer": int(layer_idx),
        "role": "attn",
        "attr": attn_attr,
        "param": attn_pname,
        "shape": list(ap.shape),
        "ndim": int(ap.ndim),
        "block_type": block_type,
    })

    # 2. MLP / Sparse MoE residual-writing projections
    mlp_mod = getattr(block, "mlp", None)
    # Qwen3.5 MoE: gated shared_expert + fused 3D experts.down_proj
    is_qwen_moe = mlp_mod is not None and hasattr(mlp_mod, "shared_expert") and hasattr(mlp_mod, "experts")
    # DeepseekV3 / Kimi MoE: ungated shared_experts MLP + ModuleList experts (no fused 3D tensor)
    is_deepseek_moe = (
        mlp_mod is not None
        and hasattr(mlp_mod, "shared_experts")
        and hasattr(mlp_mod, "experts")
        and not hasattr(mlp_mod, "shared_expert")
    )
    if is_qwen_moe:
        # Shared expert down_proj (nn.Linear, gated by sigmoid(shared_expert_gate(h)))
        sh_attr = "mlp.shared_expert.down_proj"
        sh_mod = _resolve_attr(block, sh_attr)
        if not isinstance(sh_mod, torch.nn.Linear):
            raise RuntimeError(f"Expected nn.Linear at {layers_name}[{layer_idx}].{sh_attr}")
        sh_pname = f"{layers_name}.{layer_idx}.{sh_attr}.weight"
        if sh_pname not in param_names:
            raise RuntimeError(f"Expected parameter {sh_pname} not found")
        shp = param_map[sh_pname]
        writers.append({
            "layer": int(layer_idx),
            "role": "shared_mlp",
            "attr": sh_attr,
            "param": sh_pname,
            "shape": list(shp.shape),
            "ndim": int(shp.ndim),
            "block_type": "moe",
        })

        # Routed experts fused 3D tensor (num_experts, hidden_size, moe_intermediate_size)
        exp_pname = f"{layers_name}.{layer_idx}.mlp.experts.down_proj"
        if exp_pname not in param_names:
            raise RuntimeError(f"Expected 3D routed expert parameter {exp_pname} not found")
        expp = param_map[exp_pname]
        writers.append({
            "layer": int(layer_idx),
            "role": "experts",
            "attr": "mlp.experts.down_proj",
            "param": exp_pname,
            "shape": list(expp.shape),
            "ndim": int(expp.ndim),
            "block_type": "moe",
        })
    elif is_deepseek_moe:
        # Always-on shared experts MLP is the dense residual-writing path; ModuleList routed
        # experts are not exposed as a single editable tensor (no fused 3D weight).
        sh_attr = "mlp.shared_experts.down_proj"
        sh_mod = _resolve_attr(block, sh_attr)
        if not isinstance(sh_mod, torch.nn.Linear):
            raise RuntimeError(f"Expected nn.Linear at {layers_name}[{layer_idx}].{sh_attr}")
        sh_pname = f"{layers_name}.{layer_idx}.{sh_attr}.weight"
        if sh_pname not in param_names:
            raise RuntimeError(f"Expected parameter {sh_pname} not found")
        shp = param_map[sh_pname]
        writers.append({
            "layer": int(layer_idx),
            "role": "mlp",
            "attr": sh_attr,
            "param": sh_pname,
            "shape": list(shp.shape),
            "ndim": int(shp.ndim),
            "block_type": "moe",
        })
    else:
        mlp_attr = None
        for cand in _MLP_CANDIDATES:
            m = _resolve_attr(block, cand)
            if isinstance(m, torch.nn.Linear):
                mlp_attr = cand
                break
        if mlp_attr is None:
            raise RuntimeError(f"Could not auto-discover MLP down projection in {layers_name}[{layer_idx}]")
        mlp_pname = f"{layers_name}.{layer_idx}.{mlp_attr}.weight"
        if mlp_pname not in param_names:
            raise RuntimeError(f"Expected parameter {mlp_pname} not found")
        mp = param_map[mlp_pname]
        writers.append({
            "layer": int(layer_idx),
            "role": "mlp",
            "attr": mlp_attr,
            "param": mlp_pname,
            "shape": list(mp.shape),
            "ndim": int(mp.ndim),
            "block_type": block_type,
        })

    return writers


def discover_decoder(model: torch.nn.Module) -> dict[str, Any]:
    """Inspect a live PyTorch model to discover its language decoder architecture and residual-writing matrices."""
    candidates: list[tuple[str, torch.nn.ModuleList]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.ModuleList) or len(mod) <= 8:
            continue
        low = name.lower()
        if any(tok in low for tok in _VISION_TOKENS):
            continue
        block0 = mod[0]
        if any(hasattr(block0, a) for a in ("self_attn", "linear_attn", "attn", "attention")) and any(
            hasattr(block0, m) for m in ("mlp", "feed_forward", "ffn")
        ):
            candidates.append((name, mod))

    if not candidates:
        raise RuntimeError("Could not auto-discover decoder layer ModuleList on model")
    # Prefer the deepest / largest language-model layer list
    layers_name, layers = max(candidates, key=lambda kv: (len(kv[1]), "language" in kv[0].lower(), len(kv[0])))
    n_layers = len(layers)

    param_map = dict(model.named_parameters())
    param_names = set(param_map)
    writers: list[dict[str, Any]] = []
    for l in range(n_layers):
        writers.extend(_discover_block_writers(layers[l], layers_name, l, param_names, param_map))

    attn_writers = [w for w in writers if w["role"] == "attn"]
    hidden_size = int(attn_writers[0]["shape"][0])
    for w in writers:
        out_dim = int(w["shape"][0]) if w["ndim"] == 2 else int(w["shape"][1])
        if out_dim != hidden_size:
            raise RuntimeError(f"Hidden dim mismatch on {w['param']}: shape={w['shape']} vs hidden_size={hidden_size}")

    attn_attrs = sorted({w["attr"] for w in attn_writers})
    mlp_writers = [w for w in writers if w["role"] != "attn"]
    mlp_attrs = sorted({w["attr"] for w in mlp_writers})

    # Determine representative intermediate size and MoE info
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    num_experts = int(
        getattr(text_cfg, "num_experts", 0)
        or getattr(text_cfg, "n_routed_experts", 0)
        or 0
    )
    if num_experts > 0:
        intermediate_size = int(getattr(text_cfg, "moe_intermediate_size", mlp_writers[0]["shape"][-1]))
    else:
        intermediate_size = int(mlp_writers[0]["shape"][-1])

    eligible = [w["param"] for w in writers]

    # Discover final norm (sibling of layers or child of parent module)
    norm_name = None
    parent_prefix = layers_name.rsplit(".", 1)[0] if "." in layers_name else ""
    for suffix in ("norm", "final_layernorm", "ln_f"):
        cand = f"{parent_prefix}.{suffix}".lstrip(".")
        if _resolve_attr(model, cand) is not None:
            norm_name = cand
            break

    # Discover LM head parameter name
    lm_head_name = None
    for cand in ("lm_head.weight", f"{parent_prefix}.lm_head.weight".lstrip("."), "model.lm_head.weight"):
        if cand in param_names:
            lm_head_name = cand
            break
    if lm_head_name is None:
        hits = [n for n in param_names if n.endswith("lm_head.weight") and "mtp" not in n.lower()]
        if hits:
            lm_head_name = hits[0]
    if lm_head_name is None:
        # Tied embeddings (e.g. MiniCPM-V-4.6): lm_head shares embed_tokens storage
        emb_cand = f"{parent_prefix}.embed_tokens.weight".lstrip(".")
        if emb_cand in param_names:
            lm_head_name = emb_cand

    arch_type = str(getattr(text_cfg, "model_type", None) or getattr(cfg, "model_type", None) or type(model).__name__)
    first_w = param_map[attn_writers[0]["param"]]

    return {
        "model_class": type(model).__name__,
        "decoder_arch": arch_type,
        "layers_name": layers_name,
        "layers": layers,
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_experts": num_experts,
        "is_moe": (
            any(w["role"] in ("shared_mlp", "experts") for w in writers)
            or any(str(w.get("block_type")) == "moe" for w in writers)
            or num_experts > 0
        ),
        "is_hybrid_attention": len(attn_attrs) > 1,
        "attn_out_attr": "|".join(attn_attrs),
        "mlp_out_attr": "|".join(mlp_attrs),
        "norm_name": norm_name,
        "lm_head_name": lm_head_name,
        "dtype": str(first_w.dtype).replace("torch.", ""),
        "eligible_writers": writers,
        "eligible_params": eligible,
    }


def discover_yes_no_ids(tokenizer) -> tuple[list[int], list[int]]:
    yes_ids = sorted({tokenizer.encode(s, add_special_tokens=False)[0] for s in ("Yes", "yes", "YES") if len(tokenizer.encode(s, add_special_tokens=False)) == 1})
    no_ids = sorted({tokenizer.encode(s, add_special_tokens=False)[0] for s in ("No", "no", "NO") if len(tokenizer.encode(s, add_special_tokens=False)) == 1})
    if not yes_ids or not no_ids:
        raise RuntimeError(f"Could not resolve single-token Yes/No IDs (yes={yes_ids}, no={no_ids})")
    return yes_ids, no_ids


def _is_qwen35_dense_hint(cfg: dict) -> bool:
    fam = str(cfg.get("model_family", "")).strip().lower()
    if fam == "qwen3_5":
        return True
    loc = " ".join(str(cfg.get(k, "")).lower() for k in ("model_path", "hf_id"))
    return ("qwen3.5-4b" in loc or "qwen35_4b" in loc) and "moe" not in loc and "a3b" not in loc


def detect_family(cfg: dict, model: torch.nn.Module | None = None) -> str:
    if model is not None:
        cls = type(model).__name__.lower()
        if "kimivl" in cls or "kimi_vl" in cls:
            return "kimi_vl"
        if "minicpmv4_7" in cls:
            return "minicpmv4_7"
        if "minicpm" in cls:
            return "minicpmv4_6"
        if "videochat3" in cls:
            return "videochat3"
        if "wemm" in cls:
            return "wemm_video"
        if "qwen3_5moe" in cls or "qwen3_5_moe" in cls or "qwen35" in cls:
            return "qwen3_5_moe"
        if "qwen3_5" in cls:
            return "qwen3_5"
        if "qwen2_5_vl" in cls or "qwen2vl" in cls:
            return "qwen2_5_vl"
        if "onevision" in cls:
            return "llava_onevision"
        if "llava" in cls:
            return "llava"
    hint = " ".join(str(cfg.get(k, "")).lower() for k in ("model_family", "model_name", "model_path", "hf_id"))
    if "kimi" in hint:
        return "kimi_vl"
    # MiniCPM-V-4.7 must be matched before the generic minicpm -> 4.6 rule
    if "minicpmv4_7" in hint or "minicpm-v-4.7" in hint or "minicpm47" in hint:
        return "minicpmv4_7"
    if "minicpm" in hint:
        return "minicpmv4_6"
    if "videochat3" in hint:
        return "videochat3"
    # WeMM-Video's HF config reports model_type qwen3_5: match it before any Qwen3.5 rule
    if "wemm" in hint:
        return "wemm_video"
    if _is_qwen35_dense_hint(cfg):
        return "qwen3_5"
    if "qwen3.5" in hint or "qwen3_5" in hint or "qwen35" in hint:
        return "qwen3_5_moe"
    if "qwen2.5-vl" in hint or "qwen2_5_vl" in hint or "qwen25vl" in hint:
        return "qwen2_5_vl"
    if "onevision" in hint or "llava_ov" in hint or "llavaov" in hint:
        return "llava_onevision"
    if "llava" in hint:
        return "llava"
    raise ValueError(f"Unknown VLM family for cfg={cfg}")


@dataclass
class ModelAdapter:
    model_id: str
    cfg: dict
    model_path: str
    family: str
    layers_name: str = ""
    n_layers: int = 0
    hidden_size: int = 0
    intermediate_size: int = 0
    num_experts: int = 0
    is_moe: bool = False
    is_hybrid_attention: bool = False
    attn_out_attr: str = "self_attn.o_proj"
    mlp_out_attr: str = "mlp.down_proj"
    norm_name: str | None = None
    lm_head_name: str | None = None
    decoder_arch: str = ""
    model_class: str = ""
    dtype: str = "float16"
    yes_ids: list[int] = field(default_factory=list)
    no_ids: list[int] = field(default_factory=list)
    eligible_writers: list[dict[str, Any]] = field(default_factory=list)
    eligible_params: list[str] = field(default_factory=list)
    bundle: dict[str, Any] | None = field(default=None, repr=False)
    layers: torch.nn.ModuleList | None = field(default=None, repr=False)
    _writer_by_layer_role: dict[tuple[int, str], dict[str, Any]] = field(default_factory=dict, repr=False)
    _writer_by_param: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)

    @classmethod
    def from_config(cls, model_id: str, cfg: dict, load_model: bool = True) -> "ModelAdapter":
        family = detect_family(cfg)
        mpath = str(cfg["model_path"])
        if not Path(mpath).exists() and cfg.get("hf_id"):
            mpath = str(cfg["hf_id"])

        ad = cls(model_id=model_id, cfg=cfg, model_path=mpath, family=family)
        if load_model:
            ad.load()
        else:
            ad.inspect_metadata_without_weights()
        return ad

    def _rebuild_writer_index(self) -> None:
        self._writer_by_layer_role = {(int(w["layer"]), str(w["role"])): w for w in self.eligible_writers}
        self._writer_by_param = {str(w["param"]): w for w in self.eligible_writers}

    def _resolve_local_model_dir(self) -> Path:
        p = Path(self.model_path)
        if p.exists():
            return p
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(self.model_path, local_files_only=True))

    def inspect_metadata_without_weights(self) -> None:
        """Populate architecture metadata + Yes/No token IDs from local HF config/index/tokenizer (CPU, zero weight load)."""
        from transformers import AutoConfig, AutoTokenizer

        mpath = self._resolve_local_model_dir()
        hf_cfg = AutoConfig.from_pretrained(str(mpath), trust_remote_code=True)
        text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
        self.n_layers = int(getattr(text_cfg, "num_hidden_layers"))
        self.hidden_size = int(getattr(text_cfg, "hidden_size"))
        self.num_experts = int(
            getattr(text_cfg, "num_experts", 0)
            or getattr(text_cfg, "n_routed_experts", 0)
            or 0
        )
        if self.num_experts > 0:
            self.intermediate_size = int(getattr(text_cfg, "moe_intermediate_size", getattr(text_cfg, "intermediate_size")))
            self.is_moe = True
        else:
            self.intermediate_size = int(getattr(text_cfg, "intermediate_size"))
            self.is_moe = False
        self.decoder_arch = str(getattr(text_cfg, "model_type", getattr(hf_cfg, "model_type", self.family)))
        self.model_class = str((getattr(hf_cfg, "architectures", None) or [self.family])[0])
        dt = getattr(text_cfg, "torch_dtype", None) or getattr(text_cfg, "dtype", None) or self.cfg.get("dtype", "float16")
        self.dtype = str(dt).replace("torch.", "")

        idx_file = mpath / "model.safetensors.index.json"
        single_sf = mpath / "model.safetensors"
        wmap: dict[str, str] | None = None
        if idx_file.exists():
            wmap = json.loads(idx_file.read_text())["weight_map"]
        elif single_sf.exists():
            from safetensors import safe_open

            with safe_open(str(single_sf), framework="pt") as f:
                wmap = {k: "model.safetensors" for k in f.keys()}

        if wmap is not None:
            # Find decoder prefix from layer 0 attention output weight
            sample_attn = [
                k for k in wmap
                if ".layers.0." in k
                and (k.endswith(".o_proj.weight") or k.endswith(".out_proj.weight"))
                and not any(v in k.lower() for v in _VISION_TOKENS)
            ]
            if sample_attn:
                prefix, _ = sample_attn[0].split(".layers.0.", 1)
                self.layers_name = f"{prefix}.layers"
            else:
                self.layers_name = "model.language_model.layers"

            lm_hits = [k for k in wmap if k.endswith("lm_head.weight") and "mtp" not in k.lower()]
            self.lm_head_name = lm_hits[0] if lm_hits else None
            parent = self.layers_name.rsplit(".", 1)[0] if "." in self.layers_name else ""
            if self.lm_head_name is None:
                emb_cand = f"{parent}.embed_tokens.weight".lstrip(".")
                if emb_cand in wmap:
                    self.lm_head_name = emb_cand
            norm_cand = f"{parent}.norm.weight".lstrip(".")
            self.norm_name = norm_cand[:-len(".weight")] if norm_cand in wmap else None

            writers: list[dict[str, Any]] = []
            layer_types = list(getattr(text_cfg, "layer_types", []) or [])
            for l in range(self.n_layers):
                btype = str(layer_types[l]) if l < len(layer_types) else "dense"
                # Token mixer
                attn_attr = None
                for cand in _ATTN_CANDIDATES:
                    if f"{self.layers_name}.{l}.{cand}.weight" in wmap:
                        attn_attr = cand
                        break
                if attn_attr is None:
                    raise RuntimeError(f"Could not find attention projection weight for layer {l}")
                ap = f"{self.layers_name}.{l}.{attn_attr}.weight"
                if "linear_attn" in attn_attr:
                    attn_in = int(getattr(text_cfg, "linear_num_value_heads", 0) * getattr(text_cfg, "linear_value_head_dim", 0)) or self.hidden_size
                else:
                    n_heads = int(getattr(text_cfg, "num_attention_heads", 0) or 0)
                    h_dim = int(getattr(text_cfg, "head_dim", 0) or 0)
                    attn_in = (n_heads * h_dim) if (n_heads > 0 and h_dim > 0) else self.hidden_size
                writers.append({
                    "layer": l,
                    "role": "attn",
                    "attr": attn_attr,
                    "param": ap,
                    "shape": [self.hidden_size, attn_in],
                    "ndim": 2,
                    "block_type": btype,
                })
                # MLP / MoE
                sh_p = f"{self.layers_name}.{l}.mlp.shared_expert.down_proj.weight"
                exp_p = f"{self.layers_name}.{l}.mlp.experts.down_proj"
                sh_plural = f"{self.layers_name}.{l}.mlp.shared_experts.down_proj.weight"
                if sh_p in wmap and exp_p in wmap:
                    sh_int = int(getattr(text_cfg, "shared_expert_intermediate_size", self.intermediate_size))
                    writers.append({
                        "layer": l,
                        "role": "shared_mlp",
                        "attr": "mlp.shared_expert.down_proj",
                        "param": sh_p,
                        "shape": [self.hidden_size, sh_int],
                        "ndim": 2,
                        "block_type": "moe",
                    })
                    writers.append({
                        "layer": l,
                        "role": "experts",
                        "attr": "mlp.experts.down_proj",
                        "param": exp_p,
                        "shape": [self.num_experts, self.hidden_size, self.intermediate_size],
                        "ndim": 3,
                        "block_type": "moe",
                    })
                elif sh_plural in wmap:
                    # DeepseekV3 / Kimi: ungated shared_experts; ModuleList experts not fused
                    n_shared = int(getattr(text_cfg, "n_shared_experts", 1) or 1)
                    sh_int = int(self.intermediate_size) * n_shared
                    writers.append({
                        "layer": l,
                        "role": "mlp",
                        "attr": "mlp.shared_experts.down_proj",
                        "param": sh_plural,
                        "shape": [self.hidden_size, sh_int],
                        "ndim": 2,
                        "block_type": "moe",
                    })
                else:
                    mlp_attr = None
                    for cand in _MLP_CANDIDATES:
                        if f"{self.layers_name}.{l}.{cand}.weight" in wmap:
                            mlp_attr = cand
                            break
                    if mlp_attr is None:
                        raise RuntimeError(f"Could not find MLP down_proj weight for layer {l}")
                    writers.append({
                        "layer": l,
                        "role": "mlp",
                        "attr": mlp_attr,
                        "param": f"{self.layers_name}.{l}.{mlp_attr}.weight",
                        "shape": [self.hidden_size, self.intermediate_size],
                        "ndim": 2,
                        "block_type": btype,
                    })
            self.eligible_writers = writers
            self.eligible_params = [w["param"] for w in writers]
            attn_attrs = sorted({w["attr"] for w in writers if w["role"] == "attn"})
            mlp_attrs = sorted({w["attr"] for w in writers if w["role"] != "attn"})
            self.attn_out_attr = "|".join(attn_attrs)
            self.mlp_out_attr = "|".join(mlp_attrs)
            self.is_hybrid_attention = len(attn_attrs) > 1
        else:
            self.layers_name = "model.language_model.layers"
            self.lm_head_name = "lm_head.weight"
            self.eligible_writers = []
            for l in range(self.n_layers):
                self.eligible_writers.append({"layer": l, "role": "attn", "attr": self.attn_out_attr, "param": f"{self.layers_name}.{l}.{self.attn_out_attr}.weight", "shape": [self.hidden_size, self.hidden_size], "ndim": 2, "block_type": "dense"})
                self.eligible_writers.append({"layer": l, "role": "mlp", "attr": self.mlp_out_attr, "param": f"{self.layers_name}.{l}.{self.mlp_out_attr}.weight", "shape": [self.hidden_size, self.intermediate_size], "ndim": 2, "block_type": "dense"})
            self.eligible_params = [w["param"] for w in self.eligible_writers]

        self._rebuild_writer_index()
        tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=False, trust_remote_code=True)
        self.yes_ids, self.no_ids = discover_yes_no_ids(tok)

    def load(self) -> dict[str, Any]:
        if self.family == "llava":
            from hallu_probe.full_results.llava15_7b.extract_all import build_model
        elif self.family == "qwen2_5_vl":
            from hallu_probe.full_results.qwen25vl32.extract_all import build_model
        elif self.family == "qwen3_5_moe":
            from hallu_probe.full_results.qwen35.extract_all import build_model
        elif self.family == "minicpmv4_6":
            from hallu_probe.full_results.minicpm46.extract_all import build_model
        elif self.family == "kimi_vl":
            from hallu_probe.full_results.kimivl.extract_all import build_model
        elif self.family == "llava_onevision":
            from hallu_probe.full_results.llavaov7b.extract_all import build_model
        elif self.family in _TWOPASS_FAMILY_PKG:
            build_model = _twopass_module(self.family).build_model
        else:
            raise ValueError(f"Unsupported model family {self.family}")

        self.bundle = build_model(self.cfg)
        model = self.bundle["model"]
        info = discover_decoder(model)
        self.layers_name = info["layers_name"]
        self.layers = info["layers"]
        self.n_layers = info["n_layers"]
        self.hidden_size = info["hidden_size"]
        self.intermediate_size = info["intermediate_size"]
        self.num_experts = info["num_experts"]
        self.is_moe = info["is_moe"]
        self.is_hybrid_attention = info["is_hybrid_attention"]
        self.attn_out_attr = info["attn_out_attr"]
        self.mlp_out_attr = info["mlp_out_attr"]
        self.norm_name = info["norm_name"]
        self.lm_head_name = info["lm_head_name"]
        self.decoder_arch = info["decoder_arch"]
        self.model_class = info["model_class"]
        self.dtype = info["dtype"]
        self.eligible_writers = info["eligible_writers"]
        self.eligible_params = info["eligible_params"]
        self._rebuild_writer_index()
        self.yes_ids, self.no_ids = discover_yes_no_ids(self.bundle["tokenizer"])
        return self.bundle

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "family": self.family,
            "model_class": self.model_class,
            "decoder_arch": self.decoder_arch,
            "layers_name": self.layers_name,
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_experts": self.num_experts,
            "is_moe": self.is_moe,
            "is_hybrid_attention": self.is_hybrid_attention,
            "attn_out_attr": self.attn_out_attr,
            "mlp_out_attr": self.mlp_out_attr,
            "norm_name": self.norm_name,
            "lm_head_name": self.lm_head_name,
            "dtype": self.dtype,
            "n_eligible_params": len(self.eligible_params),
            "yes_ids": self.yes_ids,
            "no_ids": self.no_ids,
        }

    def writer_roles_for_layer(self, layer: int) -> list[str]:
        if self.eligible_writers:
            return [w["role"] for w in self.eligible_writers if int(w["layer"]) == int(layer)]
        return ["attn", "shared_mlp", "experts"] if self.is_moe else ["attn", "mlp"]

    def writer_info(self, pname: str) -> dict[str, Any] | None:
        if pname in self._writer_by_param:
            return self._writer_by_param[pname]
        m = re.search(r"layers\.(\d+)\.(.+?)(?:\.weight)?$", pname)
        if m:
            return {"layer": int(m.group(1)), "role": m.group(2), "attr": m.group(2), "param": pname}
        return None

    def attn_module(self, layer: int) -> torch.nn.Module:
        assert self.layers is not None
        w = self._writer_by_layer_role.get((int(layer), "attn"))
        if w is not None:
            m = _resolve_attr(self.layers[layer], w["attr"])
            if m is not None:
                return m
        for cand in _ATTN_CANDIDATES:
            m = _resolve_attr(self.layers[layer], cand)
            if isinstance(m, torch.nn.Linear):
                return m
        raise AttributeError(f"Token-mixer output projection not found on {self.layers_name}.{layer}")

    def mlp_module(self, layer: int) -> torch.nn.Module:
        assert self.layers is not None
        if self.is_moe and hasattr(self.layers[layer], "mlp"):
            return self.layers[layer].mlp
        w = self._writer_by_layer_role.get((int(layer), "mlp"))
        if w is not None:
            m = _resolve_attr(self.layers[layer], w["attr"])
            if m is not None:
                return m
        for cand in _MLP_CANDIDATES:
            m = _resolve_attr(self.layers[layer], cand)
            if isinstance(m, torch.nn.Linear):
                return m
        raise AttributeError(f"MLP output module not found on {self.layers_name}.{layer}")

    def shared_mlp_modules(self, layer: int) -> tuple[torch.nn.Module, torch.nn.Module] | None:
        assert self.layers is not None
        mlp = getattr(self.layers[layer], "mlp", None)
        # Qwen3.5 gated shared expert only (DeepseekV3/Kimi shared_experts are ungated → role "mlp")
        if mlp is not None and hasattr(mlp, "shared_expert") and hasattr(mlp, "shared_expert_gate"):
            return mlp.shared_expert.down_proj, mlp.shared_expert_gate
        return None

    def experts_module(self, layer: int) -> torch.nn.Module | None:
        assert self.layers is not None
        mlp = getattr(self.layers[layer], "mlp", None)
        if mlp is not None and hasattr(mlp, "experts"):
            return mlp.experts
        return None

    def param_name(self, layer: int, part: str) -> str:
        layer = int(layer)
        if (layer, part) in self._writer_by_layer_role:
            return self._writer_by_layer_role[(layer, part)]["param"]
        for w in self.eligible_writers:
            if int(w["layer"]) == layer and (w["attr"] == part or w["param"].endswith(f".{part}.weight") or w["param"].endswith(f".{part}")):
                return w["param"]
        if part in ("attn", "self_attn.o_proj", "linear_attn.out_proj"):
            w = self._writer_by_layer_role.get((layer, "attn"))
            if w is not None:
                return w["param"]
            return f"{self.layers_name}.{layer}.self_attn.o_proj.weight"
        if part in ("mlp", "mlp.down_proj"):
            w = self._writer_by_layer_role.get((layer, "mlp"))
            if w is not None:
                return w["param"]
            return f"{self.layers_name}.{layer}.mlp.down_proj.weight"
        raise ValueError(f"Unknown residual-writing part {part!r} for layer {layer}")

    def load_lm_head_weight(self) -> torch.Tensor:
        """Load lm_head.weight as float32 on CPU directly from model or local safetensors (ext4)."""
        if self.bundle is not None:
            model = self.bundle["model"]
            params = dict(model.named_parameters())
            if self.lm_head_name and self.lm_head_name in params:
                return params[self.lm_head_name].detach().float().cpu()
            # Tied embeddings: lm_head.weight may be absent from named_parameters
            if hasattr(model, "lm_head") and getattr(model.lm_head, "weight", None) is not None:
                return model.lm_head.weight.detach().float().cpu()
            raise RuntimeError(f"Cannot resolve lm_head weight (lm_head_name={self.lm_head_name})")
        from safetensors import safe_open

        mpath = self._resolve_local_model_dir()
        assert self.lm_head_name is not None
        idx_file = mpath / "model.safetensors.index.json"
        if idx_file.exists():
            wmap = json.loads(idx_file.read_text())["weight_map"]
            sf = mpath / wmap[self.lm_head_name]
        else:
            sf = mpath / "model.safetensors"
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            key = self.lm_head_name if self.lm_head_name in keys else None
            if key is None and "lm_head.weight" in keys:
                key = "lm_head.weight"
            if key is None:
                # Tied: fall back to embed_tokens
                parent = self.layers_name.rsplit(".", 1)[0] if self.layers_name else "model.language_model"
                emb = f"{parent}.embed_tokens.weight"
                if emb in keys:
                    key = emb
            if key is None:
                raise RuntimeError(f"lm_head tensor not found in {sf}")
            return f.get_tensor(key).float()

    def prepare_sample_inputs(self, sample: dict) -> dict[str, Any]:
        """Build CPU-staged model input tensors matching the model's exact extraction pipeline."""
        assert self.bundle is not None, "Model must be loaded to prepare inputs"
        from hallu_probe.frames import cache_frame_paths

        paths, _ = cache_frame_paths(sample["video_path"], int(self.cfg["n_frames"]))
        if self.family == "llava":
            from hallu_probe.full_results.llava15_7b.extract_all import prepare_inputs

            inp, _, _ = prepare_inputs(self.bundle, paths, sample["prompt"])
        elif self.family == "qwen2_5_vl":
            from hallu_probe.full_results.qwen25vl32.extract_all import build_user_messages, prepare_inputs

            msgs = build_user_messages(paths, sample["prompt"], self.cfg)
            inp, _, _ = prepare_inputs(self.bundle, msgs)
        elif self.family == "qwen3_5_moe":
            content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in paths]
            content.append({"type": "text", "text": sample["prompt"]})
            messages = [{"role": "user", "content": content}]
            inp = self.bundle["processor"].apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=bool(self.cfg.get("enable_thinking", False)),
            )
        elif self.family == "minicpmv4_6":
            from hallu_probe.full_results.minicpm46.extract_all import prepare_inputs

            inp = prepare_inputs(self.bundle, paths, sample["prompt"], self.cfg)
        elif self.family == "kimi_vl":
            from hallu_probe.full_results.kimivl.extract_all import prepare_inputs

            inp = prepare_inputs(self.bundle, paths, sample["prompt"], self.cfg)
        elif self.family == "llava_onevision":
            from hallu_probe.full_results.llavaov7b.extract_all import prepare_inputs

            inp = prepare_inputs(self.bundle, paths, sample["prompt"], self.cfg)
        elif self.family in _TWOPASS_FAMILY_PKG:
            inp = _twopass_module(self.family).prepare_inputs(
                self.bundle, paths, sample["prompt"], self.cfg, video_path=sample["video_path"]
            )
        else:
            raise ValueError(f"Unsupported model family {self.family}")

        model_dtype = next(self.bundle["model"].parameters()).dtype
        out = {}
        for k, v in inp.items():
            if torch.is_tensor(v):
                if v.is_floating_point() and v.dtype != model_dtype:
                    v = v.to(dtype=model_dtype)
                out[k] = v.detach().cpu()
            else:
                out[k] = v
        return out

    def generate_answer(self, gpu_inputs: dict[str, Any], max_new_tokens: int) -> tuple[str, torch.Tensor]:
        assert self.bundle is not None
        if self.family == "llava":
            from hallu_probe.full_results.llava15_7b.extract_all import generate_answer
            return generate_answer(self.bundle, gpu_inputs, max_new_tokens)
        if self.family == "qwen2_5_vl":
            from hallu_probe.full_results.qwen25vl32.extract_all import generate_answer
            return generate_answer(self.bundle, gpu_inputs, max_new_tokens)
        if self.family == "qwen3_5_moe":
            from hallu_probe.full_results.qwen35.extract_all import generate_answer
            return generate_answer(self.bundle, gpu_inputs, max_new_tokens)
        if self.family == "minicpmv4_6":
            from hallu_probe.full_results.minicpm46.extract_all import generate_answer
            return generate_answer(self.bundle, gpu_inputs, max_new_tokens, self.cfg)
        if self.family == "kimi_vl":
            from hallu_probe.full_results.kimivl.extract_all import generate_answer
            return generate_answer(self.bundle, gpu_inputs, max_new_tokens, self.cfg)
        if self.family == "llava_onevision":
            from hallu_probe.full_results.llavaov7b.extract_all import generate_answer
            return generate_answer(self.bundle, gpu_inputs, max_new_tokens, self.cfg)
        if self.family in _TWOPASS_FAMILY_PKG:
            return _twopass_module(self.family).generate_answer(self.bundle, gpu_inputs, max_new_tokens, self.cfg)
        raise ValueError(f"Unsupported model family {self.family}")
