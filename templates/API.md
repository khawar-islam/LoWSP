# `tk` API inside run_python (sandboxed Python; allowed imports: math, numpy, torch, json, itertools, functools, collections,
# statistics, scipy, sklearn, heapq, random; no file/OS/network access; no gradients/hooks)

tk.n_layers (=24), tk.hidden_size (=1024), tk.is_moe (=False), tk.is_hybrid_attention (=True), tk.allowed_params (48 tensors)
tk.list_params(layer=None, pattern=None) -> [{param, shape, dtype}]                 permitted tensors only
tk.stats(name, svd_k=8)  -> fro / mean / std / absmax / quantiles / row+col norms / top singular values
tk.slice(name, r0, r1, c0, c1, e0=None, e1=None) -> raw numbers (<=4096 entries)
tk.get_weight(name, dtype="float32") -> torch CLONE of a permitted weight on GPU (editing the clone changes nothing)
tk.write_alignment(direction, layers=None, topk=5) -> how strongly each permitted matrix writes along a residual-stream direction
tk.capture(qids, layers, parts=("resid","attn","mlp"), pos=-1) -> {"resid_l": (n,1024), ...}  numpy float32
      activations at the LAST PROMPT TOKEN, calibration question ids only. resid_l = OUTPUT of decoder block l (= hidden_states[l+1]);
      attn_l = `linear_attn.out_proj|self_attn.o_proj` output of block l; mlp_l = `mlp.down_proj` output of block l.
tk.next_token_stats(qids) -> per sample: logit_yes, logit_no, p_yes, p_no, entropy, argmax_token   (calibration ids only)
tk.calibration_examples() -> the 128 calibration samples (question text, ground truth, baseline answer/outcome, baseline confidence)
tk.edit.rank1(name, u, v, alpha=1.0, note="")   W += alpha * u v^T   (u: out-dim, v: in-dim; vectors as torch/numpy/list)
tk.edit.scale_rows(name, rows, factor, note="")
tk.edit.add_delta(name, delta, note="")          arbitrary dense delta (torch tensor of the weight's shape)
tk.edit.summary(); tk.edit.verify(); tk.edit.restore()
Conventions: hidden_states index i (1..24) = output of decoder block i-1; the last prompt token is where the first answer
token is predicted. Weights are `bfloat16`; very small deltas can be lost to rounding (see rounding_loss_frac).
Variables persist between run_python calls. Printing is the only way to see results.
