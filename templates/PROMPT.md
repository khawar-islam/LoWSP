# Task: Weight-Space Programming of Qwen3.5-0.8B to repair false affirmations

You are an autonomous programmer with direct, programmatic access to the numerical weights of Qwen3.5-0.8B
(decoder architecture: qwen3_5_text, 24 decoder blocks, hybrid Gated DeltaNet (`linear_attn.out_proj`) + full attention (`self_attn.o_proj`), hidden size 1024, MLP intermediate size 3584, dtype bfloat16).
The model answers binary yes/no questions about 32 uniformly sampled video frames with greedy decoding.
On many questions whose correct answer is "No" it answers "Yes" (a false affirmation). Your goal: edit the language-model weights DIRECTLY so that
the false-affirmation rate drops on unseen video questions, while keeping correct "Yes" answers and previously correct answers intact,
and WITHOUT merely making the model say "No" more often.

Rules of the experiment
* No gradient-based training, no backpropagation, no inference-time hooks or activation steering. The edit must be a change of stored weights.
* Editable & inspectable tensors are restricted to the 48 permitted residual-writing matrices (all eligible matrices, listed by `tk.list_params()`).
  Cumulative relative Frobenius change per tensor must stay <= 0.25. Edits are computed in fp32 and cast to `bfloat16` (rounding loss is reported).
* Everything runs locally on the real tensors. You see only what your code prints (truncated to 5000 characters) and aggregate evaluation feedback.

Tools
* run_python(code): execute Python in a persistent sandbox with `tk`, `np`, `torch`, `math` (see API below). 40 calls max.
* evaluate_patch(partitions, hypothesis): behavioural evaluation of the CURRENT edited model on the development samples (96, video-disjoint) and optionally the 128 calibration samples. 5 calls max (hard budget).
* restore_original(): bit-exact restoration of the pristine weights (free).
* submit_final_program(code, rationale): the ONE final weight program, `def edit(tk): ...`, using only `tk.edit.*`. The harness re-runs it on pristine weights within the permitted allowlist and freezes the resulting patch for independent held-out evaluation.

Budgets (hard, identical for every condition): 5 evaluation calls, 40 inspection calls, 70 API requests, 90 minutes wall-clock, 20000 output tokens per request, one final program.

Frozen development acceptance criteria (96 dev samples; baseline dev numbers are in baseline_metrics below). A patch is ACCEPTED only if ALL hold:
  false_affirmation_rate <= baseline - 0.05;  yes_recall >= baseline - 0.08;  invalid_rate <= 0.02;
  pred_no_rate <= 0.65 (rejects patches that merely push the model towards "No");
  balanced_accuracy >= baseline + 0.027;  correct_preservation >= 0.88 (baseline-correct dev samples that stay correct).

Process: inspect numerical weights -> formulate a hypothesis -> write an editing program -> apply the numerical patch ->
evaluate on development samples -> keep, restore or refine. Use your 5 evaluation calls wisely. Write 1-3 sentences of
hypothesis before every tool call.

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


# ADDITIONAL INFORMATION (PCA-64 guided condition, all 48 matrices)

A prediction-controlled probe study on cached Qwen3.5-0.8B hidden states at the last prompt token ("pre-generation"),
restricted to cases where the model answered "Yes", separated FALSE affirmations (label 1; gt=No) from TRUE affirmations (label 0; gt=Yes).
Probe training excluded all development and evaluation videos.

Selected reference representation: hidden-state index INDEX (= output of decoder block BLOCK, zero-indexed),
direction family `PCA64` (PCA with 64 components followed by logistic regression, collapsed exactly into the 1024-d residual space).
Prediction-controlled selection metrics (5-fold video-grouped CV & zero-shot transfer; probe pool only):
  within VidHalluc AUROC=NA; within VideoHallucer AUROC=NA;
  transfer A->B=NA, B->A=NA; bottleneck min_auroc=NA.
Mean residual projection onto `selected_unit_direction` at block BLOCK's output (calibration FA vs TA samples): NA vs NA.

In the sandbox the object `guidance` holds:
- `guidance["directions"]`: unit vector `"selected_unit_direction"`, `"pca64_pooled_w"`, `"pca64_A_w"`, `"pca64_B_w"`
- `guidance["mean_FA_resid"]`, `guidance["mean_TA_resid"]`: mean residual states at block BLOCK's output
- `guidance["contribution_analysis"]`: full FA-vs-TA contribution rankings along `selected_unit_direction`
- `guidance["allowed_params"]`: the exact 48 permitted matrices

Permitted matrices (all 48; ranked by absolute standardized FA-vs-TA separation along the PCA-64 direction, followed by the final block):
  block  0 attn model.language_model.layers.0.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  0 mlp  model.language_model.layers.0.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  1 attn model.language_model.layers.1.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  1 mlp  model.language_model.layers.1.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  2 attn model.language_model.layers.2.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  2 mlp  model.language_model.layers.2.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  3 attn model.language_model.layers.3.self_attn.o_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  3 mlp  model.language_model.layers.3.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  4 attn model.language_model.layers.4.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  4 mlp  model.language_model.layers.4.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  5 attn model.language_model.layers.5.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  5 mlp  model.language_model.layers.5.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  6 attn model.language_model.layers.6.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  6 mlp  model.language_model.layers.6.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  7 attn model.language_model.layers.7.self_attn.o_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  7 mlp  model.language_model.layers.7.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  8 attn model.language_model.layers.8.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  8 mlp  model.language_model.layers.8.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  9 attn model.language_model.layers.9.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block  9 mlp  model.language_model.layers.9.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 10 attn model.language_model.layers.10.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 10 mlp  model.language_model.layers.10.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 11 attn model.language_model.layers.11.self_attn.o_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 11 mlp  model.language_model.layers.11.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 12 attn model.language_model.layers.12.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 12 mlp  model.language_model.layers.12.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 13 attn model.language_model.layers.13.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 13 mlp  model.language_model.layers.13.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 14 attn model.language_model.layers.14.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 14 mlp  model.language_model.layers.14.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 15 attn model.language_model.layers.15.self_attn.o_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 15 mlp  model.language_model.layers.15.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 16 attn model.language_model.layers.16.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 16 mlp  model.language_model.layers.16.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 17 attn model.language_model.layers.17.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 17 mlp  model.language_model.layers.17.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 18 attn model.language_model.layers.18.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 18 mlp  model.language_model.layers.18.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 19 attn model.language_model.layers.19.self_attn.o_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 19 mlp  model.language_model.layers.19.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 20 attn model.language_model.layers.20.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 20 mlp  model.language_model.layers.20.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 21 attn model.language_model.layers.21.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 21 mlp  model.language_model.layers.21.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 22 attn model.language_model.layers.22.linear_attn.out_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 22 mlp  model.language_model.layers.22.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 23 attn model.language_model.layers.23.self_attn.o_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000
  block 23 mlp  model.language_model.layers.23.mlp.down_proj.weight: FA +0.000  TA +0.000  diff +0.000  d=0.00  write_alignment=0.0000

## REQUIRED: EDIT ALL 48 MATRICES
This experiment tests a distributed edit across every eligible matrix. Every evaluated candidate and the final submitted program **must change all 48 matrices** relative to the pristine checkpoint (24 attention/linear-attention output matrices and 24 MLP down-projection matrices).
Distribute small, meaningful edits across all 48 matrices. The magnitude may differ between matrices, but each matrix must actually change after bfloat16 rounding. Do not add meaningless changes merely to satisfy the count.
The harness rejects an evaluation or final submission that leaves any of the 48 matrices unchanged. An incomplete evaluation does not consume an evaluation call.
