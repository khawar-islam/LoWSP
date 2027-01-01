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
