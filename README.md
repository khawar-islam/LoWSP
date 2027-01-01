# LoWSP with PCA

LoWSP is localized weight-space programming guided by a PCA-64 probe. The released runner edits Qwen3.5-0.8B. A programmer model inspects residual-writing language-model matrices and may change at most eight of them:

- the six non-final matrices with the largest absolute false-affirmation versus true-affirmation score along the selected PCA-64 direction
- both output matrices of the final decoder block

The other residual-writing matrices stay inspectable and read-only. Edits are direct weight changes. The pipeline does not use gradient training, adapters, or activation steering.

This directory contains the method code, fixed data splits, and prompt templates. It does not contain experiment results, trajectories, predictions, patches, or API keys.

## What the pipeline does

1. Build the probe, discovery, development, and held-out question sets.
2. Run the original model and save predictions, logits, and hidden states.
3. Fit PCA-64 probes and select the reference layer and direction.
4. Score residual-writing matrices and package the LoWSP K=8 condition.
5. Let the programmer propose a weight edit under a fixed budget.
6. Evaluate the chosen patch on the held-out benchmarks and write metrics.

The programmer sees the task text in `templates/` after packaging fills in the current model's PCA scores, baseline metrics, and the eight editable matrix names. The user prompt sent to the programmer is `PROMPT.md` followed by `KICKOFF.md`.

## Requirements

- Linux with one CUDA GPU
- Python 3.10 or newer
- This repository, which includes the LoWSP runner and the `hallu_probe` modules it imports
- Qwen3.5-0.8B weights on an ext4 filesystem. Safetensors loading fails on NTFS because that filesystem cannot memory-map the weight files
- The hallucination datasets under one `LMUData` directory:
  - `EventHallusion`
  - `VideoHallucer`
  - `VidHal`
  - `VidHalluc`
  - `ELV-Halluc`
- An OpenAI API key with access to the programmer model named in the config

Clone the repository and install the Python dependencies:

```bash
git clone https://github.com/khawar-islam/LoWSP.git
cd LoWSP
pip install -r requirements.txt
```

## Configure

From the repository root:

```bash
cp config.example.yaml config.yaml
```

Edit `config.yaml`:

- `model_path`: local Qwen3.5-0.8B directory on ext4
- `lmu_data`: dataset root. A relative path is resolved from the repository root
- `work_dir`: output directory, default `work`
- `programmer_model`: default `gpt-6.3-astra`
- `approve_spend`: leave `false` until you are ready to pay for a programming run
- `cost_cap_usd`: spending cap for one programming run
- `shards`: keep `1` on a single GPU
- `gpu`: GPU index passed through `CUDA_VISIBLE_DEVICES`

Provide the programmer key in one of these ways:

```bash
export OPENAI_API_KEY="YOUR_KEY"
```

or create `llm_key.txt`:

```text
gpt = "YOUR_KEY"
```

Do not commit `config.yaml`, `llm_key.txt`, or `work/`.

## Check the setup

```bash
python run.py check
```

This checks the config, model directory, dataset folders, protocol files, Python imports, GPU tool, and key file. It does not load the model or call the programmer.

## Run

Run the stages in order from the repository root:

```bash
python run.py prepare-data
python run.py model-check
python run.py extract
python run.py pca
python run.py package
python run.py smoke
```

`prepare-data` writes the fixed splits under `work/`. `model-check` loads the model and verifies video input and hidden-state capture. `extract` runs the original model. `pca` fits the PCA-64 probes and writes the reference-layer decision. `package` builds the LoWSP condition, including the eight editable matrices. `smoke` checks the edit interface with a scripted programmer and a two-question development evaluation. The smoke stage still needs a valid API key because it checks that the programmer model is reachable.

To run the programmer, set `approve_spend: true` in `config.yaml`, then:

```bash
python run.py program
python run.py eval
python run.py metrics
```

`program` starts one LoWSP run. The programmer may use at most 5 development evaluations, 40 inspection calls, 70 API requests, and 90 minutes. A patch is accepted only if it meets the frozen development criteria in the packaged `acceptance_criteria.json`. `eval` scores the accepted patch, or the best unsuccessful candidate if no patch was accepted. `metrics` writes `work/metrics.json`.

The full sequence can also be started with:

```bash
python run.py all
```

`all` runs through `smoke`. It continues to `program`, `eval`, and `metrics` only when `approve_spend` is true.

Logs are written to `work/logs/`. Stage outputs stay under `work/`.

## Method details used by the code

- Probe: PCA with 64 components, standard scaling of the PCA features, and logistic regression. Seed 0. Five video-grouped folds.
- Probe examples: probe-pool questions answered Yes by the original model. Label 1 is a false affirmation. Label 0 is a true affirmation.
- Reference layer: selected from probe-pool transfer scores. The final decoder layer is reported and excluded from reference selection.
- Matrix score: absolute value of `(mean_FA - mean_TA) / sqrt(0.5 * (var_FA + var_TA) + 1e-12)`, using discovery false-affirmation and true-affirmation projections onto the selected direction.
- Editable set: six highest-scoring non-final matrices, with absolute projection difference as the tie break, plus both final-block output matrices.
- Weight change limit: cumulative relative Frobenius change of at most 0.25 per edited tensor.
- Held-out sets: EventHallusion, VideoHallucer, VidHal, VidHalluc, and ELV-Halluc, using the split files in `protocol/`.

## Outputs

After a complete run, `work/` contains:

- `samples.pkl` and `train_samples.pkl`: question records built from the datasets
- `stage1/`: original-model predictions and hidden states
- `pca64/`: probe scores, selected directions, and the Stage 1 decision
- `conditions/lowsp_k8/`: packaged prompts, allowlist, and PCA guidance
- `runs/lowsp_k8/`: programmer trajectory, evaluations, and candidate patches
- `eval/`: held-out predictions
- `metrics.json`: dataset metrics for the evaluated patch

These files are produced by a run. They are not part of the release.

## Notes

- Keep dataset videos on the dataset disk. Keep model weights on ext4.
- The held-out evaluation never enters the programmer sandbox. The programmer can evaluate only the discovery and development splits.
- A programming run spends API credit. Check `cost_cap_usd` and `approve_spend` before starting `program`.
- If a stage fails, read the matching log in `work/logs/` and rerun that stage after fixing the cause.
