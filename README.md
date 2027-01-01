<div align="center">

<h1>LoWSP: Localized Weight-Space Programming for Mitigating Hallucination in Video Large Language Models</h1>

<p>
  <a href="https://khawar-islam.github.io/"><b>Khawar Islam</b></a> &nbsp;·&nbsp;
  <b>Aryan Yazdan Parast</b> &nbsp;·&nbsp;
  <b>Soyoun Won</b> &nbsp;·&nbsp;
  <a href="https://scholar.google.com/citations?user=xE_0DiwAAAAJ"><b>Naveed Akhtar</b></a>
</p>

<p>Computer Vision Research Lab, The University of Melbourne, Australia</p>

![arXiv](https://img.shields.io/badge/arXiv-coming_soon-b31b1b?logo=arxiv&logoColor=white)
![Project Page](https://img.shields.io/badge/Project_Page-coming_soon-2563eb)
[![Video](https://img.shields.io/badge/Video-3_min-d9621c)](assets/LoWSP_video.mp4)
[![Model](https://img.shields.io/badge/Model-Qwen3.5--0.8B-ffd21e?logo=huggingface)](https://huggingface.co/Qwen/Qwen3.5-0.8B)
[![License](https://img.shields.io/badge/License-Apache_2.0-0b7a5e)](LICENSE)

<img src="assets/framework.gif" width="100%" alt="Animation of the LoWSP framework. A PCA probe finds a hallucination direction, the output matrices are scored along it, and an LLM programmer edits only the localized matrices.">

<p><b>LoWSP finds the weights behind hallucination in a Video-LLM and lets an LLM edit only those.</b><br>
No gradient training, no adapters, no activation steering, and nothing extra at test time.</p>

</div>

## News

- **[2027.01]** Code for Qwen3.5-0.8B is released.

## Video

<div align="center">
<a href="assets/LoWSP_video.mp4"><img src="assets/video_thumbnail.jpg" width="70%" alt="Watch the three-minute LoWSP overview video"></a>
<br><sub>Three-minute overview with synthetic narration. Click to watch.</sub>
</div>

## Method

1. **Find the signal.** A PCA-64 probe reads the hidden state before the model answers and separates a false "yes" from a correct "yes".
2. **Find the weights.** Every output matrix is scored along the probe direction. Only 8 of 48 stay editable.
3. **Edit the weights.** An LLM programmer inspects the weights, edits only these 8 matrices and tests each edit on a development set, at most five times.

<div align="center">
<img src="assets/localization.gif" width="80%" alt="Scores of the 48 output matrices of Qwen3.5-0.8B, with the 8 editable matrices in green">
<br><sub>Scores of the 48 output matrices of Qwen3.5-0.8B. Green matrices can be edited.</sub>
</div>

## Results

Balanced accuracy (%, higher is better) on held-out videos, averaged over three runs.

<table align="center">
<thead>
<tr><th rowspan="2" align="left">Method</th><th colspan="2">Qwen3.5-0.8B</th><th colspan="2">SmolVLM2-500M</th></tr>
<tr><th>VideoHallucer</th><th>VidHalluc</th><th>VideoHallucer</th><th>VidHalluc</th></tr>
</thead>
<tbody>
<tr><td>Original model</td><td align="center">63.6</td><td align="center"><ins>84.5</ins></td><td align="center">52.7</td><td align="center">60.0</td></tr>
<tr><td>Unlocalized WSP</td><td align="center"><ins>67.9</ins></td><td align="center">84.4</td><td align="center"><ins>57.0</ins></td><td align="center"><ins>68.2</ins></td></tr>
<tr><td><b>LoWSP (Ours)</b></td><td align="center"><b>71.2</b></td><td align="center"><b>87.2</b></td><td align="center"><b>60.9</b></td><td align="center"><b>70.6</b></td></tr>
</tbody>
</table>

Further models, variants, metrics and ablations are in the paper, which will be linked here. This release runs Qwen3.5-0.8B.

## Quick Start

**1. Install.** You need Linux, one CUDA GPU and Python 3.10 or newer.

```bash
git clone https://github.com/khawar-islam/LoWSP.git
cd LoWSP
pip install -r requirements.txt
```

**2. Prepare the data.** Put the five benchmarks in one folder.

```text
LMUData/
├── EventHallusion/
├── VideoHallucer/
├── VidHal/
├── VidHalluc/
└── ELV-Halluc/
```

**3. Configure.** Set `model_path` and `lmu_data` in `config.yaml`, and export the key of the programmer.

```bash
cp config.example.yaml config.yaml
export OPENAI_API_KEY="YOUR_KEY"
python run.py check
```

**4. Run.** The first command stops before any paid programming run.

```bash
python run.py all        # data, hidden states, PCA-64, localization, smoke test
```

Then set `approve_spend: true` in `config.yaml` and start the programmer.

```bash
python run.py program    # edit the weights (spends API credit, capped by cost_cap_usd)
python run.py eval       # test the edited model on held-out videos
python run.py metrics    # write work/metrics.json
```

## Documentation

<details>
<summary><b>All stages</b></summary>

| Stage | What it does |
|---|---|
| `check` | Checks config, model, datasets, protocol files, imports, GPU tool and key. |
| `prepare-data` | Writes the fixed splits under `work/`. |
| `model-check` | Loads the model and verifies video input and hidden-state capture. |
| `extract` | Runs the original model and saves predictions, logits and hidden states. |
| `pca` | Fits the PCA-64 probes and selects the reference layer and direction. |
| `package` | Scores the matrices and builds the LoWSP condition with 8 editable matrices. |
| `smoke` | Tests the edit interface with a scripted programmer. It needs a valid API key. |
| `program` | Starts one LoWSP run. |
| `eval` | Evaluates the accepted patch, or the best candidate if none was accepted. |
| `metrics` | Writes `work/metrics.json`. |

`python run.py all` runs the stages up to `smoke`, and continues to `metrics` only when `approve_spend` is true.

</details>

<details>
<summary><b>Configuration</b></summary>

| Key | Meaning |
|---|---|
| `model_path` | Local Qwen3.5-0.8B folder on an ext4 disk. |
| `lmu_data` | Dataset root. A relative path starts from the repository root. |
| `work_dir` | Output folder, default `work`. |
| `programmer_model` | Default `gpt-6.3-astra`. |
| `approve_spend` | Keep `false` until you want to pay for a programming run. |
| `cost_cap_usd` | Spending cap of one programming run. |
| `shards`, `gpu` | Keep `shards: 1` on a single GPU. `gpu` is the GPU index. |

The key can also be stored in `llm_key.txt` as `gpt = "YOUR_KEY"`. Do not commit `config.yaml`, `llm_key.txt` or `work/`.

</details>

<details>
<summary><b>Method settings</b></summary>

- **Probe.** PCA with 64 components, standard scaling and logistic regression, seed 0, five video-grouped folds. It uses questions that the original model answered with "yes". Label 1 is a false affirmation (FA) and label 0 is a true affirmation (TA).
- **Reference layer.** Selected from the probe-pool transfer scores. The final layer is reported but not selected.
- **Matrix score.** `|mean_FA - mean_TA| / sqrt(0.5 * (var_FA + var_TA) + 1e-12)` of the projections onto the direction.
- **Editable set.** The six non-final matrices with the highest score and both output matrices of the final block. The other matrices stay readable.
- **Budget.** At most 5 development evaluations, 40 inspection calls, 70 API requests and 90 minutes.
- **Edit size.** The relative Frobenius change of each matrix is at most 0.25.
- **Acceptance.** The criteria are frozen in `templates/acceptance_criteria.json`. The programmer never sees the held-out evaluation.
- **Prompt.** `templates/PROMPT.md` followed by `templates/KICKOFF.md`, filled by the `package` stage.

</details>

<details>
<summary><b>Outputs</b></summary>

| Path in `work/` | Content |
|---|---|
| `samples.pkl`, `train_samples.pkl` | Question records built from the datasets |
| `stage1/` | Predictions and hidden states of the original model |
| `pca64/` | Probe scores, directions and the selected layer |
| `conditions/lowsp_k8/` | Prompts, editable matrices and PCA guidance |
| `runs/lowsp_k8/` | Programmer trajectory, evaluations and patches |
| `eval/`, `metrics.json` | Held-out predictions and metrics |
| `logs/` | One log per stage |

The release holds code, fixed splits and prompt templates. It does not hold results, trajectories, patches or keys.

</details>

<details>
<summary><b>Troubleshooting</b></summary>

- **Loading the weights fails.** Keep the model on ext4. NTFS cannot memory-map safetensors files.
- **A stage fails.** Read its log in `work/logs/`, fix the cause and run that stage again.

</details>

## Citation

```bibtex
@misc{islam2027lowsp,
  title        = {LoWSP: Localized Weight-Space Programming for Mitigating Hallucination in Video Large Language Models},
  author       = {Khawar Islam and Aryan Yazdan Parast and Soyoun Won and Naveed Akhtar},
  year         = {2027},
  howpublished = {\url{https://github.com/khawar-islam/LoWSP}}
}
```

## Acknowledgements

This code builds on [VLMEvalKit](https://github.com/open-compass/VLMEvalKit). Weight-space programming was introduced in [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming). We thank the authors of [EventHallusion](https://arxiv.org/abs/2409.16597), [VideoHallucer](https://github.com/patrick-tssn/VideoHallucer), [VidHal](https://github.com/Lookuz/VidHal), [VidHalluc](https://people-robots.github.io/vidhalluc) and [ELV-Halluc](https://github.com/hlsv02/ELV-Halluc).

## License

The code is released under the [Apache 2.0 License](LICENSE). Datasets and model weights keep their own licenses.
