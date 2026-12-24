<div align="center">

<h1>🎯 UNO: <u>U</u>ser Log-Drive<u>n</u> <u>O</u>ptimization</h1>
<h3>Improve Large Language Model Systems with User Logs</h3>

<p>
  <a href="https://arxiv.org/abs/2602.06470"><img src="https://img.shields.io/badge/arXiv-2602.06470-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://iclr.cc/"><img src="https://img.shields.io/badge/ICLR%202027-Accepted%20%F0%9F%8E%89-2171B5?style=for-the-badge" alt="ICLR 2027"></a>
  <a href="https://github.com/THUIR/MemoryBench"><img src="https://img.shields.io/badge/Benchmark-MemoryBench-2EA44F?style=for-the-badge&logo=github&logoColor=white" alt="MemoryBench"></a>
  <a href="README_zh.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E4%B8%AD%E6%96%87%E6%96%87%E6%A1%A3-E5534B?style=for-the-badge" alt="中文文档"></a>
</p>

<p>
  <b>Changyue Wang</b><sup>1,2</sup>,
  <b>Weihang Su</b><sup>1,2</sup>,
  <b>Qingyao Ai</b><sup>1†</sup>,
  <b>Xingzhao Yue</b><sup>2</sup>,<br>
  <b>Rui Zhang</b><sup>2</sup>,
  <b>Xiaojia Chang</b><sup>2</sup>,
  <b>Yiqun Liu</b><sup>1</sup>
</p>

<p>
  <sup>1</sup>Department of Computer Science and Technology, Tsinghua University &nbsp;&nbsp;·&nbsp;&nbsp; <sup>2</sup>TikTok<br>
  <sub><code>cy-wang24@mails.tsinghua.edu.cn</code> &nbsp;&nbsp;·&nbsp;&nbsp; <sup>†</sup>Corresponding author (<code>aiqy@tsinghua.edu.cn</code>)</sub>
</p>

<p>
  <a href="#-news">News</a> ·
  <a href="#-highlights">Highlights</a> ·
  <a href="#-main-results">Results</a> ·
  <a href="#-repository-structure">Structure</a> ·
  <a href="#-installation">Installation</a> ·
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-evaluation">Evaluation</a> ·
  <a href="#-citation">Citation</a>
</p>

<img src="assets/workflow.png" alt="UNO Framework Overview" width="96%" />

</div>

---

## 📢 News

- **[2026.12]** 🎉 **UNO has been accepted to ICLR 2027!** We have released the full end-to-end preprocessing, clustering, cognitive gap assessment, Expert/Critic LoRA training, and inference pipeline, along with Qwen3-8B MemoryBench prediction artifacts in [`raw-result/`](raw-result/).
- **[2026.02]** 📄 Preprint released on [arXiv:2602.06470](https://arxiv.org/abs/2602.06470).

> ⭐ If you find **UNO** helpful for your research on continual learning or user log-driven LLM optimization, please consider starring this repository!

---

## ✨ Highlights

Deployed LLM systems accumulate massive raw user interaction logs containing valuable procedural feedback, yet naively training on them or injecting them via RAG/memory systems often degrades performance due to unstructured noise, task heterogeneity, and the **Signal-or-Noise Dilemma** (inability to separate hard novel knowledge from harmful noise). **UNO** addresses this with four unified designs:

- **📝 Rule Distillation & Preference Construction**: Filters noisy multi-turn user dialogues into semi-structured, actionable rule sets and synthesizes rule-guided preference pairs directly from raw logs.
- **🗂️ Asymmetric Dual-Feature Clustering**: Clusters logs jointly by query and rule embeddings (`Ward` linkage) to decouple heterogeneous tasks and feedback patterns, while computing query-space centroids for rule-free routing at inference time.
- **🧭 Cognitive Gap Assessment & Simulated Verification**: Uses a lightweight reranker (`Qwen3-Reranker-0.6B`) to pre-filter high-risk clusters before training and a rule-grounded simulated verifier to gate Expert LoRAs after training—combining cost savings with noise robustness.
- **⚡ Dual-Path Experience Modules (`Primary` + `Reflective`)**: Low-gap, verified clusters deploy an **Expert LoRA** (`Primary Path`, zero extra input tokens) for direct generation; high-gap or unverified clusters fall back to a **Critic LoRA** (`Reflective Path`) that critiques and refines the base LLM's initial draft without risking parameter collapse. We also offer **UNO-Single** (Primary Path only) for strictly latency-constrained deployments.

<details>
<summary>🔍 <b>How do Primary and Reflective Experience Modules behave at inference time?</b> (Click to view JuDGE legal case study)</summary>
<br>
<div align="center">
  <img src="assets/case.png" alt="UNO Inference Case Study on JuDGE" width="84%" />
  <p><sub>On a Chinese criminal judgment task (<b>JuDGE</b>, Short-Long), the <b>Reflective Path</b> uses the Critic LoRA to supply targeted legal revision suggestions before regenerating, while the <b>Primary Path</b> directly generates an enhanced judgment via its Expert LoRA.</sub></p>
</div>
</details>

---

## 📊 Main Results

### MemoryBench Main Results (Table 1)

Performance is measured by MemoryBench's aggregate metrics ($\uparrow$): **Norm-Score** (min–max normalized) and **Z-Score**. Best results are **bolded**; second-best are <u>underlined</u>.

| Backbone | Type | Method | Short-Long<br>Norm / Z | Short-Short<br>Norm / Z | Long-Long<br>Norm / Z | Long-Short<br>Norm / Z |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Qwen3-8B** | — | Base | 74.43 / -9.52 | 72.35 / -2.31 | 63.41 / 14.87 | 46.94 / 6.02 |
| | RAG | Embedding | 73.22 / -17.04 | 72.96 / 4.21 | 62.04 / 7.58 | 48.41 / <u>12.29</u> |
| | RAG | BM25 | 74.54 / -8.83 | 72.71 / 3.50 | 61.49 / 6.50 | 48.40 / 10.87 |
| | Memory | MemOS | 72.29 / -23.07 | 66.57 / -27.26 | 57.95 / -7.71 | 47.14 / -12.16 |
| | Memory | ReMem | 71.95 / -25.55 | 70.80 / -7.69 | 59.09 / -4.30 | 43.78 / -7.70 |
| | Memory | A-Mem | 70.36 / -35.02 | 70.15 / -10.89 | 60.55 / 2.22 | 47.94 / 5.91 |
| | Memory | Mem0 | 68.25 / -51.93 | 61.07 / -48.34 | 58.29 / -5.70 | — / — |
| | Memory | MemoryOS | 74.62 / -8.96 | 70.56 / -5.68 | 45.96 / -59.89 | 38.51 / -24.87 |
| | Training | SDPO (w/ UNO Data) | 70.35 / -35.09 | 68.75 / -28.07 | 50.54 / -39.93 | 44.53 / -24.24 |
| | Training | DPO (w/ UNO Data) | 70.39 / -34.68 | 72.89 / -8.77 | 61.65 / 6.87 | 47.14 / 2.30 |
| | Training | SFT (w/ UNO Data) | 69.95 / -37.85 | 75.03 / 5.42 | 62.24 / 8.98 | <u>48.80</u> / 7.00 |
| | Training | **UNO-Single** | <u>76.36</u> / <u>2.99</u> | <u>75.82</u> / <u>15.89</u> | <u>63.77</u> / <u>15.66</u> | 46.81 / 5.34 |
| | Training | **UNO** | **77.09** / **7.16** | **76.26** / **21.54** | **64.23** / **17.74** | **49.99** / **13.49** |
| **Phi-4** | — | Base | 66.67 / -63.21 | 72.17 / -21.81 | 57.07 / -17.36 | 46.46 / -1.59 |
| | RAG | Embedding | 66.27 / -64.57 | 72.82 / -20.79 | 54.43 / -28.63 | 42.91 / -9.62 |
| | RAG | BM25 | 69.33 / -44.72 | 71.03 / -30.36 | 53.67 / -31.60 | 43.26 / -15.07 |
| | Memory | MemOS | 67.96 / -53.78 | 67.40 / -40.49 | 53.71 / -31.43 | 42.83 / -26.43 |
| | Memory | ReMem | 66.66 / -61.81 | 58.51 / -92.61 | 47.72 / -54.90 | 38.78 / -35.81 |
| | Memory | A-Mem | 67.27 / -57.95 | 70.40 / -29.58 | 53.22 / -32.94 | 39.69 / -34.26 |
| | Memory | Mem0 | 68.81 / -48.25 | 65.11 / -58.86 | 52.23 / -37.53 | — / — |
| | Memory | MemoryOS | 22.44 / -350.94 | 49.72 / -256.49 | 24.23 / -161.25 | 25.59 / -89.25 |
| | Training | SDPO (w/ UNO Data) | 66.44 / -64.43 | 62.55 / -103.62 | 47.88 / -50.87 | 34.19 / -75.07 |
| | Training | DPO (w/ UNO Data) | 67.17 / -58.71 | 71.85 / <u>-16.77</u> | 52.54 / -36.95 | 32.59 / -54.20 |
| | Training | SFT (w/ UNO Data) | 66.97 / -60.05 | 70.43 / -34.00 | 55.63 / -24.44 | 38.97 / -30.81 |
| | Training | **UNO-Single** | <u>69.61</u> / <u>-43.08</u> | <u>72.91</u> / -18.04 | <u>57.14</u> / <u>-17.10</u> | <u>47.16</u> / <u>1.93</u> |
| | Training | **UNO** | **70.66** / **-36.69** | **73.19** / **-15.94** | **57.84** / **-13.62** | **52.60** / **18.40** |

### Efficiency–Performance Trade-off & Real-World Logs (WildFB)

<div align="center">
  <img src="assets/tradeoff.png" alt="Efficiency vs Performance Trade-off" width="96%" />
  <p><sub><b>Figure 2:</b> Performance (Norm-Score) vs. extra input tokens (UNO-Single) and online inference latency (full UNO) on Qwen3-8B. Better methods lie upper-left.</sub></p>
  <br>
  <img src="assets/wildfb.png" alt="WildFB Win Rate Comparison" width="76%" />
  <p><sub><b>Figure 3:</b> Win rates (%) against original responses on real human interaction logs (<b>WildFB</b>), evaluated by WildReward-8B.</sub></p>
</div>

---

## 📁 Repository Structure

```text
UNO/
├── run.sh                           # End-to-end 4-step launcher (init -> primary -> reflective -> aggregate)
├── requirements.txt                 # Tested Python dependencies
├── assets/                          # Figures for README
├── raw-result/                      # Qwen3-8B MemoryBench prediction & summary files for UNO / UNO-Single
└── code/
    ├── main_init_test.py            # Step 1: Base/init test response generation
    ├── main.py                      # Step 2: Rule distillation, revision, clustering, gap scoring, Expert LoRA & validation
    ├── generate_rules.py            # Extract feedback-conditioned and no-feedback rule sets
    ├── revise_answer_multiple.py    # Generate rule-guided revised candidate answers
    ├── judge.py                     # Rule-grounded LLM-as-Judge scorer (candidate selection & verifier)
    ├── cluster_a.py                 # Asymmetric dual-feature Ward agglomerative clustering & query-space routing
    ├── hinfo.py                     # Cognitive gap scoring via Qwen3-Reranker-0.6B
    ├── generate_val_answer.py       # Validation generation across Expert LoRA epochs
    ├── generate_test_answer.py      # Test-time inference with vLLM runtime LoRA loading
    ├── main_reverse_user.py         # Step 3: Critic LoRA training and Reflective Path inference
    ├── get_rule_train_data.py       # Convert distilled rules into Critic SFT training data
    ├── get_revise_test.py           # Two-stage Reflective Path generation (Critic suggestion -> revision)
    ├── aggregate_uno_outputs.py     # Step 4: Merge Primary/Reflective/init outputs into UNO & UNO-Single
    ├── prompts.py                   # Prompt templates and JSON schemas
    ├── vllm_client.py               # vLLM OpenAI-compatible client & runtime LoRA adapter manager
    └── train/
        ├── dpo_sft.sh               # DeepSpeed ZeRO-3 launcher for Expert LoRA (DPO + NLL)
        ├── dpo_sft_train.py         # TRL DPOTrainer entrypoint
        ├── dpo_dataset.py           # Cluster-scoped preference dataset
        ├── sft.sh                   # DeepSpeed ZeRO-3 launcher for Critic LoRA (SFT)
        ├── sft_rules.py             # TRL SFTTrainer entrypoint
        ├── sft_dataset.py           # Cluster-scoped Critic SFT dataset
        ├── utils.py                 # Data splitting & preprocessing helpers
        └── ds_config.json           # DeepSpeed ZeRO-3 configuration
```

---

## ⚙️ Installation

```bash
git clone https://github.com/bebr2/UNO.git
cd UNO
conda create -n uno python=3.11.14
conda activate uno
pip install -r requirements.txt
```

### Required Local Resources

Prepare the following local models and [MemoryBench](https://github.com/THUIR/MemoryBench) assets:

- `Qwen3-8B` (with `qwen3_nonthinking.jinja`)
- `Qwen3-Embedding-0.6B`
- `Qwen3-Reranker-0.6B`
- MemoryBench dataset (`MEMORYBENCH_PATH`) and `configs/datasets` (`CONFIG_PATH`)

Expected model directory layout:

```text
$LLM_PATH/
├── Qwen3-8B/
│   └── qwen3_nonthinking.jinja
├── Qwen3-Embedding-0.6B/
└── Qwen3-Reranker-0.6B/
```

Export paths before running:

```bash
export HOME_PATH=/path/to/parent/of/UNO       # e.g., /data/code if repo is /data/code/UNO
export LLM_PATH=/path/to/model_root
export MEMORYBENCH_PATH=/path/to/MemoryBench-dataset
export CONFIG_PATH=/path/to/MemoryBench/configs/datasets
```

---

## 🚀 Quick Start

### 1. Start vLLM Server

Start vLLM with runtime LoRA loading enabled in a separate terminal (served at `http://localhost:8000/v1/chat/completions`):

```bash
export MODEL_NAME=Qwen3-8B
export VLLM_BATCH_INVARIANT=1
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True

CUDA_VISIBLE_DEVICES=4,5,6,7 vllm serve "$LLM_PATH/$MODEL_NAME" \
  --served-model-name "$MODEL_NAME" \
  --tensor-parallel-size 4 \
  --enable-lora \
  --max-lora-rank 64 \
  --chat-template "$LLM_PATH/$MODEL_NAME/qwen3_nonthinking.jinja"
```

### 2. Run the Full UNO Pipeline

From the repository root:

```bash
MODEL_NAME=Qwen3-8B \
DATA_TYPE=Long-Long \
OUTPUT_ROOT_PATH=./UNO/code/output_Qwen3-8B_Long-Long_uno_release \
SMALL_TEST=false \
bash run.sh
```

`run.sh` executes all four stages sequentially:
1. `main_init_test.py` — generate base/init test responses.
2. `main.py` — distill rules, generate & score revised answers, cluster logs, compute cognitive gaps, train Expert LoRAs, run simulated verification, and generate Primary-path test answers (routing test queries with `unseen_threshold=1.2` so outliers fall back to the base model).
3. `main_reverse_user.py` — train Critic LoRAs and generate Reflective-path test answers.
4. `aggregate_uno_outputs.py` — combine Primary, Reflective, and init predictions into `uno_single_test_results.json`, `uno_test_results.json`, and `uno_path_selection.json`.

> **Implementation Note (Research Convenience vs. Compute-Optimal Deployment):** In this release, `main.py` and `main_reverse_user.py` train Expert and Critic LoRAs across all clusters first and perform cognitive-gap / verifier path selection at the final `aggregate_uno_outputs.py` step. This deferred-selection design is intentional for research and ablation convenience (allowing threshold sweeps and Primary/Reflective/UNO-Single/UNO comparisons without retraining), rather than the most compute-efficient production schedule. In deployment, high-gap clusters (`min_novelty_score >= 0.45`) can directly skip Expert training and validated Primary clusters can skip Critic training following Algorithm 1 in the paper.

For a fast environment smoke test (not a paper-result reproduction):

```bash
SMALL_TEST=true bash run.sh
```

<details>
<summary>📐 <b>Default Paper Hyperparameters (Shared Across All Models & Tasks)</b></summary>

| Parameter | Default Value | Description |
| :--- | :---: | :--- |
| Clustering distance threshold | `4` | Ward linkage stopping threshold (`distance_threshold`) |
| Cognitive gap threshold (`τ*`) | `0.45` | Cluster-level `min_novelty_score` threshold (`Qwen3-Reranker-0.6B`) |
| Verifier win-rate threshold (`γ`) | `0.53` | Minimum BLEU-gated validation win rate to accept an Expert LoRA |
| Verifier BLEU-4 floor | `0.05` | Pre-filter threshold against collapsed / degenerate generations |
| Verifier judge samples | `3` | Number of judge samples averaged per validation item |
| LoRA rank / alpha / dropout | `64 / 128 / 0.05` | Applied to `q/k/v/o/up/down/gate_proj` |
| Epochs / Learning rate | `8 / 5e-4` | Cosine schedule, effective batch size `32` (4 GPUs, `bf16`) |
| Expert DPO / NLL weights / `β` | `0.5 / 0.5 / 0.1` | Max sequence length `12,000` (Expert) / `8,000` (Critic) |
| Inference temperature | `0.1` | Consistent with MemoryBench evaluation |

</details>

---

## 🧪 Evaluation

Final outputs are written to:

```text
$HOME_PATH/$OUTPUT_ROOT_PATH/$DATA_TYPE/cluster/
├── uno_single_test_results.json
├── uno_test_results.json
└── uno_path_selection.json
```

Evaluate generated responses using the official [MemoryBench Evaluation Workflow](https://github.com/THUIR/MemoryBench). For reference, the original Qwen3-8B MemoryBench predictions and summaries are included in [`raw-result/`](raw-result/).

> **Using Phi-4 or Other Backbones**: Generate the corresponding model-specific user interaction logs via MemoryBench first, then keep `MODEL_NAME`, `$LLM_PATH/$MODEL_NAME`, the vLLM `--served-model-name`, and `INIT_OUTPUT_ROOT_PATH` consistent.

---

## 📝 Citation

If you find **UNO** useful for your research, please consider citing our paper:

```bibtex
@misc{wang2026improvelargelanguagemodel,
      title={Improve Large Language Model Systems with User Logs}, 
      author={Changyue Wang and Weihang Su and Qingyao Ai and Xingzhao Yue and Rui Zhang and Xiaojia Chang and Yiqun Liu},
      year={2026},
      eprint={2602.06470},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2602.06470}, 
}
```
