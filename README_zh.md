<div align="center">

<h1>🎯 UNO: <u>U</u>ser Log-Drive<u>n</u> <u>O</u>ptimization</h1>
<h3>基于用户交互日志的大语言模型系统持续优化框架</h3>

<p>
  <a href="https://arxiv.org/abs/2602.06470"><img src="https://img.shields.io/badge/arXiv-2602.06470-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://iclr.cc/"><img src="https://img.shields.io/badge/ICLR%202027-Accepted%20%F0%9F%8E%89-2171B5?style=for-the-badge" alt="ICLR 2027"></a>
  <a href="https://github.com/THUIR/MemoryBench"><img src="https://img.shields.io/badge/%E8%AF%84%E6%B5%8B%E5%9F%BA%E5%87%86-MemoryBench-2EA44F?style=for-the-badge&logo=github&logoColor=white" alt="MemoryBench"></a>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-E5534B?style=for-the-badge" alt="English README"></a>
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
  <sup>1</sup>清华大学计算机科学与技术系 &nbsp;&nbsp;·&nbsp;&nbsp; <sup>2</sup>TikTok<br>
  <sub><code>cy-wang24@mails.tsinghua.edu.cn</code> &nbsp;&nbsp;·&nbsp;&nbsp; <sup>†</sup>通讯作者（<code>aiqy@tsinghua.edu.cn</code>）</sub>
</p>

<p>
  <a href="#-最新动态">最新动态</a> ·
  <a href="#-核心亮点">核心亮点</a> ·
  <a href="#-主要实验结果">实验结果</a> ·
  <a href="#-代码结构">代码结构</a> ·
  <a href="#-环境与资源准备">环境准备</a> ·
  <a href="#-快速开始">快速开始</a> ·
  <a href="#-评测说明">评测</a> ·
  <a href="#-引用">引用</a>
</p>

<img src="assets/workflow.png" alt="UNO 整体框架图" width="96%" />

</div>

---

## 📢 最新动态

- **[2026.12]** 🎉 **好消息：本文已被 ICLR 2027 录用！** 现已开源完整端到端代码（日志蒸馏、双特征聚类、认知鸿沟评估、Expert/Critic LoRA 训练与推理聚合），并在 [`raw-result/`](raw-result/) 中提供 Qwen3-8B 在 MemoryBench 上的原始预测与评测汇总。
- **[2026.02]** 📄 预印本已发布至 [arXiv:2602.06470](https://arxiv.org/abs/2602.06470)。

> ⭐ 如果 **UNO** 对你的持续学习或用户日志驱动大模型优化研究有帮助，欢迎点一颗 Star 支持！

---

## ✨ 核心亮点

线上部署的大语言模型系统每天都在积累海量真实用户交互日志，其中蕴含丰富的过程性反馈知识。但直接拿原始日志微调或塞进 RAG / Memory 系统往往适得其反——根源在于日志的非结构化噪声、任务异构性以及 **Signal-or-Noise Dilemma**（模型在超出自身认知边界的区域无法区分“高价值难题”与“有害噪声”）。**UNO** 通过四项核心设计系统性破解该问题：

- **📝 规则蒸馏与偏好对构建**：从多轮非结构化用户反馈中过滤无效噪声、提炼半结构化可执行规则，并按规则改写原回答构造偏好对数据。
- **🗂️ 非对称双特征聚类**：训练期拼接 Query 与规则嵌入执行 Ward 层次聚类，解耦异构任务与反馈模式；推理期仅用 Query 空间质心路由，无需规则输入即可完成匹配。
- **🧭 认知鸿沟评估 + 模拟性能验证器**：训练前通过轻量级重排模型（`Qwen3-Reranker-0.6B`）预过滤高风险簇节省算力，训练后通过基于真实用户规则的模拟验证器（Simulated Verifier）对 Expert LoRA 把关，兼顾效率与防退化安全。
- **⚡ 双路径经验模块（Primary + Reflective）**：低鸿沟且通过验证的簇直接部署 **Expert LoRA**（`Primary Path`，零额外输入 Token）；高鸿沟或未通过验证的簇自动回退至 **Critic LoRA**（`Reflective Path`），以“生成建议 → 改写初稿”的方式安全利用日志信号。同时提供纯主路径轻量版 **UNO-Single**，适配严苛延迟场景。

<details>
<summary>🔍 <b>Primary 与 Reflective 双路径在推理时如何工作？</b>（点击展开 JuDGE 刑事判决书案例）</summary>
<br>
<div align="center">
  <img src="assets/case.png" alt="UNO 在 JuDGE 数据集上的推理案例" width="84%" />
  <p><sub>在中文刑事判决书生成任务（<b>JuDGE</b>，Short-Long）上，<b>Reflective Path</b> 通过 Critic LoRA 针对初稿给出具体法律改进建议并二次改写，<b>Primary Path</b> 则直接由 Expert LoRA 输出更完备的判决文书。</sub></p>
</div>
</details>

---

## 📊 主要实验结果

### MemoryBench 主实验结果（Table 1）

采用 MemoryBench 官方聚合指标（$\uparrow$）：**Norm-Score**（min–max 归一化）与 **Z-Score**。每列最优**加粗**，次优<u>下划线</u>。

| 基座模型 | 类别 | 方法 | Short-Long<br>Norm / Z | Short-Short<br>Norm / Z | Long-Long<br>Norm / Z | Long-Short<br>Norm / Z |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Qwen3-8B** | — | Base | 74.43 / -9.52 | 72.35 / -2.31 | 63.41 / 14.87 | 46.94 / 6.02 |
| | RAG | Embedding | 73.22 / -17.04 | 72.96 / 4.21 | 62.04 / 7.58 | 48.41 / <u>12.29</u> |
| | RAG | BM25 | 74.54 / -8.83 | 72.71 / 3.50 | 61.49 / 6.50 | 48.40 / 10.87 |
| | Memory | MemOS | 72.29 / -23.07 | 66.57 / -27.26 | 57.95 / -7.71 | 47.14 / -12.16 |
| | Memory | ReMem | 71.95 / -25.55 | 70.80 / -7.69 | 59.09 / -4.30 | 43.78 / -7.70 |
| | Memory | A-Mem | 70.36 / -35.02 | 70.15 / -10.89 | 60.55 / 2.22 | 47.94 / 5.91 |
| | Memory | Mem0 | 68.25 / -51.93 | 61.07 / -48.34 | 58.29 / -5.70 | — / — |
| | Memory | MemoryOS | 74.62 / -8.96 | 70.56 / -5.68 | 45.96 / -59.89 | 38.51 / -24.87 |
| | Training | SDPO（使用 UNO 数据） | 70.35 / -35.09 | 68.75 / -28.07 | 50.54 / -39.93 | 44.53 / -24.24 |
| | Training | DPO（使用 UNO 数据） | 70.39 / -34.68 | 72.89 / -8.77 | 61.65 / 6.87 | 47.14 / 2.30 |
| | Training | SFT（使用 UNO 数据） | 69.95 / -37.85 | 75.03 / 5.42 | 62.24 / 8.98 | <u>48.80</u> / 7.00 |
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
| | Training | SDPO（使用 UNO 数据） | 66.44 / -64.43 | 62.55 / -103.62 | 47.88 / -50.87 | 34.19 / -75.07 |
| | Training | DPO（使用 UNO 数据） | 67.17 / -58.71 | 71.85 / <u>-16.77</u> | 52.54 / -36.95 | 32.59 / -54.20 |
| | Training | SFT（使用 UNO 数据） | 66.97 / -60.05 | 70.43 / -34.00 | 55.63 / -24.44 | 38.97 / -30.81 |
| | Training | **UNO-Single** | <u>69.61</u> / <u>-43.08</u> | <u>72.91</u> / -18.04 | <u>57.14</u> / <u>-17.10</u> | <u>47.16</u> / <u>1.93</u> |
| | Training | **UNO** | **70.66** / **-36.69** | **73.19** / **-15.94** | **57.84** / **-13.62** | **52.60** / **18.40** |

### 效率-性能权衡 & 真实人类日志评测（WildFB）

<div align="center">
  <img src="assets/tradeoff.png" alt="效率与性能权衡图" width="96%" />
  <p><sub><b>Figure 2：</b>Qwen3-8B 上性能（Norm-Score）vs. 额外输入 Token 数（UNO-Single）及在线推理耗时（完整 UNO），越靠左上越优。</sub></p>
  <br>
  <img src="assets/wildfb.png" alt="WildFB 胜率对比" width="76%" />
  <p><sub><b>Figure 3：</b>真实人类交互日志（<b>WildFB</b>）上相对原始回答的胜率（%），由 WildReward-8B 评测。</sub></p>
</div>

---

## 📁 代码结构

```text
UNO/
├── run.sh                           # 一键全流程入口（init -> primary -> reflective -> aggregate）
├── requirements.txt                 # 经验证的 Python 依赖
├── assets/                          # README 配图
├── raw-result/                      # Qwen3-8B 在 MemoryBench 上的 UNO / UNO-Single 原始预测与汇总
└── code/
    ├── main_init_test.py            # Step 1：生成基座模型初始测试回答
    ├── main.py                      # Step 2：规则蒸馏、改写、聚类、认知鸿沟打分、Expert LoRA 训练与验证
    ├── generate_rules.py            # 抽取含反馈 / 无反馈规则集
    ├── revise_answer_multiple.py    # 基于规则与反馈生成候选改写回答
    ├── judge.py                     # 基于用户规则的 LLM-as-Judge 评分与验证器
    ├── cluster_a.py                 # 非对称双特征 Ward 层次聚类与 Query 空间路由
    ├── hinfo.py                     # 基于 Qwen3-Reranker-0.6B 的认知鸿沟评估
    ├── generate_val_answer.py       # 对 Expert LoRA 各 epoch 生成验证集回答
    ├── generate_test_answer.py      # 基于 vLLM 运行时 LoRA 加载的测试推理
    ├── main_reverse_user.py         # Step 3：Critic LoRA 训练与 Reflective 路径推理
    ├── get_rule_train_data.py       # 将蒸馏规则转换为 Critic SFT 训练数据
    ├── get_revise_test.py           # Reflective 两阶段推理（Critic 提建议 -> 基座模型改写）
    ├── aggregate_uno_outputs.py     # Step 4：整合 Primary / Reflective / init 输出为最终结果
    ├── prompts.py                   # 提示词模板与 JSON Schema
    ├── vllm_client.py               # vLLM 推理客户端与运行时 LoRA 挂载管理
    └── train/
        ├── dpo_sft.sh               # Expert LoRA（DPO + NLL）DeepSpeed ZeRO-3 训练脚本
        ├── dpo_sft_train.py         # TRL DPOTrainer 入口
        ├── dpo_dataset.py           # 按簇切分的偏好数据集
        ├── sft.sh                   # Critic LoRA（SFT）DeepSpeed ZeRO-3 训练脚本
        ├── sft_rules.py             # TRL SFTTrainer 入口
        ├── sft_dataset.py           # 按簇切分的 Critic SFT 数据集
        ├── utils.py                 # 数据划分与预处理工具
        └── ds_config.json           # DeepSpeed ZeRO-3 配置
```

---

## ⚙️ 环境与资源准备

```bash
git clone https://github.com/bebr2/UNO.git
cd UNO
conda create -n uno python=3.11.14
conda activate uno
pip install -r requirements.txt
```

### 所需本地资源

请提前准备以下本地模型与 [MemoryBench](https://github.com/THUIR/MemoryBench) 数据：

- `Qwen3-8B`（含 `qwen3_nonthinking.jinja` 模板）
- `Qwen3-Embedding-0.6B`
- `Qwen3-Reranker-0.6B`
- MemoryBench 数据集（`MEMORYBENCH_PATH`）与 `configs/datasets`（`CONFIG_PATH`）

预期模型目录结构：

```text
$LLM_PATH/
├── Qwen3-8B/
│   └── qwen3_nonthinking.jinja
├── Qwen3-Embedding-0.6B/
└── Qwen3-Reranker-0.6B/
```

运行前设置环境变量：

```bash
export HOME_PATH=/path/to/parent/of/UNO       # 例如仓库在 /data/code/UNO，则设为 /data/code
export LLM_PATH=/path/to/model_root
export MEMORYBENCH_PATH=/path/to/MemoryBench-dataset
export CONFIG_PATH=/path/to/MemoryBench/configs/datasets
```

---

## 🚀 快速开始

### 1. 启动 vLLM 服务

在另一个终端启动支持运行时 LoRA 挂载的 vLLM 服务（默认监听 `http://localhost:8000/v1/chat/completions`）：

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

### 2. 运行 UNO 完整流程

在仓库根目录执行：

```bash
MODEL_NAME=Qwen3-8B \
DATA_TYPE=Long-Long \
OUTPUT_ROOT_PATH=./UNO/code/output_Qwen3-8B_Long-Long_uno_release \
SMALL_TEST=false \
bash run.sh
```

`run.sh` 会依次执行四个阶段：
1. `main_init_test.py`：生成基座模型初始测试回答。
2. `main.py`：规则蒸馏、候选改写与评分、双特征聚类、认知鸿沟打分、Expert LoRA 训练、模拟验证及主路径测试生成（测试路由默认传入 `unseen_threshold=1.2`，离群样本回退至基座模型）。
3. `main_reverse_user.py`：训练 Critic LoRA 并生成 Reflective 路径测试回答。
4. `aggregate_uno_outputs.py`：整合生成 `uno_single_test_results.json`、`uno_test_results.json` 与路径选择元数据 `uno_path_selection.json`。

> **实现说明（科研便利性 vs. 最高效部署）：** 本仓库的 `main.py` 和 `main_reverse_user.py` 默认会先对全部簇分别训练 Expert LoRA 与 Critic LoRA，直到最后的 `aggregate_uno_outputs.py` 才依据 cognitive gap 与验证集胜率做路径选择。这一设计主要是为了科研复现与消融分析方便（如扫描阈值、对比 Primary/Reflective 路径及 UNO/UNO-Single 而无需重训），并非算力最省的最高效部署方案；实际部署时可严格按论文 Algorithm 1 对高 gap 簇（`min_novelty_score >= 0.45`）直接跳过 Expert 训练、对验证通过的 Primary 簇跳过 Critic 训练。

如需快速冒烟检查环境（非论文复现）：

```bash
SMALL_TEST=true bash run.sh
```

<details>
<summary>📐 <b>论文统一默认超参数（全模型、全任务共享，无逐项调参）</b></summary>

| 超参数 | 默认值 | 说明 |
| :--- | :---: | :--- |
| 聚类距离阈值 | `4` | Ward 层次聚类停止阈值（`distance_threshold`） |
| 认知鸿沟阈值（`τ*`） | `0.45` | 簇级 `min_novelty_score` 预过滤阈值（`Qwen3-Reranker-0.6B`） |
| 验证器胜率阈值（`γ`） | `0.53` | 经过 BLEU 过滤后接受 Expert LoRA 的最低验证胜率 |
| BLEU-4 下限阈值 | `0.05` | 过滤空回答或严重偏离原分布的退化生成 |
| 验证器采样次数 | `3` | 每条验证样本采样 3 次取均值 |
| LoRA rank / alpha / dropout | `64 / 128 / 0.05` | 挂载于 `q/k/v/o/up/down/gate_proj` |
| 训练 Epoch / 学习率 | `8 / 5e-4` | Cosine 调度，等效 batch size `32`（4 卡，`bf16`） |
| Expert DPO / NLL 权重 / `β` | `0.5 / 0.5 / 0.1` | 最大长度 `12,000`（Expert）/ `8,000`（Critic） |
| 推理温度 | `0.1` | 与 MemoryBench 官方评测保持一致 |

</details>

---

## 🧪 评测说明

最终输出保存在：

```text
$HOME_PATH/$OUTPUT_ROOT_PATH/$DATA_TYPE/cluster/
├── uno_single_test_results.json
├── uno_test_results.json
└── uno_path_selection.json
```

请按照 [MemoryBench 官方评测流程](https://github.com/THUIR/MemoryBench) 评测上述输出文件。仓库内的 [`raw-result/`](raw-result/) 目录同时附带了论文中 Qwen3-8B 在 MemoryBench 上的原始预测与汇总结果供对照。

> **扩展至 Phi-4 或其他模型**：请先使用 MemoryBench 生成对应模型的用户交互日志，再保持 `MODEL_NAME`、模型路径、vLLM `--served-model-name` 与 `INIT_OUTPUT_ROOT_PATH` 一致即可运行。

---

## 📝 引用

如果 **UNO** 对你的研究有帮助，欢迎引用我们的论文：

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
