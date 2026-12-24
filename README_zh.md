<div align="center">

<h1>🧩 SKIM: <u>Ski</u>ll Co<u>m</u>pression</h1>
<h3>面向大语言模型的自适应多分辨率过程性知识压缩框架</h3>

<p>
  <a href="https://arxiv.org/abs/2606.12203"><img src="https://img.shields.io/badge/arXiv-2606.12203-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://iclr.cc/"><img src="https://img.shields.io/badge/ICLR%202027-Accepted%20%F0%9F%8E%89-2171B5?style=for-the-badge" alt="ICLR 2027"></a>
  <a href="https://huggingface.co/datasets/bebr2/SKIM-Data"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20%E6%95%B0%E6%8D%AE%E9%9B%86-SKIM--Data-FFD21E?style=for-the-badge" alt="HF Dataset"></a>
  <a href="https://huggingface.co/bebr2/SKIM-Qwen3-8B-Stage1"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D-Stage%201-FF9D00?style=for-the-badge" alt="Stage 1 Checkpoint"></a>
  <a href="https://huggingface.co/datasets/LittleDinoC/agent-skills"><img src="https://img.shields.io/badge/%E8%AF%AD%E6%96%99-agent--skills-2EA44F?style=for-the-badge" alt="Stage 1 Corpus"></a>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-E5534B?style=for-the-badge" alt="English README"></a>
</p>

<p>
  <b>Changyue Wang</b><sup>1*</sup>,
  <b>Weihang Su</b><sup>1</sup>,
  <b>Qingyao Ai</b><sup>1†</sup>,
  <b>Yichen Tang</b><sup>1</sup>,
  <b>Runzhong Qiao</b><sup>1</sup>,<br>
  <b>Xuancheng Li</b><sup>1</sup>,
  <b>Mo Yu</b><sup>2</sup>,
  <b>Blaze Chen</b><sup>2</sup>,
  <b>Min Zhang</b><sup>1</sup>,
  <b>Yiqun Liu</b><sup>1</sup>
</p>

<p>
  <sup>1</sup>清华大学计算机科学与技术系 &nbsp;&nbsp;·&nbsp;&nbsp; <sup>2</sup>腾讯混元（Tencent Hunyuan）<br>
  <sub><sup>*</sup>本工作完成于腾讯混元实习期间。 &nbsp;&nbsp; <sup>†</sup>通讯作者（<code>aiqy@tsinghua.edu.cn</code>）。</sub>
</p>

<p>
  <a href="#-最新动态">最新动态</a> ·
  <a href="#-核心亮点">核心亮点</a> ·
  <a href="#-主要实验结果">实验结果</a> ·
  <a href="#-预训练权重下载">预训练权重</a> ·
  <a href="#-数据准备">数据准备</a> ·
  <a href="#-三阶段训练">训练流程</a> ·
  <a href="#-评测与离线考试">评测</a> ·
  <a href="#-引用">引用</a>
</p>

<img src="assets/workflow.png" alt="SKIM 整体框架图" width="96%" />

</div>

---

## 📢 最新动态

- **[2026.12]** 🔄 **arXiv v3 与代码同步**：仓库已与最新 arXiv v3 同步，包含软压缩基线评测更新、`exam/analysis.py` 多技能回退条件修复及少量表格与命令行勘误。上述修订不影响论文的任何主要结论以及 SKIM 方法的有效性与统计显著性。
- **[2026.12]** 🎉 **好消息：本文已被 ICLR 2027 录用！** 现已正式开源完整训练与评测代码、Stage 3 任务对齐数据集（[`bebr2/SKIM-Data`](https://huggingface.co/datasets/bebr2/SKIM-Data)）以及 Stage 1 Qwen3-8B 预训练权重（[`bebr2/SKIM-Qwen3-8B-Stage1`](https://huggingface.co/bebr2/SKIM-Qwen3-8B-Stage1)）。

> ⭐ 如果 **SKIM** 对你的科研或 Agent 工程部署有帮助，欢迎点一颗 Star 支持一下！

---

## ✨ 核心亮点

可复用的自然语言技能文件（如 `SKILL.md`）正成为给 LLM Agent 注入工作流与工具协议的主流范式，但每次调用都将完整技能原文塞入上下文会带来显著的 Prefill 延迟与 Token 开销；而传统通用文本压缩方法主要面向事实型文档，极易破坏技能中可执行的过程性逻辑依赖。**SKIM** 通过四项核心设计系统性解决该问题：

- **🎯 过程性保真软压缩**：采用三阶段渐进训练（*技能重构 → 过程性 QA 预热 → 技能任务对齐*），在压缩表示中完整保留分支条件、参数协议与多轮 ReAct 工具调用轨迹。
- **🎚️ 多分辨率前缀截断**：单次离线前向即可把技能编译为一份 512-token 连续软 Token 表示，按需截断前缀即可支持不同预算（`K ∈ {256, 512}`）；在线推理**零压缩器开销**，且全技能共享**单个目标模型 LoRA**（`r=16, alpha=32`），在无技能或回退原文时自动关闭以无损保留基座能力。
- **🧠 无需人工标注的离线分辨率路由**：通过目标模型自出题、自判题的离线考试（Offline Exam），自动为每个技能选择能保持原文执行精度的最小预算（`256`、`512` 或原文回退）。
- **⚡ 显著的精度-效率前沿优势**：固定预算可将技能压缩至原长的 **15%–55%**，在单张 H20 GPU 上实现 **1.84×–2.72× Prefill 加速**，在 Qwen3-8B 与 Phi-4 五大基准上全面领先硬压缩与软压缩基线（LLMLingua-2、DAC、ICAE、500xCompressor、LatentSkill）。

<details>
<summary>🔍 <b>为什么通用文档压缩方法会在过程性技能上失效？</b>（点击展开 ToolQA 实例对比）</summary>
<br>
<div align="center">
  <img src="assets/case.png" alt="事实问答与过程性问答对比案例" width="80%" />
  <p><sub>ICAE 等通用软压缩方法可以从压缩技能中回答简单事实问题，但在依赖多步工具工作流的过程性问题上直接产生幻觉并执行失败；<b>SKIM</b> 能够完整还原并执行全部工具调用步骤。</sub></p>
</div>
</details>

---

## 📊 主要实验结果

<div align="center">
  <img src="assets/tradeoff.png" alt="Token 数量与准确率权衡曲线" width="66%" />
  <p><sub>在 Qwen3-8B 与 Phi-4 双基座、五个基准上的平均准确率 vs. 平均新增技能 Token 数。</sub></p>
</div>

### Golden-Skill 主实验准确率（%）

| 预算档位 | 方法 | Qwen3-8B<br>BigCode | Qwen3-8B<br>CHAMP | Qwen3-8B<br>Logic | Qwen3-8B<br>Theorem | Qwen3-8B<br>ToolQA | Phi-4<br>BigCode | Phi-4<br>CHAMP | Phi-4<br>Logic | Phi-4<br>Theorem | Phi-4<br>ToolQA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *0 tok* | Naive（无技能） | 40.96 | 48.88 | 77.11 | 52.07 | 28.04 | 43.77 | 52.02 | 48.55 | 45.38 | 14.83 |
| *0 tok* | LatentSkill | 40.53 | 52.91 | 71.45 | 41.50 | 10.35 | — | — | — | — | — |
| **256 tok** | 500xCompressor | 33.33 | 19.28 | 69.61 | 28.65 | 10.42 | 15.18 | 32.29 | 47.63 | 40.03 | 21.61 |
| **256 tok** | ICAE | 0.00 | 1.35 | 15.26 | 8.57 | 0.00 | 0.35 | 9.87 | 15.53 | 19.28 | 0.07 |
| **256 tok** | LLMLingua-2 | 40.70 | 52.47 | 82.11 | 58.10 | **36.36** | 43.33 | 56.95 | 52.50 | **45.92** | 14.76 |
| **256 tok** | **SKIM-Fix 256**（`×0.15–0.28`） | **44.21** | **54.26** | **83.16** | **60.24** | 35.66 | **46.58** | **58.74** | **63.16** | 43.78 | **23.08** |
| **512 tok** | LLMLingua-2 | 43.60 | 54.71 | **85.00** | 61.98 | 40.42 | 45.35 | **58.30** | 59.87 | 48.06 | 10.35 |
| **512 tok** | **SKIM-Fix 512**（`×0.30–0.55`） | **45.18** | **61.43** | **85.00** | **64.79** | **43.92** | **49.04** | 57.85 | **74.74** | **48.33** | **26.78** |
| *自适应* | **SKIM-Adaptive**（`τ=0.9`） | **46.93** | **65.92** | **83.68** | **67.87** | **46.92** | **50.35** | **61.88** | **66.97** | **48.73** | **17.27** |
| *原文* | Full Text | 49.30 | 68.16 | 85.26 | 68.81 | 47.97 | 52.19 | 61.43 | 75.66 | 51.14 | 9.79 |

### 推理效率实测（Qwen3-8B，BF16，单卡 NVIDIA H20）

| 配置 | 中位输入 Token 数 | Prefill 延迟（ms） | 首 Token 延迟 TTFT（ms） | Prefill 加速比 |
| :--- | :---: | :---: | :---: | :---: |
| Full Text | 1,276 | 215.6 | 251.9 | 1.00× |
| **SKIM-Fix 256** | **390** | **79.3** | **121.9** | **2.72×** |
| **SKIM-Fix 512** | **646** | **117.3** | **159.1** | **1.84×** |
| **SKIM-Adaptive** | **580** | **109.6** | **151.1** | **1.97×** |

---

## 📁 目录结构

```text
SKIM/
├── code/        # 核心模型（SKIMCompressor / MLPProjector / SKIMModel）、三阶段训练器、推理与 DeepSpeed 配置
├── prepare/     # Stage 1 清洗切分、Stage 2 WikiHow 转换与 Stage 3 合成问答/ReAct 构造脚本
├── exam/        # 离线分辨率选择考试（出题、压缩推理、自判题、自适应路由分析）
├── skill/       # SRA-Bench 与 ToolQA 评测推理入口
├── scripts/     # 参数化三阶段训练与基准评测启动脚本
├── configs/     # 与论文 Table 7 对齐的三阶段 .env 示例配置
└── data/        # Stage 3 数据集（bebr2/SKIM-Data）下载指引
```

---

## ⚙️ 环境安装

```bash
git clone https://github.com/bebr2/SKIM.git
cd SKIM
pip install -r code/requirements.txt
```

---

## 📦 预训练权重下载

我们开源了 **Stage 1**（`stage1_reconstruction`）的 Qwen3-8B 权重——这也是三阶段训练中算力开销最大的阶段，完全基于开源的 [LittleDinoC/agent-skills](https://huggingface.co/datasets/LittleDinoC/agent-skills)（MIT 协议）训练：[`bebr2/SKIM-Qwen3-8B-Stage1`](https://huggingface.co/bebr2/SKIM-Qwen3-8B-Stage1)。下载后可直接作为后续阶段的初始化权重，省去重跑 Stage 1 的算力成本：

```bash
huggingface-cli download bebr2/SKIM-Qwen3-8B-Stage1 --local-dir ./checkpoints/SKIM-Qwen3-8B-Stage1
```

> **关于 Stage 2 / Stage 3 权重的说明**：出于对上游第三方数据许可条款的尊重（Stage 2 预热使用了 WikiHow 语料，Stage 3 基于 Stage 2 权重继续训练），我们不公开发布基于 WikiHow 训练的 Stage 2/3 权重，而是提供完整的训练代码、Stage 1 预训练权重以及 Stage 3 对齐数据，方便社区在本地复现 Stage 2–3 或基于其他开源过程性问答语料继续微调。

---

## 📚 数据准备

### Stage 1：技能重构语料（`LittleDinoC/agent-skills`）

Stage 1 使用开源 Skill 语料 [LittleDinoC/agent-skills](https://huggingface.co/datasets/LittleDinoC/agent-skills)。运行 `prepare/prepare_stage1_data.py` 即可拉取、过滤少于 500 字符的短样本（保留约 60.9k 条技能）并切分训练/验证集：

```bash
python prepare/prepare_stage1_data.py \
  --dataset LittleDinoC/agent-skills \
  --min-chars 500 \
  --val-size 250 \
  --train-output ./prepare/output/stage1_train.jsonl \
  --val-output ./prepare/output/stage1_val.jsonl
```

### Stage 2：过程性 QA 预热

Stage 2 使用与 Stage 3 相同 JSONL 格式（`skill_map` + `messages_list`）的过程性问答数据。你可以从 WikiHow 数据集官方发布渠道（Koupaee & Wang, 2018；例如含 `title`、`text`、`headline` 或 `summary` 列的 `wikihowAll.csv`）获取 CSV 文件后用 `prepare/process_wikihow.py` 一键转换，或直接替换为其他同格式的开源过程性 QA 数据集：

```bash
python prepare/process_wikihow.py \
  --input /path/to/wikihowAll.csv \
  --output ./prepare/output/wikihow_processed.jsonl
```

### Stage 3：技能任务对齐数据（`bebr2/SKIM-Data`）

已为 **Qwen3-8B** 与 **Phi-4** 构造好的 Stage 3 数据集托管于 Hugging Face：[`bebr2/SKIM-Data`](https://huggingface.co/datasets/bebr2/SKIM-Data)：

| 文件名 | 目标模型 | 交互模式 | 样本条数 | 大小 |
| :--- | :--- | :--- | ---: | ---: |
| `stage3_qwen3_8b_direct.jsonl` | Qwen3-8B | 单技能 / 多技能直接问答（Direct QA） | 65,694 | 943 MiB |
| `stage3_qwen3_8b_react.jsonl` | Qwen3-8B | 多轮 ReAct 工具调用轨迹 | 244 | 5.5 MiB |
| `stage3_phi4_direct.jsonl` | Phi-4 (14B) | 单技能 / 多技能直接问答（Direct QA） | 65,564 | 856 MiB |
| `stage3_phi4_react.jsonl` | Phi-4 (14B) | 多轮 ReAct 工具调用轨迹 | 8 | 164 KiB |

一键下载至 `./data/` 目录（`configs/stage3_alignment.env.example` 已默认指向该路径）：

```bash
huggingface-cli download bebr2/SKIM-Data --repo-type dataset --local-dir ./data
```

<details>
<summary>🛠️ <b>针对新基座模型从头合成 Stage 3 数据（可选）</b></summary>

配置评估器与目标模型对应的 `OPENAI_API_KEY` / `OPENAI_API_BASE` 后依次运行：

```bash
python prepare/evaluate_skills.py \
  --input-file ./prepare/output/stage1_train.jsonl \
  --output-file ./prepare/output/skill_analysis.jsonl

python prepare/skill_split.py \
  --input-file ./prepare/output/skill_analysis.jsonl \
  --corpus-file ./prepare/output/stage1_train.jsonl \
  --output-file ./prepare/output/skill_splits.jsonl

python prepare/generate_answer.py \
  --analysis-file ./prepare/output/skill_analysis.jsonl \
  --origin-file ./prepare/output/stage1_train.jsonl \
  --split-file ./prepare/output/skill_splits.jsonl \
  --direct-output ./prepare/output/stage3_direct_raw.jsonl \
  --react-output ./prepare/output/stage3_react_raw.jsonl

python prepare/clean_answer_output.py \
  --input ./prepare/output/stage3_direct_raw.jsonl \
  --output ./data/stage3_direct.jsonl \
  --tokenizer Qwen/Qwen3-8B
```

</details>

---

## 🚀 三阶段训练

复制各阶段示例配置文件，按需填写 `PRIOR_CHECKPOINT` 后启动训练（默认启用 DeepSpeed ZeRO-2，8 卡全局 Batch Size = 192，对齐论文 Table 7；单卡或普通 `torchrun` 调试可设 `USE_DEEPSPEED=false`）：

```bash
# Stage 1：技能重构（或直接下载 bebr2/SKIM-Qwen3-8B-Stage1 跳过）
cp configs/stage1_reconstruction.env.example configs/stage1.env
bash scripts/train_stage1_reconstruction.sh configs/stage1.env

# Stage 2：过程性 QA 预热（设置 PRIOR_CHECKPOINT=./checkpoints/SKIM-Qwen3-8B-Stage1）
cp configs/stage2_warmup.env.example configs/stage2.env
bash scripts/train_stage2_warmup.sh configs/stage2.env

# Stage 3：技能任务对齐（设置 PRIOR_CHECKPOINT=./outputs/stage2_warmup/checkpoint-XXXX）
cp configs/stage3_alignment.env.example configs/stage3.env
bash scripts/train_stage3_alignment.sh configs/stage3.env
```

所有阶段均默认在 `bfloat16` 下联合训练多分辨率 `K ∈ {256, 512}` 前缀截断，并支持按训练损失早停（Stage 1 阈值 `0.002`，Stage 3 阈值 `0.25`）。

<details>
<summary>📐 <b>模块化权重结构与离线模型路径覆盖</b></summary>

每个保存的权重目录包含：
- `skim_checkpoint.json`（模型元信息、Projector 维度、分辨率列表及 `skill_qa_lora` 配置；兼容旧版 `zoom_checkpoint.json` / `phase15_lora`）
- `compressor/model.safetensors`
- `q_projector/model.safetensors`
- `llm/model.safetensors`（Stage 3 开启 LoRA / LLM 训练时保存）

在离线环境或使用本地模型路径时，可通过 `--compressor_model /local/path --llm_model /local/path`（或在 shell 脚本中导出 `COMPRESSOR_MODEL` / `LLM_MODEL`）覆盖 `skim_checkpoint.json` 中记录的基座模型 ID。

</details>

---

## 🧪 评测与离线考试

### 1. SRA-Bench 与 ToolQA 下游评测

将 `SKILLRAG_ROOT` 指向本地 SRA-Bench / SkillRAG 目录，传入你的 Stage 3 权重目录（如 `./outputs/stage3_alignment`）：

```bash
# Golden-skill 固定预算评测（BF16）
bash scripts/run_sra_bench.sh ./outputs/stage3_alignment skim golden_skill compress 512
bash scripts/run_sra_bench.sh ./outputs/stage3_alignment skim golden_skill compress 256

# Full-text 与 Naive 基线（按论文 Section 3.5 自动关闭 LoRA 恢复原生基座）
bash scripts/run_sra_bench.sh ./outputs/stage3_alignment skim golden_skill full_text 512
bash scripts/run_sra_bench.sh ./outputs/stage3_alignment skim naive naive 512

# Retrieval 压力测试与 ToolQA 多轮评测
bash scripts/run_sra_bench_retrieval.sh ./outputs/stage3_alignment skim 5 compress 512
bash scripts/run_toolqa.sh ./outputs/stage3_alignment skim golden_skill compress 512
```

所有路径与并发参数均支持环境变量覆盖（`RESULTS_DIR`、`CORPUS_PATH`、`RETRIEVAL_ROOT`、`TOOLQA_DATA_DIR`、`GPUS_PER_WORKER`、`COMPRESSOR_MODEL`、`LLM_MODEL`、`RUN_MODE`、`MPNET_PATH`）。

### 2. 离线分辨率选择考试（`SKIM-Adaptive`）

```bash
python exam/generate_questions.py --config exam/config.questions.example.json
python exam/run_inference_via_skill_compiler.py --config exam/config.infer.example.json
python exam/judge_answers.py --config exam/config.judge.example.json

# 结合下游 sragents evaluate 结果按阈值 tau = 0.9 计算自适应路由指标：
python exam/analysis.py \
  --tokenizer_path Qwen/Qwen3-8B \
  --eval_result_map_config_path exam/config.analysis.example.json \
  --corpus_path ./external/SkillRAG/data/bench/corpus/corpus.json \
  --exam_summary_path ./exam/output/judge_summary.json \
  --compress_accuracy_threshold 0.9
```

---

## 📝 引用

如果 **SKIM** 对你的研究有所启发，欢迎引用我们的论文：

```bibtex
@misc{wang2026adaptivemultiresolutionproceduralknowledge,
      title={Adaptive Multi-Resolution Procedural Knowledge Compression for Large Language Models}, 
      author={Changyue Wang and Weihang Su and Qingyao Ai and Yichen Tang and Runzhong Qiao and Xuancheng Li and Mo Yu and Blaze Chen and Min Zhang and Yiqun Liu},
      year={2026},
      eprint={2606.12203},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2606.12203}, 
}
```
