<div align="center">

<h1>🧩 SKIM: <u>Ski</u>ll Co<u>m</u>pression</h1>
<h3>Adaptive Multi-Resolution Procedural Knowledge Compression for Large Language Models</h3>

<p>
  <a href="https://arxiv.org/abs/2606.12203"><img src="https://img.shields.io/badge/arXiv-2606.12203-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://iclr.cc/"><img src="https://img.shields.io/badge/ICLR%202027-Accepted%20%F0%9F%8E%89-2171B5?style=for-the-badge" alt="ICLR 2027"></a>
  <a href="https://huggingface.co/datasets/bebr2/SKIM-Data"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-SKIM--Data-FFD21E?style=for-the-badge" alt="HF Dataset"></a>
  <a href="https://huggingface.co/bebr2/SKIM-Qwen3-8B-Stage1"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoint-Stage%201-FF9D00?style=for-the-badge" alt="Stage 1 Checkpoint"></a>
  <a href="https://huggingface.co/datasets/LittleDinoC/agent-skills"><img src="https://img.shields.io/badge/Corpus-agent--skills-2EA44F?style=for-the-badge" alt="Stage 1 Corpus"></a>
  <a href="README_zh.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E4%B8%AD%E6%96%87%E6%96%87%E6%A1%A3-E5534B?style=for-the-badge" alt="中文文档"></a>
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
  <sup>1</sup>Department of Computer Science and Technology, Tsinghua University &nbsp;&nbsp;·&nbsp;&nbsp; <sup>2</sup>Tencent Hunyuan<br>
  <sub><sup>*</sup>Work done during an internship at Tencent Hunyuan. &nbsp;&nbsp; <sup>†</sup>Corresponding author (<code>aiqy@tsinghua.edu.cn</code>).</sub>
</p>

<p>
  <a href="#-news">News</a> ·
  <a href="#-highlights">Highlights</a> ·
  <a href="#-main-results">Results</a> ·
  <a href="#-pretrained-checkpoint">Checkpoint</a> ·
  <a href="#-data-preparation">Data</a> ·
  <a href="#-training">Training</a> ·
  <a href="#-evaluation">Evaluation</a> ·
  <a href="#-citation">Citation</a>
</p>

<img src="assets/workflow.png" alt="SKIM Framework Overview" width="96%" />

</div>

---

## 📢 News

- **[2026.12]** 🔄 **arXiv v3 & Code Sync**: Synced the repository with the latest arXiv v3 manuscript, including updated soft-compression baseline evaluations, a multi-skill fallback fix in `exam/analysis.py`, and minor table/CLI corrections. These revisions do not affect any main conclusions, nor the effectiveness or statistical significance of SKIM.
- **[2026.12]** 🎉 **SKIM has been accepted to ICLR 2027!** We have released the full training/evaluation codebase, the Stage 3 alignment dataset ([`bebr2/SKIM-Data`](https://huggingface.co/datasets/bebr2/SKIM-Data)), and the Stage 1 Qwen3-8B checkpoint ([`bebr2/SKIM-Qwen3-8B-Stage1`](https://huggingface.co/bebr2/SKIM-Qwen3-8B-Stage1)).

> ⭐ If you find **SKIM** useful for your research or agent deployments, please consider starring this repository!

---

## ✨ Highlights

Reusable natural-language skills (e.g., `SKILL.md`) are widely used to equip LLM agents with workflows and tool protocols, yet injecting full skill texts on every invocation incurs heavy prefill latency and token cost. Generic prompt compressors target factual documents and break executable dependencies inside procedural skills. **SKIM** solves this with four key designs:

- **🎯 Procedural-Fidelity Soft Compression**: A progressive three-stage training pipeline (*Skill Reconstruction → Procedural QA Warm-Up → Skill Task Alignment*) preserves step-by-step logic, argument schemas, and multi-turn ReAct tool execution.
- **🎚️ Multi-Resolution Prefix Truncation**: A single offline forward pass encodes any skill into one 512-token continuous artifact whose prefix (`K ∈ {256, 512}`) serves multiple compression budgets on demand—with **zero online compressor overhead** and a **single shared target-LLM LoRA** (`r=16, alpha=32`) that deactivates cleanly on full-text/no-skill queries.
- **🧠 Label-Free Offline Resolution Selection**: An automated self-judgment exam routes each skill to the smallest token budget (`256`, `512`, or full-text fallback) that preserves full-text execution accuracy.
- **⚡ Strong Accuracy–Efficiency Frontier**: Compresses skills to **15%–55%** of their original length, achieving **1.84×–2.72× prefill speedup** on Qwen3-8B while consistently outperforming hard and soft compression baselines (LLMLingua-2, DAC, ICAE, 500xCompressor, LatentSkill).

<details>
<summary>🔍 <b>Why do generic document compressors fail on procedural skills?</b> (Click to view ToolQA case study)</summary>
<br>
<div align="center">
  <img src="assets/case.png" alt="Factual vs Procedural Question Case Study" width="80%" />
  <p><sub>Generic soft compressors like ICAE can answer simple factual questions from a compressed skill, yet hallucinate and fail on procedural queries that depend on multi-step tool workflows. <b>SKIM</b> faithfully executes the full tool trajectory.</sub></p>
</div>
</details>

---

## 📊 Main Results

<div align="center">
  <img src="assets/tradeoff.png" alt="Token-Accuracy Tradeoff" width="66%" />
  <p><sub>Average accuracy vs. average added skill tokens across both backbones (Qwen3-8B & Phi-4) and all five benchmarks.</sub></p>
</div>

### Golden-Skill Benchmark Accuracy (%)

| Budget | Method | Qwen3-8B<br>BigCode | Qwen3-8B<br>CHAMP | Qwen3-8B<br>Logic | Qwen3-8B<br>Theorem | Qwen3-8B<br>ToolQA | Phi-4<br>BigCode | Phi-4<br>CHAMP | Phi-4<br>Logic | Phi-4<br>Theorem | Phi-4<br>ToolQA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *0 tok* | Naive (No Skill) | 40.96 | 48.88 | 77.11 | 52.07 | 28.04 | 43.77 | 52.02 | 48.55 | 45.38 | 14.83 |
| *0 tok* | LatentSkill | 40.53 | 52.91 | 71.45 | 41.50 | 10.35 | — | — | — | — | — |
| **256 tok** | 500xCompressor | 33.33 | 19.28 | 69.61 | 28.65 | 10.42 | 15.18 | 32.29 | 47.63 | 40.03 | 21.61 |
| **256 tok** | ICAE | 0.00 | 1.35 | 15.26 | 8.57 | 0.00 | 0.35 | 9.87 | 15.53 | 19.28 | 0.07 |
| **256 tok** | LLMLingua-2 | 40.70 | 52.47 | 82.11 | 58.10 | **36.36** | 43.33 | 56.95 | 52.50 | **45.92** | 14.76 |
| **256 tok** | **SKIM-Fix 256** (`×0.15–0.28`) | **44.21** | **54.26** | **83.16** | **60.24** | 35.66 | **46.58** | **58.74** | **63.16** | 43.78 | **23.08** |
| **512 tok** | LLMLingua-2 | 43.60 | 54.71 | **85.00** | 61.98 | 40.42 | 45.35 | **58.30** | 59.87 | 48.06 | 10.35 |
| **512 tok** | **SKIM-Fix 512** (`×0.30–0.55`) | **45.18** | **61.43** | **85.00** | **64.79** | **43.92** | **49.04** | 57.85 | **74.74** | **48.33** | **26.78** |
| *Variable* | **SKIM-Adaptive** (`τ=0.9`) | **46.93** | **65.92** | **83.68** | **67.87** | **46.92** | **50.35** | **61.88** | **66.97** | **48.73** | **17.27** |
| *Full* | Full Text | 49.30 | 68.16 | 85.26 | 68.81 | 47.97 | 52.19 | 61.43 | 75.66 | 51.14 | 9.79 |

### Inference Efficiency (Qwen3-8B, BF16, Single NVIDIA H20 GPU)

| Setting | Median Input Tokens | Prefill Latency (ms) | TTFT (ms) | Prefill Speedup |
| :--- | :---: | :---: | :---: | :---: |
| Full Text | 1,276 | 215.6 | 251.9 | 1.00× |
| **SKIM-Fix 256** | **390** | **79.3** | **121.9** | **2.72×** |
| **SKIM-Fix 512** | **646** | **117.3** | **159.1** | **1.84×** |
| **SKIM-Adaptive** | **580** | **109.6** | **151.1** | **1.97×** |

---

## 📁 Repository Structure

```text
SKIM/
├── code/        # SKIM model (SKIMCompressor, MLPProjector, SKIMModel), 3-stage trainers, inference & DeepSpeed configs
├── prepare/     # Stage 1 filtering, Stage 2 WikiHow converter, and Stage 3 synthetic skill QA/ReAct pipeline
├── exam/        # Offline resolution-selection exam (question gen, inference, self-judgment, adaptive routing analysis)
├── skill/       # SRA-Bench & ToolQA benchmark inference runner
├── scripts/     # Parameterized launchers for Stages 1–3 training and benchmark evaluation
├── configs/     # Paper-aligned example .env files (Table 7 hyperparameters)
└── data/        # Instructions to fetch Stage 3 JSONL datasets from Hugging Face (bebr2/SKIM-Data)
```

---

## ⚙️ Installation

```bash
git clone https://github.com/bebr2/SKIM.git
cd SKIM
pip install -r code/requirements.txt
```

---

## 📦 Pretrained Checkpoint

We release the **Stage 1** (`stage1_reconstruction`) Qwen3-8B checkpoint—the most compute-intensive stage of the three-stage pipeline, trained purely on [LittleDinoC/agent-skills](https://huggingface.co/datasets/LittleDinoC/agent-skills) (MIT)—at [`bebr2/SKIM-Qwen3-8B-Stage1`](https://huggingface.co/bebr2/SKIM-Qwen3-8B-Stage1), so you can directly initialize subsequent stages without re-running Stage 1:

```bash
huggingface-cli download bebr2/SKIM-Qwen3-8B-Stage1 --local-dir ./checkpoints/SKIM-Qwen3-8B-Stage1
```

> **Note on Stage 2 & Stage 3 Checkpoints**: To respect upstream third-party data licensing terms (Stage 2 warm-up uses WikiHow procedural articles, and Stage 3 initializes from Stage 2), we do not publicly redistribute Stage 2 or Stage 3 weights trained on WikiHow. Instead, we provide the complete training codebase, the Stage 1 checkpoint, and the Stage 3 alignment dataset so researchers can easily reproduce Stages 2–3 locally or continue training with any permissively licensed procedural QA corpus.

---

## 📚 Data Preparation

### Stage 1: Skill Reconstruction (`LittleDinoC/agent-skills`)

Stage 1 uses the open-source skill corpus [LittleDinoC/agent-skills](https://huggingface.co/datasets/LittleDinoC/agent-skills). Run `prepare/prepare_stage1_data.py` to download it, filter out skills shorter than 500 characters (~60.9k retained skills), and split into train/val JSONL files:

```bash
python prepare/prepare_stage1_data.py \
  --dataset LittleDinoC/agent-skills \
  --min-chars 500 \
  --val-size 250 \
  --train-output ./prepare/output/stage1_train.jsonl \
  --val-output ./prepare/output/stage1_val.jsonl
```

### Stage 2: Procedural QA Warm-Up

Stage 2 uses procedural QA pairs in the same JSONL schema (`skill_map` + `messages_list`) as Stage 3. Obtain the WikiHow dataset from its official release (Koupaee & Wang, 2018; e.g., `wikihowAll.csv` with `title`, `text`, and `headline`/`summary` columns) and convert it with `prepare/process_wikihow.py` (or substitute any open procedural QA dataset formatted in the same JSONL schema):

```bash
python prepare/process_wikihow.py \
  --input /path/to/wikihowAll.csv \
  --output ./prepare/output/wikihow_processed.jsonl
```

### Stage 3: Skill Task Alignment (`bebr2/SKIM-Data`)

Pre-built Stage 3 datasets for **Qwen3-8B** and **Phi-4** are hosted on Hugging Face at [`bebr2/SKIM-Data`](https://huggingface.co/datasets/bebr2/SKIM-Data):

| File | Target LLM | Interaction Mode | Records | Size |
| :--- | :--- | :--- | ---: | ---: |
| `stage3_qwen3_8b_direct.jsonl` | Qwen3-8B | Direct skill QA (single- & multi-skill) | 65,694 | 943 MiB |
| `stage3_qwen3_8b_react.jsonl` | Qwen3-8B | Multi-turn ReAct tool-use trajectories | 244 | 5.5 MiB |
| `stage3_phi4_direct.jsonl` | Phi-4 (14B) | Direct skill QA (single- & multi-skill) | 65,564 | 856 MiB |
| `stage3_phi4_react.jsonl` | Phi-4 (14B) | Multi-turn ReAct tool-use trajectories | 8 | 164 KiB |

Download directly into `./data/` (referenced by `configs/stage3_alignment.env.example`):

```bash
huggingface-cli download bebr2/SKIM-Data --repo-type dataset --local-dir ./data
```

<details>
<summary>🛠️ <b>Regenerating Stage 3 Data from Scratch for a New Target Model (Optional)</b></summary>

Configure `OPENAI_API_KEY` / `OPENAI_API_BASE` for the evaluator and target LLM endpoints, then run:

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

## 🚀 Training

Copy the example config for each stage, set `PRIOR_CHECKPOINT` for Stages 2–3, and run the launcher scripts (DeepSpeed ZeRO-2 enabled by default, global batch size 192 on 8 GPUs matching Paper Table 7; set `USE_DEEPSPEED=false` for single-GPU / plain `torchrun` runs):

```bash
# Stage 1: Skill Reconstruction (or skip by downloading bebr2/SKIM-Qwen3-8B-Stage1)
cp configs/stage1_reconstruction.env.example configs/stage1.env
bash scripts/train_stage1_reconstruction.sh configs/stage1.env

# Stage 2: Procedural QA Warm-Up (set PRIOR_CHECKPOINT=./checkpoints/SKIM-Qwen3-8B-Stage1)
cp configs/stage2_warmup.env.example configs/stage2.env
bash scripts/train_stage2_warmup.sh configs/stage2.env

# Stage 3: Skill Task Alignment (set PRIOR_CHECKPOINT=./outputs/stage2_warmup/checkpoint-XXXX)
cp configs/stage3_alignment.env.example configs/stage3.env
bash scripts/train_stage3_alignment.sh configs/stage3.env
```

All stages train jointly over multi-resolution prefix budgets `K ∈ {256, 512}` in `bfloat16` with loss-based early stopping (`0.002` for Stage 1, `0.25` for Stage 3).

<details>
<summary>📐 <b>Modular Checkpoint Format & Offline Model Overrides</b></summary>

Each saved checkpoint directory contains:
- `skim_checkpoint.json` (model metadata, projector dimensions, resolution list, and `skill_qa_lora` config; legacy `zoom_checkpoint.json` / `phase15_lora` is also supported)
- `compressor/model.safetensors`
- `q_projector/model.safetensors`
- `llm/model.safetensors` (Stage 3, when LoRA/LLM training is enabled)

When running offline or with local model mirrors, pass `--compressor_model /local/path --llm_model /local/path` (or export `COMPRESSOR_MODEL` / `LLM_MODEL` for shell scripts) to override base model IDs stored in `skim_checkpoint.json`.

</details>

---

## 🧪 Evaluation

### 1. SRA-Bench & ToolQA Benchmark Evaluation

Set `SKILLRAG_ROOT` to a local SRA-Bench / SkillRAG checkout and pass your trained Stage 3 checkpoint directory (e.g., `./outputs/stage3_alignment`):

```bash
# Golden-skill fixed-budget evaluation (BF16)
bash scripts/run_sra_bench.sh ./outputs/stage3_alignment skim golden_skill compress 512
bash scripts/run_sra_bench.sh ./outputs/stage3_alignment skim golden_skill compress 256

# Full-text & Naive baselines (LoRA auto-deactivated on unmodified base LLM per Section 3.5)
bash scripts/run_sra_bench.sh ./outputs/stage3_alignment skim golden_skill full_text 512
bash scripts/run_sra_bench.sh ./outputs/stage3_alignment skim naive naive 512

# Retrieval stress test & ToolQA multi-turn evaluation
bash scripts/run_sra_bench_retrieval.sh ./outputs/stage3_alignment skim 5 compress 512
bash scripts/run_toolqa.sh ./outputs/stage3_alignment skim golden_skill compress 512
```

All paths and worker settings can be configured via environment variables (`RESULTS_DIR`, `CORPUS_PATH`, `RETRIEVAL_ROOT`, `TOOLQA_DATA_DIR`, `GPUS_PER_WORKER`, `COMPRESSOR_MODEL`, `LLM_MODEL`, `RUN_MODE`, `MPNET_PATH`).

### 2. Offline Resolution-Selection Exam (`SKIM-Adaptive`)

```bash
python exam/generate_questions.py --config exam/config.questions.example.json
python exam/run_inference_via_skill_compiler.py --config exam/config.infer.example.json
python exam/judge_answers.py --config exam/config.judge.example.json

# Combine exam routing (tau = 0.9) with downstream `sragents evaluate` JSONs:
python exam/analysis.py \
  --tokenizer_path Qwen/Qwen3-8B \
  --eval_result_map_config_path exam/config.analysis.example.json \
  --corpus_path ./external/SkillRAG/data/bench/corpus/corpus.json \
  --exam_summary_path ./exam/output/judge_summary.json \
  --compress_accuracy_threshold 0.9
```

---

## 📝 Citation

If you find **SKIM** helpful in your research, please consider citing our paper:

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
