# Stage 3 Skill Task Alignment Data

The Stage 3 datasets are hosted on Hugging Face at **[bebr2/SKIM-Data](https://huggingface.co/datasets/bebr2/SKIM-Data)** (moved off Git LFS so cloning the code repository remains lightweight).

## Download

```bash
huggingface-cli download bebr2/SKIM-Data --repo-type dataset --local-dir ./data
```

This downloads all four Stage 3 JSONL files into `./data/`:

- `stage3_qwen3_8b_direct.jsonl` (65,694 records)
- `stage3_qwen3_8b_react.jsonl` (244 records)
- `stage3_phi4_direct.jsonl` (65,564 records)
- `stage3_phi4_react.jsonl` (8 records)
