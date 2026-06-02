# CLAUDE.md

This file gives Claude Code the context needed to assist with this project effectively.

---

## Project Overview

A hands-on LLM fine-tuning learning project. The goal is to learn fine-tuning by doing. 
Current focus: **Gemma 4 E4B LoRA fine-tuning on Apple Silicon via MLX**.

---

## Environment

- **Machine**: MacBook Pro M4, 48GB unified memory
- **Python package manager**: `uv` — always use `uv add` / `uv run`, never `pip`
- **Framework**: `mlx-vlm` for multimodal inference and fine-tuning
- **Model**: `mlx-community/gemma-4-e4b-it-4bit` (cached in HuggingFace hub)

---

## Project Structure

```
finetune/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── data/
│   ├── train.jsonl       # SFT training data
│   └── valid.jsonl       # Validation data
├── models/               # Local model weights (if any)
├── adapters/             # LoRA adapter output
└── scripts/              # Helper scripts
```

---

## Key Commands

```bash
# Run inference
uv run mlx_vlm generate \
  --model mlx-community/gemma-4-e4b-it-4bit \
  --prompt "your prompt here" \
  --max-tokens 200

# Run fine-tuning (once data is ready)
uv run mlx_lm.lora --config lora_config.yaml

# Fuse adapter into base model
uv run mlx_lm.fuse \
  --model mlx-community/gemma-4-e4b-it-4bit \
  --adapter-path ./adapters \
  --save-path ./models/gemma-4-e4b-finetuned
```

---

## Data Format

SFT data uses messages JSONL format. Each line:

```jsonl
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

`data/train.jsonl` — training samples
`data/valid.jsonl` — held-out validation samples (5–10% of total)

---

## What to Watch During Training

| Metric | Healthy | Action |
|---|---|---|
| `train loss` | Steadily decreasing | — |
| `val loss` | Slowly decreasing | — |
| `val loss` rising | Overfitting | Stop immediately (Ctrl+C) |
| `tokens/sec` dropping | Memory pressure | Check with `asitop` |

---

## Principles

- Learn by doing — run first, understand later
- No math prerequisites needed at this stage
- Data quality > data quantity
- val loss > train loss in importance
- The goal is business application, not academic exercise
