# LLM Fine-Tuning: A Hands-On Primer

*Notes distilled from a first hands-on LoRA fine-tuning session on Gemma 4 E4B (MLX, Apple M4).*

---

## 0. The Project at a Glance

We fine-tuned `mlx-community/gemma-4-e4b-it-4bit` with LoRA on **50 hand-written automotive short-video script samples** (Chinese 抖音 style). The goal was not to ship a model — it was to **build intuition** by running the full pipeline end-to-end and observing what happens.

What we ran:
- 50 training samples + 5 validation samples (10% holdout)
- LoRA rank 8, learning rate 1e-4, batch size 1, 4 epochs (200 iters)
- Training time: ~5 minutes on M4 48GB
- Trainable params: 20.35M / 7993M = **0.255%** of the model

What we observed (the punchline):
- **Train loss dropped from 4.19 → 0.30** (clear staircase pattern across epoch boundaries)
- Style transfer worked beautifully (model learned all the formatting templates and opening hooks)
- Factual accuracy collapsed (model hallucinated nonsense like "fuel range of 2,100,000 km")

This document captures the lessons, framed as a study guide.

---

## 1. The Two Orthogonal Axes

The single most important mental model to internalize:

> **SFT defines *what* the model learns. LoRA defines *how* the weights are updated.**

They are not alternatives. They are two independent dimensions:

```
                              ┌─ Full Fine-tuning  (updates 100% of weights)
"HOW" the weights move        │
(parameter-update strategy)   ├─ LoRA              (updates ~0.25%)
                              │
                              ├─ QLoRA / Adapters / Prefix-tuning
                              └─

                              ┌─ Pre-training      (raw text, predict next token)
                              │
"WHAT" the model learns       ├─ SFT               (instruction → response pairs)
(training objective)          │
                              ├─ DPO / ORPO / KTO  (preference data)
                              │
                              └─ RLHF / GRPO       (online RL with rewards)
```

Any combination is valid:
- **SFT + Full fine-tuning** → official "Instruct" models from labs
- **SFT + LoRA** ← **what we did**
- **DPO + LoRA** → cheap preference alignment
- **GRPO + LoRA** → DeepSeek R1's recipe (small scale)

**Diagnostic shortcut**:
- Data is `(input, output)` pairs → SFT
- Data is `(input, good_output, bad_output)` triples → DPO/ORPO
- Data is unlabeled text → Pre-training

---

## 2. How LoRA Actually Works

The math, in one line:

```
Original layer:  y = W · x          (W is a huge dense matrix, e.g. 2048×2048)
LoRA-adapted:    y = W · x + B · A · x
                 where A: (2048×r), B: (r×2048),  r = rank (e.g. 8)
```

W is **frozen**. We only train the tiny matrices A and B. Their product `B·A` is the "patch" added to the original weights.

**Why this works**:
- A 2048×2048 matrix has 4M params; A and B together have only `(2048+2048)×8 = 32K` params — **128× cheaper**.
- Style, format, and behavioral adaptation live in **low-rank subspaces** of weight space. You don't need to update every weight to change behavior dramatically.
- LoRA is usually inserted only at attention `q_proj`/`v_proj` (sometimes also `k_proj`, `o_proj`, MLP layers).

**What's actually saved on disk**:
- A `.safetensors` file containing every A and B matrix as named tensors.
- Our 200-iter checkpoint: 1233 tensors, 20.35M params, 77.8 MB.
- Tensor names look like `language_model.model.layers.9.self_attn.v_proj.B`.
- Values are tiny floats near zero (range ~[-0.02, +0.02]) — LoRA learns small perturbations.

---

## 3. The Dataset: train.jsonl vs valid.jsonl

Both files are identical in format (messages JSONL). They differ only in role:

| File | Role | Used for |
|---|---|---|
| `train.jsonl` | The model **learns from** these | Gradient updates |
| `valid.jsonl` | The model **never sees** these in training | Loss measurement (overfit check) |

Standard JSONL format (one JSON object per line):

```jsonl
{"messages": [
  {"role": "user", "content": "..."},
  {"role": "assistant", "content": "..."}
]}
```

**The diagnostic rules**:

| Pattern | Diagnosis | Action |
|---|---|---|
| train loss ↓, val loss ↓ | Healthy learning | Continue |
| train loss ↓, val loss flat | Capacity reached | Consider stopping |
| train loss ↓, val loss ↑ | **Overfitting** | Stop immediately |
| train loss flat | Not learning | Bug in data, lr too low, or model frozen |

**Critical principle**: val loss matters more than train loss. A model that memorizes training data is useless — generalization is the only thing that matters.

---

## 4. Reading Our Loss Curve (The Overfitting Story)

| Iter | Train Loss | Interpretation |
|---|---|---|
| 5 | 4.19 | Starting point — base model is foreign to this style |
| 50 (epoch 1) | 3.32 | First pass complete; pattern starting to emerge |
| 100 (epoch 2) | 1.61 | **Large drop** — model "gets it" |
| 150 (epoch 3) | 0.76 | Style now memorized |
| 200 (epoch 4) | 0.30 | **Memorization complete — overfit** |

The staircase pattern (large drops at epoch boundaries) is the unmistakable signature of **repeated exposure to the same small dataset**. By epoch 4, the model isn't generalizing — it's recalling.

**The qualitative evidence** (from comparing base vs tuned on 5 held-out prompts):
- Style transfer: ✓ Templates, openings, formatting all learned perfectly
- Factual accuracy: ✗ "SL03 fuel consumption 3.8L" (SL03 is fully electric — no fuel concept exists)
- Numerical sanity: ✗ "Range of 2,100,000 km on one tank"
- Recombination: ✗ Outputs mash up phrases from training samples

---

## 5. Why Tiny Weight Changes Cause Huge Behavior Changes

The most counter-intuitive observation:

```
Tensor at iter 50  → iter 200:
  Mean absolute change in values: 0.0018  (≈ 0.18%)
  
Yet behavior is completely different.
```

**Why**:

1. **Behavior is not uniformly distributed across weights.** A small subset of weights (attention projections, certain MLP rows) controls output style. LoRA inserts adapters exactly there.

2. **Small parameters × strong gradient signal = large behavior shift.** When 50 highly stylistically-consistent samples are seen 4 times, gradients push the same direction repeatedly. The LoRA matrices, even if barely moving, are tuned to *bend the output distribution* sharply.

3. **Overfitting ≠ large weight change.** A spring barely stretched (small param change) but held in one direction (style locked) is exactly the right metaphor. Parameter distance and behavioral distance are not the same thing.

**The implication**: LoRA is a high-leverage tool. 0.25% of parameters can change 90% of the perceived output. This is both its superpower and its danger.

---

## 6. Beyond SFT-LoRA: The Method Tree

LoRA-SFT is excellent for **style transfer** and **format learning**. It is poor at:
- Injecting new factual knowledge (model still says wrong things)
- Teaching capabilities the base model lacks
- Preventing catastrophic forgetting of other skills
- Handling subjective quality judgments

Each of these limitations has a standard remedy:

| Symptom | Real bottleneck | Upgrade direction |
|---|---|---|
| Style learned but facts wrong | Model doesn't know the domain | **RAG** or continued pre-training |
| Task A learned but task B forgotten | Catastrophic forgetting | Mix base data, lower lr, multi-adapter |
| Simple OK, multi-step reasoning fails | Reasoning not trained | CoT data + DPO or GRPO |
| Style "almost right" but not quite | SFT can't learn taste | **DPO / ORPO** |
| Model can't do this at all | LoRA capacity insufficient | Full fine-tune or change base model |
| Outputs verifiable, model still wrong | SFT doesn't use correctness signal | **GRPO** with verifier |

---

## 7. The Algorithm Family Tree

Two fundamentally different families of post-SFT training:

```
                    Post-SFT Training
                          │
            ┌─────────────┴─────────────┐
            │                            │
      ┌─────▼──────┐              ┌──────▼──────┐
      │ Preference │              │  Online RL  │
      │ (Offline)  │              │ (Rollouts)  │
      └────────────┘              └─────────────┘
       Static dataset              Model samples
       No sampling                  during training
       Implicit reward              Explicit reward
            │                            │
      ┌─────┴────────┐              ┌────┴────────┐
      DPO   ORPO  KTO              PPO    GRPO   RLOO
      IPO   SimPO                  REINFORCE++
```

| Property | DPO / ORPO / KTO | PPO / GRPO |
|---|---|---|
| Family | Preference optimization | Reinforcement learning |
| Data | Static `(prompt, chosen, rejected)` | Model generates live, verifier scores |
| Sampling during training | No | Yes (must) |
| Needs reward model | No | Yes (or programmatic verifier) |
| Compute cost (vs SFT) | 1.2× | 2-4× |
| Like | "Strong SFT" | "True RL" |
| Best for | Subjective quality / taste | Objective verifiable correctness |

**ORPO specifically**: a refinement of DPO that combines SFT and preference learning into one stage, eliminating the need for a frozen reference model. Cheaper and simpler than DPO; same family.

---

## 8. GRPO — The DeepSeek R1 Recipe

GRPO (Group Relative Policy Optimization) is PPO's leaner cousin. Its key insight:

> **Eliminate the critic network. Use the group's average reward as the baseline.**

### How PPO works (the expensive way)

```
Policy model → produces answer
Reward model → scores it (e.g. 85)
Critic model → predicts "this prompt usually scores 80"
Advantage    = 85 - 80 = +5 → push policy toward this answer
```

Three networks must be maintained simultaneously (policy + reward + critic), each as large as the base model. Memory and instability are major problems.

### How GRPO works (the cheap way)

```
For one prompt, sample G=8 answers from current policy
Verifier scores them: [85, 60, 90, 75, 80, 55, 95, 70]
Group mean = 76, group std = 13

Advantage_i = (score_i - mean) / std

Answer 7 (score 95): advantage = +1.46  → reinforce strongly
Answer 6 (score 55): advantage = -1.62  → suppress

Backprop only through policy.
```

**The critic is gone — peers are the baseline.**

### Why R1 chose GRPO

R1 trains on math and code, where rewards are **rule-checkable** (does the code run? is the math answer correct?). Combined with GRPO:

- No reward model needed (replaced by deterministic verifier)
- No critic needed (replaced by group mean)
- **Only the policy network is trained** → compute cost cut by 60-75%

This is why R1 reached frontier-level math reasoning on academic-scale budgets.

### When GRPO applies

| Required | Description |
|---|---|
| ✓ Programmatic reward | Verifier must score answers automatically |
| ✓ Sample budget | Need to generate G answers per training step (8× inference cost) |
| ✓ Reward variance | If all answers score the same, no signal |
| ✗ Subjective tasks | "Which Douyin script is more viral?" — no verifier, use DPO instead |

---

## 9. Strategic Pattern: The Multi-Stage Pipeline

Real projects rarely use a single training stage. A typical pipeline for a capable domain model:

```
Stage 0:  Define I/O contract                  ← most important; gets skipped most often
Stage 1:  Continued pre-training (optional)    ← inject raw domain knowledge
Stage 2:  SFT (LoRA)                           ← teach instruction following
Stage 3:  DPO / ORPO                           ← refine taste / preference
Stage 4:  GRPO with verifier                   ← teach problem-solving (if applicable)
```

**Data requirements scale by stage**:

| Task type | Samples needed |
|---|---|
| Style transfer (Douyin scripts) | 50-300 |
| Capability learning (new task type) | 3,000-10,000+ |
| Continued pre-training (domain knowledge) | GBs of unlabeled text |

**Data sourcing strategies** (in order of cost-efficiency):

1. **Synthetic generation** — Python program produces (input, output) pairs from templates. Can produce 100k samples cheaply. Critical for code/math/structured tasks.
2. **Larger-model distillation** — Use GPT-4 / Claude to label data; you filter. Quality high, throughput medium.
3. **Web scraping** — Crawl GitHub / Reddit / domain forums. Cheap but noisy; heavy cleaning required.
4. **Human annotation** — Highest quality, lowest throughput. Reserve for small seed sets and final QA.

---

## 10. Local (Apple Silicon / MLX) vs Cloud (NVIDIA / PyTorch)

### What transfers (80% of the value)

Everything conceptual is portable:
- Dataset format (HuggingFace JSONL is universal)
- Hyperparameter intuition (lr / rank / dropout / epochs)
- Loss curve reading
- Overfitting recognition
- Multi-stage pipeline thinking
- Data-quality-over-quantity principle
- Verifier-in-the-loop pattern

These are the durable skills. **They don't depend on the framework.**

### What requires re-learning (one to two weeks)

| Concern | MLX (local) | CUDA + PyTorch (cloud) |
|---|---|---|
| Training framework | `mlx-lm`, `mlx-vlm` | `transformers` + `trl` + `peft` |
| LoRA library | Built-in | **PEFT** (HuggingFace) |
| SFT trainer | `mlx_vlm.lora` | **`trl.SFTTrainer`** |
| DPO/ORPO trainer | `--train-mode orpo` | **`trl.DPOTrainer` / `ORPOTrainer`** |
| GRPO trainer | None official | **`trl.GRPOTrainer`** |
| Multi-GPU | N/A | DeepSpeed / FSDP / accelerate |
| Quantization | mlx 4bit built-in | bitsandbytes / GPTQ / AWQ |
| Inference serving | `mlx_vlm.generate` | vLLM / TGI |
| Monitoring | stdout | wandb / tensorboard |

The parameter names align almost exactly because `mlx-vlm` mirrors `trl/peft` API design.

### Hardware boundaries (M4 48GB)

| Task | Feasible? | Notes |
|---|---|---|
| 8B SFT-LoRA | ✓ | What we did; ~5 min |
| 8B DPO/ORPO LoRA | ✓ | ~1.2× SFT cost |
| 8B GRPO-LoRA | ⚠ | Memory fits, but 8× slower per step + many more steps needed → days |
| 8B Full fine-tune | ✗ | Memory exhausted |
| 1-3B GRPO (toy) | ✓ | Excellent for building RL intuition |
| Continued pre-training (10GB text) | ✗ | Not realistic on M4 |

### Cost order-of-magnitude (cloud H100)

| Task | Single H100 |
|---|---|
| 8B SFT-LoRA, 5k samples, 4 epochs | ~$2 |
| 8B full fine-tune | ~$15 |
| 27B SFT-LoRA | ~$25 |
| Continued pre-training (10GB) | ~$500 |

For most learning experiments, **a single H100 hour solves what your laptop cannot.**

---

## 11. The Critical Wisdom (Things Easy to Underestimate)

### a) "70% of problems don't need training"
Most real-world deployments are won by:
- Prompt engineering + few-shot examples
- RAG (retrieval-augmented generation)
- Tool use / function calling
- Multi-step pipelines

**Reach for fine-tuning only when these are insufficient.** Training is expensive, brittle, and slow to update.

### b) Verifiers are the moat (for verifiable tasks)
For projects like CAD generation, code synthesis, math:
- The training algorithm is commoditized (trl, peft, etc.)
- The base model is commoditized (open-weights everywhere)
- **The verifier is the project's actual intellectual property.**

A great verifier + mediocre algorithm beats a poor verifier + sophisticated algorithm every time.

### c) Data is more important than algorithm
A small clean dataset beats a large messy one. A diverse 1000-sample set beats a redundant 10000-sample one. Stage 0 (defining the I/O contract) is the most leverage you have.

### d) Choose the base model wisely
Domain-specialized base models (Qwen2.5-Coder, DeepSeek-Math, etc.) usually beat general-purpose models on their domains. **Base-model choice often matters more than fine-tuning technique.**

### e) Three things to monitor relentlessly
1. **val loss** (not train loss)
2. **tokens/sec** (memory pressure indicator)
3. **representative qualitative samples** (loss numbers lie; actual outputs don't)

---

## 12. A Realistic Learning Path Forward

```
Stage A (done)
└─ SFT-LoRA on style-transfer task; observe overfitting; learn loss curves

Stage B (1-2 weeks)
└─ DPO or ORPO on the same project
   → Goal: feel the difference between "mimicry" (SFT) and "preference" (DPO)

Stage C (2-3 weeks)
└─ RAG pipeline on a knowledge task
   → Goal: experience the "training-free" alternative that often wins

Stage D (1 month)
└─ Toy GRPO on 1-3B model with simple verifier (e.g. GSM8K math)
   → Goal: build RL intuition before any cloud spend

Stage E (when ready)
└─ Move to cloud: replicate Stage B/C/D with PyTorch + trl
   → Goal: learn the production toolchain; scale to real model sizes
```

---

## 13. Reading List (For Further Self-Study)

| Topic | Resource |
|---|---|
| LoRA fundamentals | "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., 2021) |
| DPO | "Direct Preference Optimization" (Rafailov et al., 2023) |
| ORPO | "ORPO: Monolithic Preference Optimization" (Hong et al., 2024) |
| GRPO + RL recipe | DeepSeek R1 technical report |
| RAG patterns | LlamaIndex docs; "Retrieval-Augmented Generation for LLMs: A Survey" |
| Tooling | HuggingFace `trl` source code (especially `SFTTrainer`, `DPOTrainer`, `GRPOTrainer`) |

---

## 14. Final Reflection

The most important skill in this field is **not knowing every technique, but knowing which technique fits which problem.** The decision tree we built across this session is:

```
Output verifiable programmatically?
├── Yes → GRPO with verifier (DeepSeek R1 pattern)
└── No
    ├── Have (good, bad) pairs?
    │   └── Yes → DPO / ORPO
    └── No
        ├── Just need style/format change?
        │   └── Yes → SFT with LoRA (this project)
        └── Need new knowledge?
            └── RAG (almost always better than training)
```

The trap most beginners fall into is **trying to fine-tune their way out of every problem.** The mature engineer reaches for prompt engineering and RAG first, then SFT-LoRA, then preference methods, and only finally RL — in that order of escalating cost and complexity.

You now have direct experience with the first rung of this ladder, complete with the overfitting failure mode that no textbook conveys as well as actually watching it happen.

The rest is a matter of repetition, scale, and curiosity.

---

*Written after a first hands-on session with Gemma 4 E4B + LoRA on Apple Silicon. Numbers and observations are real; intuitions are the author's, not gospel.*
