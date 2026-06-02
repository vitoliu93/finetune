# Reading List for Self-Study

*Tailored to a software engineer who has just completed a first SFT+LoRA session, plans to ship Douyin-style video assistance + a CAD operation model, and will eventually move from MLX to cloud GPUs.*

---

## 0. Reading Principles First

Read these notes before diving in. They will save you weeks.

1. **Read papers backwards.** Open the abstract, then jump straight to the **experiments/results** section. If the results matter to you, then read the method. Skip the related work and most of the math on first pass. Most papers are 30% signal, 70% padding — you only need the signal.

2. **Read source code when a paper is stuck.** A 200-line `SFTTrainer` implementation often makes a paper click in 30 minutes that you'd struggle with for hours conceptually. Source code is concrete, but it isn't always self-explanatory either — use it as a *complement* to papers, not a wholesale replacement.

3. **Don't read in order of fame.** "The Transformer paper" is famous but irrelevant to you right now — use The Illustrated Transformer (Phase 1) for the mental model. Recency > fame for practitioners, but recency isn't the only ordering rule either: cheap precursors (best-of-N + rejection sampling) often beat reading the latest hot RL paper. Pick the next resource by what *unblocks tomorrow's work*, not by what's trending.

4. **Always read with a project in mind.** Every paper should answer: *"How does this change something I would do tomorrow?"* If you can't answer, defer it.

5. **Read 5 papers deeply > skim 50 papers.** The compounding value comes from the ones you understand cold, not the ones you've heard of.

---

## 1. The Reading Path (Sequenced)

### Phase 1 — Lock in what you just did, hands-on first (1-2 weeks)

**Goal**: Make LoRA + SFT *unambiguous* in your head. After this phase, you should be able to explain LoRA to another engineer on a whiteboard from scratch. **Order matters here**: touch the artifact you produced first, then read the code that produced it, then read the paper that motivated the code. Doing it backwards (paper → code → artifact) is what kills momentum for engineers with strong shipping instincts.

#### a) Inspect your own adapter (your code)
Before reading anything, write a 30-line Python script that loads `./adapters/adapters.safetensors`, lists every tensor name and shape, and prints which base-model module each LoRA pair attaches to. Confirm with your own eyes:
- The tensors come in `lora_A` / `lora_B` pairs.
- Shapes match `(r, in)` and `(out, r)` with your `r=8`.
- The base weights are absent — only the deltas are saved.
- Count the parameters; verify it matches the "trainable params" line your training log printed.
- **Why**: Every later resource will reference these objects. If you can already point at them in your own file, the rest reads like documentation for something you've already touched.
- **Time**: 30 minutes
- **Priority**: ★★★★★

#### b) Sebastian Raschka — "Code LoRA from Scratch"
- Lightning AI Studio: https://lightning.ai/lightning-ai/studios/code-lora-from-scratch
- **Why for you**: Raschka strips LoRA down to ~50 lines of PyTorch: a `LoRALayer`, a `LinearWithLoRA` wrapper, and a small finetune loop. **For a code-first engineer with zero ML, this is the single highest-leverage resource available.** It collapses "what is LoRA" into something you can read top-to-bottom in one sitting.
- **Time**: 1-2 hours (read + run)
- **Priority**: ★★★★★

#### c) Source code: PEFT's LoRA layer
- HuggingFace PEFT repo: https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py
- **Why**: The production version of what Raschka stripped down. Shows `y = Wx + BAx` plus all the real-world plumbing (merging, scaling, dropout, target-module dispatch). After Raschka, this becomes legible instead of intimidating.
- **What to look for**: `LoraLayer.update_layer()`, `Linear.forward()` — see how `lora_A`, `lora_B`, and `scaling` interact. Cross-reference the tensor names you saw in step (a).
- **Time**: 45 minutes
- **Priority**: ★★★★★

#### d) LoRA paper
- **Hu et al., 2021** — "LoRA: Low-Rank Adaptation of Large Language Models"
- arxiv: https://arxiv.org/abs/2106.09685
- **Why for you, now**: After (a) (b) (c), the paper is mostly a confirmation read. The math has no surprises left. The interesting parts are the **rank ablations** and the **target-module ablations** (which layers to adapt) — those map to choices you'll actually make. Save the paper for last; read it in an evening.
- **Read**: Sections 1, 4 (Method), 7 (Empirical Investigation). Skip section 6.
- **Time**: 1-2 hours
- **Priority**: ★★★★

#### e) The Illustrated Transformer (recommended, not optional)
- Jay Alammar: https://jalammar.github.io/illustrated-transformer/
- **Why for you**: You need a *mental model* of attention — what Q/K/V are, what "per-head" means, what self-attention vs. cross-attention looks like. Not the historical paper, not the math. A clean picture book of the architecture you're modifying. **Far more useful than reading "Attention Is All You Need".**
- **Time**: 1 hour
- **Priority**: ★★★★

> Note: TRL's `sft_trainer.py` was previously in this phase. It's been moved to Phase 2 because it teaches *training plumbing* (data collation, trainer state, gradient accumulation), not *LoRA*. Reading it before you've solidified LoRA blurs the two concepts.

---

### Phase 1.5 — Eval & training-loop hygiene (1 week, BEFORE any new training)

**Why this phase exists**: Your first LoRA run showed "style transferred, facts hallucinated." The natural reflex is to jump to DPO. **That's wrong.** The actual next chapter is *being able to tell what your model just did*. Without that, every subsequent training run is guesswork. Most LLM-fine-tune failures in practice are eval failures, not algorithm failures.

This phase has no headline paper. It's a checklist of practitioner concerns that nobody writes survey papers about but every shipping engineer learns the hard way.

#### a) Chat-template parity
- **What**: The exact token sequence your *training* code feeds the model vs. the exact sequence your *inference* code feeds the model. They are almost never identical by default.
- **How to check**: Print `tokenizer.apply_chat_template(messages, tokenize=False)` for one training row, then print what `apply_chat_template` produces during inference. Diff them character-by-character. The difference (e.g., a stray `<bos>`, a missing `\n`, a different system message) is often the dominant source of weird inference behavior.
- **Reference**: HuggingFace's "Chat templating" docs — https://huggingface.co/docs/transformers/main/en/chat_templating
- **Priority**: ★★★★★

#### b) Assistant-only loss masking
- **What**: During SFT you almost always want loss computed *only on assistant tokens*, not on user/system tokens. Otherwise the model also tries to "learn to be the user", which dilutes the signal you care about.
- **How to check**: In your training code, find where labels are constructed. If `labels == input_ids` everywhere, you're training on user tokens too. Look for a mask that sets user-token labels to `-100` (PyTorch's ignore index) or the MLX equivalent.
- **Reference**: TRL's `DataCollatorForCompletionOnlyLM` source — https://github.com/huggingface/trl/blob/main/trl/trainer/utils.py
- **Priority**: ★★★★★

#### c) EOS behavior
- **What**: Your training data must end with an EOS token, and your inference must stop on it. If either side is broken, the model either rambles forever or stops too early.
- **How to check**: At training time, confirm the last token of each `input_ids` row is `tokenizer.eos_token_id`. At inference time, confirm your generation config has `eos_token_id` set to the same value.
- **Priority**: ★★★★

#### d) Tokenizer inspection for your domain
- **What**: How does the tokenizer split your domain vocabulary? "P7+" and "SL03" and "800V快充" all have very different token costs and BPE merge behavior than English.
- **How to check**: `tokenizer.tokenize("小鹏P7+ 800V快充 零百6.7秒")` and look at the output. Note how many tokens each product name takes. High token counts on key terms aren't automatically a bug, but they raise the cost per example and increase the chance the model learns the term inconsistently (one tokenization in training, a different one in user inputs).
- **Priority**: ★★★

#### e) Adapter artifact literacy
- **What**: You must be able to read an `adapter_config.json` and recognize: `r`, `lora_alpha`, `target_modules`, `lora_dropout`, `bias`, `task_type`. You must also know the **naming difference** between MLX-saved LoRA tensors and PEFT-saved LoRA tensors — they're not the same, and that matters the day you try to load an MLX adapter into a PyTorch pipeline (or vice versa).
- **Action**: Open your `./adapters/adapter_config.json` and your `./adapters/adapters.safetensors`. Write a one-page note in plain English explaining what each field means and what each tensor's role is.
- **Priority**: ★★★★

#### f) Build a real eval set (separate from `valid.jsonl`)
- **What**: `valid.jsonl` is for monitoring training loss. It is **not** an evaluation set. A real eval set has:
  - **Golden prompts**: 20-50 prompts you actually care about, not random held-out training-like prompts.
  - **Fact probes**: prompts that test factual correctness (e.g., "深蓝SL03 的能源类型" → must say "纯电", not "混动"). This is what catches the hallucination problem you already saw.
  - **Style probes**: prompts that test whether the structural pattern you wanted (e.g., 3-act script with timestamps) actually appears.
  - **Base-vs-tuned diff**: every eval prompt run on both models, side-by-side, scored by you or a stronger model.
- **You've already built half of this** — your `compare.py` is the skeleton. Now formalize the prompt set and add structured scoring.
- **Priority**: ★★★★★

#### g) Reference reading
- Eugene Yan, "Evaluation & Hallucination Detection for Abstractive Summaries" — https://eugeneyan.com/writing/abstractive/ (the methodology generalizes; ignore that the topic is summarization)
- Hamel Husain, "Your AI Product Needs Evals" — https://hamel.dev/blog/posts/evals/
- HuggingFace's `lm-evaluation-harness` README — https://github.com/EleutherAI/lm-evaluation-harness (don't run it; just understand how it structures a benchmark)
- **Time**: 2-3 hours total
- **Priority**: ★★★★

**Exit criterion for this phase**: you can answer, for your most recent fine-tune, *"in which 3 ways is my tuned model demonstrably better than base, and in which 3 ways is it demonstrably worse?"* — with evidence, not vibes. Once you can, move on.

---

### Phase 2 — Beyond mimicry: preference learning (2-4 weeks)

**Goal**: Internalize the difference between "supervised mimicry" (SFT) and "preference shaping" (DPO/ORPO). After this phase, you should be able to design a DPO experiment from scratch.

#### a) InstructGPT paper
- **Ouyang et al., 2022** — "Training language models to follow instructions with human feedback"
- arxiv: https://arxiv.org/abs/2203.02155
- **Why for you**: This is the paper that made ChatGPT possible. It explains the *SFT → RM → PPO* pipeline that defined the post-2022 era. You don't need to *use* this pipeline (it's expensive), but the **conceptual scaffolding** here is unavoidable. Every subsequent RL-for-LLM paper assumes you've read this.
- **Read**: Sections 3 (Methods) and 4 (Results). Skip 5 (Discussion).
- **Time**: 2-3 hours
- **Priority**: ★★★★★

#### b) DPO paper
- **Rafailov et al., 2023** — "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"
- arxiv: https://arxiv.org/abs/2305.18290
- **Why for you**: DPO is your most likely *next step* after SFT-LoRA. The core insight — *PPO without a reward model* — is elegant and changed the industry. Reading this directly after InstructGPT makes the contrast immediate.
- **Read**: Sections 1, 4 (Method), 6 (Experiments). Skip the long derivation in section 5 on first pass.
- **Time**: 1-2 hours
- **Priority**: ★★★★★

#### c) ORPO paper
- **Hong et al., 2024** — "ORPO: Monolithic Preference Optimization without Reference Model"
- arxiv: https://arxiv.org/abs/2403.07691
- **Why for you**: Your `mlx-vlm` already supports ORPO via `--train-mode orpo`. This means you can run an ORPO experiment **tonight** if you have preference data. Reading the paper is a 1-hour investment that immediately unlocks a new training mode.
- **Time**: 45 minutes - 1 hour
- **Priority**: ★★★★

#### d) Source code: TRL's DPOTrainer
- https://github.com/huggingface/trl/blob/main/trl/trainer/dpo_trainer.py
- **What to look for**: How the reference model is kept frozen, how `chosen` and `rejected` are batched together, where the log-prob ratio is computed.
- **Time**: 2 hours
- **Priority**: ★★★★

#### e) Source code: TRL's SFTTrainer
- https://github.com/huggingface/trl/blob/main/trl/trainer/sft_trainer.py
- **Why for you, now**: This is the cloud-side equivalent of `mlx_vlm.lora`. Read it after LoRA is solid in your head (Phase 1) and you've handled eval hygiene (Phase 1.5), so the trainer's plumbing doesn't blur with LoRA's mechanics. **One day spent here saves a week of confusion when you migrate to 火山引擎.**
- **What to look for**: How `formatting_func`, `data_collator`, and `peft_config` are wired together. Where the training loop calls `model.forward()` and `loss.backward()`. Cross-reference against `DataCollatorForCompletionOnlyLM` you read in Phase 1.5(b).
- **Time**: 2-3 hours
- **Priority**: ★★★★★

---

### Phase 3 — Frontier: verifier-based RL (1-2 months)

**Goal**: Understand the modern verifier-based RL recipe deeply enough to apply a small version of it to your CAD project. This is the part of the field that's moving fastest in 2025-2026.

**Mental model first**: every method in this phase is a variation on the same three-step loop:
1. **Sample** N candidate outputs from the current model for a given prompt.
2. **Grade** each candidate with an *external verifier* (unit tests, geometry check, math checker, regex match). The grade is a number, not a human preference.
3. **Update** the model to make higher-graded outputs more likely.

The differences between methods are in *step 3*: best-of-N + SFT is the cheapest, RLVR/RFT/GRPO are progressively richer. Read the resources below in that ladder order — cheapest first. Don't start at GRPO; you'll burn weeks debugging an algorithm whose intuition you don't yet have.

**What you should actually produce at each rung** (don't just read — ship):

| Rung | Reading | Required artifact |
|---|---|---|
| Best-of-N + rejection SFT | STaR + Tulu 3 §RLVR | A verifier script (geometry / regex / unit-test). A `pass@k` script that runs N samples and scores them. A "rejection-sampled" dataset file produced by the verifier. |
| RLVR (Tulu-style) | Tulu 3 paper + `open-instruct` code + OpenAI RFT docs | A reward function that takes a generation and returns a scalar; a training run with logged per-step reward; an eval report comparing rung-2 vs. rung-3 on your golden prompts. |
| RLEF (multi-turn) | RLEF paper | A multi-turn rollout loop in code; a feedback-formatting function; a turn-limit + private-test reward implementation. |
| GRPO | DeepSeek-Math + R1 + TRL `grpo_trainer.py` | A working GRPO config; a KL-vs-reward chart over training; a comparison report against the best rung-3 result. |

If you can't write the artifact, you didn't really learn the rung. Reading without producing is theater.

#### a) Best-of-N + rejection sampling (the cheap floor)
- No single paper here; this is the **practitioner-level baseline** every more sophisticated method beats.
- The recipe: generate N completions per prompt → keep the ones a verifier accepts → SFT on those. That's it. No RL, no rollouts, no reward model.
- **Why for you, first**: This is what you should actually try on your CAD project before anything else. If best-of-N + rejection sampling SFT already meets your geometry-check target, you're done — no GRPO needed. Most engineers skip this step and over-engineer; don't.
- **Reading**: STaR paper (below) is essentially the formalization of this idea.
- **Priority**: ★★★★★ (do this before anything fancier)

#### b) STaR — Self-Taught Reasoner
- **Zelikman et al., 2022** — "STaR: Self-Taught Reasoner"
- arxiv: https://arxiv.org/abs/2203.14465
- **Why for you**: A useful precursor that names the rejection-sampling-with-verifier idea. Read it for vocabulary and historical context, not as your recipe — Tulu 3 (below) is the actual anchor for this phase.
- **Time**: 1.5 hours
- **Priority**: ★★★ (historical/conceptual; not the recipe you'll ship)

#### c) Tulu 3 — RLVR (Reinforcement Learning with Verifiable Rewards)
- **Lambert et al., AI2, 2024** — "Tülu 3: Pushing Frontiers in Open Language Model Post-Training"
- arxiv: https://arxiv.org/abs/2411.15124
- **Why for you**: Tulu 3 is the **open recipe** for the SFT → DPO → RLVR pipeline. RLVR specifically uses **verifiable signals** (unit tests, formal proofs, fact-checkers) as the reward — which is exactly your CAD setup with a geometry checker. AI2 released the data, the code (`allenai/open-instruct`), and the model weights. This is the closest thing to a "ship-ready" reference recipe for your project.
- **Read**: The post-training pipeline overview + the RLVR section.
- **Time**: 3-4 hours
- **Priority**: ★★★★★ (read before DeepSeek-R1)

#### d) OpenAI Reinforcement Fine-Tuning (product-shaped mental model)
- Docs: https://platform.openai.com/docs/guides/reinforcement-fine-tuning
- Graders guide: https://platform.openai.com/docs/guides/graders
- Cookbook: https://cookbook.openai.com/examples/reinforcement_fine_tuning
- **Why for you**: OpenAI productized RFT as "you bring the grader, we run the RL." Reading their grader-design documentation gives you a clean **product-shaped mental model** of verifier-based RL that strips away the math. Even if you never use the OpenAI API, the grader design patterns transfer directly to whatever you build with TRL or Tulu's `open-instruct`.
- **Time**: 1-2 hours
- **Priority**: ★★★★

#### e) RLEF — RL with Execution Feedback (closest to CAD)
- **Gehring et al., Meta FAIR, 2024** — "RLEF: Grounding Code LLMs in Execution Feedback with Reinforcement Learning"
- arxiv: https://arxiv.org/abs/2410.02089
- **Why for you**: RLEF puts the verifier *inside* a multi-turn loop — the model writes code, it's executed, the failure trace is fed back, the model revises, repeat — and PPO updates the whole interaction. This is structurally closer to a CAD-design loop ("emit OpenSCAD → render → measure geometry → revise") than any other paper. **For the CAD project, this is the must-read.**
- **Time**: 2-3 hours
- **Priority**: ★★★★★ (especially for CAD)

#### f) DeepSeek-Math paper (GRPO's birthplace)
- **Shao et al., 2024** — "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models"
- arxiv: https://arxiv.org/abs/2402.03300
- **Why for you**: GRPO was introduced *here*, not in R1. The math paper is more pedagogical — it spends time motivating why critic-free RL helps. Read after Tulu 3 and RLEF, when you want to understand the specific algorithmic trick (group-relative baseline) that powers DeepSeek's work.
- **Read**: Section 4 (Reinforcement Learning). Skip the rest unless interested.
- **Time**: 1-2 hours
- **Priority**: ★★★★

#### g) DeepSeek-R1 technical report
- **DeepSeek, 2025** — "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"
- arxiv: https://arxiv.org/abs/2501.12948
- **Why for you**: The most-discussed verifier-RL recipe of 2025. After Tulu 3 + DeepSeek-Math this reads like a sophisticated extension — cold-start SFT, multi-stage RL, rejection sampling between stages. Pay attention to how they handle the *cold start* (a small SFT on curated reasoning traces before any RL) — that's the practical detail you'll copy.
- **Read**: All of it. It's well-written.
- **Time**: 3-4 hours
- **Priority**: ★★★★★

#### h) Source code: TRL's GRPOTrainer
- https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py
- **Why for you**: The cleanest open implementation of GRPO. ~600 lines. Read after the papers and the mystery dissolves.
- **What to look for**: How rollouts are batched, the `_compute_advantages` function (this is literally `(reward - mean) / std`), and how the KL penalty against the reference model is applied.
- **Time**: 3-4 hours
- **Priority**: ★★★★★

#### i) Constitutional AI / RLAIF (light skim)
- **Bai et al., 2022** — "Constitutional AI: Harmlessness from AI Feedback"
- arxiv: https://arxiv.org/abs/2212.08073
- **Why**: For context only. Shows how AI itself can replace humans in preference labeling. Relevant background for your video project if you ever need quality filtering at scale.
- **Time**: 30 min skim
- **Priority**: ★★

---

### Phase 4 — System & scaling fundamentals (read in parallel with phases 2-3)

These are "always relevant" pieces that don't need to be sequenced. Pick up during downtime.

#### a) Chinchilla scaling laws
- **Hoffmann et al., 2022** — "Training Compute-Optimal Large Language Models"
- arxiv: https://arxiv.org/abs/2203.15556
- **Why for you**: When you plan compute budgets on 火山引擎, this paper tells you *how much data your model can absorb before extra training is wasted*. Critical for not throwing money at problems.
- **Read**: Just the conclusion + their Figure 3. The full paper is long; the takeaway is concise.
- **Time**: 1 hour (skim mode)
- **Priority**: ★★★★

#### b) QLoRA paper
- **Dettmers et al., 2023** — "QLoRA: Efficient Finetuning of Quantized LLMs"
- arxiv: https://arxiv.org/abs/2305.14314
- **Why for you**: You're already using 4bit base + LoRA. This paper formalizes what you're doing and pushes it further (NF4, double quant, paged optimizers). Useful when you scale up.
- **Time**: 1-2 hours
- **Priority**: ★★★

#### c) DoRA paper (a LoRA variant worth knowing)
- **Liu et al., 2024** — "DoRA: Weight-Decomposed Low-Rank Adaptation"
- arxiv: https://arxiv.org/abs/2402.09353
- **Why for you**: A drop-in variant that often beats LoRA on the same compute budget. Worth knowing the technique exists; whether it replaces vanilla LoRA broadly is still playing out. Read it as a low-cost upgrade option, not a forced migration.
- **Time**: 1 hour
- **Priority**: ★★★

#### d) The "ML Engineering" notebook by Stas Bekman
- https://github.com/stas00/ml-engineering
- **Why for you**: Free book / collection of notes on production-grade LLM training. Topics include multi-GPU, DeepSpeed, debugging, profiling. **The single best practical resource for the MLX→cloud transition.**
- **Time**: Browse 30 min, deep-read sections as needed
- **Priority**: ★★★★

#### e) Production mechanics for cloud migration (the boring stuff that bites you)

When you move to 火山引擎, the technical algorithm is the easy part. What kills projects is the operational layer below. Add these to your reading queue:

- **Dataset versioning** — pin every training run to a specific dataset commit. Cheap options: a `data_version` field in your run config; HuggingFace Datasets' `revision=`; or DVC (https://dvc.org). Whichever you pick, *use it before your second run*.
- **Experiment tracking** — Weights & Biases or MLflow. Tag every run with: dataset version, model hash, hyperparameters, hardware. Without this you'll waste a week trying to remember which checkpoint was the good one.
  - W&B quickstart: https://docs.wandb.ai/quickstart
  - MLflow tracking: https://mlflow.org/docs/latest/tracking.html
- **Checkpoint naming & retention** — settle on a scheme (`{model}_{dataset_v}_{train_mode}_{iter}.safetensors`) before you have 30 unlabelled checkpoints. Pick a retention policy (keep every Nth + the best-eval one).
- **Eval reports** — store every run's eval output as a structured file (JSON/CSV) alongside the checkpoint. Don't keep eval results in your head or in chat history.
- **Reproducibility** — record the exact `pip freeze` / `uv.lock` for every run. CUDA driver versions and library minor versions silently change behavior.
- **Cost controls** — set 火山引擎 spending alerts. Spin GPUs down aggressively. A forgotten H100 for 8 hours overnight costs more than a month of MLX experiments.
- **Time**: Browse during weeks 4-8. Implement the tooling *before* your first cloud run.
- **Priority**: ★★★★

---

## 2. Project-Specific Reading

### For the Douyin / Video Application Side

Honest take: there's not much academic work directly relevant to "viral Chinese short video script generation." Your real edges here are **data quality and prompt engineering**, not novel algorithms.

What's worth reading:

#### a) RAG survey (when you build a "content reference" system)
- **Gao et al., 2023** — "Retrieval-Augmented Generation for Large Language Models: A Survey"
- arxiv: https://arxiv.org/abs/2312.10997
- **Time**: 2 hours
- **Priority**: ★★★★ (highly relevant if KOX-ICC has any kind of knowledge base)

#### b) Synthetic data generation patterns
- **Anthropic blog**: "How we built our multi-agent research system" (or any equivalent piece on synthetic data pipelines)
- **Why**: 80% of your project's quality will come from how you generate synthetic training data, not how you train. There's no single great paper here, but practitioner blogs (Anthropic, OpenAI, HuggingFace) cover patterns well.
- **Priority**: ★★★★

#### c) Skip
- Video generation papers (Sora, etc.) — different domain, will mislead.
- Most "prompt engineering" papers — outdated within 6 months; just read recent OpenAI/Anthropic cookbooks instead.

---

### For the CAD Operation Project

This is where reading pays off most. Your project sits at the **intersection of code generation + verifier-based RL**, which is heavily researched.

**Recommended ladder for CAD** — climb it in order, stop when you hit your quality target:

| Rung | Method | Effort | When to stop here |
|---|---|---|---|
| 1 | SFT on hand-curated OpenSCAD examples | 1 weekend | Style/syntax correct but geometry often wrong |
| 2 | Best-of-N + rejection-sampling SFT (verifier picks winners, SFT on winners) | 1 week | Geometry-pass rate >70% on your eval set |
| 3 | Tulu-3-style RLVR with your geometry verifier as the reward | 2-4 weeks | Geometry-pass rate >85% |
| 4 | RLEF-style multi-turn (model emits → render → measure → revise → repeat) | 1-3 months | You actually need iterative refinement |
| 5 | Full GRPO with KL regularization | only if rung 4 plateaus | — |

**Do not start at rung 4 or 5.** Most projects achieve their target at rung 2 or 3 and never need the harder steps.

#### a) OpenSCAD documentation (not academic, but the non-negotiable starting point)
- https://openscad.org/documentation.html
- **Why**: You can't generate good OpenSCAD if you don't fluently read it. Spend a weekend writing 50 models by hand. **This investment is non-negotiable** — and arguably you should not even start any of the papers below until you've done it. Without OpenSCAD fluency, you can't write the verifier, the eval set, or the synthetic training data.
- **Time**: 1 weekend
- **Priority**: ★★★★★ (do first)

#### b) Codex / HumanEval paper (foundation)
- **Chen et al., 2021** — "Evaluating Large Language Models Trained on Code"
- arxiv: https://arxiv.org/abs/2107.03374
- **Why**: The original "model writes code, test suite verifies" paper. Your CAD project is structurally identical (model writes OpenSCAD, geometry checker verifies). Gives you the vocabulary — `pass@k`, `temperature`, `n_samples` — that every subsequent paper assumes.
- **Read**: Sections 2, 3, 5 (HumanEval).
- **Time**: 2 hours
- **Priority**: ★★★★★

#### c) Tulu 3 RLVR (rung 3)
- **Lambert et al., AI2, 2024** — "Tülu 3: Pushing Frontiers in Open Language Model Post-Training"
- arxiv: https://arxiv.org/abs/2411.15124
- code: https://github.com/allenai/open-instruct
- **Why**: The cleanest open recipe for "use a verifier as the reward signal." Most directly applicable to CAD of any paper. **This is the recipe you'll likely ship.**
- **Time**: 3-4 hours (already covered in Phase 3 — re-read with CAD glasses on)
- **Priority**: ★★★★★

#### d) RLEF (rung 4)
- **Gehring et al., Meta FAIR, 2024** — "RLEF: Grounding Code LLMs in Execution Feedback with Reinforcement Learning"
- arxiv: https://arxiv.org/abs/2410.02089
- **Why**: The clearest paper on multi-turn code-execution-feedback RL. If your CAD pipeline ever moves from "emit a full design" to "emit a design, render, measure, revise," this paper is your blueprint.
- **Time**: 2-3 hours (covered in Phase 3)
- **Priority**: ★★★★★

#### e) STaR — the cheap precursor (rung 2 vocabulary, not the anchor)
- **Zelikman et al., 2022** — "STaR: Self-Taught Reasoner"
- arxiv: https://arxiv.org/abs/2203.14465
- **Why**: Names the rejection-sampling SFT loop at rung 2 and gives you vocabulary. Tulu 3 is the actual anchor for the ladder; STaR is supporting reading.
- **Time**: 1.5 hours
- **Priority**: ★★★

#### f) Toolformer / ReAct (only if you go agent-route)
- **Schick et al., 2023** — "Toolformer: Language Models Can Teach Themselves to Use Tools"
- arxiv: https://arxiv.org/abs/2302.04761
- **Yao et al., 2022** — "ReAct: Synergizing Reasoning and Acting in Language Models"
- arxiv: https://arxiv.org/abs/2210.03629
- **Why**: If your CAD model evolves into an agent that calls a CAD API (rather than emitting code blobs), these define the paradigm.
- **Time**: 2 hours each
- **Priority**: ★★★★ (★★★★★ if you go agent route)

---

## 3. Ongoing Subscriptions (Low Effort, High Yield)

Subscribe to these and read whenever they publish:

| Source | What | Why |
|---|---|---|
| **Cameron Wolfe's "Deep (Learning) Focus" substack** | https://cameronrwolfe.substack.com | Best explainer of recent papers. ~weekly. |
| **Sebastian Raschka's substack** | https://magazine.sebastianraschka.com | Practical LLM engineering. Code-heavy. |
| **Lilian Weng's blog** | https://lilianweng.github.io | Deep dives. Less frequent but dense. |
| **HuggingFace blog** | https://huggingface.co/blog | Practical writeups + new feature releases. |
| **DeepSeek Twitter/X** | @deepseek_ai | They publish frontier work and release notes early. |

---

## 4. Source Code Reading Map (Priority Order)

When you want to learn by reading code rather than papers:

| Order | Repo / File | What you'll learn |
|---|---|---|
| 1 | Raschka's `code-lora-from-scratch` (Lightning Studio) | LoRA in ~50 lines, no framework noise |
| 2 | `huggingface/peft → lora/layer.py` | LoRA math implementation in production form |
| 3 | `huggingface/trl → utils.py` (`DataCollatorForCompletionOnlyLM`) | Assistant-only loss masking |
| 4 | `huggingface/trl → sft_trainer.py` | Cloud-side SFT loop |
| 5 | `huggingface/trl → dpo_trainer.py` | DPO implementation |
| 6 | `allenai/open-instruct` (Tulu 3 code) | **Reference RLVR recipe — closest to your CAD setup** |
| 7 | `huggingface/trl → grpo_trainer.py` | GRPO implementation |
| 8 | `ml-explore/mlx-vlm → trainer/sft_trainer.py` | MLX-side equivalent (you've half-seen) |
| 9 | `unslothai/unsloth → kernels/` | Optimized Triton kernels — only if you go deep on speed |

**Reading strategy**: don't read top-to-bottom. Use grep / IDE jump-to-definition. Start at the training loop (`for step in range(iters)`), follow each function call as you encounter it.

---

## 5. What NOT to Read First (Even Though It's Famous)

These are mentioned everywhere but will mislead or bore a practitioner at your stage. Defer them.

| Title | Why defer |
|---|---|
| "Attention Is All You Need" (2017) | Foundational but archaeological. You need a *mental model* of attention (use The Illustrated Transformer in Phase 1) — you don't need the original paper to build modern fine-tunes. |
| "GPT-3 paper" (2020) | Historically important but the practical recipes have moved on. Use DeepSeek-R1 and Tulu 3 for the current playbook. |
| FlashAttention 1/2/3 | Optimization-level. Irrelevant unless you're writing custom CUDA kernels. |
| Most MoE papers (Mixtral etc.) | Not relevant to single-model fine-tuning. |
| RLHF survey papers | Most are out of date by 6 months. Read the *latest* DeepSeek report instead. |

**Rule**: when in doubt, prefer **a recent technical report from a frontier lab** (DeepSeek, AI2, Anthropic, Meta, Mistral) over an older theoretical paper.

---

## 6. How to Read a Paper Efficiently (30-Minute Method)

When time is short, use this loop on every paper:

```
Step 1 (5 min):  Read abstract + look at all figures
Step 2 (5 min):  Read introduction (last paragraph esp.) + conclusion
Step 3 (10 min): Scan section headers; read the methods section selectively
Step 4 (10 min): Open the GitHub code; find the function that implements the method
                  (this step replaces 50% of paper reading)
```

If after Step 1+2 the paper still seems relevant, do Step 3+4. If not, drop it.

**Note-taking discipline**: After every paper, write 3 sentences:
1. What problem does it solve?
2. What's the core trick?
3. What would I do differently in my project because of this?

If you can't write sentence 3, the paper wasn't worth reading at this stage.

---

## 7. A Suggested Calendar (~4 months at evening + weekend pace)

This assumes ~6-10 hrs/week, not full-time. If you can put in more, compress; if less, stretch. The point of the calendar is the *order*, not the timing.

| Month | Reading | Output |
|---|---|---|
| **Month 1** | Phase 1 (Raschka LoRA-from-scratch + PEFT source + LoRA paper) → Phase 1.5 (eval hygiene checklist + build a real eval set) | A 30-prompt eval set with fact probes + style probes. A documented adapter (you can explain every tensor). Verified chat-template parity. |
| **Month 2** | TRL `sft_trainer.py` + `dpo_trainer.py` → InstructGPT + DPO + ORPO | Run DPO or ORPO on Douyin if you have preference pairs (or generate them with a stronger model). Compare against your Month-1 baseline using the real eval set. |
| **Month 3** | OpenSCAD weekend → Codex paper → STaR → Tulu 3 RLVR + OpenAI RFT docs | Rung 1 + Rung 2 on CAD: SFT on 50-100 hand-curated examples, then best-of-N + rejection-sampling SFT with your geometry verifier. Ship a `pass@k` script. |
| **Month 4** | RLEF + DeepSeek-Math + DeepSeek-R1 + TRL `grpo_trainer.py` → ml-engineering book + cloud production mechanics (4.e) | Rung 3 (Tulu-style RLVR) on CAD. Stand up experiment tracking + dataset versioning before your first cloud run. Migrate pipeline to PyTorch + TRL on 火山引擎. |
| **Month 5+** | Re-read whichever phase felt weakest. Read latest 2026 frontier reports as they ship. | Iterate on the project that's actually shipping. |

**Don't push to Month 4 with broken Month 1 fundamentals.** Slipping a month here is fine; slipping over a shaky foundation is expensive.

After Month 3 you'll have:
- Direct experience with SFT and DPO/ORPO
- Source-level familiarity with the production toolchain (TRL + PEFT)
- A clear sense of when to train vs. when to RAG vs. when to prompt
- An OpenSCAD generation prototype at rung 1-2 (SFT + best-of-N rejection sampling)

After Month 4 you'll have:
- At least one verifier-based RL variant under your belt (Tulu-style RLVR)
- A pipeline running on 火山引擎 with proper experiment tracking and dataset versioning
- A clearer sense of when each method in the ladder is worth its cost

That's not "junior ML engineer" level. That's already practitioner-grade.

---

## 8. Closing Note

The field has a strange property: **the best 20 papers will teach you 80% of what you need to ship real systems**. Most of the noise comes from the other 200 papers you don't need to read.

Stay practitioner-minded. Read with a project. Ship something — anything — between every two reading sessions. Theory without practice rots fast in this field.

You have an unusual advantage: you came at this from an engineering background, with a real project in mind, and you've already shipped a complete fine-tuning loop. **Most ML engineers spend their first year reading and never running anything end-to-end.** You did it backwards, which is correct.

Now read.

---

*Curated for an engineer transitioning from MLX local experiments to cloud production fine-tuning, with KOX-ICC video creation and CAD operation as anchor projects.*
