"""Side-by-side comparison: base model vs LoRA-adapted model.

Runs every prompt in data/valid.jsonl twice — once on the base model, once with
the LoRA adapter applied — and prints both outputs so you can eyeball the
style/structure shift the fine-tune actually produced.
"""
import argparse
import json
import sys
from pathlib import Path

from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template

MODEL = "mlx-community/gemma-4-e4b-it-4bit"
ADAPTER = "./adapters"
VALID = "./data/valid.jsonl"
MAX_TOKENS = 400

SEP = "─" * 70
HEADER = "═" * 70


def load_prompts(path: str) -> list[str]:
    out = []
    for line in open(path, encoding="utf-8"):
        msgs = json.loads(line)["messages"]
        out.append(next(m["content"] for m in msgs if m["role"] == "user"))
    return out


def run(model, processor, config, prompt: str) -> str:
    formatted = apply_chat_template(processor, config, prompt)
    result = generate(model, processor, formatted, max_tokens=MAX_TOKENS, verbose=False)
    return result.text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=ADAPTER, help="adapter dir (use a checkpoint subpath to test earlier iter)")
    ap.add_argument("--limit", type=int, default=None, help="only run first N prompts")
    args = ap.parse_args()

    prompts = load_prompts(VALID)
    if args.limit:
        prompts = prompts[: args.limit]

    print(f"{HEADER}\nBASE MODEL: {MODEL}\nADAPTER: {args.adapter}\nPROMPTS: {len(prompts)}\n{HEADER}\n", flush=True)

    # ---- Base ----
    print(">> Loading base model...", flush=True)
    model, processor = load(MODEL)
    config = model.config
    base_outputs = []
    for i, p in enumerate(prompts, 1):
        print(f"   [base {i}/{len(prompts)}] generating...", flush=True)
        base_outputs.append(run(model, processor, config, p))
    del model, processor

    # ---- Adapted ----
    print(">> Loading model with LoRA adapter...", flush=True)
    model, processor = load(MODEL, adapter_path=args.adapter)
    config = model.config
    tuned_outputs = []
    for i, p in enumerate(prompts, 1):
        print(f"   [tuned {i}/{len(prompts)}] generating...", flush=True)
        tuned_outputs.append(run(model, processor, config, p))

    # ---- Report ----
    print(f"\n{HEADER}\nRESULTS\n{HEADER}\n", flush=True)
    for i, (p, b, t) in enumerate(zip(prompts, base_outputs, tuned_outputs), 1):
        print(f"\n【Prompt {i}】 {p}\n{SEP}")
        print(f"📕 BASE\n{b}\n{SEP}")
        print(f"📗 TUNED\n{t}\n{SEP}")


if __name__ == "__main__":
    sys.exit(main())
