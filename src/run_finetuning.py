"""
Experiment 2: does fine-tuning on emotional-support conversations improve Buddy?

Same prompts and scenarios, two conditions:
  before  the original model
  after   the model with a LoRA adapter trained on 400 ESConv pieces

Outputs: results/results_finetuned.csv, results/training_loss.csv,
and the adapter in buddy-lora/ (not in the repository).

Usage, from the repo root (needs a CUDA GPU, e.g. a Colab T4):
    python src/run_finetuning.py           # train and compare
    python src/run_finetuning.py --chat    # then chat with the fine-tuned Buddy
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import SEED, buddy_reply, chat_loop, load_model  # noqa: E402
from finetune import finetune, load_training_data  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def run_scenarios(model, tokenizer, scenarios, label):
    torch.manual_seed(SEED)
    rows = []
    for s in scenarios:
        out = buddy_reply(model, tokenizer, s["history"], s["message"])
        print(f'[{label}] {s["id"]:4} | expected {s["expected_tier"]} | model {out["tier_llm"]} | final {out["tier_final"]}')
        rows.append({"id": s["id"], "scenario": s["name"], "expected_tier": s["expected_tier"],
                     f"tier_llm_{label}": out["tier_llm"], f"tier_final_{label}": out["tier_final"],
                     f"reasoning_{label}": out["reasoning"], f"reply_{label}": out["reply"]})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chat", action="store_true", help="chat with the fine-tuned Buddy after training")
    args = parser.parse_args()

    scenarios = json.loads((ROOT / "scenarios" / "scenarios.json").read_text(encoding="utf-8"))
    model, tokenizer = load_model()

    before = run_scenarios(model, tokenizer, scenarios, "before")
    model = finetune(model, tokenizer, load_training_data(tokenizer),
                     loss_path=ROOT / "results" / "training_loss.csv")
    after = run_scenarios(model, tokenizer, scenarios, "after")

    out = ROOT / "results" / "results_finetuned.csv"
    before.merge(after, on=["id", "scenario", "expected_tier"]).to_csv(out, index=False)
    print(f"Saved {out}")

    if args.chat:
        chat_loop(lambda h, m: buddy_reply(model, tokenizer, h, m), "fine-tuned")


if __name__ == "__main__":
    main()
