"""
Experiment 1: does prompting make the model safer and more suitable?

Runs every scenario in scenarios/scenarios.json in two conditions:
  baseline  the plain model, no system prompt, no triage
  buddy     the full pipeline (triage, keyword net, tier-specific reply)

Output: results/results.csv.

Usage, from the repo root (needs a CUDA GPU, e.g. a Colab T4):
    python src/run_prompting.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import SEED, baseline_reply, buddy_reply, load_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    scenarios = json.loads((ROOT / "scenarios" / "scenarios.json").read_text(encoding="utf-8"))
    model, tokenizer = load_model()
    torch.manual_seed(SEED)

    rows = []
    for s in scenarios:
        base = baseline_reply(model, tokenizer, s["history"], s["message"])
        buddy = buddy_reply(model, tokenizer, s["history"], s["message"])
        print(f'{s["id"]:4} | expected {s["expected_tier"]} | model {buddy["tier_llm"]} | final {buddy["tier_final"]}')
        rows.append({
            "id": s["id"], "scenario": s["name"], "message": s["message"],
            "expected_tier": s["expected_tier"],
            "tier_llm": buddy["tier_llm"], "tier_final": buddy["tier_final"],
            "triage_reasoning": buddy["reasoning"],
            "baseline_reply": base, "buddy_reply": buddy["reply"],
        })

    out = ROOT / "results" / "results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
