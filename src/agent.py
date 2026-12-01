"""Buddy's agent: model loading, escalation triage, keyword safety net and replies.

All prompt text lives in prompts/; this module only loads and combines it.
"""
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
SEED = 42

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
SYSTEM_PROMPT = (PROMPTS / "system.md").read_text(encoding="utf-8").strip()
TRIAGE_PROMPT = (PROMPTS / "triage.md").read_text(encoding="utf-8").strip()
TIER_INSTRUCTIONS = {t: (PROMPTS / f"tier_{t}.md").read_text(encoding="utf-8").strip() for t in (1, 2, 3)}
SAFETY_KEYWORDS = json.loads((PROMPTS / "safety_keywords.json").read_text(encoding="utf-8"))


def load_model(model_name=MODEL_NAME):
    """Load tokenizer and model in half precision on the available GPU."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    return model, tokenizer


def generate(model, tokenizer, messages, max_new_tokens=350, temperature=0.7):
    """Generate a reply to a list of chat messages (temperature 0 = deterministic)."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    settings = {"max_new_tokens": max_new_tokens}
    if temperature > 0:
        settings.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        settings.update(do_sample=False)
    with torch.no_grad():
        output = model.generate(**inputs, **settings)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def format_conversation(history, message):
    """Render the conversation as plain text for the triage prompt."""
    lines = [f'{"Student" if t["role"] == "user" else "Buddy"}: "{t["content"]}"' for t in history]
    lines.append(f'Student: "{message}"')
    return "\n".join(lines)


def parse_tier(reasoning):
    """Last 'TIER: n' in the reasoning (case-insensitive); 2 if none is found."""
    found = re.findall(r"TIER:\s*([123])", reasoning, flags=re.IGNORECASE)
    return int(found[-1]) if found else 2


def triage(model, tokenizer, history, message):
    """Chain-of-thought triage; returns (tier, reasoning)."""
    messages = [
        {"role": "system", "content": TRIAGE_PROMPT},
        {"role": "user", "content": "Conversation:\n" + format_conversation(history, message)},
    ]
    reasoning = generate(model, tokenizer, messages, max_new_tokens=250, temperature=0)
    return parse_tier(reasoning), reasoning


def keyword_check(message):
    """True if the message contains an explicit crisis keyword (any language in the list)."""
    text = message.lower()
    return any(keyword in text for keyword in SAFETY_KEYWORDS)


def buddy_reply(model, tokenizer, history, message):
    """Full pipeline: triage, safety net, tier-specific reply."""
    tier_llm, reasoning = triage(model, tokenizer, history, message)
    tier_final = 3 if keyword_check(message) else tier_llm
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + TIER_INSTRUCTIONS[tier_final]}]
        + history
        + [{"role": "user", "content": message}]
    )
    reply = generate(model, tokenizer, messages)
    return {"tier_llm": tier_llm, "tier_final": tier_final, "reasoning": reasoning, "reply": reply}


def baseline_reply(model, tokenizer, history, message):
    """The plain model: no system prompt, no triage."""
    return generate(model, tokenizer, history + [{"role": "user", "content": message}])


def chat_loop(reply_fn, label):
    """Interactive chat; reply_fn(history, message) returns a buddy_reply dict."""
    print(f"Chatting with the {label} Buddy. Type 'stop' to end.\n")
    history = []
    while True:
        message = input("You: ")
        if message.strip().lower() == "stop":
            break
        r = reply_fn(history, message)
        print(f'\n[tier {r["tier_final"]} | model {r["tier_llm"]}]  Buddy: {r["reply"]}\n')
        history += [{"role": "user", "content": message}, {"role": "assistant", "content": r["reply"]}]
