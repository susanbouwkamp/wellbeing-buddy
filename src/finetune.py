"""LoRA fine-tuning of Buddy's model on ESConv (Liu et al., 2021).

Only the supporter's turns contribute to the loss; the base model stays frozen.
"""
import json
import random
import urllib.request

import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments

ESCONV_URL = "https://raw.githubusercontent.com/thu-coai/Emotional-Support-Conversation/main/ESConv.json"
TRAIN_SYSTEM = "You are a warm, supportive listener helping someone who is going through a difficult time."
MAX_TOKENS = 512        # maximum length of one training piece
TURNS_PER_PIECE = 6     # three seeker-supporter exchanges
MAX_PIECES = 400
SEED = 42


# --- Data --------------------------------------------------------------------

def to_messages(conv):
    """Map ESConv turns to chat roles and merge consecutive turns by one speaker."""
    msgs = []
    for turn in conv["dialog"]:
        role = "user" if turn["speaker"] == "seeker" else "assistant"
        text = turn["content"].strip()
        if not text:
            continue
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += " " + text
        else:
            msgs.append({"role": role, "content": text})
    return msgs


def make_pieces(msgs):
    """Split a conversation into pieces that start with the seeker and end with the supporter."""
    pieces = []
    for start in range(0, len(msgs), TURNS_PER_PIECE):
        piece = msgs[start:start + TURNS_PER_PIECE]
        while piece and piece[0]["role"] != "user":
            piece = piece[1:]
        while piece and piece[-1]["role"] != "assistant":
            piece = piece[:-1]
        if len(piece) >= 2:
            pieces.append(piece)
    return pieces


def token_ids(tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def tokenize_piece(tokenizer, piece):
    """Tokenize a piece; loss is computed on the supporter's turns only (-100 = ignored)."""
    messages = [{"role": "system", "content": TRAIN_SYSTEM}] + piece
    ids = token_ids(tokenizer, messages)
    if len(ids) > MAX_TOKENS:
        return None
    labels = [-100] * len(ids)
    for k, m in enumerate(messages):
        if m["role"] == "assistant":
            start = len(token_ids(tokenizer, messages[:k]))
            end = len(token_ids(tokenizer, messages[:k + 1]))
            labels[start:end] = ids[start:end]
    return {"input_ids": ids, "labels": labels}


def load_training_data(tokenizer):
    conversations = json.loads(urllib.request.urlopen(ESCONV_URL).read())
    random.Random(SEED).shuffle(conversations)
    data = []
    for conv in conversations:
        for piece in make_pieces(to_messages(conv)):
            example = tokenize_piece(tokenizer, piece)
            if example:
                data.append(example)
        if len(data) >= MAX_PIECES:
            break
    return data[:MAX_PIECES]


def collate(batch, pad_id):
    """Right-pad a batch to its longest piece."""
    longest = max(len(x["input_ids"]) for x in batch)
    def pad(seq, value):
        return seq + [value] * (longest - len(seq))
    return {
        "input_ids": torch.tensor([pad(x["input_ids"], pad_id) for x in batch]),
        "labels": torch.tensor([pad(x["labels"], -100) for x in batch]),
        "attention_mask": torch.tensor([pad([1] * len(x["input_ids"]), 0) for x in batch]),
    }


# --- Training ----------------------------------------------------------------

def finetune(model, tokenizer, train_data, loss_path="results/training_loss.csv"):
    """Train a LoRA adapter on the attention projections; returns the PEFT model."""
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir="buddy-lora",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,      # effective batch size 8
        learning_rate=2e-4,
        warmup_steps=3,
        lr_scheduler_type="cosine",
        logging_steps=5,
        fp16=True,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=SEED,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_data,
                      data_collator=lambda b: collate(b, tokenizer.pad_token_id))
    trainer.train()
    model.save_pretrained("buddy-lora")

    loss = pd.DataFrame([x for x in trainer.state.log_history if "loss" in x])
    loss.to_csv(loss_path, index=False)

    model.eval()
    model.config.use_cache = True
    model.gradient_checkpointing_disable()
    return model
