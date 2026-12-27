"""Fit a local question writer or generate drafts for human review."""
import argparse
import csv
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"


def prompt(tokenizer, course, topic):
    return tokenizer.apply_chat_template([
        {"role": "system", "content": "You write short university exam questions."},
        {"role": "user", "content": f"Write one practice question on {topic} for {course}. No answer."}
    ], add_generation_prompt=True, tokenize=True)


def fit(model, tokenizer, courses, args):
    if args.adapter.exists():
        raise ValueError("Choose a new adapter directory to preserve earlier runs.")
    examples = set()
    for c in courses:
        for t in c["topics"]:
            for q in t["questions"]:
                examples.add((c["university"] + " " + c["course"] + " " + c["exam"], t["topic"], q))
    samples = []
    for course, topic, question in sorted(examples):
        prefix = prompt(tokenizer, course, topic)
        target = tokenizer.encode(question, add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(prefix + target) > 512:
            raise ValueError(f"Shorten training example for {course} / {topic}")
        samples.append((torch.tensor([prefix + target]), torch.tensor([[-100] * len(prefix) + target])))
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05, task_type="CAUSAL_LM"
    ))
    model.train()
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0003)
    losses = []
    for epoch in range(args.epochs):
        random.shuffle(samples)
        total = 0
        for x, y in samples:
            optimizer.zero_grad()
            loss = model(input_ids=x.to(model.device), labels=y.to(model.device), use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        losses.append(round(total / len(samples), 4))
        print(f"Epoch {epoch+1}: training loss {losses[-1]}", flush=True)
    model.save_pretrained(args.adapter, safe_serialization=True)
    (args.adapter / "run.json").write_text(json.dumps({
        "base": BASE, "revision": REV, "examples": len(samples), "training_loss": losses,
        "purpose": "Drafting practice questions only"
    }, indent=2), encoding="utf-8")


@torch.inference_mode()
def draft(model, tokenizer, courses, args):
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    with args.drafts.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "topic", "question"])
        seen = set()
        for c in courses:
            for t in c["topics"]:
                if t["id"] in seen:
                    continue
                seen.add(t["id"])
                course = c["university"] + " " + c["course"] + " " + c["exam"]
                x = torch.tensor([prompt(tokenizer, course, t["topic"])], device=model.device)
                tokens = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                        max_new_tokens=80, do_sample=True, temperature=0.65,
                                        top_p=0.9, no_repeat_ngram_size=4,
                                        pad_token_id=tokenizer.eos_token_id)
                q = tokenizer.decode(tokens[0, x.shape[1]:], skip_special_tokens=True).strip()
                if q and q[0] not in "=+-@" and q not in t["questions"]:
                    writer.writerow([t["id"], t["topic"], " ".join(q.split())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--drafts", type=Path, help="Write unverified drafts instead of training")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    courses = json.loads(args.catalogue.read_text(encoding="utf-8"))
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, use_safetensors=True)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    (draft if args.drafts else fit)(model, tokenizer, courses, args)
