"""Train a constrained language model that routes study questions to reviewed cards."""
import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from exams.model import BASE, REV

LETTERS = "ABC"


def encode(tokenizer, course, topics, query):
    if len(topics) != len(LETTERS):
        raise ValueError("This checkpoint requires three lessons per course")
    options = "\n".join(f"{letter}. {topic}" for letter, topic in zip(LETTERS, topics))
    content = f"{course}: Choose the best topic for this study question.\n{options}\nQuestion: {query}\nLetter only."
    return tokenizer.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)


def load_base():
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, use_safetensors=True)
    return tokenizer, model


def scores(model, tokenizer, inputs):
    # Only three possible next tokens. Avoid allocating logits for every input position.
    ids = [tokenizer.encode(s, add_special_tokens=False) for s in LETTERS]
    if any(len(i) != 1 for i in ids):
        raise ValueError("Expected single-token choices")
    width = max(map(len, inputs))
    x = torch.tensor([s + [tokenizer.eos_token_id] * (width - len(s)) for s in inputs], device=model.device)
    last = torch.tensor([len(s) - 1 for s in inputs], device=model.device)
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    hidden = base.model(input_ids=x, use_cache=False).last_hidden_state
    return hidden[torch.arange(len(inputs)), last] @ base.lm_head.weight[[i[0] for i in ids]].T


class Tutor:
    def __init__(self, path):
        self.tokenizer, base = load_base()
        self.model = PeftModel.from_pretrained(base, path).eval()
        self.topics = json.loads((path / "run.json").read_text(encoding="utf8"))["topics"]

    @torch.inference_mode()
    def predict(self, code, titles, query):
        if self.topics.get(code) != titles:
            raise ValueError("Course and model version mismatch")
        x = encode(self.tokenizer, code, titles, query)
        return scores(self.model, self.tokenizer, [x]).argmax().item()


def batches(rows, size=4):
    for pos in range(0, len(rows), size):
        yield rows[pos:pos+size]


@torch.inference_mode()
def evaluate(model, tokenizer, probes):
    model.eval()
    correct = 0
    for batch in batches(probes):
        x, y = zip(*batch)
        predictions = scores(model, tokenizer, x).argmax(dim=1).tolist()
        correct += sum(a == b for a, b in zip(predictions, y))
    return correct


def train(source, output, epochs):
    if output.exists() or epochs < 1:
        raise ValueError("Use a fresh directory and a positive epoch count")
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    data = json.loads(source.read_text(encoding="utf8"))
    tokenizer, base = load_base()
    train_rows, probes, files, seen, titles = [], [], set(), set(), {}
    for c in data:
        code = c["course"]
        names = titles[code] = [t["topic"] for t in c["topics"]]
        for j, topic in enumerate(c["topics"]):
            probes.append((encode(tokenizer, code, names, topic["probe"]), j))
            for e in topic["examples"]:
                query = " ".join(e["text"].split())
                if not query or query.casefold() in seen:
                    continue
                seen.add(query.casefold())
                files.add(e["id"])
                train_rows.append((encode(tokenizer, code, names, query), j))
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                             lora_dropout=0.05, task_type="CAUSAL_LM"))
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.00025)
    report = dict(base=BASE, revision=REV, topics=titles, training_examples=len(train_rows),
                  source_files=len(files), probe_count=len(probes), base_hits=evaluate(model, tokenizer, probes),
                  epochs=[])
    print(len(train_rows), "training examples,", len(files), "files, baseline", report["base_hits"], flush=True)
    for i in range(epochs):
        model.train()
        random.shuffle(train_rows)
        total = 0
        for batch in batches(train_rows):
            x, y = zip(*batch)
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(scores(model, tokenizer, x), torch.tensor(y, device=model.device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()*len(batch)
        result = dict(epoch=i+1, loss=round(total/len(train_rows), 4), probe_hits=evaluate(model, tokenizer, probes))
        report["epochs"].append(result)
        print(result, flush=True)
        model.save_pretrained(output, safe_serialization=True)
        (output / "run.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    train(args.examples, args.output, args.epochs)
