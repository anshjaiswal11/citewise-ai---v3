"""Single-example MiniLM and merged SmolLM2 for CPU-only inference."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ASSETS = Path(__file__).resolve().parent / "assets"


def data(filename):
    return json.loads((ASSETS / filename).read_text(encoding="utf8"))


@lru_cache(maxsize=2)
def load(name):
    weights = {}
    for part in ASSETS.glob(name + "-*.npz"):
        with np.load(part, allow_pickle=False) as archive:
            for key in archive.files:
                weights[key] = archive[key]
    for key in list(weights):
        if key.endswith(".scale"):
            target = key[:-6]
            weights[target] = weights[target] * weights.pop(key)
    tok = Tokenizer.from_file(str(ASSETS / (name + ".json")))
    # These are single-example requests. No padding or attention mask is needed.
    tok.no_padding()
    tok.enable_truncation(max_length=256 if name == "mini" else 416)
    return weights, tok


def attend(q, k, v, causal=False):
    dots = (q @ k.swapaxes(1, 2)) / np.float32(q.shape[-1] ** 0.5)
    if causal:
        dots[:, np.triu(np.ones(dots.shape[1:], dtype=bool), 1)] = -np.inf
    exp = np.exp(dots - dots.max(axis=-1, keepdims=True))
    result = (exp / exp.sum(axis=-1, keepdims=True)) @ v
    return result.transpose(1, 0, 2).reshape(q.shape[1], -1)


def embed(text):
    w, tok = load("mini")
    ids = tok.encode(text.lower()).ids

    def norm(x, key):
        x = x - x.mean(axis=-1, keepdims=True)
        return x / np.sqrt((x*x).mean(axis=-1, keepdims=True) + 1e-12) * w[key+".weight"] + w[key+".bias"]

    def dense(x, key):
        return x @ w[key+".weight"].T + w[key+".bias"]

    x = norm(w["embeddings.word_embeddings.weight"][ids]
             + w["embeddings.position_embeddings.weight"][:len(ids)]
             + w["embeddings.token_type_embeddings.weight"][0], "embeddings.LayerNorm")
    for layer in range(6):
        key = f"encoder.layer.{layer}."
        q, k, v = [dense(x, key+"attention.self."+p).reshape(len(ids), 12, 32).transpose(1, 0, 2)
                   for p in ("query", "key", "value")]
        x = norm(x + dense(attend(q,k,v), key+"attention.output.dense"), key+"attention.output.LayerNorm")
        y = dense(x, key+"intermediate.dense")
        y = 0.5 * y * (1 + np.tanh(0.79788456 * (y + 0.044715 * y*y*y)))
        x = norm(x + dense(y, key+"output.dense"), key+"output.LayerNorm")
    v = x.mean(axis=0)
    return v / np.linalg.norm(v)


def classify(code, topics, query):
    w, tok = load("smol")
    options = "\n".join(f"{letter}. {topic}" for letter, topic in zip("ABC", topics))
    prompt = ("<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
              f"<|im_start|>user\n{code}: Choose the best topic for this study question.\n{options}\n"
              f"Question: {query}\nLetter only.<|im_end|>\n<|im_start|>assistant\n")
    ids = tok.encode(prompt, add_special_tokens=False).ids
    pos = np.arange(len(ids), dtype=np.float32)[:, None] * 100000.0 ** (-np.arange(32, dtype=np.float32) / 32)
    cos, sin = np.cos(pos), np.sin(pos)

    def rotate(x):
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate((a*cos - b*sin, b*cos + a*sin), axis=-1)

    def norm(x, name):
        return x * (1 / np.sqrt((x*x).mean(axis=-1, keepdims=True) + 1e-5)) * w[name+".weight"]

    x = w["model.embed_tokens.weight"][ids]
    for i in range(30):
        prefix = f"model.layers.{i}."
        y = norm(x, prefix+"input_layernorm")
        q,k,v = [(y @ w[prefix+"self_attn."+p+"_proj.weight"].T).reshape(len(ids), -1, 64).transpose(1,0,2)
                 for p in "qkv"]
        context = attend(rotate(q), rotate(k).repeat(3, axis=0), v.repeat(3, axis=0), True)
        x += context @ w[prefix+"self_attn.o_proj.weight"].T
        y = norm(x, prefix+"post_attention_layernorm")
        gate = y @ w[prefix+"mlp.gate_proj.weight"].T
        up = y @ w[prefix+"mlp.up_proj.weight"].T
        x += (gate / (1 + np.exp(-gate)) * up) @ w[prefix+"mlp.down_proj.weight"].T
    return int(np.argmax(norm(x[-1], "model.norm") @ w["choice"].T))


VECTORS = {k: np.array(v, dtype=np.float32) for k,v in data("index.json").items()}
COURSES = data("lessons.json")
NAMES = {c["course"]: [t["topic"] for t in c["topics"]] for c in COURSES}


def search(course, query):
    vector = embed(query)
    ordered = sorted(((float(score), code, index)
                      for code, vectors in VECTORS.items() if not course or code == course
                      for index, score in enumerate(vectors @ vector)), reverse=True)
    score, code, index = ordered[0]
    method = "semantic"
    if score < (0.13 if course else 0.24):
        return dict(index=None, course=course, method=method)
    if code == ordered[1][1] and score - ordered[1][0] < 0.06:
        candidate = classify(code, NAMES[code], query)
        method = "semantic+smollm2-lora"
        if candidate in (index, ordered[1][2]):
            index = candidate
    return dict(index=index, course=code, method=method)
