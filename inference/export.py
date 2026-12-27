"""Build a minimal Vercel directory from the pinned base models and local adapter."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
EXAMS = ROOT.parent / "backend/exams"


def weights(repo, revision, directory, label, adapter=None):
    home = Path(snapshot_download(repo, revision=revision, allow_patterns=["model.safetensors", "tokenizer.json"]))
    shutil.copy(home / "tokenizer.json", directory / (label + ".json"))
    matrices = {}
    if adapter:
        params = json.loads((adapter / "adapter_config.json").read_text())
        scale = params["lora_alpha"] / params["r"]
        lora = load_file(adapter / "adapter_model.safetensors")
        merged = 0
    with safe_open(home / "model.safetensors", framework="pt", device="cpu") as base:
        for key in base.keys():
            if key.endswith("position_ids") or key.startswith("pooler."):
                continue
            tensor = base.get_tensor(key).float()
            if adapter:
                stem = "base_model.model." + key.removesuffix(".weight") + ".lora_"
                if stem + "A.weight" in lora:
                    tensor = tensor + scale * (lora[stem+"B.weight"] @ lora[stem+"A.weight"])
                    merged += 2
            m = tensor.numpy()
            if key == "model.embed_tokens.weight":
                tok = Tokenizer.from_file(str(home / "tokenizer.json"))
                ids = [tok.encode(c, add_special_tokens=False).ids[0] for c in "ABC"]
                matrices["choice"] = m[ids].copy()
            if m.ndim == 2 and m.size > 1024:
                factor = np.maximum(np.abs(m).max(axis=1, keepdims=True) / 127, 1e-10)
                matrices[key] = np.rint(m / factor).astype("int8")
                matrices[key + ".scale"] = factor
            else:
                matrices[key] = m
    if adapter and merged != len(lora):
        raise ValueError("Unmerged LoRA tensors")
    # Keep each file comfortably below individual upload limits.
    parts = 3 if adapter else 1
    chunks = [{} for _ in range(parts)]
    for key in sorted(matrices, key=lambda k: -matrices[k].nbytes):
        min(chunks, key=lambda c: sum(x.nbytes for x in c.values()))[key] = matrices[key]
    for i, chunk in enumerate(chunks):
        np.savez(directory / f"{label}-{i}.npz", **chunk)


def export(adapter, out):
    torch.set_num_threads(3)
    out.mkdir(parents=True, exist_ok=True)
    directory = out / "assets"
    directory.mkdir(exist_ok=True)
    for name in ("app.py", "engine.py", "notebook.py", "requirements.txt", ".python-version", "vercel.json"):
        shutil.copy(ROOT / name, out / name)
    for name in ("catalogue.json", "lessons.json"):
        shutil.copy(EXAMS / name, directory / name)
    report = json.loads((adapter / "run.json").read_text())
    cards = json.loads((EXAMS / "lessons.json").read_text(encoding="utf8"))
    assert {c["course"]: [t["topic"] for t in c["topics"]] for c in cards} == report["topics"]
    shutil.copy(adapter / "index.json", directory / "index.json")
    weights(report["base"], report["revision"], directory, "smol", adapter)
    weights("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            directory, "mini")
    print("Build bytes", sum(x.stat().st_size for x in directory.iterdir()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.adapter, args.output)
