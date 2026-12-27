"""Create a local semantic index, benchmark it and check the LoRA tie-break."""
import argparse
import json
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

from exams.tutor_model import Tutor

LESSONS = Path(__file__).with_name("lessons.json")


def encoder():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                               revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41", device="cpu")


def encode(net, texts):
    return net.encode(texts, normalize_embeddings=True, convert_to_tensor=True,
                      show_progress_bar=False, batch_size=16)


class LessonIndex:
    def __init__(self, folder):
        torch.set_num_threads(3)
        self.net = encoder()
        self.vectors = json.loads((folder / "index.json").read_text(encoding="utf8"))
        self.tutor = Tutor(folder)
        self.mode = json.loads((folder / "evaluation.json").read_text(encoding="utf8"))["mode"]

    def search(self, code, topics, text):
        if topics != self.tutor.topics[code]:
            raise ValueError("Rebuild the index for this catalogue")
        sims = torch.tensor(self.vectors[code]) @ encode(self.net, [text])[0]
        order = sims.argsort(descending=True).tolist()
        if sims[order[0]] < 0.13:
            return None
        if self.mode == "hybrid" and sims[order[0]] - sims[order[1]] < 0.06:
            choice = self.tutor.predict(code, topics, text)
            if choice in order[:2]:
                return choice
        return order[0]


def build(examples, folder):
    torch.set_num_threads(4)
    net = encoder()
    data = json.loads(examples.read_text(encoding="utf8"))
    cards = {c["course"]: c["topics"] for c in json.loads(LESSONS.read_text(encoding="utf8"))}
    vectors = {}
    probes = []
    for group in data:
        code = group["course"]
        vectors[code] = []
        titles = [c["topic"] for c in cards[code]]
        for i, t in enumerate(group["topics"]):
            card = cards[code][i]
            assert t["topic"] == card["topic"]
            texts = [t["topic"], card["lesson"], card["question"], card["answer"]]
            passages = list(dict.fromkeys(e["text"] for e in t["examples"]))
            v = encode(net, texts + passages)
            centroid = v[:4].mean(0) * 0.75 + v[4:].mean(0) * 0.25
            vectors[code].append(torch.nn.functional.normalize(centroid, dim=0).tolist())
            probes.append((code, titles, t["probe"], i))
    (folder / "index.json").write_text(json.dumps(vectors), encoding="utf8")
    hits = hybrid = ties = 0
    tutor = Tutor(folder)
    for (code, titles, text, target), q in zip(probes, encode(net, [p[2] for p in probes])):
        sims = torch.tensor(vectors[code]) @ q
        order = sims.argsort(descending=True).tolist()
        choice = order[0] if sims[order[0]] >= 0.13 else None
        hits += int(choice == target)
        if choice is not None and sims[order[0]] - sims[order[1]] < 0.06:
            ties += 1
            llm = tutor.predict(code, titles, text)
            if llm in order[:2]:
                choice = llm
        hybrid += int(choice == target)
    report = dict(probes=len(probes), semantic_hits=hits, hybrid_hits=hybrid, ties=ties,
                  mode="hybrid" if hybrid >= hits else "semantic")
    print(report)
    (folder / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    build(args.examples, args.folder)
