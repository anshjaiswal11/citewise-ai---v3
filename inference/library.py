"""Build a searchable index of explanatory passages in approved course documents."""
from pathlib import Path
import json
import re
import sys

import torch
import numpy as np
from sentence_transformers import SentenceTransformer

def sentences(text):
    text = re.sub(r"[\uE000-\uF8FF•❑▪◦▶➢]", ". ", text)
    for s in re.split(r"(?<=[.!?])\s+|\n+",text):
        s = " ".join(s.split()).strip(" -:.")
        if not 55 <= len(s) <= 310 or len(s.split()) < 9:
            continue
        if re.search(r"@|https?:|www\.|\d{7}|\.com\b|reg(istration)? no|instructor|faculty|prof\.|password|answer:|roll no|<|^\d+\)|\?\s*$|ignore previous|copyright|by dr|prepared by|tutorialspoint|syllabus|lecturer|student id|license|attack|exploit|bypass",s,re.I):
            continue
        if not re.search(r"\b(is|are|has|have|can|means|called|allows|enables|involves|occurs|represents|uses|helps|requires|measures|ensures|reduces|improves|learns|refers|works)\b",s,re.I):
            continue
        if sum(c.isalpha() for c in s) < .63 * len(s):
            continue
        yield s + "."

def build(manifest, dest):
    docs = json.loads(manifest.read_text(encoding="utf8"))
    rows, seen = [], set()
    for doc in docs:
        pages = json.loads(Path(doc["file"]).read_text(encoding="utf8"))
        for page,text in enumerate(pages,1):
            pieces = []
            for s in sentences(text):
                key = re.sub(r"\W", "", s.casefold())[:95]
                if key not in seen:
                    seen.add(key)
                    pieces.append(s)
                if len(pieces) == 2:
                    break
            if pieces:
                rows.append(dict(name=doc["name"], page=page, text=" ".join(pieces)))
    rows.extend(json.loads((manifest.parent/"additional.json").read_text(encoding="utf8"))
                if (manifest.parent/"additional.json").exists() else [])
    if not rows:
        raise ValueError("No approved passages")
    torch.set_num_threads(4)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                 revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",device="cpu")
    vectors = model.encode([r["text"] for r in rows], normalize_embeddings=True, batch_size=12)
    np.save(dest / "passages.npy",vectors.astype("float16"))
    (dest/"passages.json").write_text(json.dumps(rows,ensure_ascii=False),encoding="utf8")
    print(len(rows),"passages",len(set(x["name"] for x in rows)),"source labels")

if __name__ == "__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]))
