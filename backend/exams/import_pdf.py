"""Suggest page-level tags for manual review, keeping all source text local."""
import argparse
import csv
import re
from pathlib import Path

import fitz

from exams.train import rows


def suggest(pdf, keywords):
    with fitz.open(pdf) as doc:
        if doc.needs_pass:
            raise ValueError(f"Password-protected paper: {pdf}")
        tags, missing = {}, []
        for n, page in enumerate(doc, 1):
            text = " ".join(page.get_text().casefold().split())
            if len(text) < 40:
                missing.append(n)
            for key, pattern in keywords.items():
                if pattern.search(text):
                    tags.setdefault(key, n)
        if missing:
            raise ValueError(f"{pdf}: check scans or run OCR on pages {missing} before importing")
        if not tags:
            raise ValueError(f"{pdf}: no topics matched, review your keywords")
        return " ".join(f"{k}:{n}" for k, n in tags.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV containing local file paths and sitting metadata")
    parser.add_argument("keywords", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    patterns = {}
    for key, terms in rows(args.keywords, "id keywords"):
        aliases = [re.escape(t.strip().casefold()) for t in terms.split("|") if t.strip()]
        if not aliases or key in patterns:
            parser.error(f"Empty or duplicate keyword group {key}")
        patterns[key] = re.compile(r"(?<!\w)(?:" + "|".join(aliases) + r")(?!\w)")
    result = []
    for uni, code, exam, session, path in rows(args.manifest, "university course exam session path"):
        tags = suggest(args.manifest.parent / path, patterns)
        result.append([uni, code, exam, session, "private", tags])
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("university course exam session source topics".split())
        writer.writerows(result)
    print(f"Review all {len(result)} rows against the originals before adding to papers.csv.")
