"""Fit a topic recurrence model per course and export a student-safe catalogue."""
import argparse
import csv
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit


def rows(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns.split():
            raise ValueError(f"{path} needs columns {columns}")
        for row in reader:
            if None in row or not all(v and v.strip() for v in row.values()):
                raise ValueError(f"{path}:{reader.line_num} missing or extra field")
            yield [v.strip() for v in row.values()]


def rank(history, decay):
    """Fit exponentially weighted occurrence rates, one vote per sitting."""
    scores = defaultdict(float)
    for age, paper in enumerate(reversed(history)):
        for key in paper["topics"]:
            scores[key] += decay ** age
    return sorted(scores, key=lambda k: (-scores[k], k))


def hits(history, target, decay):
    top = rank(history, decay)[:3]
    return len(set(top).intersection(target["topics"])), len(top)


def tune(history):
    # Use expanding windows on earlier sittings. Prefer ordinary frequency on ties.
    def objective(decay):
        return sum(hits(history[:i], history[i], decay)[0] for i in range(2, len(history)))
    return max((1.0, 0.85, 0.6), key=objective)


def build(folder):
    questions = {}
    for key, topic, question in rows(folder / "questions.csv", "id topic question"):
        item = questions.setdefault(key, {"id": key, "topic": topic, "questions": []})
        if item["topic"] != topic or question in item["questions"]:
            raise ValueError(f"Conflicting name or duplicate question for {key}")
        item["questions"].append(question)

    groups = defaultdict(dict)
    sources = set()
    for uni, code, exam, session, source, tags in rows(
        folder / "papers.csv", "university course exam session source topics"
    ):
        papers = groups[uni, code, exam]
        if session != "undated":
            month = date.fromisoformat(session + "-01")
            if month > date.today() or month.strftime("%Y-%m") != session:
                raise ValueError(f"Expected past month YYYY-MM, got {session}")
        url = urlsplit(source)
        if source != "private":
            if url.scheme != "https" or not url.hostname or url.username or url.query or url.fragment:
                raise ValueError("Use a public HTTPS source without query or fragment, or private")
            if source in sources:
                raise ValueError(f"Duplicate source for {code} {session}")
            sources.add(source)
        if session in papers:
            raise ValueError(f"Combine sets for {code} {session} into one sitting")
        topics = {}
        for tag in tags.split():
            key, page = tag.rsplit(":", 1)
            if key not in questions or int(page) < 1 or key in topics:
                raise ValueError(f"Invalid or repeated topic {tag} for {code} {session}")
            topics[key] = int(page)
        papers[session] = {"session": session, "source": None if source == "private" else source,
                           "topics": topics}
    if not groups:
        raise ValueError("No exam papers")

    catalogue = []
    for (uni, code, exam), papers in groups.items():
        history = [papers[k] for k in sorted(papers) if k != "undated"]
        # Keep undated material out of every forecast, including evaluation.
        ranked = len(history) >= 3
        selected = history if ranked else list(papers.values())
        decay = tune(history) if ranked else None
        test = None
        if len(history) >= 4:
            train, last = history[:-1], history[-1]
            matches, count = hits(train, last, tune(train))
            test = {"session": last["session"], "matches": matches, "count": count,
                    "baseline": hits(train, last, 1.0)[0]}
        keys = rank(history, decay) if ranked else sorted(
            set().union(*(p["topics"] for p in selected)), key=lambda k: questions[k]["topic"]
        )
        topics = []
        for k in keys:
            evidence = [{"session": p["session"], "source": p["source"], "page": p["topics"][k]}
                        for p in reversed(selected) if k in p["topics"]]
            topics.append({**questions[k], "evidence": evidence})
        catalogue.append({"university": uni, "course": code, "exam": exam,
                          "sessions": sorted(p["session"] for p in selected),
                          "decay": decay, "test": test, "topics": topics})
    return catalogue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = build(args.folder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.output)
    for course in data:
        print(course["course"], len(course["sessions"]), "papers", "holdout", course["test"])
