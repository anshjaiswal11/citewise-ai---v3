import csv
import json
import re
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import fitz
from fastapi.testclient import TestClient

from exams.import_pdf import suggest
from exams.standalone import app
from exams.train import build, hits, tune

ROOT = Path(__file__).parent


class ExamTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        (self.folder / "questions.csv").write_text("id,topic,question\na,A,Why A?\nb,B,Why B?\nc,C,Why C?\nd,D,Why D?\n")

    def data(self, entries):
        with (self.folder / "papers.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow("university course exam session source topics".split())
            writer.writerows(entries)
        return build(self.folder)

    def test_api_and_reproducible_catalogue(self):
        actual = TestClient(app).get("/api/exams/catalogue")
        self.assertEqual(actual.status_code, 200)
        self.assertEqual(actual.json(), json.loads((ROOT / "catalogue.json").read_text(encoding="utf-8")))
        starter = build(ROOT / "starter")
        self.assertEqual([len(c["sessions"]) for c in starter], [1, 1, 6])
        self.assertEqual(starter[-1]["test"]["matches"], 3)

    def test_lessons_are_public_but_sources_stay_private(self):
        response = TestClient(app).get("/api/exams/lessons")
        courses = response.json()["courses"]
        self.assertEqual(len({c["course"] for c in courses}), 19)
        for c in courses:
            self.assertEqual(len(c["topics"]), 3)
            for t in c["topics"]:
                self.assertEqual(set(t), {"topic", "lesson", "question", "answer", "source"})
                self.assertTrue(all(t.values()))
        self.assertNotIn("drive.google", response.text)

    def test_tutor_input_and_disabled_model(self):
        client = TestClient(app)
        path = "/api/exams/match"
        self.assertEqual(client.post(path, json={"course":"bad","query":"hello"}).status_code, 404)
        self.assertEqual(client.post(path, json={"course":"CSE408","query":"a"*281}).status_code, 422)
        with patch("exams.api.model_dir", None):
            self.assertEqual(client.post(path, json={"course":"CSE408","query":"LCS"}).status_code, 503)

    def test_lesson_match_and_no_match(self):
        with patch("exams.api.model_dir", "models"), patch("exams.api.local_index") as model:
            model.return_value.search.side_effect = [1, None]
            for answer in [1, None]:
                res = TestClient(app).post("/api/exams/match", json={"course":"CSE408","query":"knapsack"})
                self.assertEqual(res.json(), {"index":answer})

    def test_boundaries_and_private_sources(self):
        data = self.data([
            ["LPU", "CS", "ETE", "2022-12", "private", "a:1"],
            ["LPU", "CS", "MTE", "2022-12", "private", "b:2"],
            ["Other", "CS", "ETE", "2022-12", "private", "c:2"],
            ["LPU", "OS", "ETE", "2022-12", "private", "d:2"]
        ])
        self.assertEqual([c["topics"][0]["id"] for c in data], list("abcd"))
        self.assertTrue(all(c["decay"] is None and c["test"] is None for c in data))
        self.assertIsNone(data[0]["topics"][0]["evidence"][0]["source"])

    def test_holdout_cannot_leak_future_or_undated_topics(self):
        data = self.data([["LPU", "CS", "ETE", month, "private", tags] for month, tags in [
            ("2023-06", "d:1"), ("2020-06", "a:1"), ("2021-06", "a:2"),
            ("2022-06", "a:3"), ("undated", "b:4")
        ]])[0]
        self.assertEqual(data["test"], dict(count=1, matches=0, session="2023-06", baseline=0))
        self.assertEqual([t["id"] for t in data["topics"]], ["a", "d"])

    def test_decay_selection(self):
        papers = [{"topics": dict.fromkeys(group)} for group in ["abc", "abd", "d"]]
        self.assertLess(tune(papers), 1)
        self.assertEqual(hits(papers[:2], papers[2], 1), (0, 3))

    def test_reject_duplicate_sittings_bad_pages_and_unsafe_urls(self):
        row = ["LPU", "CS", "ETE", "2022-06", "private", "a:1"]
        for invalid in [row, row[:3] + ["2023-06", "private", "b:0"],
                        row[:3] + ["2023-06", "javascript:alert(1)", "b:1"],
                        row[:3] + ["2023-06", "private", "a:1 a:2"]]:
            with self.assertRaises(ValueError):
                self.data([row, invalid])

    def test_pdf_import_and_scan_guard(self):
        path = self.folder / "example.pdf"
        with fitz.open() as pdf:
            pdf.new_page().insert_text((50, 50), "Explain how a stack works. Give a worked example of a stack.")
            pdf.save(path)
        self.assertEqual(suggest(path, {"a": re.compile("stack")}), "a:1")
        with fitz.open() as pdf:
            pdf.new_page()
            pdf.save(self.folder / "blank.pdf")
        with self.assertRaisesRegex(ValueError, "OCR"):
            suggest(self.folder / "blank.pdf", {})
