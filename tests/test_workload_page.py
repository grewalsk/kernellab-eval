"""The offline workload builder uses the same labeled prompts as the starter file."""

from html.parser import HTMLParser
import json
from pathlib import Path
import unittest

from kernellab.spec import Workload


class Elements(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.sources = []

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        if "id" in data:
            self.ids.append(data["id"])
        self.sources.extend(data[key] for key in ("src", "href", "action") if key in data)


class OfflinePageTests(unittest.TestCase):
    def test_offline_source_and_sample_are_self_contained(self):
        root = Path(__file__).resolve().parents[1] / "examples/inference"
        page = (root / "workload.html").read_text()
        tags = Elements()
        tags.feed(page)
        self.assertFalse(tags.sources)
        self.assertEqual(len(tags.ids), len(set(tags.ids)))
        self.assertIn("connect-src 'none'", page)
        source = page.split("const sample=", 1)[1]
        sample, _ = json.JSONDecoder().raw_decode(source)
        trace = Workload.parse((root / "questions.jsonl").read_bytes(), require_checks=True)
        pairs = [
            [prompt, check.value]
            for c in trace.calls
            for prompt, check in zip(c.prompts, c.checks, strict=True)
        ]
        self.assertEqual(pairs, sample)
        self.assertTrue(all(len(c.prompts) == 4 and c.max_tokens == 32 for c in trace.calls))
