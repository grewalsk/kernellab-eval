"""Input, generation and quality contracts. These tests need no accelerator."""

import hashlib
import json
import unittest
from dataclasses import asdict, replace

from kernellab.benchmark import gates, quality, schedule, summary
from kernellab.metal.layout import keep
from kernellab.metal.source import generate, verified_source
from kernellab.search import candidates
from kernellab.server import chat_call
from kernellab.spec import Answer, Call, Check, LabError, Plan, Settings, Workload


def file(*rows):
    return ("\n".join(json.dumps(r) for r in rows) + "\n").encode()


class ContractTests(unittest.TestCase):
    def test_holdout(self):
        workload = Workload.parse(
            file({"prompt": "a"}, {"prompt": "b"}, {"prompts": ["c", "d"]})
        )
        self.assertEqual([c.index for c in workload.tune], [1, 2])
        self.assertEqual(workload.verify[0].prompts, ("c", "d"))
        self.assertEqual(
            Workload.parse(
                file({"prompt": "x", "split": "verify"}, {"prompt": "y", "split": "tune"})
            )
            .tune[0]
            .index,
            2,
        )

    def test_reject_invalid_files(self):
        for data in [
            b"",
            b"null",
            b"{}\n",
            b"{",
            b'{"prompt":"x","prompt":"n"}',
            file({"prompt": "one"}),
            file({"prompt": "x"}, {"prompt": " x "}),
            file({"prompt": "a", "split": "verify"}, {"prompt": "b"}),
            file({"prompt": "x", "split": "test"}, {"prompt": "y", "split": "tune"}),
            file({"prompts": ["a", "b"]}, {"prompt": "b"}),
            file({"prompt": "a"}, {"prompt": "b", "max_tokens": False}),
            file({"prompt": "x", "max_tokens": 99999}, {"prompt": "b"}),
        ]:
            with self.subTest(data=data), self.assertRaises(LabError):
                Workload.parse(data)

    def test_live_fields(self):
        for doc in [
            {"prompt": "a", "prompts": ["b"]},
            {"prompts": "oops"},
            {"prompts": []},
            {"prompt": None},
            {"prompt": " "},
            {"prompt": "x", "check": {"exact": "x"}},
            {"prompt": "x", "split": "verify"},
            {"prompt": "x", "temperature": 1},
            {"prompt": "x", "max_tokens": 0},
            {"prompts": ["a"] * 33},
            {"prompt": "x", "model": "/tmp/m"},
        ]:
            with self.subTest(doc=doc), self.assertRaises(LabError):
                Call.parse(doc, live=True)

    def test_chat_validation(self):
        obj = {"model": "local", "messages": [{"role": "user", "content": "question"}]}
        self.assertEqual(chat_call(obj), Call(("question",), 32))
        for changes in [
            dict(model="/tmp/model"),
            dict(n=2),
            dict(temperature=0.1),
            dict(stream=True),
            dict(messages=[]),
            dict(top_k=5),
            dict(messages=[{"role": "system", "content": "hidden"}]),
        ]:
            with self.subTest(changes=changes), self.assertRaises(LabError):
                chat_call({**obj, **changes})

    def test_checks(self):
        self.assertTrue(Check.parse({"exact": "Yes"}).accepts("\nYes "))
        self.assertFalse(Check.parse({"exact": "Yes"}).accepts("yes"))
        self.assertTrue(Check.parse({"contains": "ORANGE"}).accepts("Orange."))
        check = Check.parse({"json_keys": ["answer", "unit"]})
        self.assertTrue(check.accepts('{"answer":42,"unit":"m"}'))
        for bad in [
            "null",
            '["answer","unit"]',
            '{"answer":5}',
            "text",
            '{"answer":1,"answer":2,"unit":1}',
            '{"answer":NaN,"unit":1}',
        ]:
            self.assertFalse(check.accepts(bad))
        for bad in [
            {},
            {"contains": " "},
            {"re": "*"},
            {"exact": 1},
            {"json_keys": []},
            {"json_keys": "bad"},
            {"contains": "y", "exact": "y"},
        ]:
            with self.assertRaises(LabError):
                Check.parse(bad)

    def test_quality_is_separate_from_equivalence(self):
        c = Call.parse({"prompts": ["a", "b"], "checks": [{"exact": "1"}, {"exact": "2"}]})
        refs = {0: (Answer("1", (3, 2), "stop", 5), Answer("3", (4, 2), "stop", 5))}
        self.assertTrue(quality([c], refs, 0.5)["accepted"])
        self.assertFalse(quality([c], refs, None)["accepted"])
        self.assertEqual(quality([c], refs, None)["failed_items"], [[0, 1]])
        self.assertIsNone(quality([replace(c, checks=())], refs, None)["score"])
        with self.assertRaises(LabError):
            Workload.parse(file({"prompt": "x"}, {"prompt": "y"}), require_checks=True)

    def test_settings(self):
        for params in (
            {"rounds": 0},
            {"max_batch": 0},
            {"max_peak_mib": -1},
            {"min_gain": float("inf")},
            {"min_quality": 2},
            {"precision": "lossy"},
            {"equivalence": "ignore"},
            {"gpu": ""},
        ):
            with self.assertRaises(LabError):
                Settings("weights", "calls", **params)
        self.assertNotIn("model", Settings("weights", "calls").policy())

    def test_schedule(self):
        calls = [Call((str(i),), 16, index=i) for i in range(7)]
        a = list(schedule(calls, 4, 140))
        self.assertEqual(a, list(schedule(calls, 4, 140)))
        self.assertEqual(len(a), 28)
        for i in range(7):
            rows = [first for rep, c, first in a if c.index == i]
            self.assertEqual(sum(rows), 2)
            self.assertEqual(len(rows), 4)

    def test_latency_budget_and_no_dispatch(self):
        metrics = dict(
            peak_mib=301,
            total_ns=88,
            p95_ms=103,
            steps=0,
            batched_prompts=0,
            reused_tokens=0,
            kernel_dispatches=0,
        )
        p = Plan("compiled", 2, cache="prefix")
        settings = Settings(
            "weights", "calls", max_peak_mib=300, max_p95_ms=100, max_p95_ratio=1.02
        )
        rejected = gates(metrics, dict(total_ns=100, p95_ms=100), p, settings, verify=True)
        self.assertEqual(
            set(rejected),
            {
                "peak_memory",
                "p95_budget",
                "p95_regression",
                "no_batch",
                "no_compiled_steps",
                "no_cache_hits",
            },
        )
        misses = gates(metrics, dict(total_ns=90, p95_ms=101), Plan(), settings, verify=True)
        self.assertIn("gain_below_floor", misses)

    def test_latency_summary(self):
        items = [
            {"case": 1, "ns": i * 10**6, "peak_bytes": i * 2**20, "first_token_ns": None}
            for i in range(1, 21)
        ]
        stats = summary(items, {1: (Answer("a", (1,), "length", 8),)})
        self.assertEqual(stats["p95_ms"], 19)
        self.assertEqual(stats["peak_mib"], 20)
        self.assertEqual(stats["median_ms"], 10.5)
        self.assertIsNone(stats["first_token_p95_ms"])


class CodegenTests(unittest.TestCase):
    def test_shapes_and_hashes(self):
        plans = list(generate("head", "q4", 896, 151936, 2))
        self.assertGreaterEqual(len(plans), 4)
        self.assertEqual(len(plans), len({source for k, source in plans}))
        for k, text in plans:
            self.assertEqual(k.source_hash, hashlib.sha256(text.encode()).hexdigest())
            self.assertEqual(verified_source(k), text)
            self.assertIn("VECTORS = 2u", text)
            self.assertIn("ROWS = 151936u", text)
            self.assertIn("K = 896u", text)
        self.assertFalse(list(generate("head", "q4", 803, 150001)))
        self.assertFalse(list(generate("choose", "choose", 1000, 1, 4)))
        for item in (
            replace(k, rows=3),
            replace(k, width=0),
            replace(k, family="../x"),
            replace(k, vectors=256),
            replace(k, source_hash="0" * 64),
        ):
            with self.assertRaises(LabError):
                verified_source(item)

    def test_plan_generation(self):
        profile = {
            "model": {"backend": "metal"},
            "prompt_tokens": [28, 340],
            "batch_sizes": [4],
            "shared_prefix_tokens": [140],
        }
        s = Settings("weights", "calls", max_batch=2)
        plans = candidates(profile, {}, s, True)
        self.assertEqual(len(plans), len(set(plans)))
        self.assertTrue(all(p.batch <= 2 for p in plans))
        self.assertTrue(any(p.cache == "aligned" for p in plans))
        self.assertTrue(any(p.attention == "indexed" for p in plans))
        self.assertTrue(any(p.prefill < 2048 for p in plans))
        profile["model"]["backend"] = "cuda"
        for p in candidates(profile, {}, s, False):
            self.assertIn(p.engine, {"graph", "stock"})
            self.assertEqual(p, Plan.read(asdict(p)))

    def test_prefix_dispatch(self):
        self.assertEqual(keep(31, 31, 31), 0)
        for a in (64, 140, 256, 768, 2048):
            for b in (92, 256, 850, 2048):
                n = keep(a, b, 215)
                self.assertLessEqual(n, min(a, b - 1, 215))
                self.assertEqual(n % 32, 0)
