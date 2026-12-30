"""Deterministic inputs and real loopback requests with a tiny in-memory backend."""

from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import unittest

from kernellab import LabError
from kernellab.metal.source import generate
from kernellab.spec import Call, Plan
from scripts import client_replay as client
from scripts.client_results import ROLES, _stats, jobs, summarize
from tests.test_deployment import Fixture


class MemoryFixture(Fixture):
    def audit(self, runner, call, reference):
        self.assert_answers = runner.run(call).answers == reference
        frames = sum(len(a.token_ids) for a in reference)
        return dict(
            metric="raw_logits",
            frames=frames,
            values=frames * 8,
            different_frames=int(not self.assert_answers),
        )


class ClientTests(unittest.TestCase):
    def test_order_balance(self):
        schedule = jobs(24, [1, 8], 443)
        for n in (1, 8):
            rows = [j for j in schedule if j["clients"] == n and j["pass"] >= 0]
            self.assertEqual(len(rows), 9)
            for pos in range(3):
                self.assertEqual(set(ROLES), {r["role"] for r in rows[pos::3]})
                group = rows[pos * 3 : pos * 3 + 3]
                self.assertEqual(group[0]["slices"], group[1]["slices"])
                self.assertEqual(group[1]["slices"], group[2]["slices"])
        for bad in ([], [3, 3], [5], [0], [33]):
            with self.assertRaises(ValueError):
                jobs(24, bad, 443)

    def test_prefix_reuse_cannot_mix_independent_clients(self):
        from scripts.client_results import _verify_trial

        job = {"clients": 2, "pass": 0, "role": "selected", "slices": [[0], [1]]}
        rows = [{"id": i, "start": 0, "queued": 10, "width": 2, "ns": 120} for i in range(2)]
        groups = [{"ids": [1, 0], "peak": 10, "ns": 100, "kernels": 1}]
        trial = dict(job, rows=rows, groups=groups)
        doc = {"caps": [2, 2], "peak_limit": 20}
        _verify_trial(doc, job, trial, Plan(batch=2), set())
        for cache in ("prefix", "aligned", "block"):
            with self.assertRaisesRegex(ValueError, "Impossible batch size"):
                _verify_trial(doc, job, trial, Plan(batch=2, cache=cache), set())

    def test_dispatches_cannot_consume_the_same_gpu_time_twice(self):
        from scripts.client_results import _verify_trial

        job = {"clients": 2, "pass": 0, "role": "serial", "slices": [[0], [1]]}
        rows = [{"id": i, "start": 0, "queued": 10, "width": 1, "ns": 120} for i in range(2)]
        groups = [{"ids": [i], "peak": 10, "ns": 100, "kernels": 0} for i in range(2)]
        trial = dict(job, rows=rows, groups=groups)
        doc = {"caps": [2, 2], "peak_limit": 20}
        with self.assertRaisesRegex(ValueError, "outside client timer"):
            _verify_trial(doc, job, trial, Plan(), set())
        rows[1]["ns"] = 210
        _verify_trial(doc, job, trial, Plan(), set())

    def test_correct_replies_deadline_and_wall_clock(self):
        runs = [
            dict(
                rows=[
                    dict(id=0, start=0, ns=500_000_000),
                    dict(id=1, start=1, ns=499_999_990),
                    dict(id=2, start=0, ns=500_000_001),
                ],
                groups=[dict(ids=[0, 1, 2], peak=128)],
            )
        ]
        stats = _stats(runs, [True, False, True], 500)
        self.assertEqual((stats["requests"], stats["correct"], stats["on_time"]), (3, 2, 1))
        self.assertEqual(stats["wall_ns"], 500_000_001)
        self.assertEqual(stats["p95_ms"], 500.000001)
        self.assertAlmostEqual(stats["correct_on_time_per_s"], 2)
        self.assertIsNone(_stats(runs, [True, False, True], 1)["ms_per_correct_on_time"])

    def test_loopback_matches_and_rejects_tampering(self):
        backend = MemoryFixture()
        runtime = client._Capture()
        runtime.release = {"id": "test"}
        runtime.refresh = lambda **kwargs: False
        runtime._marker = lambda _: None
        runtime.settings = None
        runtime.limit = 64 * 2**20
        cases = [Call((f"test prompt {i}",), 4) for i in range(4)]
        runtime.indices = {c.prompts[0]: i for i, c in enumerate(cases)}
        kernel, _ = next(generate("head", "q4", 896, 151936))
        plan = Plan(engine="compiled", batch=2, kernels=(kernel,))
        runners = {
            "serial": backend.build(),
            "selected": backend.build(plan),
            "no-kernels": backend.build(replace(plan, kernels=())),
        }
        payloads = [json.dumps(dict(prompt=c.prompts[0], max_tokens=4)) for c in cases]
        answers = [runners["serial"].run(c).answers[0] for c in cases]
        expected = [json.loads(json.dumps(asdict(a))) for a in answers]
        doc = dict(
            matched=True,
            release="test",
            workload="held-out",
            plan=asdict(plan),
            source=sha256(Path(client.__file__).read_bytes()).hexdigest(),
            sizes=[2, 2],
            tokens=[2] * 4,
            passed=[True, True, True, False],
            caps=[4] * 4,
            peak_limit=runtime.limit,
            min_quality=0.75,
            clients=[2],
            seed=443,
            window_ms=5,
            deadline_ms=500,
        )
        direct = dict(
            release="test",
            workload="held-out",
            reference="mlx_lm.stream_generate",
            calls=2,
            matched=True,
            different=[],
            checks=4,
            prompts=4,
            tokens=8,
            reference_passed=3,
            candidate_passed=3,
        )
        schedule = jobs(4, [2], 443)
        doc["trials"] = [
            client._trial(runtime, runners[j["role"]], j, payloads, expected, 5)
            for j in schedule
        ]
        doc["audits"] = client._audit(
            backend, runners, doc["trials"], cases, answers, runtime.limit
        )
        result = summarize(doc, direct, vocab=8)
        for arm in ROLES:
            self.assertEqual(result["results"]["2"][arm]["correct"], 9)
        self.assertNotIn("test prompt", json.dumps(doc))
        for change in (
            lambda d: d["trials"].pop(),
            lambda d: d["trials"][0]["rows"][0].update(queued=10**16),
            lambda d: d["trials"][0]["groups"][0].update(peak=2**30),
            lambda d: d["audits"].pop(),
            lambda d: d["audits"][0].update(different_frames=1),
            lambda d: d["trials"][0]["rows"][0].update(width=4),
            lambda d: d.update(passed=[True] * 4),
            lambda d: d.update(source="different"),
        ):
            with self.assertRaises(ValueError):
                other = deepcopy(doc)
                change(other)
                summarize(other, direct)
        backend.mode = "wrong"
        with self.assertRaisesRegex(LabError, "Answer changed"):
            client._trial(runtime, runners["selected"], schedule[0], payloads, expected, 5)
