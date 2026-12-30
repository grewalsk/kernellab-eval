"""Exercise the three-arm HTTP harness with tiny, deterministic fake weights."""

from copy import deepcopy
from dataclasses import asdict
import json
import unittest

from kernellab import Runtime
from kernellab.spec import Call, Plan
from kernellab.metal.source import generate
from scripts import client_replay as client
from scripts.traffic_replay import Observed
from scripts.traffic_results import schedule, sources, summarize
from tests.test_clients import MemoryFixture


class HttpStudyTests(unittest.TestCase):
    def test_control_plans_and_schedule(self):
        backend = MemoryFixture()
        runtime = Observed.__new__(Observed)
        Runtime.__init__(runtime)
        runtime.release = {"id": "live"}
        runtime.refresh = lambda **kwargs: False
        runtime._marker = lambda _: None
        runtime.settings = None
        runtime.limit = 64 * 2**20
        cases = [Call((f"review {i}",), 4) for i in range(4)]
        runtime.indices = {c.prompts[0]: i for i, c in enumerate(cases)}
        kernel, _ = next(generate("head", "q4", 896, 151936))
        plans = dict(
            serial=Plan(),
            prior=Plan("compiled", batch=2, cache="aligned", kernels=(kernel,)),
            selected=Plan("compiled", batch=2),
        )
        runners = {name: backend.build(plan) for name, plan in plans.items()}
        payloads = [
            json.dumps(dict(prompt=c.prompts[0], max_tokens=c.max_tokens)).encode()
            for c in cases
        ]
        reference = [runners["serial"].run(c).answers[0] for c in cases]
        expected = json.loads(json.dumps([asdict(a) for a in reference]))
        doc = dict(
            matched=True,
            sources=sources(),
            workload="fresh",
            release="live",
            prior="previous",
            sizes=[1] * 4,
            passed=[False, True, True, True],
            positive=[True, False, True, False],
            tokens=[2] * 4,
            caps=[4] * 4,
            peak_limit=runtime.limit,
            plan=asdict(plans["selected"]),
            prior_plan=asdict(plans["prior"]),
            clients=[2],
            seed=443,
            window_ms=5,
            deadline_ms=500,
            min_quality=0.75,
        )
        check = dict(
            workload="fresh",
            release="live",
            reference="mlx_lm.stream_generate",
            calls=4,
            prompts=4,
            tokens=8,
            matched=True,
            different=[],
            checks=4,
            candidate_passed=3,
            reference_passed=3,
        )
        previous = {**check, "release": "previous"}
        doc["trials"] = [
            client._trial(runtime, runners[job["role"]], job, payloads, expected, 5)
            for job in schedule(4, [2], 443)
        ]
        doc["audits"] = client._audit(
            backend, runners, doc["trials"], cases, reference, runtime.limit
        )
        summary = summarize(doc, check, previous, vocab=8)
        self.assertEqual(summary["labels"]["positive"], {"passed": 1, "n": 2})
        self.assertEqual(set(summary["results"]["2"]), set(plans))
        for name in plans:
            self.assertEqual(summary["results"]["2"][name]["correct"], 9)
        self.assertEqual(summary["results"]["2"]["prior"]["dispatches"], {1: 12})
        self.assertNotIn("review 0", json.dumps(doc))
        for mutate in (
            lambda d: d["trials"][0]["groups"].pop(),
            lambda d: d["trials"][0]["rows"][0].update(width=9),
            lambda d: d["audits"][0].update(different_frames=1),
            lambda d: d["audits"].pop(),
            lambda d: d["sources"].update({"kernellab_traffic.py": "new"}),
            lambda d: d.update(positive=[]),
            lambda d: d.update(matched=False),
            lambda d: d.update(prior="live"),
        ):
            with self.assertRaises(ValueError):
                other = deepcopy(doc)
                mutate(other)
                summarize(other, check, previous, vocab=8)
        with self.assertRaises(ValueError):
            summarize(doc, check, {**previous, "matched": False})
