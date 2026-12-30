"""Two-plan service lifecycle tests with deterministic in-memory timings."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kernellab import LabError, Settings, identity, benchmark, optimize
from kernellab.dispatch import Dispatch
from kernellab.registry import Registry
from kernellab.spec import Call
from kernellab_profiles import ProfileRuntime, _page
from tests.test_deployment import Fixture


class Backend(Fixture):
    over_budget = False

    def profile(self, calls):
        info = super().profile(calls)
        info["batch_sizes"] = [len(c.prompts) for c in calls]
        return info

    def audit(self, runner, call, reference):
        doc = super().audit(runner, call, reference)
        doc.update(frames=len(reference) * 2, values=len(reference) * 10)
        return doc

    @staticmethod
    def measure(backend, runner, call):
        values, row = Fixture.measure(backend, runner, call)
        if runner.plan.batch > 1 and len(call.prompts) > 1:
            row["batched_prompts"] = len(call.prompts)
            row["ns"] //= runner.plan.batch
        if backend.over_budget:
            row["peak_bytes"] = 99 * 2**20
        return values, row


class ProfilesTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.device = "one"
        self.model = self.root / "model"
        self.model.mkdir()
        for file in ("config.json", "model.safetensors", "tokenizer.json"):
            (self.model / file).write_bytes(b"mock")
        self.backend = Backend()
        self.enterContext(
            patch.object(
                identity,
                "device",
                side_effect=lambda g: {"backend": "metal", "name": self.device},
            )
        )
        self.enterContext(
            patch.object(identity, "live_device", side_effect=lambda g: self.device)
        )
        self.enterContext(patch.object(identity, "is_cuda", return_value=False))
        self.load = self.enterContext(
            patch.object(identity, "make_backend", return_value=self.backend)
        )
        self.enterContext(patch.object(benchmark, "time_call", side_effect=Backend.measure))
        self.states = {}
        self.refs = {}
        self.settings = {}
        for n in (1, 4):
            trace = self.root / f"{n}.jsonl"
            rows = [{"prompts": [f"private-sample-{i}-{j}" for j in range(n)]} for i in (0, 1)]
            trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.settings[n] = Settings(
                self.model, trace, gpu="metal", precision="q4", max_peak_mib=40
            )
            self.states[n] = self.root / f"state-{n}"
            self.refs[n] = optimize(self.settings[n], state=self.states[n])
            self.assertEqual(self.refs[n]["plan"]["batch"], n)
        self.load.reset_mock()

    def runtime(self, shadow=False):
        return ProfileRuntime(self.states[4], self.states[1], log=lambda _: None, shadow=shadow)

    def test_one_backend_partial_and_full_requests(self):
        with self.runtime(shadow=True) as runtime:
            self.load.assert_called_once()
            for n in (1, 2, 3, 4, 5, 1):
                got = runtime.generate([str(i) for i in range(n)])
                w = 4 if n >= 4 else 1
                self.assertEqual(got.metrics["route_width"], w)
                self.assertTrue(got.metrics["matched"])
                self.assertEqual(got.release, self.refs[w]["id"])
                self.assertIn(f"-b{w}-", got.plan)
                self.assertEqual(len(got.answers), n)
            page = _page(runtime, "/")
            self.assertNotIn("private-sample", page)
            self.assertNotIn(str(self.root), page)
            info = _page(runtime, "/health")
            self.assertEqual(info["profiles"]["batch"], 4)
            self.assertEqual(info["profiles"]["single"], self.refs[1]["id"])
            self.load.assert_called_once()

    def test_queue_uses_the_arrival_group_and_preserves_caller_identity(self):
        with self.runtime() as runtime:
            queue = Dispatch(runtime, _page, 0)
            self.addCleanup(queue.close)
            replies = [queue.submit(Call((str(i),), 5)) for i in range(5)]
            queue.step(0)
            queue.step(0)
            self.assertEqual(
                [r.result(timeout=1).release for r in replies],
                [self.refs[4]["id"]] * 4 + [self.refs[1]["id"]],
            )
            self.assertTrue(all(len(r.result().answers) == 1 for r in replies))

    def test_stale_secondary_blocks_all_requests_until_corrected(self):
        with self.runtime() as runtime:
            path = Path(self.settings[1].workload)
            initial = path.read_bytes()
            path.write_text('{"prompt":"short"}\n')
            with self.assertRaises(LabError):
                runtime.generate(["x"] * 4)
            with self.assertRaisesRegex(LabError, "Pairing failed"):
                runtime.generate("x")
            path.write_bytes(initial)
            self.assertEqual(runtime.generate("x").release, self.refs[1]["id"])
            path.write_bytes(initial.replace(b"private-sample", b"updated"))
            single = runtime.generate("x")
            self.assertNotEqual(single.release, self.refs[1]["id"])
            self.assertEqual(runtime.generate(["y"] * 4).release, self.refs[4]["id"])

    def test_device_change_reoptimizes_both_paths(self):
        with self.runtime() as runtime:
            self.device = "two"
            for n in (4, 1):
                self.assertNotEqual(runtime.generate(["x"] * n).release, self.refs[n]["id"])
                self.assertEqual(
                    Registry(self.states[n]).active()["identity"]["device"]["name"], "two"
                )
            self.assertEqual(self.backend.searches, 4)

    def test_shadow_failure_quarantines_both_profiles(self):
        with self.runtime(shadow=True) as runtime:
            self.backend.mode = "wrong"
            got = runtime.generate("solo")
            self.assertEqual(got.metrics["fallback"], "output_mismatch")
            self.assertEqual(got.answers[0].token_ids, (1, 2))
            self.assertTrue(runtime.quarantined)
            self.assertEqual(
                runtime.generate(["x"] * 4).metrics["fallback"], "previous_mismatch"
            )

    def test_joint_budget_and_incompatible_precision_block_startup(self):
        self.backend.over_budget = True
        with self.assertRaisesRegex(LabError, "memory budget"):
            self.runtime().refresh()
        self.backend.over_budget = False
        optimize(replace(self.settings[1], precision="fp16"), state=self.states[1])
        with self.assertRaisesRegex(LabError, "same precision"):
            self.runtime().refresh()

    def test_mixed_trace_goes_through_the_loopback_server(self):
        import contextlib
        import io
        from scripts.mixed_replay import run, schedule

        rows = [{"prompt": "new"}, {"prompts": ["a", "b", "c", "d"]}]
        trace = self.root / "test.jsonl"
        trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with contextlib.redirect_stdout(io.StringIO()):
            d = run(self.states[4], self.states[1], trace, window_ms=0)
        self.assertEqual(len(d["trials"]), 6)
        self.assertEqual(
            d["calls"],
            [{"case": 1, "width": 1, "tokens": 2}, {"case": 2, "width": 4, "tokens": 8}],
        )
        for row, expected in zip(d["trials"], schedule([1, 2], 731), strict=True):
            self.assertEqual((row["pass"], row["case"], row["order"]), expected)
            self.assertEqual(row["single"]["width"], 1)
            self.assertEqual(row["burst"]["width"], 4)
            self.assertEqual(row["auto"]["width"], 1 if row["case"] == 1 else 4)
        self.assertNotIn('"new"', json.dumps(d))

    def test_refuse_same_state(self):
        with self.assertRaisesRegex(LabError, "separate"):
            ProfileRuntime(self.states[1], self.states[1])
