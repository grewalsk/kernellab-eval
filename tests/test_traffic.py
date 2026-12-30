"""Per-request scheduling, validation and activation for the optional client tuner."""

import contextlib
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kernellab import LabError, Settings, benchmark, identity
from kernellab.registry import Registry
from kernellab.spec import Call, Plan
import kernellab_start as start
import kernellab_traffic as traffic
from tests.test_profiles import Backend


def measured(backend, runner, call):
    a, m = Backend.measure(backend, runner, call)
    if backend.mode == "slow" and runner.plan != Plan():
        m["ns"] = 30_000_000
    if backend.mode == "ordered":
        a = tuple(replace(row, text=q) for row, q in zip(a, call.prompts, strict=True))
    return a, m


class TuningTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        for file in ("config.json", "model.safetensors", "tokenizer.json"):
            (self.model / file).write_bytes(b"mock")
        self.trace = self.root / "trace.jsonl"
        items = [
            {
                "prompt": f"private value {i}",
                "check": {"exact": "ok"},
                "max_tokens": 5,
                "split": part,
            }
            for i, part in enumerate(["tune"] * 4 + ["verify"] * 4 + ["audit"] * 4)
        ]
        self.trace.write_text("".join(json.dumps(r) + "\n" for r in items))
        self.settings = Settings(
            self.model,
            self.trace,
            precision="q4",
            max_batch=2,
            min_quality=1.0,
            rounds=1,
            verify_all=True,
            max_peak_mib=40,
        )
        self.reg = Registry(self.root / "active" / "traffic")
        self.config = traffic.policy(2, 5)
        self.name = "Fake device"
        self.backend = Backend()
        self.enterContext(
            patch.object(
                identity, "device", side_effect=lambda _: dict(backend="metal", name=self.name)
            )
        )
        self.enterContext(
            patch.object(identity, "live_device", side_effect=lambda _: self.name)
        )
        self.enterContext(patch.object(identity, "is_cuda", return_value=False))
        self.enterContext(patch.object(identity, "make_backend", return_value=self.backend))
        self.enterContext(patch.object(benchmark, "time_call", side_effect=measured))

    def publish(self, *, force=False, config=None):
        with self.reg.lock():
            return traffic._search(
                self.reg,
                identity.identify(self.settings),
                config or self.config,
                lambda _: None,
                force,
            )

    def test_split_validation_and_cap(self):
        inputs = identity.identify(self.settings)
        grouped = traffic._grouped(inputs, 2)
        self.assertEqual(len(grouped.workload.calls), 6)
        self.assertEqual(grouped.fingerprint, inputs.fingerprint)
        self.assertEqual(grouped.settings, inputs.settings)
        self.assertEqual(
            [p for c in grouped.workload.calls for p in c.prompts],
            [c.prompts[0] for c in inputs.workload.calls],
        )
        self.assertEqual([len(c.prompts) for c in grouped.workload.calls], [2] * 6)
        self.assertEqual(len({c.index for c in grouped.workload.calls}), 6)
        with self.assertRaises(LabError):
            traffic._grouped(inputs, 5)
        items = inputs.workload.tune
        original = replace(
            inputs,
            workload=replace(
                inputs.workload, tune=(items[0], replace(items[1], max_tokens=3), *items[2:])
            ),
        )
        self.assertEqual(
            [len(c.prompts) for c in traffic._grouped(original, 2).workload.tune], [1, 1, 2]
        )

    def test_shortlist_keeps_fastest_fresh_eligible_plan_per_width(self):
        def row(p, ns, bad=False):
            return dict(
                plan=asdict(p), candidate={"total_ns": ns}, rejected=["wrong"] if bad else []
            )

        base = Plan("compiled", batch=4)
        fast = replace(base, page=64)
        report = dict(
            verification=[
                row(fast, 20),
                row(base, 30),
                row(replace(base, batch=8), 1),
                row(replace(base, batch=2), 1, True),
                row(replace(base, cache="aligned"), 1),
                row(replace(base, cache="prefix"), 2),
                row(replace(base, batch=1), 34),
            ]
        )
        self.assertEqual(
            [Plan.read(r["plan"]) for r in traffic._shortlist(report, 4)],
            [fast, replace(base, batch=1)],
        )

    def test_real_queue_exact_order_including_partial_groups(self):
        self.backend.mode = "ordered"
        cases = [Call((f"client-{i}",), 5, index=i) for i in range(7)]
        refs, _ = benchmark.reference(
            self.backend, cases, replace(self.settings, min_quality=None)
        )
        plan = Plan("compiled", batch=2)
        runner = self.backend.build(plan)
        trial = traffic._Trial(runner, 1 << 30)
        rows = traffic._pass(trial, cases, refs, [3, 4, 0, 6, 2, 5, 1], traffic.policy(3, 5))
        self.assertEqual(sorted(r["case"] for r in rows), list(range(7)))
        self.assertIn(1, [r["width"] for r in rows])
        groups = traffic._audit_groups(self.backend, trial)
        self.assertEqual(groups["frames"], 14)
        self.assertEqual(groups["values"], 70)
        self.assertGreaterEqual(groups["groups"], 4)
        self.backend.mode = "drift"
        with self.assertRaises(LabError):
            traffic._audit_groups(self.backend, trial)
        self.backend.mode = "wrong"
        with self.assertRaises(LabError):
            traffic._pass(trial, cases, refs, list(range(7)), self.config)
        self.backend.mode = "ordered"
        with self.assertRaises(LabError):
            traffic._pass(traffic._Trial(runner, 1), cases, refs, list(range(7)), self.config)

    def test_queue_gates_and_timing_summary(self):
        rows = [
            [
                dict(
                    start=i * 100,
                    ns=100 if i < 19 else 500,
                    queued_ns=5,
                    first_token_ns=20,
                    peak_bytes=2048,
                    width=1,
                )
                for i in range(20)
            ]
        ]
        stats = traffic._totals(rows)
        self.assertEqual(stats["total_ns"], 2400)
        self.assertEqual(stats["p95_ms"], 0.0001)
        self.assertEqual(stats["requests_by_width"], {"1": 20})

        def perform(trial, *args):
            return [
                {
                    **r,
                    "ns": r["ns"] * (2 if trial.active_plan != Plan() else 1),
                    "first_token_ns": None,
                }
                for r in rows[0]
            ]

        with patch.object(traffic, "_pass", side_effect=perform):
            calls = identity.identify(self.settings).workload.tune
            refs, _ = benchmark.reference(self.backend, calls, self.settings)
            row = traffic._queue(
                self.backend,
                calls,
                refs,
                Plan("compiled", batch=2),
                replace(self.settings, max_first_token_ms=2),
                self.config,
            )
            self.assertEqual(
                set(row["rejected"]),
                {"no_batch", "first_token_unavailable", "gain_below_floor", "p95_regression"},
            )

    def test_activation_and_reoptimization_with_serial_fallback(self):
        # Make the decision deterministic. Actual queue scheduling is exercised above.
        def time_profile(backend, calls, refs, plan, settings, config):
            return dict(
                name=plan.name,
                candidate={
                    "total_ns": 2 if plan.batch == 2 else 4,
                    "requests_per_s": 5.0,
                    "p95_ms": 3.0,
                },
                serial={"total_ns": 10},
                rejected=[],
            )

        with patch.object(traffic, "_queue", side_effect=time_profile):
            first = self.publish()
            self.assertEqual(first["id"], self.publish()["id"])
            self.assertEqual(first["plan"]["batch"], 2)
            self.assertEqual(self.backend.searches, 1)
            service = traffic.service_summary(self.reg)
            self.assertEqual(service["release"], first["id"])
            self.assertIn("audit", service)
            with traffic.ClientRuntime(
                self.reg.root, log=lambda _: None, shadow=True
            ) as runtime:
                self.assertEqual(traffic._page(runtime, "/health")["clients"], 2)
                self.assertNotIn("private value", traffic._page(runtime, "/"))
                self.assertTrue(runtime.generate("help").metrics["matched"])
                self.assertFalse(runtime.refresh())
                self.name = "Second device"
                self.assertTrue(runtime.refresh())
                self.assertNotEqual(runtime.release["id"], first["id"])
                self.assertEqual(self.backend.searches, 2)
                current = runtime.release["id"]
                (self.model / "model.safetensors").write_bytes(b"more")
                self.backend.mode = "slow"
                self.assertTrue(runtime.refresh())
                self.assertNotEqual(runtime.release["id"], current)
                self.assertEqual(runtime.active_plan, Plan())
                last = runtime.release["id"]
                valid = self.trace.read_bytes()
                self.trace.write_bytes(valid.replace(b'"ok"', b'"wrong"'))
                with self.assertRaises(LabError):
                    runtime.generate("must not serve")
                self.assertEqual(self.reg.active()["id"], last)
                self.assertIsNone(runtime._runner)
                self.trace.write_bytes(valid)
                self.assertEqual(runtime.generate("restored").release, last)
            updated = self.publish(config=traffic.policy(2, 0))
            self.assertNotEqual(updated["id"], last)
            with self.assertRaises(LabError):
                traffic.serve_clients(self.reg.root, batch_window_ms=5, shadow=False, log=print)

    def test_final_gate_preserves_previous_pointer(self):
        self.backend.mode = "slow"
        previous = self.publish()
        calls = 0

        def reject(*args):
            nonlocal calls
            calls += 1
            return dict(name=Plan().name, rejected=["p95_budget"] if calls > 1 else [])

        with (
            patch.object(traffic, "_queue", side_effect=reject),
            self.assertRaisesRegex(LabError, "Final queue audit"),
        ):
            self.publish(force=True)
        self.assertEqual(self.reg.active()["id"], previous["id"])

    def test_launcher_and_incompatible_settings(self):
        root = self.reg.root.parent
        opts = [
            "--state",
            str(root),
            "--clients",
            "2",
            "--model",
            str(self.model),
            "--workload",
            str(self.trace),
            "--max-batch",
            "2",
            "--precision",
            "q4",
            "--no-open",
        ]
        with (
            patch.object(start.subprocess, "run") as run,
            patch.object(traffic, "serve_clients") as serve,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            run.return_value.returncode = 0
            self.assertEqual(start.main(opts), 0)
            command = run.call_args.args[0]
            self.assertEqual(command[2], "kernellab_traffic")
            self.assertEqual(serve.call_args.args[0], self.reg.root)
            self.backend.mode = "slow"
            self.assertEqual(traffic.main(command[3:]), 0)
            self.assertEqual(start.main(["--state", str(root), "--no-open"]), 0)
            self.assertEqual(serve.call_count, 2)
            self.assertEqual(run.call_count, 1)
            for flags in (["--clients", "0"], ["--single-state", "other"], ["--retarget"]):
                with self.assertRaises(SystemExit):
                    start.main(opts + flags)
        with self.assertRaises(LabError):
            traffic.policy(2, float("nan"))
        self.settings = replace(self.settings, equivalence="tokens")
        with self.assertRaises(LabError):
            self.publish()
