"""Live FIFO decisions and two-release lifecycle with deterministic model doubles."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kernellab import LabError
from kernellab.registry import Registry
from kernellab.spec import Call, Plan
import kernellab_start as start
import kernellab_traffic as traffic
import kernellab_varying as routes
from tests import test_traffic


class GroupTests(unittest.TestCase):
    def setUp(self):
        runtime = SimpleNamespace(active_plan=Plan("compiled", batch=4))
        self.queue = routes.VaryingDispatch(runtime, None, 0)
        self.addCleanup(self.queue.close)
        self.item = Call(("first",), 3)
        self.queue.submit(self.item)
        self.first = self.queue.pending.popleft()

    def test_lone_request_never_waits(self):
        self.queue.window_ns = 10**9
        with patch.object(
            self.queue.ready, "wait", side_effect=AssertionError("unexpected wait")
        ):
            self.assertEqual(self.queue._group(self.first), [self.first])

    def test_barriers_preserve_other_callers(self):
        for barrier in ("/health", Call(("other cap",), 5), Call(("a", "b"), 3)):
            for item in [self.item, barrier, self.item, self.item]:
                self.queue.submit(item)
            before = list(self.queue.pending)
            self.assertEqual(self.queue._group(self.first), [self.first])
            self.assertEqual(list(self.queue.pending), before)
            self.queue.pending.clear()

    def test_partial_group_stays_queued_until_full(self):
        for name in ("second", "third"):
            self.queue.submit(Call((name,), 3))
        self.assertEqual(self.queue._group(self.first), [self.first])
        self.queue.submit(Call(("fourth",), 3))
        self.queue.submit(Call(("next",), 3))
        group = self.queue._group(self.first)
        self.assertEqual(
            [r.item.prompts[0] for r in group], ["first", "second", "third", "fourth"]
        )
        self.assertEqual(self.queue.pending[0].item.prompts, ("next",))

    def test_arrivals_can_complete_an_already_pending_group(self):
        self.queue.window_ns = 10**9
        self.queue.submit(self.item)

        def join(timeout):
            self.queue.submit(self.item)
            self.queue.submit(self.item)

        with patch.object(self.queue.ready, "wait", side_effect=join):
            self.assertEqual(len(self.queue._group(self.first)), 4)
        self.assertFalse(self.queue.pending)


class VariableLoadTests(unittest.TestCase):
    def setUp(self):
        # Use the same mock hardware and labels as the single-load tests.
        self.fixture = test_traffic.TuningTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.root = self.fixture.root / "pair"
        self.regs = [Registry(self.root / role / "traffic") for role in ("single", "burst")]

        def trial(backend, calls, refs, plan, settings, config):
            return dict(
                name=plan.name,
                candidate={"total_ns": 10 // plan.batch, "requests_per_s": 3.0, "p95_ms": 2.0},
                serial={"total_ns": 20},
                rejected=[],
            )

        self.enterContext(patch.object(traffic, "_queue", side_effect=trial))
        for n, reg in enumerate(self.regs, 1):
            self.fixture.reg = reg
            self.fixture.publish(config=traffic.policy(n, 0))
        self.r = routes.VaryingRuntime(self.root, shadow=True, log=lambda _: None)
        self.addCleanup(self.r.close)

    def test_replies_name_the_actual_release_and_respect_fifo(self):
        with self.r as runtime:
            single, busy = [reg.active()["id"] for reg in self.regs]
            self.assertEqual(runtime.generate("alone").release, single)
            self.assertEqual(runtime.generate(["a", "b"]).release, busy)
            health = routes._page(runtime, "/health")
            self.assertFalse(health["profiles"]["wait_when_alone"])
            self.assertEqual(health["profiles"]["clients"], [1, 2])
            page = routes._page(runtime, "/")
            for s in ("private value", str(self.root)):
                self.assertNotIn(s, page)
            for s in (single, busy):
                self.assertIn(s, page)
            q = routes.VaryingDispatch(runtime, None, 0)
            self.addCleanup(q.close)
            requests = [q.submit(Call((p,), 5)) for p in ("first", "second", "last")]
            self.assertTrue(q.step(0))
            self.assertFalse(requests[-1].done())
            self.assertTrue(q.step(0))
            self.assertEqual([r.result().release for r in requests], [busy, busy, single])
            self.assertEqual([r.result().metrics["requests"] for r in requests], [2, 2, 1])

    def test_two_serial_plans_route_by_backlog_and_shadow_the_selected_runner(self):
        self.fixture.backend.mode = "slow"
        self.fixture.publish(config=traffic.policy(2, 0), force=True)
        self.fixture.backend.mode = "ok"
        single, busy = [reg.active()["id"] for reg in self.regs]
        with self.r as runtime:
            self.assertEqual(runtime.active_plan, Plan())
            quiet = runtime.generate("alone")
            self.assertTrue(quiet.metrics["matched"])
            self.assertEqual(quiet.release, single)
            self.assertEqual(quiet.metrics["client_route"], "single")
            group = runtime.generate(["a", "b"])
            self.assertEqual(group.release, busy)
            self.assertEqual(group.plan, "stock-b1")
            self.assertNotIn("matched", group.metrics)
            q = routes.VaryingDispatch(runtime, routes._page, 5)
            self.addCleanup(q.close)
            first = q.submit(Call(("first",), 5))
            last = q.submit(Call(("last",), 5))
            q.submit("/health")
            self.assertTrue(q.step(0))
            self.assertFalse(last.done())
            self.assertTrue(q.step(0))
            for future, release, name in ((first, busy, "burst"), (last, single, "single")):
                reply = future.result()
                self.assertEqual(reply.release, release)
                self.assertEqual(reply.metrics["client_route"], name)
                self.assertEqual(reply.metrics["route_width"], 1)
                self.assertEqual(reply.metrics["requests"], 1)
            self.assertTrue(last.result().metrics["matched"])
            self.fixture.backend.mode = "wrong"
            failure = runtime.generate("oops")
            self.assertEqual(failure.metrics["fallback"], "output_mismatch")
            self.assertEqual(failure.plan, "stock-b1")
            self.assertTrue(runtime.quarantined)
            self.assertEqual(
                runtime.generate(["a", "b"]).metrics["fallback"], "previous_mismatch"
            )

    def test_reloads_and_rechecks_both_paths(self):
        with self.r as runtime:
            prior = [reg.active()["id"] for reg in self.regs]
            self.assertFalse(runtime.refresh())
            self.fixture.name = "Changed GPU"
            self.assertTrue(runtime.refresh())
            now = [reg.active()["id"] for reg in self.regs]
            self.assertTrue(all(x != y for x, y in zip(prior, now, strict=True)))
            self.fixture.backend.mode = "slow"
            weights = self.fixture.model / "model.safetensors"
            weights.write_bytes(b"other model")
            self.assertTrue(runtime.refresh())
            self.assertEqual(runtime.active_plan, Plan())
            self.assertEqual(runtime.generate("question").plan, "stock-b1")
            original = self.fixture.trace.read_bytes()
            self.fixture.trace.write_bytes(original.replace(b'"ok"', b'"wrong"'))
            with self.assertRaises(LabError):
                runtime.generate("must fail")
            self.assertIsNone(runtime._runner)
            self.fixture.trace.write_bytes(original)
            self.assertTrue(runtime.refresh())
            self.assertEqual(runtime.active_plan, Plan())

    def test_failed_solo_shadow_quarantines_both_paths(self):
        with self.r as runtime:
            self.fixture.backend.mode = "wrong"
            out = runtime.generate("first")
            self.assertEqual(out.metrics["fallback"], "output_mismatch")
            self.assertEqual(
                runtime.generate(["a", "b"]).metrics["fallback"], "previous_mismatch"
            )
            self.assertEqual(runtime.active_plan, Plan())

    def test_unequal_policies_and_excess_memory_never_serve(self):
        current = self.regs[1].active()
        prior = self.regs[0].active()
        with self.assertRaisesRegex(LabError, "identical"):
            routes._compatible(dict(prior, fingerprint="changed"), current)
        self.fixture.backend.over_budget = True
        with self.assertRaises(LabError):
            self.r.generate("blocked")
        self.assertIsNone(self.r._runner)
        self.fixture.backend.over_budget = False
        self.fixture.reg = self.regs[0]
        self.fixture.settings = replace(self.fixture.settings, min_quality=0.5)
        self.fixture.publish(config=traffic.policy(1, 0))
        with self.assertRaisesRegex(LabError, "matching"):
            self.r.generate("blocked")


class StartTests(unittest.TestCase):
    def test_new_search_and_reopen(self):
        with (
            TemporaryDirectory() as d,
            redirect_stdout(StringIO()),
            patch.object(
                start.subprocess, "run", return_value=SimpleNamespace(returncode=0)
            ) as run,
            patch.object(routes, "serve_varying") as serve,
        ):
            root = Path(d)
            cmd = ["--state", d]
            self.assertEqual(
                start.main(
                    cmd
                    + ["--varying-clients", "8", "--workload", "file.jsonl", "--model", "model"]
                ),
                0,
            )
            self.assertEqual(run.call_count, 2)
            for (n, role), call in zip(
                ((1, "single"), (8, "burst")), run.call_args_list, strict=True
            ):
                argv = call.args[0]
                self.assertEqual(argv[2], "kernellab_traffic")
                self.assertEqual(argv[argv.index("--clients") + 1], str(n))
                target = root / role / "traffic"
                self.assertEqual(argv[-1], str(target))
                target.mkdir(parents=True)
                (target / "active.json").touch()
            self.assertEqual(start.main(cmd), 0)
            self.assertEqual(serve.call_count, 2)
            self.assertEqual(run.call_count, 2)
            for flags in (
                ["--clients", "1"],
                ["--varying-clients", "1"],
                ["--model", "x"],
                ["--retarget"],
            ):
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    start.main(cmd + flags)
            self.assertEqual(run.call_count, 2)

    def test_failed_search_does_not_open_either_route(self):
        with (
            TemporaryDirectory() as d,
            redirect_stdout(StringIO()),
            patch.object(
                start.subprocess,
                "run",
                side_effect=[SimpleNamespace(returncode=0), SimpleNamespace(returncode=1)],
            ),
            patch.object(routes, "serve_varying") as serve,
        ):
            result = start.main(
                [
                    "--state",
                    d,
                    "--varying-clients",
                    "8",
                    "--workload",
                    "file",
                    "--model",
                    "model",
                ]
            )
            self.assertEqual(result, 1)
            serve.assert_not_called()
