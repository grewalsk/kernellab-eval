"""Failure injection for the real search, activation and rollback code.

A small deterministic backend tests control flow. It never produces published timings.
"""

import json
import os
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kernellab import LabError, Runtime, Settings, ensure, optimize, rollback
from kernellab import benchmark, identity
from kernellab.check import check
from kernellab.metal.source import generate
from kernellab.registry import Registry
from kernellab.spec import Answer, Plan, Result


class FakeRunner:
    def __init__(self, backend, plan):
        self.backend = backend
        self.plan = plan

    def run(self, call):
        b = self.backend
        if b.mode == "compile" and self.plan.engine == "compiled":
            raise RuntimeError("Simulated compiler failure")
        mismatch = b.mode == "wrong" and self.plan.engine != "stock"
        values = tuple(Answer("ok", (8 if mismatch else 1, 2), "stop", 4) for _ in call.prompts)
        return Result(
            values,
            dict(
                steps=int(self.plan.engine == "compiled"),
                kernel_dispatches=int(bool(self.plan.kernels)),
                batched_prompts=0,
                first_token_ns=1000,
            ),
        )

    def close(self):
        pass


class Fixture:
    can_align = False
    precision = "q4"

    def __init__(self):
        self.mode = "ok"
        self.searches = 0
        self.on_probe = lambda: None

    def profile(self, calls):
        self.searches += 1
        return {
            "model": {"backend": "metal"},
            "prompt_tokens": [4, 4],
            "shared_prefix_tokens": [],
            "batch_sizes": [1],
            "samples": [{"prefill_ns": 1, "decode_ns": 3}],
        }

    def probe(self, call, emit, tile):
        self.on_probe()
        k, text = next(generate("head", "q4", 896, 151936))
        emit(k, text)
        return [{"variants": [{}]}], (k,), (k,)

    def build(self, plan=Plan()):
        return FakeRunner(self, plan)

    def audit(self, runner, call, reference):
        return {
            "values": 10,
            "frames": 2,
            "different_frames": int(self.mode == "drift" and runner.plan.engine != "stock"),
        }

    @staticmethod
    def measure(backend, runner, call):
        result = runner.run(call)
        ms = (10 if runner.plan.kernels else 15) if runner.plan.engine == "compiled" else 20
        if backend.mode == "slow" and runner.plan.engine != "stock":
            ms = 22
        return result.answers, {
            "ns": ms * 10**6,
            "peak_bytes": int(2**20 * (30 if runner.plan.kernels else 15)),
            **result.stats,
        }

    def sync(self):
        pass

    def collect(self):
        pass

    def reset_peak(self):
        pass

    def peak(self):
        return 15 * 2**20


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.base = Path(root.name)
        self.state = self.base / "state"
        self.reg = Registry(self.state)
        self.model = self.base / "model"
        self.model.mkdir()
        for name in ("config.json", "model.safetensors", "tokenizer.json"):
            (self.model / name).write_bytes(b"ab")
        self.work = self.base / "workload.jsonl"
        self.work.write_text(
            '{"prompt":"sensitive-a","check":{"exact":"ok"}}\n'
            '{"prompt":"sensitive-b","check":{"contains":"ok"}}\n'
        )
        self.settings = Settings(self.model, self.work, equivalence="scores")
        self.fixture = Fixture()
        self.gpu = "device-1"
        self.start(patch.object(identity, "device", side_effect=lambda g: {"name": self.gpu}))
        self.start(patch.object(identity, "live_device", side_effect=lambda g: self.gpu))
        self.start(patch.object(identity, "make_backend", return_value=self.fixture))
        self.start(patch.object(benchmark, "time_call", side_effect=self.fixture.measure))

    def start(self, mock):
        mock.start()
        self.addCleanup(mock.stop)

    def deploy(self, **params):
        return optimize(replace(self.settings, **params), state=self.state)

    def test_fastest_and_private(self):
        release = self.deploy()
        self.assertTrue(release["plan"]["kernels"])
        self.assertEqual(release["relative_time"], 0.5)
        self.assertEqual(self.reg.active(), release)
        self.assertEqual(self.deploy()["id"], release["id"])
        self.assertEqual(ensure(self.state)["id"], release["id"])
        self.assertEqual(self.fixture.searches, 1)
        for p in self.state.rglob("*"):
            if p.is_file():
                self.assertNotIn("sensitive-", p.read_text())
        self.assertEqual(self.reg.pointer.stat().st_mode & 0o077, 0)

    def test_tied_output_but_changed_token_is_excluded(self):
        self.fixture.mode = "wrong"
        release = self.deploy()
        self.assertEqual(Plan.read(release["plan"]), Plan())
        report = json.loads((self.reg.runs / release["id"] / "report.json").read_text())
        self.assertTrue(all("output_mismatch" in t["rejected"] for t in report["screen"]))

    def test_score_drift_and_slow_and_errors(self):
        for mode in ("drift", "slow", "compile"):
            with self.subTest(mode=mode):
                self.fixture.mode = mode
                d = optimize(self.settings, state=self.state, force=True)
                self.assertEqual(Plan.read(d["plan"]), Plan())

    def test_budget_selects_a_smaller_plan(self):
        doc = self.deploy(max_peak_mib=19)
        self.assertEqual(doc["plan"]["engine"], "compiled")
        self.assertFalse(doc["plan"]["kernels"])

    def test_rejection_preserves_pointer(self):
        valid = self.deploy()
        for limit in ({"max_p95_ms": 9}, {"max_peak_mib": 2}):
            with self.assertRaises(LabError):
                self.deploy(**limit)
            self.assertEqual(self.reg.active(), valid)

    def test_failing_reference_prevents_activation(self):
        self.work.write_text(self.work.read_text().replace('"exact":"ok"', '"exact":"no"'))
        with self.assertRaisesRegex(LabError, "quality"):
            self.deploy()
        self.assertFalse(self.reg.pointer.exists())

    def test_auto_refresh_and_unsupported_changes(self):
        initial = self.deploy()
        with Runtime(self.state) as runtime:
            self.assertEqual(runtime.generate("new").release, initial["id"])
            self.gpu = "device-2"
            self.assertNotEqual(runtime.generate("new").release, initial["id"])
            self.assertFalse(runtime.refresh())
            for path in ("tokenizer.json", "config.json", "model.safetensors"):
                before = self.reg.active()["fingerprint"]
                (self.model / path).write_bytes(b"cd")
                self.assertTrue(runtime.refresh())
                self.assertNotEqual(self.reg.active()["fingerprint"], before)
            activated = self.reg.active()["id"]
            self.work.write_text(self.work.read_text().replace("sensitive-a", "another prompt"))
            self.assertNotEqual(runtime.generate("new").release, activated)
            self.work.write_text("invalid")
            with self.assertRaises(LabError):
                runtime.generate("blocked")
            self.assertIsNone(runtime.release)
            with self.assertRaisesRegex(LabError, "Retuning failed"):
                runtime.generate("blocked")
        self.assertEqual(self.fixture.searches, 6)

    def test_atomic_symlink_replacement(self):
        current = self.base / "current"
        current.symlink_to(self.model, target_is_directory=True)
        before = self.deploy(model=current)
        newer = self.base / "v2"
        newer.mkdir()
        for p in self.model.iterdir():
            (newer / p.name).write_bytes(b"next")
        link = self.base / "incoming"
        link.symlink_to(newer, target_is_directory=True)
        os.replace(link, current)
        self.assertNotEqual(ensure(self.state)["fingerprint"], before["fingerprint"])

    def test_guard_against_mid_search_changes(self):
        previous = self.deploy()
        self.fixture.on_probe = lambda: (self.model / "model.safetensors").write_bytes(b"other")
        with self.assertRaisesRegex(LabError, "changed"):
            optimize(self.settings, state=self.state, force=True)
        self.assertEqual(self.reg.active(), previous)

    def test_rollback(self):
        a = self.deploy()
        b = self.deploy(rounds=3)
        self.assertNotEqual(a, b)
        self.assertEqual(rollback(self.state), a)
        (self.model / "config.json").write_bytes(b"new")
        with self.assertRaisesRegex(LabError, "stale"):
            rollback(self.state)
        self.assertEqual(self.reg.active(), a)

    def test_tampered_kernel(self):
        doc = self.deploy()
        path = next((self.reg.runs / doc["id"] / "kernels").glob("*.metal"))
        path.write_text("mutated source")
        with self.assertRaisesRegex(LabError, "kernel source"):
            self.reg.active()
        with self.assertRaises(LabError):
            Runtime(self.state).generate("blocked")

    def test_malformed_release_and_pointer(self):
        doc = self.deploy()
        path = self.reg.runs / doc["id"] / "report.json"
        path.write_text("{}")
        with self.assertRaisesRegex(LabError, "report"):
            self.reg.active()
        self.reg.pointer.write_text('{"current":{"id":"../escape"}}')
        with self.assertRaisesRegex(LabError, "identifier"):
            self.reg.active()

    def test_new_replay_does_not_promote(self):
        d = self.deploy()
        with self.assertRaisesRegex(LabError, "fresh"):
            check(self.work, state=self.state)
        path = self.base / "fresh.jsonl"
        path.write_text(self.work.read_text().replace("sensitive", "other"))
        self.assertTrue(check(path, state=self.state)["accepted"])
        self.fixture.mode = "wrong"
        self.assertFalse(check(path, state=self.state)["accepted"])
        self.assertEqual(self.reg.active(), d)

    def two_plans(self):
        selected = self.deploy()
        other = self.base / "other"
        inputs = self.base / "other.jsonl"
        inputs.write_text(self.work.read_text().replace("sensitive", "old"))
        control = optimize(
            replace(self.settings, workload=inputs, max_peak_mib=19), state=other
        )
        trace = self.base / "fresh.jsonl"
        trace.write_text(self.work.read_text().replace("sensitive", "fresh"))
        return selected, other, control, trace

    def test_compare_existing_releases_without_changing_them(self):
        from scripts.compare_releases import run
        from scripts.summarize_inference import summarize

        selected, other, control, trace = self.two_plans()
        one = run(self.state, other, trace)
        two = run(self.state, other, trace, seed=110)
        self.assertTrue(one["accepted"])
        self.assertEqual(one["control_release"], control["id"])
        self.assertNotIn("fresh-", json.dumps(one))
        self.assertNotIn(str(self.model), json.dumps(one))
        self.assertEqual(one["control_confirmation"]["checks_passed"], 2)
        summary = summarize([one, two], resamples=100)
        self.assertEqual(summary["pairs"], 8)
        self.assertAlmostEqual(summary["time_reduction_pct"], 100 / 3)
        self.assertEqual(summary["control_release"], control["id"])
        for key in ("control_release", "control_fingerprint", "ordered_requests"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Mixed"):
                summarize([one, dict(two, **{key: "different"})], resamples=100)
        self.assertEqual(self.reg.active(), selected)
        self.assertEqual(Registry(other).active(), control)
        self.assertEqual(self.fixture.searches, 2)

    def test_compare_fails_on_overlaps_stale_models_and_mismatches(self):
        from scripts.compare_releases import run

        _, other, control, trace = self.two_plans()
        old = Path(control["settings"]["workload"])
        for overlap in (self.work, old):
            with self.assertRaisesRegex(LabError, "outside both"):
                run(self.state, other, overlap)
        with self.assertRaisesRegex(LabError, "different inference plans"):
            run(self.state, self.state, trace)
        with self.assertRaisesRegex(LabError, "even"):
            run(self.state, other, trace, rounds=3)
        self.fixture.mode = "wrong"
        self.assertFalse(run(self.state, other, trace)["accepted"])
        self.fixture.mode = "drift"
        self.assertFalse(run(self.state, other, trace)["accepted"])
        self.fixture.mode = "ok"
        trace.write_text(trace.read_text().replace("ok", "incorrect"))
        self.assertEqual(run(self.state, other, trace)["failure"], "reference_quality")
        old.write_text(old.read_text() + "\n")
        with self.assertRaisesRegex(LabError, "current"):
            run(self.state, other, trace)

    def test_two_release_check_rejects_precision_change_and_moving_trace(self):
        from scripts import compare_releases

        _, other, _, trace = self.two_plans()
        different = self.base / "fp16"
        optimize(replace(self.settings, precision="fp16"), state=different)
        with self.assertRaisesRegex(LabError, "same precision"):
            compare_releases.run(self.state, different, trace)
        original = compare_releases._test

        def change(*args):
            original(*args)
            trace.write_text(trace.read_text().replace("fresh", "different"))

        with patch.object(compare_releases, "_test", side_effect=change):
            with self.assertRaisesRegex(LabError, "Replay inputs changed"):
                compare_releases.run(self.state, other, trace)

    def test_report_binds_the_other_deployment_before_showing_times(self):
        from scripts.compare_releases import run
        from scripts.replay_report import build_report

        _, other, control, trace = self.two_plans()
        paired = run(self.state, other, trace)
        serial = check(trace, state=self.state)
        baseline = self.base / "baseline.json"
        baseline.write_text(json.dumps(serial))
        previous = self.base / "previous.json"
        previous.write_text(json.dumps(paired))
        with self.assertRaisesRegex(ValueError, "control-state"):
            build_report(self.state, [baseline, previous])
        with self.assertRaisesRegex(ValueError, "No paired"):
            build_report(self.state, [baseline], other)
        page = build_report(self.state, [baseline, previous], other)
        records = page.split('id="data">', 1)[1].split("</script>", 1)[0]
        group = json.loads(records)["reports"][0]["study"]["replays"][1]
        self.assertEqual(group["title"], "Other deployment · " + control["id"][:10])
        self.assertNotIn(str(self.base), page)
        for key in ("control_release", "control_fingerprint"):
            previous.write_text(json.dumps(dict(paired, **{key: "unexpected"})))
            with self.subTest(key=key), self.assertRaises(ValueError):
                build_report(self.state, [baseline, previous], other)
        paired["control_plan"] = paired["selected_plan"]
        previous.write_text(json.dumps(paired))
        with self.assertRaises(ValueError):
            build_report(self.state, [baseline, previous], other)

    def test_session_report_consistency_and_privacy(self):
        from scripts.replay_report import build_report

        release = self.deploy()
        trace = self.base / "private.jsonl"
        trace.write_text(self.work.read_text().replace("sensitive", "unseen"))
        primary = self.base / "serial.json"
        removal = self.base / "no-kernels.json"
        good = check(trace, state=self.state)
        alt = check(trace, state=self.state, against="no-kernels")
        primary.write_text(json.dumps(good))
        removal.write_text(json.dumps(alt))
        with patch.object(identity, "make_backend", side_effect=AssertionError):
            page = build_report(self.state, [removal, primary])
            self.assertIn("Serial generation", page)
            self.assertIn("without generated kernels", page)
            self.assertNotIn("sensitive-a", page)
            self.assertNotIn("unseen-a", page)
            self.assertNotIn(str(self.base), page)
            self.assertNotIn("/*DATA*/", page)
            self.assertEqual(self.reg.active(), release)
            with self.assertRaisesRegex(ValueError, "serial"):
                build_report(self.state, [removal])
            with self.assertRaisesRegex(ValueError, "Repeated"):
                build_report(self.state, [primary, primary])
            for key in ("workload", "release", "fingerprint"):
                removal.write_text(json.dumps(dict(alt, **{key: "different"})))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    build_report(self.state, [primary, removal])

    def test_report_refuses_a_failed_quality_check(self):
        from scripts.replay_report import build_report

        self.deploy()
        trace = self.base / "private.jsonl"
        trace.write_text(
            self.work.read_text().replace("sensitive", "unseen").replace("ok", "other")
        )
        file = self.base / "one.json"
        file.write_text(json.dumps(check(trace, state=self.state, min_quality=0.75)))
        with self.assertRaisesRegex(ValueError, "Reference failed"):
            build_report(self.state, [file])

    def test_concurrent_writers_share_the_winner(self):
        results = []
        threads = [
            threading.Thread(target=lambda: results.append(self.deploy()["id"]))
            for _ in range(3)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5)
        self.assertEqual(len(results), 3)
        self.assertEqual(len(set(results)), 1)
        self.assertEqual(self.fixture.searches, 1)

    def test_third_split_is_final_only(self):
        before = self.deploy()
        tune = {"prompt": "T", "split": "tune"}
        verify = {"prompt": "V", "split": "verify"}
        audit = {"prompt": "A", "split": "audit", "check": {"exact": "ok"}}

        def load(*calls):
            self.work.write_text("".join(json.dumps(c) + "\n" for c in calls))

        load(tune, verify, dict(audit, prompt="T "))
        with self.assertRaisesRegex(LabError, "disjoint"):
            self.deploy()
        load(tune, verify, dict(audit, check={"exact": "not ok"}))
        with self.assertRaisesRegex(LabError, "quality"):
            self.deploy()
        self.assertEqual(before, self.reg.active())
        load(tune, verify, audit)
        selected = self.deploy()
        d = json.loads((self.reg.runs / selected["id"] / "report.json").read_text())
        self.assertEqual(d["audit"]["plan"], selected["plan"])
        self.assertEqual(d["audit"]["confirmation"]["checks_passed"], 1)
        self.assertEqual(d["audit"]["confirmation"]["tokens"], 2)
        self.assertTrue(all(p["case"] == 3 for p in d["audit"]["pairs"]))
        self.assertTrue(all(p["case"] != 3 for t in d["verification"] for p in t["pairs"]))
        extra = self.base / "fresh"
        extra.write_text('{"prompt":"A"}\n{"prompt":"Z"}\n')
        with self.assertRaisesRegex(LabError, "fresh"):
            check(extra, state=self.state)

    def test_sealed_failure_does_not_rerank(self):
        previous = self.deploy()
        self.work.write_text(
            '{"prompt":"a","split":"tune"}\n{"prompt":"b","split":"verify"}\n{"prompt":"c","split":"audit"}\n'
        )
        original = self.fixture.audit

        def audit(runner, call, reference):
            data = original(runner, call, reference)
            if call.index == 3:
                data["different_frames"] = 1
            return data

        self.fixture.audit = audit
        with self.assertRaisesRegex(LabError, "Final audit"):
            self.deploy()
        self.assertEqual(previous, self.reg.active())

    def test_shadow_mismatch_returns_reference_and_quarantines(self):
        before = self.deploy()
        with Runtime(self.state, shadow=True, prepare=True) as runtime:
            ok = runtime.generate("test")
            self.assertTrue(ok.metrics["matched"])
            self.assertEqual(
                ok.metrics["ns"], ok.metrics["candidate_ns"] + ok.metrics["shadow_ns"]
            )
            self.fixture.mode = "wrong"
            bad = runtime.generate("test")
            self.assertFalse(bad.metrics["matched"])
            self.assertTrue(runtime.quarantined)
            self.assertEqual(bad.answers, ok.answers)
            self.assertEqual(bad.plan, Plan().name)
            self.assertEqual(bad.release, before["id"])
            self.fixture.mode = "ok"
            self.work.touch()
            runtime.refresh(full=True)
            self.assertEqual(runtime.generate("test").metrics["fallback"], "previous_mismatch")
            new = self.deploy(seed=30)
            live = runtime.generate("test")
            self.assertFalse(runtime.quarantined)
            self.assertEqual(live.release, new["id"])
            self.assertTrue(live.metrics["matched"])

    def test_server_and_rollback_reject_score_drift(self):
        self.deploy()
        current = self.deploy(rounds=3)
        self.fixture.mode = "drift"
        with self.assertRaisesRegex(LabError, "scores"):
            Runtime(self.state, prepare=True).refresh()
        with self.assertRaisesRegex(LabError, "scores"):
            rollback(self.state)
        self.assertEqual(self.reg.active(), current)

    def test_ttft_budget_and_cuda_option(self):
        with self.assertRaisesRegex(LabError, "budgets"):
            self.deploy(max_first_token_ms=0.001, max_peak_mib=1)
        with self.assertRaisesRegex(LabError, "CUDA"):
            self.deploy(include_compile=True)
        accepted = self.deploy(max_first_token_ms=0.002)
        self.assertEqual(accepted["metrics"]["first_token_p95_ms"], 0.001)

    def test_public_export_is_self_contained(self):
        from kernellab.report import html, public_summary

        self.deploy()
        page = html(self.reg)
        self.assertNotIn("sensitive-", page)
        self.assertNotIn(str(self.base), page)
        self.assertNotIn("/*DATA*/", page)
        self.assertNotIn("<script src", page)
        self.assertEqual(public_summary(self.reg)["verify"]["passed"], 1)
        self.assertIn('"live":false', page)
        with patch(
            "kernellab.report.public_summary", return_value={"model": "</script><script>leak()"}
        ):
            unsafe = html(self.reg)
            self.assertNotIn("</script><script>leak()", unsafe)
