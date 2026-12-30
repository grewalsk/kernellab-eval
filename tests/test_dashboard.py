"""Test the manual local launcher without starting a browser or server."""

import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from kernellab import LabError
import kernellab_start as dashboard


class DashboardTests(unittest.TestCase):
    def test_open_only_one_local_address(self):
        def serve(state, *, port, shadow, batch_window_ms, log):
            self.assertEqual(state, Path("my-state"))
            self.assertEqual(port, 0)
            self.assertTrue(shadow)
            self.assertEqual(batch_window_ms, 5)
            log("Loading checkpoint")
            log("Serving https://example.org · unusable URL")
            log("Serving http://127.0.0.1:12345 · Ctrl-C to stop")
            log("Serving http://127.0.0.1:12345 · Ctrl-C to stop")
            raise KeyboardInterrupt

        with (
            patch.object(dashboard, "serve", side_effect=serve),
            patch.object(dashboard.webbrowser, "open") as show,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            options = ["--state", "my-state", "--shadow", "--batch-window-ms", "5"]
            self.assertEqual(dashboard.main(options), 0)
            show.assert_called_once_with("http://127.0.0.1:12345/#try")
            show.reset_mock()
            self.assertEqual(dashboard.main([*options, "--no-open"]), 0)
            show.assert_not_called()

    def test_queue_note_describes_real_grouping_capability(self):
        f = dashboard._queue_note
        self.assertIsNone(f({"batch": 4, "cache": "fresh"}))
        self.assertIn("idle", f({"batch": 1, "cache": "fresh"}))
        for mode in ("prefix", "aligned", "block"):
            self.assertIn("stay separate", f({"batch": 4, "cache": mode}))

    def test_validation_failure_keeps_browser_closed(self):
        with (
            patch.object(dashboard, "serve", side_effect=LabError("stale")),
            patch.object(dashboard.webbrowser, "open") as show,
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            self.assertEqual(dashboard.main([]), 1)
            self.assertIn("stale", errors.getvalue())
            show.assert_not_called()

    def test_full_workflow_uses_one_state_and_separate_tuning_process(self):
        from kernellab.cli import parser

        opts = [
            "--model",
            "local model",
            "--gpu",
            "auto",
            "--workload",
            "requests.jsonl",
            "--precision",
            "q4",
            "--min-quality",
            "0.75",
            "--max-first-token-ms",
            "150",
        ]
        flags = ["--no-open", "--state", "my state", "--batch-window-ms", "3"]
        with (
            patch.object(dashboard.subprocess, "run") as run,
            patch.object(dashboard, "serve") as serve,
        ):
            run.return_value.returncode = 0
            self.assertEqual(dashboard.main([*opts, *flags]), 0)
            run.assert_called_once()
            argv = run.call_args.args[0]
            self.assertEqual(
                argv[:4], [dashboard.sys.executable, "-m", "kernellab", "optimize"]
            )
            parsed = parser().parse_args(argv[3:])
            self.assertEqual(parsed.model, "local model")
            self.assertEqual(parsed.min_quality, 0.75)
            self.assertEqual(parsed.max_first_token_ms, 150)
            serve.assert_called_once()
            self.assertEqual(serve.call_args.args[0], Path(parsed.state))
            self.assertEqual(serve.call_args.kwargs["batch_window_ms"], 3)
            run.reset_mock()
            self.assertEqual(dashboard.main(flags), 0)
            run.assert_not_called()

    def test_do_not_start_previous_release_after_tuning_failure(self):
        with (
            patch.object(dashboard.subprocess, "run") as run,
            patch.object(dashboard, "serve") as serve,
        ):
            for code in (1, 2, -9):
                run.return_value.returncode = code
                self.assertGreater(dashboard.main(["--model", "bad", "--workload", "bad"]), 0)
            serve.assert_not_called()
            run.reset_mock()
            for flags in (
                ["--batch-window-ms", "nan"],
                ["--batch-window-ms", "-1"],
                ["--port", "-1"],
                ["--port", "65536"],
                ["--port", "local"],
                ["--json"],
            ):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    dashboard.main(flags)
            run.assert_not_called()
            serve.assert_not_called()

    def test_pair_requires_two_deployments_and_explicit_local_mode(self):
        from tempfile import TemporaryDirectory

        with (
            TemporaryDirectory() as root,
            patch("kernellab_profiles.serve_profiles") as serve_profiles,
            patch.object(dashboard, "serve") as serve,
            patch.object(dashboard.subprocess, "run") as run,
            patch.object(dashboard.webbrowser, "open") as browser,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            primary = Path(root) / "a"
            single = Path(root) / "b"
            single.mkdir()
            opts = [
                "--state",
                str(primary),
                "--single-state",
                str(single),
                "--port",
                "3333",
                "--batch-window-ms",
                "5",
                "--shadow",
            ]
            with self.assertRaises(SystemExit):
                dashboard.main(opts)
            (single / "active.json").write_text("{}")
            with self.assertRaises(SystemExit):
                dashboard.main(["--state", str(single), "--single-state", str(single)])
            serve_profiles.assert_not_called()
            self.assertEqual(dashboard.main(opts), 0)
            args = serve_profiles.call_args
            self.assertEqual(args.args, (primary, single))
            self.assertEqual(args.kwargs["port"], 3333)
            self.assertEqual(args.kwargs["batch_window_ms"], 5)
            self.assertTrue(args.kwargs["shadow"])
            browser.assert_not_called()
            args.kwargs["log"]("Serving http://127.0.0.1:3333 · Ctrl-C to stop")
            browser.assert_called_once_with("http://127.0.0.1:3333/#try")
            serve.assert_not_called()
            run.assert_not_called()


class WorkloadDirectoryTests(unittest.TestCase):
    def setUp(self):
        from tempfile import TemporaryDirectory

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workload = Path(temporary.name) / "mixed requests"
        self.workload.mkdir()
        self.root = Path(temporary.name) / "my state"
        self.single = self.workload / "single.jsonl"
        self.burst = self.workload / "burst.jsonl"
        self.single.write_text('{"prompt":"A"}\n{"prompt":"B"}\n')
        self.burst.write_text('{"prompts":["C","D"]}\n{"prompts":["E","F"]}\n')
        self.args = [
            "--state",
            str(self.root),
            "--model",
            "example model",
            "--gpu",
            "metal",
            "--workload",
            str(self.workload),
            "--precision",
            "q4",
            "--rounds",
            "4",
            "--max-p95-ratio",
            "1",
            "--max-peak-mib",
            "1024",
            "--verify-all",
            "--batch-window-ms",
            "5",
            "--shadow",
            "--no-open",
        ]

    def test_prepare_both_before_serving_and_keep_limits(self):
        from kernellab.cli import parser

        events = []

        def tune(args, check):
            self.assertFalse(check)
            opts = parser().parse_args(args[3:])
            self.assertEqual(opts.model, "example model")
            self.assertEqual(opts.precision, "q4")
            self.assertEqual(opts.rounds, 4)
            self.assertTrue(opts.verify_all)
            self.assertEqual((opts.max_p95_ratio, opts.max_peak_mib), (1, 1024))
            path = Path(opts.workload)
            self.assertEqual(self.workload, path.parent)
            self.assertEqual(Path(opts.state), self.root / path.stem)
            events.append(path.stem)
            return dashboard.subprocess.CompletedProcess(args, 0)

        def launch(primary, single, **kwargs):
            self.assertEqual(primary, self.root / "burst")
            self.assertEqual(single, self.root / "single")
            self.assertTrue(kwargs["shadow"])
            self.assertEqual(kwargs["batch_window_ms"], 5)
            events.append("serve")

        with (
            patch.object(dashboard.subprocess, "run", side_effect=tune),
            patch("kernellab_profiles.serve_profiles", side_effect=launch),
            patch.object(dashboard, "serve") as simple,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(dashboard.main(self.args), 0)
            self.assertEqual(events, ["single", "burst", "serve"])
            simple.assert_not_called()

    def test_failure_of_either_search_never_opens_a_server(self):
        with (
            patch("kernellab_profiles.serve_profiles") as pair,
            patch.object(dashboard, "serve") as simple,
            patch.object(dashboard.subprocess, "run") as optimize,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for codes in ([2], [0, 2]):
                optimize.reset_mock()
                optimize.side_effect = [
                    dashboard.subprocess.CompletedProcess([], n) for n in codes
                ]
                self.assertEqual(dashboard.main(self.args), 2)
                self.assertEqual(optimize.call_count, len(codes))
            simple.assert_not_called()
            pair.assert_not_called()

    def test_only_eligible_folders_start_a_search(self):
        with (
            patch.object(dashboard.subprocess, "run") as optimize,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                dashboard.main([*self.args, "--single-state", str(self.root)])
            for bad in (
                ["--gpu", "cuda:0"],
                ["--max-batch", "1"],
                ["--equivalence", "tokens"],
                ["--include-compile"],
                ["--min-quality", "0.75"],
            ):
                with self.subTest(flags=bad):
                    self.assertEqual(dashboard.main(self.args + bad), 1)
            self.root.mkdir()
            (self.root / "active.json").write_text("{}")
            self.assertEqual(dashboard.main(self.args), 1)
            (self.root / "active.json").unlink()
            single = self.single.read_text()
            self.single.write_bytes(self.burst.read_bytes())
            self.assertEqual(dashboard.main(self.args), 1)
            self.single.write_text(single)
            for wrong in (
                '{"prompt":"C"}\n{"prompt":"D"}\n',
                '{"prompts":["C","D"]}\n{"prompts":["E","F","G"]}\n',
                '{"prompts":["B","D"]}\n{"prompts":["E","F"]}\n',
                '{"bad data":4}\n',
            ):
                self.burst.write_text(wrong)
                self.assertEqual(dashboard.main(self.args), 1)
            self.burst.unlink()
            self.assertEqual(dashboard.main(self.args), 1)
            optimize.assert_not_called()

    def test_same_prompt_can_appear_at_both_widths_in_one_split(self):
        self.burst.write_text('{"prompts":["A","C"]}\n{"prompts":["B","F"]}\n')
        jobs = dashboard._folder_jobs(
            self.root, self.workload, ["--gpu", "metal", "--model", "example"]
        )
        self.assertEqual(len(jobs), 2)

    def test_reopen_saved_directory_and_prioritize_explicit_state(self):
        for role in ("single", "burst"):
            dest = self.root / role
            dest.mkdir(parents=True)
            (dest / "active.json").write_text("{}")
        with (
            patch.object(dashboard.subprocess, "run") as optimize,
            patch("kernellab_profiles.serve_profiles") as pair,
            patch.object(dashboard, "serve") as basic,
        ):
            args = ["--state", str(self.root), "--no-open"]
            self.assertEqual(dashboard.main(args), 0)
            self.assertEqual(pair.call_args.args, (self.root / "burst", self.root / "single"))
            basic.assert_not_called()
            pair.reset_mock()
            (self.root / "active.json").write_text("{}")
            self.assertEqual(dashboard.main(args), 0)
            self.assertEqual(basic.call_args.args, (self.root,))
            pair.assert_not_called()
            optimize.assert_not_called()


class WorkloadDirectoryRecord(unittest.TestCase):
    def test_recorded_launch_bound_to_example_traces_and_release_ids(self):
        from hashlib import sha256

        from kernellab.spec import Workload
        from scripts.inference_results import ROOT, RESULTS, load

        record = load(RESULTS / "metal-start" / "launch.json")
        batch = load(RESULTS / "metal-cache" / "selection.json")
        self.assertEqual(record["engine"], batch["engine"])
        health = record["health"]
        pair = health["profiles"]
        self.assertEqual(health["status"], "ready")
        self.assertTrue(health["shadow"] and not health["quarantined"])
        self.assertEqual(pair["batch"], 4)
        self.assertLessEqual(pair["canary_peak_bytes"], 1024 * 2**20)
        self.assertEqual(pair["burst"], health["release"])
        self.assertEqual(health["plan"], record["releases"]["burst"]["plan"])
        self.assertTrue(record["same_releases"])
        self.assertNotEqual(pair["single"], pair["burst"])
        for route, name in [("single", "single"), ("burst", "questions")]:
            saved = record["releases"][route]
            self.assertEqual(saved["release"], pair[route])
            self.assertTrue(0 < saved["timing_ratio"] <= 0.97)
            data = (ROOT / "examples" / "inference" / (name + ".jsonl")).read_bytes()
            self.assertEqual(saved["input"], sha256(data).hexdigest())
            calls = Workload.parse(data).calls
            proof = saved["confirmed"]
            self.assertEqual(proof["calls"], len(calls))
            self.assertEqual(proof["prompts"], sum(len(c.prompts) for c in calls))
            self.assertEqual(proof["checks_run"], sum(len(c.checks) for c in calls))
            self.assertEqual(proof["checks_passed"], proof["checks_run"])
            self.assertEqual(sum(s["frames"] for s in proof["score_replays"]), proof["tokens"])
            for replay in proof["score_replays"]:
                self.assertEqual(replay["different_frames"], 0)
                self.assertEqual(replay["values"], replay["frames"] * 151936)
        self.assertEqual([r["prompts"] for r in record["checks"]], [1, 4, 2, 1])
        for row in record["checks"]:
            self.assertTrue(row["matched"])
            self.assertEqual(row["route"], "burst" if row["prompts"] >= 4 else "single")
        self.assertGreater(
            record["start_to_health_ns"],
            sum(x["tuning_ns"] for x in record["releases"].values()),
        )
        for tag in ("reuse", "reopen"):
            self.assertTrue(0 < record[tag + "_to_health_ns"] < record["start_to_health_ns"])
