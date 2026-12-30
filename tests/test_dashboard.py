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
