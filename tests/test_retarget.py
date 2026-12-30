"""Rebinding a saved deployment must retain all output and latency requirements."""

import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kernellab import LabError, Settings
from kernellab.cli import parser
import kernellab_start as start


class RetargetTests(unittest.TestCase):
    def setUp(self):
        store = TemporaryDirectory()
        self.addCleanup(store.cleanup)
        self.root = Path(store.name)
        (self.root / "active.json").touch()
        self.prior = {
            "settings": {
                "model": "old weights",
                "workload": "old prompts.jsonl",
                "gpu": "cuda:2",
                "precision": "fp16",
                "min_gain": 0,
                "max_p95_ms": 150.5,
                "max_first_token_ms": 42,
                "max_peak_mib": 1024,
                "seed": 0,
                "max_batch": 4,
                "min_quality": 0.75,
                "verify_all": True,
                "include_compile": True,
                "equivalence": "scores",
                "rounds": 4,
            },
            "identity": {"device": {"name": "Tesla T4"}},
        }
        active = patch("kernellab.registry.Registry.active", return_value=self.prior)
        active.start()
        self.addCleanup(active.stop)

    def test_portable_policy_and_unchanged_gates(self):
        for gpu in ("metal", "cuda:0"):
            with (
                self.subTest(gpu=gpu),
                patch.object(start.subprocess, "run") as run,
                patch.object(start, "serve") as serve,
                contextlib.redirect_stdout(io.StringIO()) as log,
            ):
                run.return_value.returncode = 0
                code = start.main(
                    [
                        "--state",
                        str(self.root),
                        "--retarget",
                        "--gpu",
                        gpu,
                        "--model",
                        "new weights",
                        "--workload",
                        "new prompts.jsonl",
                        "--no-open",
                    ]
                )
                self.assertEqual(code, 0)
                parsed = vars(parser().parse_args(run.call_args.args[0][3:]))
                self.assertEqual(parsed.pop("state"), str(self.root))
                self.assertEqual(parsed.pop("command"), "optimize")
                self.assertFalse(parsed.pop("force"))
                self.assertFalse(parsed.pop("json"))
                expected = {
                    **self.prior["settings"],
                    "model": "new weights",
                    "workload": "new prompts.jsonl",
                    "gpu": gpu,
                    "include_compile": gpu != "metal",
                }
                self.assertEqual(Settings(**parsed), Settings(**expected))
                self.assertEqual("Skipping" in log.getvalue(), gpu == "metal")
                serve.assert_called_once()
        self.assertTrue(self.prior["settings"]["include_compile"])

    def test_missing_relocated_files_and_unsupported_policy_never_serve(self):
        with (
            patch.object(start.subprocess, "run") as run,
            patch.object(start, "serve") as serve,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            cmd = ["--state", str(self.root), "--retarget", "--gpu", "cuda:0"]
            run.return_value.returncode = 1
            self.assertEqual(start.main(cmd), 1)
            run.assert_called_once()
            with self.assertRaises(SystemExit):
                start.main([*cmd, "--min-quality", "0"])
            self.prior["settings"]["precision"] = "q4"
            self.assertEqual(start.main(cmd), 1)
            run.assert_called_once()
            serve.assert_not_called()
        with self.assertRaises(LabError):
            start._retarget(self.root / "empty", None, [], print)


class TransferRecordTests(unittest.TestCase):
    def test_t4_to_metal_retains_thresholds_and_accepts_only_stock(self):
        from kernellab.spec import Plan, digest
        from scripts.inference_results import load, RESULTS

        src = load(RESULTS / "cuda" / "selection.json")
        root = RESULTS / "metal-retarget"
        event = load(root / "launch.json")
        dest = load(root / "selection.json")
        fresh = load(root / "independent.json")
        self.assertEqual(event["from_release"], src["id"])
        self.assertEqual(event["source_fingerprint"], src["fingerprint"])
        self.assertEqual(event["target_fingerprint"], dest["fingerprint"])
        self.assertEqual(event["target_identity"], dest["identity"])
        self.assertEqual(digest(dest["identity"]), dest["fingerprint"])
        self.assertEqual(src["device"]["name"], "Tesla T4")
        self.assertEqual(dest["device"]["name"], "Apple M1 Pro")
        for group in ("model", "workload"):
            self.assertEqual(src["identity"][group], dest["identity"][group])
        self.assertTrue(src["policy"]["include_compile"])
        expected = {k: v for k, v in src["policy"].items() if k != "include_compile"}
        self.assertEqual(dest["policy"], expected)
        self.assertEqual(dest["identity"]["policy"], expected)
        self.assertEqual(Plan.read(dest["plan"]), Plan())
        self.assertEqual(len(dest["verification"]), 4)
        for candidate in dest["verification"]:
            self.assertEqual(candidate["rejected"], ["gain_below_floor"])
            self.assertGreater(candidate["relative_time"], 1 - expected["min_gain"])
        for phase in ("first_launch", "second_launch"):
            details = event[phase]
            self.assertEqual(details["health"]["release"], dest["id"])
            self.assertEqual(details["health"]["plan"], dest["name"])
            self.assertEqual(details["health"]["status"], "ready")
            self.assertTrue(details["passed"])
            self.assertLess(details["observed_peak"], details["limit"])
        self.assertTrue(event["unchanged"] and event["retained_previous"])
        self.assertEqual(event["blocked_rollback"], "missing_source_paths")
        self.assertEqual(dest["id"], fresh["release"])
        self.assertTrue(fresh["matched"] and fresh["different"] == [])
        self.assertEqual(
            fresh["workload"], load(RESULTS / "cuda" / "independent.json")["workload"]
        )
        self.assertEqual(fresh["tokens"], 551)
        for subset in ("evidence", "audit_check"):
            section = dest[subset]
            scores = section["score_replays"]
            self.assertEqual(sum(s["frames"] for s in scores), section["tokens"])
            self.assertTrue(all(s["different_frames"] == 0 and s["values"] for s in scores))
            self.assertGreaterEqual(
                section["checks_passed"] / section["checks_run"], expected["min_quality"]
            )
