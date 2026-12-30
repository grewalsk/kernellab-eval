"""The guided launcher never evaluates path input or provisions a remote device."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.inference import interactive as guided


class GuidedLaunchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "local models"
        self.model = self.root / "Qwen2.5-0.5B-Instruct"
        self.model.mkdir(parents=True)
        for item in ("config.json", "tokenizer.json", "model.safetensors"):
            (self.model / item).touch()
        self.sample = self.root / "requests with spaces.jsonl"
        calls = [
            dict(prompt=f"Hello {i}", max_tokens=5, check={"contains": "Hello"})
            for i in range(6)
        ]
        self.sample.write_text("".join(json.dumps(c) + "\n" for c in calls))

    def run_dialog(self, replies, gpu="metal", code=0):
        device = {"name": "Example", "backend": gpu}
        commands = [
            "--gpu",
            gpu,
            "--default-model",
            str(self.model),
            "--root",
            str(self.root / "state"),
            "--shadow",
            "--no-open",
        ]
        output = StringIO()
        with (
            patch.object(guided.identity, "device", return_value=device),
            patch.object(guided.kernellab_start, "main", return_value=0) as start,
            patch("builtins.input", side_effect=replies),
            redirect_stdout(output),
            redirect_stderr(output),
        ):
            self.assertEqual(guided.main(commands), code, output.getvalue())
        if code:
            start.assert_not_called()
            return None, output.getvalue()
        start.assert_called_once()
        args = start.call_args.args[0]
        self.assertEqual(args[-2:], ["--no-open", "--shadow"])
        return dict(zip(args[:-2:2], args[1:-2:2], strict=True)), output.getvalue()

    def test_blank_inputs_use_the_bundled_workload_and_published_floor(self):
        opts, log = self.run_dialog(["", "", "", "", ""])
        self.assertEqual(Path(opts["--model"]), self.model)
        self.assertEqual(Path(opts["--workload"]), guided.HERE / "questions.jsonl")
        self.assertEqual(opts["--precision"], "q4")
        self.assertNotIn("--clients", opts)
        self.assertEqual(opts["--min-quality"], "0.75")
        self.assertIn("16 answer checks", log)
        self.assertFalse(Path(opts["--state"]).exists())

    def test_changing_client_load_uses_a_separate_state(self):
        pair, text = self.run_dialog(["", "", "", "1-1", "1-12", "1-4", ""])
        again, _ = self.run_dialog(["", "", "", "1–2", ""])
        fixed, _ = self.run_dialog(["", "", "", "4", ""])
        self.assertEqual(pair["--varying-clients"], "4")
        self.assertEqual(again["--varying-clients"], "2")
        self.assertIn("Two searches", text)
        self.assertNotIn("--clients", pair)
        self.assertNotEqual(fixed["--state"], pair["--state"])
        self.assertEqual(again["--state"], pair["--state"])

    def test_dragged_and_literal_paths_reuse_state_linked_to_the_inputs(self):
        def escaped(p):
            return str(p).replace(" ", r"\ ")

        first, log = self.run_dialog(
            [
                "missing",
                escaped(self.model),
                shlex.quote(str(self.sample)),
                "bad",
                "q4",
                "6",
                "two",
                "2",
                "nan",
                "-1",
                "101",
                "75",
            ]
        )
        self.assertIn("Check the path", log)
        self.assertIn("Choose one of", log)
        self.assertEqual(first["--clients"], "2")
        self.assertEqual(first["--min-quality"], "0.75")
        self.assertEqual(first["--workload"], str(self.sample))
        single, _ = self.run_dialog(["", str(self.sample), "q4", "1", "75"])
        self.assertEqual(first["--state"], single["--state"])
        ordinary, _ = self.run_dialog(["", str(self.sample), "q4", "file", ""])
        self.assertNotEqual(first["--state"], ordinary["--state"])
        self.assertEqual(ordinary["--min-quality"], "1.0")

    def test_gpu_defaults_and_paired_workload(self):
        cuda, _ = self.run_dialog(["", str(self.sample), "", "90"], gpu="cuda")
        self.assertEqual(cuda["--precision"], "fp16")
        self.assertNotIn("--clients", cuda)
        self.assertEqual(cuda["--min-quality"], "0.9")
        _, message = self.run_dialog(["", str(self.root)], gpu="cuda", code=1)
        self.assertIn("single JSONL", message)
        _, message = self.run_dialog(["", str(self.root)], code=1)
        self.assertIn("burst.jsonl", message)
        (self.root / "single.jsonl").write_bytes(self.sample.read_bytes())
        burst = [
            json.loads(row)
            for row in (guided.HERE / "questions.jsonl").read_text().splitlines()
        ]
        for row in burst:
            del row["checks"]
        (self.root / "burst.jsonl").write_text("".join(json.dumps(row) + "\n" for row in burst))
        pair, log = self.run_dialog(["", str(self.root), "checkpoint"])
        self.assertNotIn("--clients", pair)
        self.assertIn("partial labels", log)
        self.assertEqual(pair["--precision"], "checkpoint")

    def test_cancel_and_reject_malformed_files_before_launch(self):
        self.run_dialog([EOFError()], code=130)
        self.run_dialog([KeyboardInterrupt()], code=130)
        self.sample.write_text('{"bad":true}\n')
        self.run_dialog(["", str(self.sample)], code=1)
        # Shell syntax in a filename is literal. A non-existent path prompts again.
        weird = self.root / "$(hello world).jsonl"
        weird.write_text('{"prompt":"first"}\n{"prompt":"second"}\n')
        opts, log = self.run_dialog(["", str(weird), "", "file"])
        self.assertNotIn("--min-quality", opts)
        self.assertIn("No task labels", log)
        self.assertEqual(opts["--workload"], str(weird))
