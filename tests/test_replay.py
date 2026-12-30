import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path

from kernellab_eval.benchmark import demo, batch_benchmark
from kernellab_eval.cli import main
from kernellab_eval.replay import audit_files, check_file, read_reports

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ReplayTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "scores.jsonl"

    def test_invalid_logs(self):
        first = '{"id":"a","tasks":{"t":[2,3]}}\n'
        for bad in [
            '{"id":"b","tasks":{"t":[1,3],"t":[1,3]}}',
            '{"id":"x","id":"b","tasks":{"t":[1,3]}}',
            first,
            "",
            "\n",
            "[]",
            '{"id":"b","tasks":{"t":[true,3]}}',
            '{"id":"b","tasks":{"t":[2,4]}}',
            '{"id":"b","tasks":{"y":[1,3]}}',
            '{"id":"b","extra":0,"tasks":{"t":[1,3]}}',
            '{"id":4,"tasks":{"t":[1,3]}}',
            '{"id":" ","tasks":{"t":[1,3]}}',
        ]:
            self.path.write_text(first + bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read_reports(self.path)

    def test_last_approval_is_the_next_baseline(self):
        self.path.write_text(
            "".join(
                json.dumps(dict(id=label, tasks={"test": [score, 100]})) + "\n"
                for label, score in [
                    ("base", 90),
                    ("reject", 86),
                    ("reject2", 87),
                    ("ok", 88),
                    ("ok2", 86),
                ]
            )
        )
        result = audit_files(self.path, detail=True)
        self.assertEqual(result["full"], 500)
        self.assertEqual(result["approved"], 2)
        self.assertEqual(
            [r["baseline"] for r in result["receipts"]], ["base", "base", "base", "ok"]
        )
        with self.assertRaisesRegex(ValueError, "exactly two"):
            check_file(self.path)

    def test_profile_and_simple_first_task(self):
        history = EXAMPLES / "reports.jsonl"
        result = audit_files(history, profile=EXAMPLES / "profile.jsonl", first="boolq")
        self.assertEqual(result["excluded_profile_questions"], 199397)
        self.assertEqual(result["decisions"], 10)
        self.assertEqual(result["approved"], 1)
        self.assertEqual(result["policies"]["first"]["used"], 65684)
        self.assertEqual(result["policies"]["adaptive"]["used"], 72938)
        self.assertEqual(result["policies"]["history"]["used"], 65684)
        with self.assertRaisesRegex(ValueError, "overlap"):
            audit_files(history, profile=history)
        with self.assertRaisesRegex(ValueError, "Unknown first"):
            audit_files(history, first="missing")

    def test_package_data(self):
        result = demo()
        self.assertEqual(result["ran"], 2800)
        self.assertEqual(result["skipped"], 15327)
        self.assertEqual(result["reason"]["required"], 1968)
        self.assertEqual(result["reason"]["best_possible"], 1963)
        benchmark = batch_benchmark()
        self.assertEqual(benchmark["approved"], 25)
        self.assertEqual(benchmark["policies"]["history"]["skipped"], 530295)

    def test_check_exit_codes_and_json(self):
        for name, code in [("passing", 0), ("change", 1)]:
            output = StringIO()
            with redirect_stdout(output):
                result = main(["check", str(EXAMPLES / f"{name}.jsonl"), "--json"])
            self.assertEqual(result, code)
            response = json.loads(output.getvalue())
            self.assertEqual(response["approved"], code == 0)
        with redirect_stdout(StringIO()) as demo_text:
            self.assertEqual(main([]), 0)
        self.assertIn("1,963", demo_text.getvalue())

    def test_invalid_commands_exit_2(self):
        for args in [
            ["check", "absent.jsonl"],
            ["check", str(EXAMPLES / "passing.jsonl"), "--drop", "-1"],
            ["replay", str(EXAMPLES / "reports.jsonl"), "--detail"],
            ["benchmark", "--batches", "--window", "pair"],
        ]:
            with (
                self.subTest(args=args),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                main(args)
            self.assertEqual(error.exception.code, 2)
