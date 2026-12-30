"""The offline workload split is deterministic and disjoint without a GPU or network."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import unittest

from examples.inference import reviews
from kernellab.spec import Workload


class ReviewWorkloadTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            f"Example {label} review {i}.\t{label}" for label in (0, 1) for i in range(150)
        ]

    def test_new_traffic_labels_leave_all_earlier_trials_intact(self):
        more = [
            f"Extra example {label} review {i}.\t{label}"
            for label in (0, 1)
            for i in range(100)
        ]
        base = reviews.build([*self.rows, *more], 1)
        extras = reviews.build([*self.rows, *more], 1, extra=True)
        clients = Workload.parse(extras.pop("clients"), require_checks=True)
        self.assertEqual(extras, base)
        previous = {
            p for raw in base.values() for c in Workload.parse(raw).calls for p in c.prompts
        }
        self.assertEqual(len(previous), 224)
        subset = {c.prompts[0] for c in clients.calls}
        self.assertEqual(len(subset), 256)
        self.assertFalse(previous & subset)
        self.assertEqual(sum(c.checks[0].value == "positive" for c in clients.calls), 128)

    def test_varying_load_preserves_all_prior_samples(self):
        rows = [f"Review {j} {i}\t{j}" for j in (0, 1) for i in range(400)]
        docs = reviews.build(rows, 1, varying=True)
        fresh = Workload.parse(docs.pop("varying"), require_checks=True)
        self.assertEqual(docs, reviews.build(rows, 1, extra=True))
        seen = {p for d in docs.values() for c in Workload.parse(d).calls for p in c.prompts}
        held_out = {c.prompts[0] for c in fresh.calls}
        self.assertEqual((len(seen), len(held_out)), (480, 256))
        self.assertFalse(seen & held_out)
        self.assertEqual(sum(c.checks[0].value == "positive" for c in fresh.calls), 128)

    def test_order_and_normalized_duplicates(self):
        expected = reviews.build(self.rows)
        self.assertEqual(expected, reviews.build(reversed(self.rows)))
        duplicate = "  ExAmPlE  0   review 10.  \t0"
        self.assertEqual(expected, reviews.build([*self.rows, duplicate]))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            reviews.build([*self.rows, duplicate[:-1] + "1"])

    def test_selection_and_replay_are_disjoint_and_balanced(self):
        for batch in (1, 4):
            docs = reviews.build(self.rows, batch)
            selection = Workload.parse(docs["selection"], require_checks=True)
            fresh = Workload.parse(docs["replay"], require_checks=True)
            samples = (selection.tune, selection.verify, selection.audit, fresh.calls)
            prompts = []
            for calls, (_, count) in zip(samples, reviews.SPLITS, strict=True):
                self.assertEqual(len(calls) * batch, count)
                self.assertTrue(
                    all(len(c.prompts) == batch and c.max_tokens == 6 for c in calls)
                )
                prompts.extend(p for c in calls for p in c.prompts)
                counts = Counter()
                for c in calls:
                    for check in c.checks:
                        for label in ("positive", "negative"):
                            counts[label] += int(check.accepts(label))
                        self.assertFalse(check.accepts("positive."))
                        self.assertFalse(check.accepts("Negative"))
                self.assertEqual(counts["positive"], counts["negative"])
                self.assertEqual(sum(counts.values()), count)
            self.assertEqual(len(set(prompts)), 224)
            self.assertFalse(any("split" in json.loads(s) for s in docs["replay"].splitlines()))

    def test_refuse_partial_or_invalid_labels(self):
        for inputs in (self.rows[:12], [*self.rows, "Missing\t3"], [*self.rows, "\t1"]):
            with self.assertRaises(ValueError):
                reviews.build(inputs)
        with self.assertRaises(ValueError):
            reviews.build(self.rows, 2)

    def test_offline_cli_pins_the_archive_and_protects_existing_requests(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from zipfile import ZipFile

        with (
            TemporaryDirectory() as folder,
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            root = Path(folder)
            target = root / "cases"
            source = root / "sentiment.zip"
            with ZipFile(source, "w") as z:
                z.writestr(
                    "sentiment labelled sentences/yelp_labelled.txt", "\n".join(self.rows)
                )
            args = ["reviews.py", "--data", folder, "--out", str(target)]
            fixture_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            with patch("sys.argv", args):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    reviews.main()
                with patch.dict(reviews.SOURCE, sha256=fixture_hash):
                    reviews.main()
                    reviews.main()
                    for name, data in reviews.build(self.rows).items():
                        self.assertEqual((target / f"{name}.jsonl").read_bytes(), data)
                    path = target / "replay.jsonl"
                    path.write_bytes(b"unrelated input")
                    with self.assertRaises(SystemExit):
                        reviews.main()
                    self.assertEqual(path.read_bytes(), b"unrelated input")
