"""Exact synthetic timings for mixed widths. No GPU, model or corpus is needed."""

from dataclasses import asdict
from hashlib import sha256
import json
import math
import unittest

from kernellab import LabError
from kernellab.spec import Plan
from scripts.deadline import check_floor, evaluate, samples


def labeled_replay():
    calls = [
        {"prompts": [f"Example {i}-{j}" for j in range(n)], "checks": [{"exact": "ok"}] * n}
        for i, n in enumerate((1, 2, 1))
    ]
    raw = "".join(json.dumps(c) + "\n" for c in calls).encode()
    quality = dict(
        accepted=True,
        prompts=4,
        checked=4,
        passed=3,
        score=0.75,
        failed_items=[[2, 1]],
        emitted_tokens=4,
    )
    pairs = [
        dict(
            case=i,
            round=k,
            first="stock" if k else "candidate",
            stock={"ns": before * 10**6},
            candidate={"ns": after * 10**6},
        )
        for k in (0, 1)
        for i, (before, after) in enumerate(((500, 100), (600, 300), (200, 100)), 1)
    ]
    digest = sha256(raw).hexdigest()
    record = dict(
        accepted=True,
        seed=73,
        rounds=2,
        release="fixture",
        fingerprint="example",
        workload=digest,
        against="serial",
        equivalence="scores",
        control_plan=asdict(Plan()),
        reference=dict(quality=quality, rows=[{"case": i} for i in (1, 2, 3)]),
        comparison=dict(
            pairs=pairs,
            plan={},
            rejected=[],
            stock={"total_ns": 2600 * 10**6},
            candidate={"total_ns": 1000 * 10**6},
        ),
        candidate_confirmation=dict(
            calls=3,
            tokens=4,
            prompts=4,
            checks_run=4,
            checks_passed=3,
            score_replays=[
                {"different_frames": 0, "frames": n, "values": n * 8} for n in (1, 2, 1)
            ],
        ),
    )
    independent = dict(
        release="fixture",
        workload=digest,
        calls=3,
        prompts=4,
        checks=4,
        tokens=4,
        matched=True,
        different=[],
        candidate_passed=3,
        reference_passed=3,
    )
    return raw, [record], independent


class DeadlineTests(unittest.TestCase):
    def test_label_misses_deadline_boundary_and_all_elapsed_time(self):
        data = samples(*labeled_replay())
        self.assertNotIn("Example", json.dumps(data))
        stats = evaluate(data, 500)
        self.assertEqual((stats["attempts"], stats["passes"]), (8, 6))
        self.assertEqual(stats["stock"]["passing_on_time"], 4)
        self.assertEqual(stats["stock"]["passing_late"], 2)
        self.assertEqual(stats["stock"]["ms_per_passing_on_time"], 650)
        self.assertEqual(stats["candidate"]["passing_on_time"], 6)
        self.assertAlmostEqual(stats["candidate"]["ms_per_passing_on_time"], 1000 / 6)
        self.assertEqual(evaluate(data, 499.999)["stock"]["passing_on_time"], 2)
        self.assertEqual(evaluate(data, 600)["stock"]["passing_on_time"], 6)
        self.assertIsNone(evaluate(data, 99)["candidate"]["ms_per_passing_on_time"])
        for limit in (-1, 0, math.inf, math.nan, 1e12):
            with self.assertRaises(ValueError):
                evaluate(data, limit)

    def test_incomplete_and_changed_inputs_fail_closed(self):
        raw, docs, independent = labeled_replay()
        with self.assertRaisesRegex(ValueError, "same workload"):
            samples(raw + b"\n", docs, independent)
        with self.assertRaises(LabError):
            samples(raw.replace(b'{"exact": "ok"}', b"null"), docs, independent)
        for changes in (
            {"matched": False},
            {"tokens": 3},
            {"candidate_passed": 4},
            {"release": "other"},
        ):
            with self.assertRaises(ValueError):
                samples(raw, docs, {**independent, **changes})
        docs[0]["reference"]["quality"]["failed_items"] = [[1, 1]]
        with self.assertRaisesRegex(ValueError, "prompt index"):
            samples(raw, docs, independent)

    def test_no_credit_for_failed_or_unverified_controls(self):
        raw, docs, independent = labeled_replay()
        for change in ({"accepted": False}, {"equivalence": "tokens"}):
            with self.assertRaises(ValueError):
                samples(raw, [{**docs[0], **change}], independent)
        docs[0]["candidate_confirmation"]["score_replays"][0]["different_frames"] = 1
        with self.assertRaisesRegex(ValueError, "Score drift"):
            samples(raw, docs, independent)

    def test_per_label_counts_are_opt_in_and_distinct(self):
        raw, docs, independent = labeled_replay()
        raw = raw.replace(b'"exact": "ok"', b'"exact": "other"', 2)
        docs[0]["workload"] = independent["workload"] = sha256(raw).hexdigest()
        plain = samples(raw, docs, independent)
        self.assertNotIn("labels", plain)
        data = samples(raw, docs, independent, by_label=True)
        self.assertEqual(
            data["labels"],
            [
                {"label": "ok", "count": 2, "correct": 1},
                {"label": "other", "count": 2, "correct": 2},
            ],
        )
        self.assertTrue(check_floor(data, 0.5)["accepted"])
        self.assertFalse(check_floor(data, 0.75)["accepted"])
        with self.assertRaises(ValueError):
            check_floor(data, math.nan)
        raw = raw.replace(b'"exact"', b'"contains"')
        docs[0]["workload"] = independent["workload"] = sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError, "requires exact"):
            samples(raw, docs, independent, by_label=True)
