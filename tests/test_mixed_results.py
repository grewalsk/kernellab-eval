"""Replay checks from the real Mac service. No accelerator dependencies."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from scripts.summarize_mixed import verified

FOLDER = Path(__file__).resolve().parents[1] / "results" / "inference" / "metal-mixed"


class MixedEvidence(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((FOLDER / "http.json").read_bytes())
        self.direct = {
            role: json.loads((FOLDER / f"direct-b{n}.json").read_bytes())
            for role, n in (("single", 1), ("burst", 4))
        }

    def check(self, doc=None, direct=None):
        return verified(
            self.doc if doc is None else doc,
            self.direct if direct is None else direct,
            limit=2**30,
            require_kernels=(1, 4),
            resamples=200,
        )

    def test_all_arms_and_strata_use_measured_client_times(self):
        d = self.check()
        self.assertEqual(d, self.check())
        self.assertEqual(d["prompts"], 96)
        self.assertEqual(d["score_values"], d["tokens"] * 151936)
        self.assertEqual(d["individual"], 48)
        self.assertEqual(d["grouped"], 12)
        self.assertEqual(d["warmups"], 6)
        for policy, arm in d["policies"].items():
            self.assertEqual(arm["calls"], 180)
            self.assertEqual(d["by_width"]["1"][policy]["calls"], 144)
            self.assertEqual(d["by_width"]["4"][policy]["calls"], 36)
            self.assertEqual(
                arm["total_ns"], sum(v[policy]["total_ns"] for v in d["by_width"].values())
            )
            times = sorted(x[policy]["client_ns"] for x in self.doc["trials"])
            self.assertEqual(arm["total_ns"], sum(times))
            self.assertEqual(arm["p95_ms"], times[170] / 1e6)
            if policy != "auto":
                saved = 100 * (1 - d["policies"]["auto"]["total_ns"] / sum(times))
                self.assertEqual(arm["time_reduction_pct"], saved)
                self.assertLess(*arm["percentile_interval_pct"])

    def test_bad_route_timing_or_incomplete_order_cannot_get_a_speed_claim(self):
        for mutation in (
            lambda d: d["warmups"].pop(),
            lambda d: d["trials"].pop(),
            lambda d: d["trials"][1]["order"].reverse(),
            lambda d: d["trials"][4]["single"].update(width=4),
            lambda d: d["trials"][0]["burst"].update(width=1),
            lambda d: d["trials"][0]["auto"].update(width=3),
            lambda d: d["trials"][0]["auto"].update(client_ns=1),
            lambda d: d["trials"][0]["auto"].update(first_token_ns=0),
            lambda d: d["trials"][0]["auto"].update(kernel_dispatches=0),
            lambda d: d["trials"][0]["auto"].update(peak_bytes=2**30 + 1),
            lambda d: d["calls"][1].update(case=d["calls"][0]["case"]),
            lambda d: d["reference"].update(accepted=False),
            lambda d: d.update(router="0" * 64),
            lambda d: d.update(harness="0" * 64),
            lambda d: d.update(matched=False),
        ):
            case = deepcopy(self.doc)
            mutation(case)
            with (
                self.subTest(line=mutation.__code__.co_firstlineno),
                self.assertRaises(ValueError),
            ):
                self.check(case)

    def test_both_scores_and_independent_framework_loads_are_required(self):
        for role in ("single", "burst"):
            for field, value in (
                ("different_frames", 1),
                ("frames", 0),
                ("values", 0),
                ("metric", "probabilities"),
                ("case", 30),
            ):
                case = deepcopy(self.doc)
                case["score_replays"][role][0][field] = value
                with self.subTest(role=role, field=field), self.assertRaises(ValueError):
                    self.check(case)
            for field, value in (
                ("reference", "other"),
                ("release", "previous"),
                ("tokens", 1),
                ("workload", "changed"),
                ("different", [3]),
                ("matched", False),
            ):
                direct = deepcopy(self.direct)
                direct[role][field] = value
                with self.subTest(role=role, field=field), self.assertRaises(ValueError):
                    self.check(direct=direct)
