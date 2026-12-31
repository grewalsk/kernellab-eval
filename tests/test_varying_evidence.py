"""Recompute the full HTTP schedule and fail closed on corrupted evidence."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from scripts import inference_results as reports
from scripts import varying_results as replay


QUEUE = Path(__file__).resolve().parents[1] / "results/inference/metal-queue"
ROOT = QUEUE / "varying"


class ScheduleTests(unittest.TestCase):
    def test_every_request_and_position_is_balanced(self):
        sessions = list(replay.schedule())
        self.assertEqual(len(sessions), 9)
        for position in range(3):
            self.assertEqual(
                {jobs[0]["role"] for jobs in sessions[position::3]}, set(replay.ROLES)
            )
        for index in range(3):
            group = sessions[3 * index : 3 * index + 3]
            runs = []
            for warm, *jobs in group:
                self.assertEqual(warm["pass"], -1)
                self.assertEqual(len(warm["slices"]), 8)
                self.assertEqual(len(jobs), 4)
                self.assertEqual(
                    [j["clients"] for j in jobs], [8, 1] * 2 if index == 1 else [1, 8] * 2
                )
                runs.append([j["slices"] for j in jobs])
                order = [i for j in jobs for row in j["slices"] for i in row]
                self.assertEqual(sorted(order), list(range(256)))
            self.assertEqual(runs[0], runs[1])
            self.assertEqual(runs[0], runs[2])


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.busy = reports.load(QUEUE / "selection.json")
        cls.data = reports.load(ROOT / "requests.json")
        cls.single = reports.load(ROOT / "single.json")
        cls.burst = reports.load(ROOT / "burst.json")

    def test_two_deployments_and_three_schedules(self):
        evidence = reports.varying_http(QUEUE, self.busy)
        self.assertEqual(evidence["requests"], 2304)
        self.assertEqual(evidence["passed"], 218)
        self.assertEqual(evidence["by_class"], {"negative": 126, "positive": 92})
        self.assertEqual(evidence["groups_verified"], len(self.data["audits"]))
        self.assertGreater(evidence["values_checked"], 512 * 151936)
        by_load = evidence["results"]
        for role in replay.ROLES:
            total = by_load["all"][role]
            for k in ("correct", "on_time", "requests", "wall_ns"):
                self.assertEqual(total[k], by_load["1"][role][k] + by_load["8"][role][k])
            self.assertEqual(total["correct"], 654)
            self.assertEqual(sum(total["passes_ns"]), total["wall_ns"])
        self.assertEqual(by_load["1"]["varying"]["dispatches"], {1: 384})
        self.assertGreater(by_load["8"]["varying"]["dispatches"].get(4, 0), 0)
        auto = by_load["all"]["varying"]
        self.assertEqual(
            evidence["qualified"],
            all(
                auto["wall_ns"] <= 0.97 * fixed["wall_ns"] and auto["p95_ms"] <= fixed["p95_ms"]
                for fixed in (by_load["all"]["single"], by_load["all"]["burst"])
            ),
        )
        self.assertNotIn("/Users/", json.dumps(self.data))

    def test_old_source_digests_are_bound_to_the_complete_archived_run(self):
        self.assertNotEqual(self.data["sources"], replay.sources())
        self.assertTrue(replay._recorded(self.data))
        changed = deepcopy(self.data)
        changed["trials"][1]["rows"][0]["ns"] += 1
        self.assertFalse(replay._recorded(changed))
        current = dict(self.data, sources=replay.sources())
        self.assertTrue(replay._recorded(current))
        replay.summarize(current, self.single, self.burst)

    def test_clocks_routes_and_scores_must_agree(self):
        for change in (
            lambda d: d.update(seed=11),
            lambda d: d["plans"]["burst"].update(batch=3),
            lambda d: d["releases"].update(single=d["releases"]["burst"]),
            lambda d: d["sources"].update(extra="unbound"),
            lambda d: d["trials"].pop(),
            lambda d: d["trials"][1].update(phase=2),
            lambda d: d["trials"][1]["rows"][0].update(ns=0),
            lambda d: d["trials"][1]["rows"][0].update(route="burst"),
            lambda d: d["trials"][1]["groups"][0].update(route="burst"),
            lambda d: d["trials"][1]["groups"][0].update(kernels=5),
            lambda d: d["audits"][0].update(different_frames=1),
            lambda d: d["audits"].pop(),
            lambda d: d["audits"].append(d["audits"][0]),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                modified = deepcopy(self.data)
                modified["sources"] = replay.sources()
                change(modified)
                with self.assertRaises(ValueError):
                    replay.summarize(modified, self.single, self.burst)

    def test_deadline_can_change_without_altering_times_or_accuracy(self):
        fast = replay.verify(ROOT, deadline_ms=0.001)
        slow = replay.verify(ROOT, deadline_ms=86400000)
        for role in replay.ROLES:
            a, b = [r["results"]["all"][role] for r in (fast, slow)]
            self.assertEqual(a["on_time"], 0)
            self.assertEqual(b["on_time"], 654)
            self.assertEqual(a["wall_ns"], b["wall_ns"])
        self.assertEqual(fast["qualified"], slow["qualified"])
