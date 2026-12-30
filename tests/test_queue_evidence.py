"""Check the binding from registered client selection through independent HTTP replay."""

from copy import deepcopy
from hashlib import sha256
import unittest
from unittest.mock import patch

from scripts import queue_evidence as evidence
from scripts.inference_results import RESULTS, checked_report, load, verify_footprint

ROOT = RESULTS / "metal-queue"


class ClientRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selected = load(ROOT / "selection.json")
        cls.prior = load(RESULTS / "metal-reviews" / "selection.json")
        cls.trace = load(ROOT / "requests.json")

    def test_integrated_release_and_http_results(self):
        data = checked_report(ROOT)
        clients = data["study"]["clients"]
        self.assertEqual(data["service"]["selected"], data["name"])
        self.assertNotEqual(data["service"]["grouped"], data["name"])
        self.assertEqual(data["service"]["policy"]["clients"], 8)
        self.assertEqual(data["plan"]["batch"], 4)
        self.assertEqual(len(data["plan"]["kernels"]), 5)
        self.assertEqual(data["plan"]["cache"], "fresh")
        self.assertEqual(clients["tokens"], 512)
        self.assertEqual(clients["passed"], 201)
        self.assertEqual(sum(r["n"] for r in clients["labels"].values()), 256)
        self.assertEqual(sum(r["passed"] for r in clients["labels"].values()), 201)
        self.assertEqual(clients["groups_audited"], len(self.trace["audits"]))
        self.assertTrue(0 < clients["process_peak_mib"] <= 2400)
        for clients_in_run, arms in clients["results"].items():
            self.assertEqual(set(arms), {"prior", "selected", "serial"})
            for name, row in arms.items():
                self.assertEqual(row["requests"], 768)
                self.assertEqual(row["correct"], 603)
                self.assertEqual(len(row["correct_ns"]), 603)
                self.assertEqual(
                    sum(t <= 500_000_000 for t in row["correct_ns"]), row["on_time"]
                )
                self.assertEqual(sum(width * n for width, n in row["dispatches"].items()), 768)
                if name != "selected" or clients_in_run == "1":
                    self.assertEqual(row["dispatches"], {1: 768})
                self.assertEqual(sum(p["wall_ns"] for p in row["passes"]), row["wall_ns"])
        path = ROOT / "requests.json"
        self.assertEqual(
            load(ROOT / "process.json")["record"], sha256(path.read_bytes()).hexdigest()
        )
        self.assertRaises(
            ValueError, verify_footprint, load(ROOT / "process.json"), ROOT / "queue.json"
        )

    def test_changed_queue_data_cannot_qualify(self):
        base = load(ROOT / "queue.json")
        evidence.verify_choice(ROOT, self.selected)
        read = evidence._record
        for change in (
            lambda d: d.update(selected=self.prior["name"]),
            lambda d: d["policy"].update(clients=1),
            lambda d: d["verification"].pop(),
            lambda d: d["verification"][0]["passes"]["candidate"][0].pop(),
            lambda d: d["audit"]["candidate"].update(total_ns=1),
            lambda d: d["audit"]["confirmation"].update(values=1),
            lambda d: d["audit"]["passes"]["serial"][0][0].update(width=4),
        ):
            bad = deepcopy(base)
            change(bad)
            with (
                patch.object(
                    evidence,
                    "_record",
                    side_effect=lambda path: bad if path.name == "queue.json" else read(path),
                ),
                self.assertRaises(ValueError),
            ):
                evidence.verify_choice(ROOT, self.selected)

    def test_changed_releases_controls_or_schedule(self):
        for change in (
            {"release": "bad"},
            {"fingerprint": "bad"},
            {"prior": "bad"},
            {"prior_plan": self.selected["plan"]},
            {"seed": 51},
            {"deadline_ms": 499},
            {"min_quality": 0},
            {"workload": "bad"},
        ):
            with (
                patch.object(
                    evidence,
                    "_record",
                    side_effect=lambda path: {**self.trace, **change}
                    if path.name == "requests.json"
                    else load(path),
                ),
                self.assertRaises(ValueError),
            ):
                evidence.client_study(ROOT, self.selected, self.prior)

    def test_ordinal_answer_and_label_checks(self):
        evidence.verify_labels(ROOT)
        audit = load(ROOT / "label-check.json")
        self.assertEqual(
            [(r["prompts"], r["correct"], r["tokens"]) for r in audit["checks"]],
            [(128, 103, 256), (256, 201, 512)],
        )
        for change in (
            lambda d: d.update(source="different"),
            lambda d: d["checks"].pop(),
            lambda d: d["checks"][1].update(correct_sha256="different"),
            lambda d: d["checks"][0]["confusion"]["positive"].update(positive=44),
        ):
            edited = deepcopy(audit)
            change(edited)
            with (
                patch.object(
                    evidence,
                    "_record",
                    side_effect=lambda path: edited
                    if path.name == "label-check.json"
                    else load(path),
                ),
                self.assertRaises(ValueError),
            ):
                evidence.verify_labels(ROOT)
        for key in ("passed", "positive"):
            edited = deepcopy(self.trace)
            # Leave the total fixed and change which reviews were correct or positive.
            v = edited[key]
            first, second = v.index(False), v.index(True)
            v[first], v[second] = v[second], v[first]
            with (
                patch.object(
                    evidence,
                    "_record",
                    side_effect=lambda path: edited
                    if path == ROOT / "requests.json"
                    else load(path),
                ),
                self.assertRaises(ValueError),
            ):
                evidence.verify_labels(ROOT)

    def test_independent_decoder_rejects_changed_results(self):
        from scripts.independent_reviews import compare

        rows = [("a", "positive"), ("b", "negative")]
        expected = {"positive": [True, False], "passed": [True, False], "tokens": [2, 2]}
        actual = [("positive", 2), ("other", 2)]
        self.assertEqual(compare(rows, actual, [expected])["confusion"]["negative"]["other"], 1)
        for output in (
            [("negative", 2), ("negative", 2)],
            [("positive", 1), ("other", 3)],
            actual[:1],
        ):
            self.assertRaises(ValueError, compare, rows, output, [expected])
        self.assertRaises(
            ValueError, compare, rows, actual, [{**expected, "positive": [False, True]}]
        )

    def test_reconfiguration_on_the_same_workload(self):
        area = ROOT / "one"
        single = load(area / "selection.json")
        self.assertEqual(evidence.verify_load_change(ROOT, self.selected), single["name"])
        for modify in (
            lambda d: d.update(previous="missing"),
            lambda d: d["service"]["policy"].update(clients=8),
            lambda d: d["identity"].update(workload="wrong"),
            lambda d: d["audit_check"]["score_replays"][0].update(values=0),
        ):
            alternate = deepcopy(single)
            modify(alternate)
            with (
                patch.object(
                    evidence,
                    "_record",
                    side_effect=lambda path: alternate
                    if path == area / "selection.json"
                    else load(path),
                ),
                self.assertRaises(ValueError),
            ):
                evidence.verify_load_change(ROOT, self.selected)

    def test_recompute_gate_decisions_and_worker_assignments(self):
        trace = load(ROOT / "queue.json")
        first = trace["verification"][0]
        for mutate in (
            lambda x: x.update(rejected=["gain_below_floor"]),
            lambda x: x["passes"]["candidate"][0].reverse(),
            lambda x: x["passes"]["serial"][0][0].update(first_token_ns=0),
            lambda x: x["passes"]["candidate"][0][0].update(queued_ns=-1),
        ):
            data = deepcopy(first)
            mutate(data)
            view = {k: v for k, v in data.items() if k != "passes"}
            with self.assertRaises(ValueError):
                evidence._verify_queue(data, view, width=4, clients=8)
