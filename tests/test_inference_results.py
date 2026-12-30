"""Adversarial checks for replay evidence. These do not load a GPU package."""

import json
from pathlib import Path
import unittest

from scripts.summarize_inference import summarize


RECORDS = Path(__file__).resolve().parents[1] / "results" / "inference" / "metal-replay"


def read(name):
    return json.loads((RECORDS / (name + ".json")).read_bytes())


class EvidenceTests(unittest.TestCase):
    def test_cluster_by_input_not_iteration(self):
        docs = [read("serial-" + str(seed)) for seed in (73, 110, 147)]
        stats = summarize(docs, resamples=200)
        self.assertEqual(stats["distinct_calls"], 12)
        self.assertEqual(stats["pairs"], 72)
        self.assertEqual(stats["score_values"], 325_902_720)
        self.assertEqual(stats["prompts"], 48)
        self.assertEqual(stats["tokens"], 2145)
        times = {
            k: sum(p[k]["ns"] for d in docs for p in d["comparison"]["pairs"])
            for k in ("stock", "candidate")
        }
        expected = 100 * (1 - times["candidate"] / times["stock"])
        self.assertAlmostEqual(stats["time_reduction_pct"], expected)
        self.assertEqual(stats, summarize(docs, resamples=200))

    def test_passing_answer_time_includes_failures_and_every_process(self):
        docs = [read("serial-" + str(seed)) for seed in (73, 110)]
        for doc in docs:
            q = doc["reference"]["quality"]
            failed = [[row["case"], 0] for row in doc["reference"]["rows"]]
            self.assertEqual(len(failed), 12)
            q.update(checked=48, passed=36, score=0.75, failed_items=failed)
            doc["candidate_confirmation"].update(checks_run=48, checks_passed=36)
        result = summarize(docs, resamples=100)
        for arm in ("stock", "candidate"):
            total = sum(p[arm]["ns"] for d in docs for p in d["comparison"]["pairs"])
            self.assertAlmostEqual(result[arm]["ms_per_passing_answer"], total / (4 * 36) / 1e6)
        for doc in docs:
            q = doc["reference"]["quality"]
            q.update(checked=47, passed=35, score=35 / 47)
            doc["candidate_confirmation"].update(checks_run=47, checks_passed=35)
        self.assertNotIn("ms_per_passing_answer", summarize(docs, resamples=100)["stock"])

    def test_reject_inconsistent_accuracy(self):
        base = read("serial-73")
        self.assertNotIn("ms_per_passing_answer", summarize([base], resamples=100)["stock"])
        for fields in (
            {"score": 0.9},
            {"checked": 49},
            {"passed": 1},
            {"checked": 48, "passed": 48, "score": 0},
            {"checked": 1, "passed": 0, "score": 0, "failed_items": [[1000, 0]]},
            {"checked": 2, "passed": 0, "score": 0, "failed_items": [[1, 0], [1, 0]]},
        ):
            doc = read("serial-73")
            doc["reference"]["quality"].update(**fields)
            with self.assertRaises(ValueError):
                summarize([doc], resamples=100)

    def test_require_consistent_eligible_documents(self):
        first, other = read("serial-73"), read("serial-110")
        for case in (
            first,
            read("no-kernels-110"),
            dict(other, accepted=False),
            dict(other, release="old"),
            dict(other, workload="overlap"),
        ):
            with self.subTest(seed=case["seed"]), self.assertRaises(ValueError):
                summarize([first, case], resamples=100)

    def test_require_balanced_timings(self):
        for field, value in (("case", -2), ("round", 2), ("first", "third")):
            doc = read("serial-73")
            doc["comparison"]["pairs"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize([doc], resamples=100)
        doc = read("serial-73")
        doc["comparison"]["pairs"][2]["stock"]["ns"] += 20
        with self.assertRaisesRegex(ValueError, "Time total"):
            summarize([doc], resamples=100)

    def test_check_both_sides_of_generated_kernel_comparison(self):
        for role in ("candidate_confirmation", "control_confirmation"):
            for field, value in (("values", 0), ("frames", -3), ("different_frames", 1)):
                with self.subTest(role=role, field=field), self.assertRaises(ValueError):
                    doc = read("no-kernels-73")
                    doc[role]["score_replays"][0][field] = value
                    summarize([doc], resamples=100)
            doc = read("no-kernels-73")
            del doc[role]
            with self.assertRaisesRegex(ValueError, "confirmation"):
                summarize([doc], resamples=100)


class ReleaseRecordTests(unittest.TestCase):
    def mutate(self, filename, action, *, device="cuda"):
        import tempfile
        from shutil import copytree

        from scripts.inference_results import checked_report

        with tempfile.TemporaryDirectory() as tmp:
            run = copytree(RECORDS.parent / device, Path(tmp) / device)
            file = run / filename
            doc = json.loads(file.read_bytes())
            action(doc)
            file.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                checked_report(run)

    def test_review_counts_must_match_the_locked_labels_and_each_split(self):
        def swap(labels):
            i, j = labels.index(0), labels.index(1)
            labels[i], labels[j] = labels[j], labels[i]

        self.mutate("labels/yelp.json", swap, device="metal-reviews")
        self.mutate(
            "selection.json",
            lambda d: d["audit_control"]["quality"].update(passed=23, score=23 / 32),
            device="metal-reviews",
        )
        self.mutate(
            "selection.json",
            lambda d: d["audit_check"].update(checks_passed=32),
            device="metal-reviews",
        )
        self.mutate(
            "serial-110.json",
            lambda d: d.update(seed=111),
            device="metal-reviews",
        )

    def test_actual_control_must_agree_with_label(self):
        self.mutate("no-kernels-73.json", lambda d: d["control_plan"].update(batch=2))

    def test_replay_needs_real_graph_capture(self):
        self.mutate("cudagraphs-73.json", lambda d: d["compiler"].update(captured_roots=0))
        self.mutate("cudagraphs-110.json", lambda d: d["compiler"].update(probe_replays=0))

    def test_original_reference_failure_cannot_become_a_pass(self):
        self.mutate(
            "routing/serial.json",
            lambda d: d["reference"]["quality"].update(accepted=True),
        )

    def test_independent_replay_must_cover_all_tokens(self):
        self.mutate("independent.json", lambda d: d.update(tokens=1))

    def test_independent_replay_matches_reference_labels_and_backend(self):
        self.mutate("independent.json", lambda d: d.update(checks=1))
        self.mutate("independent.json", lambda d: d.update(reference="mlx_lm.stream_generate"))
        self.mutate(
            "runtime/facts.json", lambda d: d.update(candidate_passed=48), device="metal"
        )

    def test_http_pair_identity_and_reference_must_agree(self):
        def duplicate_round(d):
            p = d["pairs"][0]
            p["round"] = 1 - p["round"]

        self.mutate("http.json", duplicate_round, device="metal")
        self.mutate(
            "http.json", lambda d: d["reference"].update(emitted_tokens=5), device="metal"
        )


class PairedDeploymentRecords(unittest.TestCase):
    def test_merge_requires_the_same_requests_and_real_deployment_ids(self):
        from scripts.inference_results import compare_workloads
        from tempfile import TemporaryDirectory
        from shutil import copytree

        main = RECORDS.parent
        runs = [
            json.loads((main / key / "selection.json").read_bytes())
            for key in ("metal-single", "metal")
        ]
        with TemporaryDirectory() as tmp:
            folder = copytree(main / "metal-cross", Path(tmp) / "cross")
            for key in ("control_release", "ordered_requests"):
                with self.subTest(key=key):
                    originals = {}
                    for file in folder.glob("audit-[0-9]*.json"):
                        originals[file] = file.read_bytes()
                        doc = json.loads(originals[file])
                        doc[key] = "f" * len(doc[key])
                        file.write_text(json.dumps(doc))
                    with self.assertRaises(ValueError):
                        compare_workloads(folder, *runs)
                    for file, raw in originals.items():
                        file.write_bytes(raw)
            file = folder / "individual-direct-b4.json"
            doc = json.loads(file.read_bytes())
            doc["different"] = [{"fields": ["ids"]}]
            file.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                compare_workloads(folder, *runs)


class PublishedMeasurements(unittest.TestCase):
    def test_readme_rows_from_raw_pairs(self):
        """Keep the headline figures independently reproducible without importing a backend."""
        import re
        from scripts.inference_results import ROOT, RESULTS, load

        text = (ROOT / "README.md").read_text()
        block = text.split("<!-- measured:start -->")[1].split("<!-- measured:end -->")[0]
        rows = re.findall(
            r"^\| \[.+?\]\(results/inference/([\w-]+)/\) · (\d+) prompts? \| (.*)\|$",
            block,
            re.M,
        )
        self.assertEqual(
            [key for key, _, _ in rows], ["metal-cache-single", "metal-cache", "cuda"]
        )
        tokens = 0
        for key, width, metrics in rows:
            folder = RESULTS / key
            direct = load(folder / "independent.json")
            release = load(folder / "selection.json")
            self.assertTrue(direct["matched"])
            self.assertEqual(direct["release"], release["id"])
            self.assertEqual(direct["calls"], 12)
            self.assertEqual(direct["prompts"], 12 * int(width))
            self.assertEqual(release["plan"]["batch"], int(width))
            tokens += direct["tokens"]
            values = []
            for control in ("serial", "no-kernels"):
                pairs = []
                for seed in (73, 110, 147):
                    doc = load(folder / f"{control}-{seed}.json")
                    self.assertTrue(doc["accepted"])
                    self.assertEqual(doc["against"], control)
                    self.assertEqual(doc["release"], direct["release"])
                    self.assertEqual(doc["workload"], direct["workload"])
                    self.assertEqual(doc["candidate_confirmation"]["tokens"], direct["tokens"])
                    pairs.extend(doc["comparison"]["pairs"])
                self.assertEqual(len(pairs), 72)
                stock = sum(p["stock"]["ns"] for p in pairs)
                plan = sum(p["candidate"]["ns"] for p in pairs)
                if control == "serial":
                    values.extend(f"{t / len(pairs) / 1e6:,.1f} ms" for t in (stock, plan))
                values.append(f"{1 - plan / stock:.1%}")
            self.assertEqual([v.strip() for v in metrics.split("|")], values)
        self.assertIn(f"{tokens:,} generated token IDs", block)


class ClientEvidenceTests(unittest.TestCase):
    def test_workload_binding_and_measurement_integrity(self):
        from copy import deepcopy
        from unittest.mock import patch

        from scripts import inference_results as evidence

        for name in ("metal-cache", "metal-reviews"):
            root = RECORDS.parent / name
            source = root / "clients" / "requests.json"
            selected = evidence.load(root / "selection.json")
            original = evidence.load(source)
            base = evidence.published_clients(root, selected)
            for n in ("1", "8"):
                for data in base["results"][n].values():
                    self.assertEqual(len(data["correct_ns"]), 309)
                    self.assertEqual(
                        sum(ns <= 500_000_000 for ns in data["correct_ns"]), data["on_time"]
                    )
            read_file = evidence.load

            def mix_up(data):
                correct = data["passed"].index(True)
                wrong = data["passed"].index(False)
                data["passed"][correct], data["passed"][wrong] = False, True

            for mutate in (
                mix_up,
                lambda d: d.update(fingerprint="unrelated"),
                lambda d: d.update(deadline_ms=1000),
                lambda d: d.update(window_ms=6),
                lambda d: d["caps"].__setitem__(0, 9),
                lambda d: d["plan"].update(batch=2),
            ):
                doc = deepcopy(original)
                mutate(doc)
                with (
                    patch.object(
                        evidence,
                        "load",
                        side_effect=lambda p: doc if p == source else read_file(p),
                    ),
                    self.assertRaises(ValueError),
                ):
                    evidence.published_clients(root, selected)

            bad = evidence.load(source.with_name("process.json"))
            bad["record"] = "unrelated"
            with self.assertRaises(ValueError):
                evidence.verify_footprint(bad, source)
