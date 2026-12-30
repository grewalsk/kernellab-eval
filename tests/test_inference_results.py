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
