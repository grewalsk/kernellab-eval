"""Validate the scoped cache policy independently of a Metal device."""

import unittest
from kernellab.metal.allocator import bounded_cache, CACHE_LIMIT_BYTES


class Allocator:
    def __init__(self, value):
        self.limit = value
        self.cached = 0
        self.clears = 0

    def set_cache_limit(self, value):
        previous, self.limit = self.limit, value
        return previous

    def get_cache_memory(self):
        return self.cached

    def clear_cache(self):
        self.clears += 1
        self.cached = 0


class AllocatorTests(unittest.TestCase):
    def test_nested_calls_reclaim_large_buffers_and_restore_the_host(self):
        host = Allocator(2**34)
        with bounded_cache(host) as effective:
            self.assertEqual(effective, CACHE_LIMIT_BYTES)
            self.assertEqual(host.limit, effective)
            with bounded_cache(host):
                host.cached = 4 * effective
            self.assertEqual(host.cached, 0)
            self.assertEqual(host.limit, effective)
            host.cached = effective
        self.assertEqual(host.clears, 1)
        self.assertEqual(host.limit, 2**34)
        self.assertEqual(host.cached, effective)

    def test_stricter_policy_and_disabled_cache_survive_a_failure(self):
        for previous in (0, 512 * 2**10):
            host = Allocator(previous)
            with self.assertRaisesRegex(RuntimeError, "test"):
                with bounded_cache(host) as budget:
                    self.assertEqual(host.limit, previous)
                    self.assertEqual(budget, previous)
                    host.cached = previous + 1
                    raise RuntimeError("test")
            self.assertEqual(host.limit, previous)
            self.assertEqual(host.clears, 1)

    def test_replay_respects_a_lower_host_limit(self):
        from scripts.inference_results import verify_buffers

        for k in (0, 2**20, CACHE_LIMIT_BYTES):
            row = dict(active_bytes=4, peak_bytes=5, cache_bytes=k, cache_limit_bytes=k)
            verify_buffers([row], CACHE_LIMIT_BYTES, "local")
            row["cache_bytes"] += 1
            with self.assertRaises(ValueError):
                verify_buffers([row], CACHE_LIMIT_BYTES, "local")

    def test_restores_host_limit_when_reclaim_raises(self):
        host = Allocator(2**33)
        host.cached = 2**32

        def error():
            raise RuntimeError("allocator failure")

        host.clear_cache = error
        with self.assertRaisesRegex(RuntimeError, "allocator failure"), bounded_cache(host):
            pass
        self.assertEqual(host.limit, 2**33)


class FootprintTests(unittest.TestCase):
    def test_exit_and_footprint_threshold(self):
        from unittest.mock import Mock, patch
        from scripts.sample_footprint import watch

        for capped in (False, True):
            child = Mock(pid=123)
            if capped:
                child.poll.side_effect = [None, None, None]
                child.returncode = -15
            else:
                child.poll.side_effect = [None, None, 0, 0]
                child.returncode = 0
            sizes = Mock(side_effect=[512, 1500])
            with patch("scripts.sample_footprint.time.sleep"):
                result = watch(child, sizes, 1024 if capped else 0)
            self.assertEqual(result["peak_observed"], 1500)
            self.assertEqual(result["stop"], "memory" if capped else "exit")
            self.assertEqual(child.terminate.called, capped)
            self.assertEqual(result["code"], child.returncode)

    def test_monitor_error_closes_the_replay(self):
        from unittest.mock import Mock
        from scripts.sample_footprint import watch

        child = Mock(pid=123)
        child.poll.return_value = None
        with self.assertRaisesRegex(OSError, "Lost access"):
            watch(child, lambda pid: None, 100)
        child.terminate.assert_called_once()
        child.wait.assert_called_once()


class SavedMemoryTests(unittest.TestCase):
    def setUp(self):
        from scripts.inference_results import RESULTS, load

        self.root = RESULTS / "metal-cache"
        self.file = self.root / "extractive" / "allocator.json"
        self.selected = load(self.root / "selection.json")
        self.independent = load(self.file.with_name("independent.json"))
        self.doc = load(self.file)
        self.monitor = load(self.file.with_name("process-samples.json"))

    def check(self):
        from scripts.inference_results import verify_memory_replay

        return verify_memory_replay(self.doc, self.selected, self.independent, self.file)

    def test_both_orders_and_only_supported_observations(self):
        from copy import deepcopy

        self.assertEqual(self.check()["calls"], 48)
        original = self.doc
        for field, value in (
            ("case", 2),
            ("pass", 1),
            ("prompts", 3),
            ("checks", 3),
            ("matched", False),
            ("tokens", 0),
            ("passed", 5),
            ("active_bytes", 0),
            ("peak_bytes", 1024 * 2**20 + 1),
            ("cache_limit_bytes", 2**30),
            ("cache_bytes", -1),
            ("candidate_cache_bytes", CACHE_LIMIT_BYTES + 1),
            ("cache_bytes", CACHE_LIMIT_BYTES + 1),
        ):
            self.doc = deepcopy(original)
            self.doc["records"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check()

    def test_refuse_missing_or_mismatched_observations(self):
        row = self.doc["records"].pop()
        with self.assertRaises(ValueError):
            self.check()
        self.doc["records"].append(row)
        self.independent["candidate_passed"] -= 1
        with self.assertRaises(ValueError):
            self.check()
        self.independent["candidate_passed"] += 1
        self.doc["workload"] = "another trace"
        with self.assertRaises(ValueError):
            self.check()

    def test_bind_process_samples_to_replay_and_exit_code(self):
        from scripts.inference_results import verify_footprint

        data = self.monitor
        self.assertGreater(verify_footprint(data, self.file), 0)
        for field, value in (
            ("record", "unknown"),
            ("stop", "memory"),
            ("code", -15),
            ("peak_observed", data["threshold"] + 1),
            ("samples", []),
            ("samples", list(reversed(data["samples"]))),
            ("samples", [[0.01, 50], [0.02, data["peak_observed"] + 1]]),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_footprint({**data, field: value}, self.file)
