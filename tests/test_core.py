import itertools
import unittest
from fractions import Fraction

from kernellab_eval import evaluate_release, historical_order


class ReleaseTests(unittest.TestCase):
    def test_all_small_binary_suites_against_rational_reference(self):
        cases = 0
        for n in range(1, 7):
            for drop in (0, 1, 2, 25, 50, 100):
                for old in range(n + 1):
                    for bits in itertools.product((0, 1), repeat=n):
                        expected = Fraction(sum(bits), n) + Fraction(drop, 100) >= Fraction(
                            old, n
                        )
                        for width in (1, 3):
                            visited = []

                            def score(task, start, stop):
                                visited.extend(range(start, stop))
                                return sum(bits[start:stop])

                            result = evaluate_release(
                                {"t": (old, n)}, score, drop_points=drop, width=width
                            )
                            self.assertEqual(result["approved"], expected)
                            self.assertEqual(visited, list(range(result["ran"])))
                            self.assertEqual(result["ran"] + result["skipped"], n)
                            if expected:
                                self.assertEqual(result["next_baseline"], {"t": (sum(bits), n)})
                                self.assertIsNone(result["reason"])
                                self.assertEqual(result["ran"], n)
                            else:
                                reason = result["reason"]
                                self.assertLess(reason["best_possible"], reason["required"])
                                self.assertIsNone(result["next_baseline"])
                            cases += 1
        self.assertEqual(cases, 9216)

    def test_equal_bound_must_not_end_a_task(self):
        # At two questions the best possible score is exactly the required four.
        bits = [0, 0, 1, 1, 1, 1]
        result = evaluate_release(
            {"a": [5, 6]}, lambda name, i, j: sum(bits[i:j]), drop_points=25, width=2
        )
        self.assertEqual(result["next_baseline"], {"a": (4, 6)})

    def test_no_extra_callbacks_after_a_failure(self):
        for within, calls in [(True, [(0, 4)]), (False, [(0, 4), (4, 8), (8, 10)])]:
            asked = []

            def score(name, start, stop):
                self.assertEqual(name, "A")
                asked.append((start, stop))
                return 0

            verdict = evaluate_release(
                {"A": (10, 10), "B": (4, 8)},
                score,
                width=4,
                order=["A", "B"],
                within_task=within,
            )
            self.assertEqual(asked, calls)
            self.assertEqual(verdict["skipped"], 18 - calls[-1][1])

    def test_approval_scores_every_task_even_with_no_minimum(self):
        touched = []

        def score(name, start, stop):
            touched.append((name, start, stop))
            return 0

        result = evaluate_release({"B": (2, 3), "A": (1, 1)}, score, drop_points=100, width=2)
        self.assertEqual(touched, [("A", 0, 1), ("B", 0, 2), ("B", 2, 3)])
        self.assertEqual(result["next_baseline"], {"A": (0, 1), "B": (0, 3)})

    def test_callback_error_propagates(self):
        def fail(*args):
            raise TimeoutError("scoring failed")

        with self.assertRaisesRegex(TimeoutError, "scoring failed"):
            evaluate_release({"a": (1, 1)}, fail)

    def test_input_snapshot_survives_callback_mutation(self):
        tasks = ["a", "b"]
        base = {"a": [1, 1], "b": [1, 1]}

        def score(name, start, stop):
            tasks.clear()
            base["b"][0] = 0
            return int(name == "a")

        result = evaluate_release(base, score, order=tasks)
        self.assertFalse(result["approved"])
        self.assertEqual(result["reason"]["task"], "b")

    def test_invalid_scores_and_options_never_run_inference(self):
        def forbidden(*args):
            self.fail("Scorer ran before validation")

        for table in [
            None,
            {},
            {"": [0, 1]},
            {" ": (0, 1)},
            {"a": [1]},
            {"a": [1, 0]},
            {"a": (False, 2)},
            {"a": (0, True)},
            {"a": (1.0, 2)},
            {"a": (0, 0)},
            {"a": (-1, 3)},
            {"a": (4, 3)},
            {1: (0, 2)},
        ]:
            with self.subTest(table=table), self.assertRaises(ValueError):
                evaluate_release(table, forbidden)
        for opts in [
            dict(order="ab"),
            dict(order=["a", "a"]),
            dict(order=["b"]),
            dict(order=["a", "c"]),
            dict(order=[[], "b"]),
            dict(order=1),
            dict(drop_points=-1),
            dict(drop_points=101),
            dict(drop_points=2.0),
            dict(drop_points=False),
            dict(width=0),
            dict(width=True),
            dict(within_task=1),
        ]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                evaluate_release({"a": (1, 2), "b": (3, 4)}, forbidden, **opts)

    def test_invalid_batch_count_including_incomplete_final_batch(self):
        for count in (None, True, 1.0, -1, 2, "1"):
            with self.subTest(count=count), self.assertRaises(ValueError):
                evaluate_release({"t": (2, 3)}, lambda t, i, j: 2 if i == 0 else count, width=2)

    def test_ranking_by_adjacent_failures_per_question(self):
        r1 = {"a": (4, 4), "b": (5, 5), "c": (4, 4)}
        r2 = {**r1, "b": (4, 5)}
        self.assertEqual(historical_order([r1, r2]), ["b", "a", "c"])
        self.assertEqual(historical_order([r1, r2], 20), ["a", "c", "b"])
        for bad in ([r1], [r1, {"a": (4, 4)}], [r1, {**r1, "b": (5, 6)}]):
            with self.assertRaises(ValueError):
                historical_order(bad)
