"""Opt-in, model-backed integration test. No downloads or cloud provisioning.

KERNELLAB_TEST_ASSETS points to a directory containing both example models.
"""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kernellab import Call, LabError, Runtime, Settings, ensure, identity, optimize, rollback
from kernellab.registry import Registry


def serial(settings, call):
    backend = identity.make_backend(settings)
    runner = backend.build()
    try:
        expected = runner.run(call).answers
        backend.sync()
        return expected
    finally:
        runner.close()


@unittest.skipUnless(
    os.environ.get("KERNELLAB_TEST_ASSETS"),
    "Set KERNELLAB_TEST_ASSETS for the two-model GPU test",
)
class ReloadTests(unittest.TestCase):
    def test_live_checkpoint_swap_and_rollback(self):
        assets = Path(os.environ["KERNELLAB_TEST_ASSETS"]).resolve()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        weights = root / "weights"
        trace = root / "calls.jsonl"
        state = root / "state"
        registry = Registry(state)

        def swap(name):
            link = root / "incoming"
            link.symlink_to(assets / name, target_is_directory=True)
            link.replace(weights)

        def trace_file(invalid=False):
            rows = [
                {"prompt": p, "max_tokens": 6}
                for p in ("How do you brew tea?", "What is a volcano?")
            ]
            if invalid:
                rows[0]["check"] = {"exact": "unreachable response for deployment test"}
            trace.write_text("".join(json.dumps(r) + "\n" for r in rows))

        swap("Qwen2.5-0.5B-Instruct")
        trace_file()
        precision = "fp16" if identity.is_cuda("auto") else "q4"
        settings = Settings(weights, trace, precision=precision, rounds=1)
        first = optimize(settings, state=state, log=print)
        self.assertEqual(first["id"], ensure(state)["id"])
        call = Call(("What is a violin?",), 6)
        expected = serial(settings, call)
        with Runtime(state, prepare=True, log=print, shadow=True) as runtime:
            y = runtime.infer(call)
            self.assertEqual(y.answers, expected)
            self.assertEqual(y.release, first["id"])
            swap("SmolLM2-135M-Instruct")
            z = runtime.infer(call)
            self.assertNotEqual(y.release, z.release)
            self.assertEqual(z.answers, serial(settings, call))
            self.assertNotEqual(
                registry.active()["identity"]["model"], first["identity"]["model"]
            )
            trace_file(True)
            with self.assertRaisesRegex(LabError, "quality"):
                runtime.generate("Blocked", max_tokens=3)
            self.assertEqual(registry.active()["id"], z.release)
            trace_file()
            self.assertEqual(runtime.infer(call).release, z.release)
            with self.assertRaisesRegex(LabError, "stale"):
                rollback(state)
        forced = ensure(state, force=True, log=print)
        self.assertNotEqual(forced["id"], z.release)
        self.assertEqual(rollback(state)["id"], z.release)
        self.assertEqual(registry.active()["id"], z.release)
