"""Optional end-to-end test of local startup, idle retuning and fail-closed serving."""

from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from kernellab import identity
from kernellab.registry import Registry


@unittest.skipUnless(
    os.environ.get("KERNELLAB_TEST_ASSETS"), "Requires a local Qwen checkpoint"
)
class LaunchTests(unittest.TestCase):
    def test_start_refresh_failure_and_recovery(self):
        self._exercise(clients=False)

    @unittest.skipIf(identity.is_cuda("auto"), "Client selection requires Apple silicon")
    def test_client_server_retunes_on_idle_model_swap(self):
        self._exercise(clients=True)

    def _exercise(self, *, clients):
        assets = Path(os.environ["KERNELLAB_TEST_ASSETS"]).resolve()
        weights = assets / "Qwen2.5-0.5B-Instruct"
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        trace = base / "sample prompts.jsonl"
        state = base / "test state"
        log = base / "process.log"
        if clients:
            link = base / "active model"
            link.symlink_to(weights, target_is_directory=True)
            weights = link
        registry = Registry(state / "traffic" if clients else state)

        def update(limit, invalid=False):
            rows = [
                {"prompt": p, "max_tokens": limit}
                for p in ("Describe a cat.", "Why do birds sing?")
            ]
            if clients:
                rows = [
                    dict(split=stage, prompt=text, max_tokens=limit)
                    for stage, texts in (
                        ("tune", ["Describe a cat.", "Why do birds sing?"]),
                        ("verify", ["What are the seasons?", "How do plants grow?"]),
                    )
                    for text in texts
                ]
            if invalid:
                rows[0]["check"] = {"exact": "This answer is deliberately unreachable."}
            incoming = base / "incoming"
            incoming.write_text("".join(json.dumps(r) + "\n" for r in rows))
            incoming.replace(trace)

        def active():
            return registry.active()["id"]

        def until(pattern):
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline and proc.poll() is None:
                match = re.search(pattern, log.read_text())
                if match:
                    return match
                time.sleep(0.2)
            self.fail(log.read_text()[-1600:])

        def request(path="/health", status=200, body=None):
            client = HTTPConnection("127.0.0.1", port, timeout=120)
            try:
                if body:
                    client.request(
                        "POST", path, json.dumps(body), {"Content-Type": "application/json"}
                    )
                else:
                    client.request("GET", path)
                response = client.getresponse()
                doc = json.loads(response.read())
                self.assertEqual(response.status, status, doc)
                return doc
            finally:
                client.close()

        update(6)
        precision = "fp16" if identity.is_cuda("auto") else "q4"
        command = [
            sys.executable,
            "-m",
            "kernellab_start",
            "--model",
            str(weights),
            "--workload",
            str(trace),
            "--gpu",
            "auto",
            "--precision",
            precision,
            "--state",
            str(state),
            "--rounds",
            "1",
            "--no-open",
            "--shadow",
            "--batch-window-ms",
            "0",
        ]
        if clients:
            command.extend(["--clients", "2", "--max-batch", "2"])
        with log.open("w") as file:
            proc = subprocess.Popen(
                command, stdout=file, stderr=subprocess.STDOUT, start_new_session=True
            )
        try:
            port = int(until(r"Serving http://127\.0\.0\.1:(\d+)")[1])
            first = active()
            self.assertEqual(request()["release"], first)
            if clients:
                initial = registry.active()
                probe = {"prompt": "What is a planet?", "max_tokens": 8}
                self.assertEqual(request("/generate", body=probe)["release"], first)
                incoming = base / "new model"
                incoming.symlink_to(assets / "SmolLM2-135M-Instruct", target_is_directory=True)
                incoming.replace(weights)
            else:
                update(8)
            # Wait for the idle check without triggering a refresh with a request.
            until("Loaded the current deployment")
            second = active()
            self.assertNotEqual(first, second)
            self.assertEqual(request()["release"], second)
            if clients:
                current = registry.active()
                self.assertEqual(current["service"], initial["service"])
                self.assertEqual(
                    current["identity"]["workload"], initial["identity"]["workload"]
                )
                self.assertNotEqual(current["identity"]["model"], initial["identity"]["model"])
                self.assertEqual(request()["clients"], 2)
                self.assertEqual(request()["window_ms"], 0)
            prompt = {"prompt": "What is a planet?", "max_tokens": 8}
            before = request("/generate", body=prompt)
            self.assertEqual(before["release"], second)
            self.assertNotIn("fallback", before["metrics"])
            update(6 if clients else 8, invalid=True)
            request(status=503)
            request("/generate", status=503, body=prompt)
            self.assertEqual(active(), second)
            update(6 if clients else 8)
            after = request("/generate", body=prompt)
            self.assertEqual(after["release"], second)
            self.assertEqual(before["answers"], after["answers"])
            self.assertFalse(request()["quarantined"])
            if clients:
                for response in (before, after):
                    self.assertNotIn("fallback", response["metrics"])
                    if current["plan"]["engine"] != "stock":
                        self.assertTrue(response["metrics"]["matched"])
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=15)
        self.assertEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
