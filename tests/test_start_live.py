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


@unittest.skipUnless(
    os.environ.get("KERNELLAB_TEST_ASSETS"), "Requires a local Qwen checkpoint"
)
class LaunchTests(unittest.TestCase):
    def test_start_refresh_failure_and_recovery(self):
        weights = Path(os.environ["KERNELLAB_TEST_ASSETS"]).resolve() / "Qwen2.5-0.5B-Instruct"
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        trace = base / "sample prompts.jsonl"
        state = base / "test state"
        log = base / "process.log"

        def update(limit, invalid=False):
            rows = [
                {"prompt": p, "max_tokens": limit}
                for p in ("Describe a cat.", "Why do birds sing?")
            ]
            if invalid:
                rows[0]["check"] = {"exact": "This answer is deliberately unreachable."}
            incoming = base / "incoming"
            incoming.write_text("".join(json.dumps(r) + "\n" for r in rows))
            incoming.replace(trace)

        def active():
            return json.loads((state / "active.json").read_bytes())["current"]["id"]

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
        with log.open("w") as file:
            proc = subprocess.Popen(
                command, stdout=file, stderr=subprocess.STDOUT, start_new_session=True
            )
        try:
            port = int(until(r"Serving http://127\.0\.0\.1:(\d+)")[1])
            first = active()
            self.assertEqual(request()["release"], first)
            update(8)
            # Wait for the idle check without triggering a refresh with a request.
            until("Loaded the current deployment")
            second = active()
            self.assertNotEqual(first, second)
            self.assertEqual(request()["release"], second)
            prompt = {"prompt": "What is a planet?", "max_tokens": 8}
            before = request("/generate", body=prompt)
            self.assertEqual(before["release"], second)
            self.assertNotIn("fallback", before["metrics"])
            update(8, invalid=True)
            request(status=503)
            request("/generate", status=503, body=prompt)
            self.assertEqual(active(), second)
            update(8)
            after = request("/generate", body=prompt)
            self.assertEqual(after["release"], second)
            self.assertEqual(before["answers"], after["answers"])
            self.assertFalse(request()["quarantined"])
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
