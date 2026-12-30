"""The serving path must preserve request boundaries under concurrency."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import http.client
import json
import threading
import unittest

from kernellab.deployment import Completion
from kernellab.dispatch import Dispatch
from kernellab.server import CoalescingServer, LocalServer, _resource
from kernellab.spec import Answer, Call, LabError, Plan


class Echo:
    """A deterministic test double to identify swapped, duplicated or stale replies."""

    def __init__(self):
        self.active_plan = Plan("compiled", batch=4)
        self.release = {"id": "example"}
        self.quarantined = False
        self.shadow = False
        self.log = []
        self.threads = set()
        self.ready = True

    def refresh(self):
        self.threads.add(threading.get_ident())
        if not self.ready:
            raise LabError("Unavailable")
        return False

    def infer(self, call, *, independent=False):
        self.threads.add(threading.get_ident())
        self.log.append((call, independent))
        if "too long" in call.prompts:
            raise LabError("Context")
        answers = tuple(Answer(x.upper(), (1, 2), "stop", 3) for x in call.prompts)
        return Completion("example", self.active_plan.name, answers, {"ns": 500})


def send_request(port, path, obj=None, **extra):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        data = json.dumps(obj).encode() if obj is not None else None
        headers = {"Content-Type": "application/json", **extra}
        client.request("GET" if data is None else "POST", path, body=data, headers=headers)
        response = client.getresponse()
        return response.status, json.loads(response.read())
    finally:
        client.close()


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.echo = Echo()
        self.q = Dispatch(self.echo, _resource, 0)
        self.addCleanup(self.q.close)

    def submit(self, text, limit=4):
        return self.q.submit(Call((text,), limit))

    def test_groups_by_token_limit_and_validated_batch(self):
        futures = [self.submit(str(i)) for i in range(5)]
        futures.append(self.submit("six", 7))
        for i in range(3):
            self.assertTrue(self.q.step(0))
        self.assertFalse(self.q.step(0))
        self.assertEqual([len(c.prompts) for c, _ in self.echo.log], [4, 1, 1])
        replies = [f.result(timeout=1) for f in futures]
        self.assertEqual([r.answers[0].text for r in replies], ["0", "1", "2", "3", "4", "SIX"])
        self.assertEqual([r.metrics["requests"] for r in replies], [4, 4, 4, 4, 1, 1])
        self.assertTrue(all(r.metrics["elapsed_ns"] >= r.metrics["queued_ns"] for r in replies))

    def test_explicit_bursts_stay_intact(self):
        a = self.q.submit(Call(("a", "b"), 4))
        b = self.submit("c")
        self.q.step(0)
        self.assertEqual(len(a.result(timeout=1).answers), 2)
        self.assertFalse(b.done())
        self.q.step(0)
        self.assertEqual(b.result(timeout=1).answers[0].text, "C")

    def test_no_shared_prefix_across_clients(self):
        self.echo.active_plan = replace(self.echo.active_plan, cache="prefix")
        a, b = self.submit("left"), self.submit("right")
        self.q.step(0)
        self.assertTrue(a.done())
        self.assertFalse(b.done())
        self.q.step(0)
        self.assertTrue(all(not independent for _, independent in self.echo.log))

    def test_split_invalid_input(self):
        a, b = self.submit("left"), self.submit("too long")
        self.q.step(0)
        self.assertEqual(a.result(timeout=1).answers[0].text, "LEFT")
        with self.assertRaises(LabError):
            b.result(timeout=1)

    def test_overload_and_unavailable(self):
        self.q.capacity = 1
        a = self.submit("first")
        with self.assertRaises(LabError):
            self.submit("full")
        self.echo.ready = False
        self.q.step(0)
        with self.assertRaises(LabError):
            a.result(timeout=1)
        b = self.submit("pending")
        self.q.close()
        with self.assertRaises(LabError):
            b.result(timeout=1)
        with self.assertRaises(LabError):
            self.submit("closed")

    def test_api_backpressure_and_shutdown(self):
        with CoalescingServer(0, self.echo, window_ms=200, poll=0.2) as server:
            start = threading.Barrier(4)

            def client(i):
                start.wait(4)
                return send_request(
                    server.server_port, "/generate", {"prompt": str(i), "max_tokens": 4}
                )

            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            try:
                with ThreadPoolExecutor(4) as pool:
                    results = list(pool.map(client, range(4)))
                self.assertEqual(
                    [v[1]["answers"][0]["text"] for v in results], ["0", "1", "2", "3"]
                )
                self.assertEqual({v[1]["metrics"]["requests"] for v in results}, {4})
                self.assertEqual(
                    send_request(server.server_port, "/health")[1]["release"], "example"
                )
                self.assertEqual(self.echo.threads, {thread.ident})
            finally:
                server.shutdown()
                thread.join(4)
            self.assertFalse(thread.is_alive())

    def test_loopback_contract(self):
        with LocalServer(0, self.echo) as server:
            thread = threading.Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
            )
            thread.start()
            port = server.server_port
            try:
                self.assertEqual(send_request(port, "/health", Host="remote.invalid")[0], 403)
                self.assertEqual(
                    send_request(port, "/health", Origin="https://other.invalid")[0], 403
                )
                self.assertEqual(send_request(port, "/missing")[0], 404)
                self.assertEqual(
                    send_request(
                        port, "/generate", {"prompt": "x"}, **{"Content-Type": "text/plain"}
                    )[0],
                    415,
                )
                self.assertEqual(
                    send_request(port, "/generate", {"prompt": "x", "max_tokens": 0})[0], 400
                )
                c = {"messages": [{"role": "user", "content": "hello"}], "temperature": 0}
                body = send_request(port, "/v1/chat/completions", c)[1]
                self.assertEqual(body["choices"][0]["message"]["content"], "HELLO")
                self.assertEqual(body["usage"]["total_tokens"], 5)
                self.assertEqual(send_request(port, "/v1/models")[1]["data"][0]["id"], "local")
                self.echo.ready = False
                self.assertEqual(send_request(port, "/health")[0], 503)
            finally:
                server.shutdown()
                thread.join(4)
