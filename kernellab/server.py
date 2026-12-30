"""Loopback-only inference with a foreground drift check and no prompt logging."""

import json
import time
import uuid
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from threading import BoundedSemaphore, Thread

from .dispatch import Dispatch

from .deployment import Runtime
from .spec import Call, LabError, parse_json


def chat_call(obj):
    allowed = {"model", "messages", "temperature", "max_tokens", "stream", "n"}
    if not isinstance(obj, dict) or set(obj) - allowed or obj.get("model", "local") != "local":
        raise LabError("Use model local and the documented chat fields")
    if (
        obj.get("temperature", 0) != 0
        or obj.get("stream", False) is not False
        or obj.get("n", 1) != 1
    ):
        raise LabError("Only greedy, non-streaming generation with one completion is supported")
    messages = obj.get("messages")
    if not (
        isinstance(messages, list)
        and len(messages) == 1
        and isinstance(messages[0], dict)
        and set(messages[0]) == {"role", "content"}
        and messages[0]["role"] == "user"
    ):
        raise LabError("Send exactly one user message")
    return Call((messages[0]["content"],), obj.get("max_tokens", 32))


def chat_response(completion):
    a = completion.answers[0]
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "local",
        "system_fingerprint": completion.release,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": a.text},
                "finish_reason": a.finish,
            }
        ],
        "usage": {
            "prompt_tokens": a.prompt_tokens,
            "completion_tokens": len(a.token_ids),
            "total_tokens": a.prompt_tokens + len(a.token_ids),
        },
    }


def _resource(runtime, path):
    runtime.refresh()
    release = runtime.release
    if path == "/":
        from .report import html

        return html(
            runtime.reg, live=True, shadow=runtime.shadow, quarantined=runtime.quarantined
        )
    if path == "/v1/models":
        return {
            "object": "list",
            "data": [{"id": "local", "object": "model", "owned_by": "local"}],
        }
    return {
        "status": "ready",
        "release": release["id"],
        "plan": runtime.active_plan.name,
        "shadow": runtime.shadow,
        "quarantined": runtime.quarantined,
    }


class LocalServer(HTTPServer):
    def __init__(self, port, runtime, *, poll=5.0, log=print):
        self.runtime = runtime
        self.poll = poll
        self.last_check = time.monotonic()
        self.log = log
        self.last_failure = None
        super().__init__(("127.0.0.1", port), Handler)

    def handle_item(self, item):
        return (
            _resource(self.runtime, item) if isinstance(item, str) else self.runtime.infer(item)
        )

    def service_actions(self):
        self.poll_inputs()

    def poll_inputs(self):
        if time.monotonic() - self.last_check >= self.poll:
            self.last_check = time.monotonic()
            try:
                if self.runtime.refresh():
                    self.log("Loaded the current deployment")
                self.last_failure = None
            except Exception as exc:
                # Keep polling for a corrected model, file or release. Serving always
                # calls refresh again, so an old release cannot bypass this failure.
                if type(exc) is not self.last_failure:
                    self.log(f"Deployment unavailable ({type(exc).__name__})")
                self.last_failure = type(exc)


class CoalescingServer(ThreadingMixIn, LocalServer):
    """Accept local HTTP traffic concurrently. Run the GPU on its owning thread."""

    daemon_threads = True
    request_queue_size = 64

    def __init__(self, port, runtime, *, window_ms, poll=5, log=print):
        self.dispatch = Dispatch(runtime, _resource, window_ms)
        self._connections = BoundedSemaphore(64)
        super().__init__(port, runtime, poll=poll, log=log)

    def service_actions(self):
        # The listener thread must never call into the GPU runtime.
        pass

    def process_request(self, request, client_address):
        if not self._connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connections.release()

    def handle_item(self, item):
        return self.dispatch.submit(item).result()

    def run(self):
        listener = Thread(
            target=self.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="kernellab-http",
            daemon=True,
        )
        listener.start()
        try:
            while listener.is_alive():
                self.dispatch.step(timeout=min(0.25, self.poll))
                self.poll_inputs()
        finally:
            self.dispatch.close()
            self.shutdown()
            listener.join()


class Handler(BaseHTTPRequestHandler):
    server_version = "KernelLab"
    sys_version = ""
    timeout = 5

    def log_message(self, *args):
        pass

    def _send(self, code, obj, *, html=False):
        data = obj.encode() if html else json.dumps(obj, allow_nan=False).encode()
        self.send_response(code)
        self.send_header(
            "Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8"
        )
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def _reject(self, code, message):
        self._send(code, {"error": {"message": message}})

    def _local(self):
        hosts = {f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")}
        if self.headers.get("Host") not in hosts or self.headers.get("Origin") not in (
            None,
            "http://" + self.headers.get("Host", ""),
        ):
            self._reject(403, "Loopback clients only")
            return False
        return True

    def do_GET(self):
        if not self._local():
            return
        if self.path not in ("/health", "/v1/models", "/"):
            return self._reject(404, "Unknown resource")
        try:
            self._send(200, self.server.handle_item(self.path), html=self.path == "/")
        except Exception:
            self._reject(503, "No current validated release is available")

    def do_POST(self):
        if not self._local():
            return
        chat = self.path == "/v1/chat/completions"
        if not chat and self.path != "/generate":
            return self._reject(404, "Unknown resource")
        if self.headers.get_content_type() != "application/json":
            return self._reject(415, "Use application/json")
        try:
            if (
                self.headers.get("Transfer-Encoding")
                or len(self.headers.get_all("Content-Length", [])) != 1
            ):
                raise ValueError()
            length = int(self.headers["Content-Length"])
            if not 0 < length <= 4_000_000:
                return self._reject(413, "Invalid request size")
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError()
            obj = parse_json(data)
            call = chat_call(obj) if chat else Call.parse(obj, live=True)
        except LabError as exc:
            return self._reject(400, str(exc))
        except (ValueError, RecursionError, TimeoutError):
            return self._reject(400, "Malformed JSON request")
        try:
            completion = self.server.handle_item(call)
            self._send(200, chat_response(completion) if chat else asdict(completion))
        except Exception:
            self._reject(
                503, "Inference unavailable. Check the model context and deployment status."
            )


def serve(state, port=8765, *, poll=5.0, log=print, shadow=False, batch_window_ms=None):
    if not 0 <= port <= 65535 or not 0.1 <= poll <= 86400:
        raise LabError("Check the local port and drift poll interval")
    if batch_window_ms is not None and not 0 <= batch_window_ms <= 1000:
        raise LabError("Batch window must be between 0 and 1000 ms")
    with Runtime(state, log=log, shadow=shadow, prepare=True) as runtime:
        if batch_window_ms is not None:
            server = CoalescingServer(
                port, runtime, window_ms=batch_window_ms, poll=poll, log=log
            )
        else:
            server = LocalServer(port, runtime, poll=poll, log=log)
        with server:
            log(f"Serving http://127.0.0.1:{server.server_port} · Ctrl-C to stop")
            if batch_window_ms is not None:
                server.run()
            else:
                server.serve_forever(poll_interval=min(0.5, poll))
