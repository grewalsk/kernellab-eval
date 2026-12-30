"""Private, immutable run records and a single atomic deployment pointer."""

import fcntl
import hashlib
import json
import os
import re
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .spec import LabError, Plan, Settings, digest, parse_json


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sync_dir(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, data):
    """Write on the same volume and publish only a complete, flushed file."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _sync_dir(path.parent)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_json(path, obj):
    atomic(path, (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def _read(path):
    try:
        doc = parse_json(path.read_bytes())
        if not isinstance(doc, dict):
            raise ValueError()
        return doc
    except (OSError, ValueError, RecursionError):
        raise LabError(f"Cannot read {path.name} in the deployment store") from None


def _id(name):
    if not isinstance(name, str) or not re.fullmatch("[a-f0-9]{32}", name):
        raise LabError("Invalid release identifier")
    return name


def _source_name(k):
    return k.source_hash + (".triton" if k.family == "triton" else ".metal")


class Run:
    def __init__(self, root):
        self.id = uuid.uuid4().hex
        self.folder = root / self.id
        self.folder.mkdir(mode=0o700)
        (self.folder / "kernels").mkdir(mode=0o700)

    def emit(self, k, source):
        if hashlib.sha256(source.encode()).hexdigest() != k.source_hash:
            raise LabError("Kernel source digest mismatch")
        atomic(self.folder / "kernels" / _source_name(k), source.encode())

    def report(self, doc):
        write_json(self.folder / "report.json", doc)


class Registry:
    def __init__(self, state=".kernellab"):
        self.root = Path(state).expanduser().absolute()
        self.runs = self.root / "runs"
        self.pointer = self.root / "active.json"

    @contextmanager
    def lock(self):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.runs.mkdir(mode=0o700, exist_ok=True)
        with (self.root / "writer.lock").open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield self
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def begin(self):
        return Run(self.runs)

    def pointers(self):
        if not self.pointer.exists():
            return {"current": None, "previous": None}
        pointer = _read(self.pointer)
        if not isinstance(pointer.get("current"), dict):
            raise LabError("Missing active release")
        return pointer

    def resolve(self, pointer):
        if not isinstance(pointer, dict):
            raise LabError("No validated release is available")
        folder = self.runs / _id(pointer.get("id"))
        doc = _read(folder / "release.json")
        if (
            doc.get("id") != folder.name
            or digest(doc) != pointer.get("digest")
            or doc.get("schema") != 1
            or digest(doc.get("identity")) != doc.get("fingerprint")
        ):
            raise LabError("Release identity mismatch")
        report = _read(folder / "report.json")
        if (
            digest(report) != doc["report_digest"]
            or report.get("status") != "validated"
            or report.get("selected") != doc["plan"]
            or report.get("fingerprint") != doc["fingerprint"]
        ):
            raise LabError("Release does not match its validation report")
        try:
            plan = Plan.read(doc["plan"])
            settings = Settings(**doc["settings"])
        except (TypeError, KeyError, ValueError):
            raise LabError("Malformed inference plan") from None
        if settings.policy() != doc["identity"].get("policy"):
            raise LabError("Serving policy differs from the validated policy")
        for kernel in plan.kernels:
            key = kernel.source_hash
            if not re.fullmatch("[a-f0-9]{64}", key):
                raise LabError("Malformed kernel identifier")
            path = folder / "kernels" / _source_name(kernel)
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != key:
                raise LabError("Selected kernel source was removed or changed")
        return doc

    def active(self):
        return self.resolve(self.pointers()["current"])

    def activate(self, run, doc):
        if doc.get("id") != run.id:
            raise LabError("Invalid candidate release")
        write_json(run.folder / "release.json", doc)
        ref = {"id": run.id, "digest": digest(doc)}
        loaded = self.resolve(ref)
        current = self.pointers()["current"]
        write_json(self.pointer, {"current": ref, "previous": current, "updated": utc()})
        return loaded

    def undo(self, check):
        with self.lock():
            pointers = self.pointers()
            previous = pointers.get("previous")
            before = self.resolve(previous)
            check(before)
            write_json(
                self.pointer,
                {"current": previous, "previous": pointers["current"], "updated": utc()},
            )
            return before
