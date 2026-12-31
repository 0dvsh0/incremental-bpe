"""One private subprocess per session. Only anonymous pipes carry the document."""
from array import array
from base64 import b64decode, b64encode
import json
import subprocess
import sys
from threading import RLock

from . import Engine, IbpeError, Session, _unicode, _validate_edit


def _dispatch(s, request):
    op, *args = request
    if op == "edit":
        rev, keep, ids = s.edit(*args)
    elif op == "snapshot":
        rev, keep, ids = s.revision, 0, s.snapshot()
    elif op == "compact":
        s.compact()
        return [0]
    else:
        raise ValueError("unknown operation")
    return [0, rev, keep, s.token_count, b64encode(ids).decode("ascii")]


def _worker():
    stream = sys.stdin.buffer
    try:
        config, text = json.loads(stream.readline())
        with Engine(**config) as engine, engine.open(text) as s:
            print(json.dumps([0, s.token_count]), flush=True)
            for line in stream:
                try:
                    result = _dispatch(s, json.loads(line))
                except IbpeError as error:
                    result = [error.status]
                print(json.dumps(result), flush=True)
    except IbpeError as error:
        print(json.dumps([error.status]), flush=True)


class IsolatedSession(Session):
    """Close joins the worker. A lost pipe invalidates the session."""

    def __init__(self, config, text):
        self._lock = RLock()
        self._revision = 0
        self._handle = None
        self._child = subprocess.Popen(
            [sys.executable, "-I", "-m", "incremental_bpe._isolated"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._handle = self._child.pid
        try:
            self._known_count, = self._call([config, text])
        except BaseException:
            self._stop()
            raise

    def _stop(self):
        self._handle = None
        child = self._child
        try:
            child.stdin.close()
        except OSError:
            # A terminated worker can report EINVAL on a buffered pipe flush
            # on Windows. Always close the read end and reap the child.
            pass
        child.stdout.close()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()

    def _call(self, request):
        self._require_open()
        try:
            self._child.stdin.write(json.dumps(request).encode() + b"\n")
            self._child.stdin.flush()
            line = self._child.stdout.readline()
            if not line:
                raise BrokenPipeError("worker exited")
            status, *result = json.loads(line)
        except (ValueError, OSError) as exc:
            self._stop()
            raise RuntimeError("worker unavailable, restore from the authoritative text") from exc
        if status:
            raise IbpeError(status)
        return result

    def _transfer(self, request):
        rev, keep, count, data = self._call(request)
        ids = array("I", b64decode(data, validate=True))
        if keep + len(ids) != count:
            self._stop()
            raise RuntimeError("inconsistent worker response")
        self._revision, self._known_count = rev, count
        return rev, keep, ids

    def edit(self, revision: int, remove_bytes: int, append: str | bytes) -> tuple[int, int, array]:
        with self._lock:
            self._require_open()
            _validate_edit(revision, remove_bytes)
            text = _unicode(append)
            text.encode()
            return self._transfer(["edit", revision, remove_bytes, text])

    def snapshot(self) -> array:
        with self._lock:
            return self._transfer(["snapshot"])[2]

    def compact(self) -> None:
        with self._lock:
            self._call(["compact"])

    def close(self) -> None:
        with self._lock:
            self._require_open()
            self._stop()


if __name__ == "__main__":
    _worker()
