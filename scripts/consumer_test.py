#!/usr/bin/env python3
"""T4: one long session through the C ABI and the PyBlood wheel, then lifecycle.

Run with an interpreter that has the built wheel and tiktoken installed:

    python scripts/consumer_test.py [workload-session]
"""
from __future__ import annotations

import ctypes
import gc
import sys
import threading
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "scripts"))

import tiktoken

import ibpe
import incremental_bpe
import workload


def rss_kib() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError("VmRSS missing")


def long_session(name: str, enc) -> None:
    trace = workload.load()[name]
    library = ibpe.Library()
    engine = incremental_bpe.Engine()
    through_c = library.open("cl100k_base", trace.init)
    through_pyblood = engine.open(trace.init)
    ids = through_c.snapshot()
    assert ids == through_pyblood.snapshot() and workload.id_hash(ids) == trace.init_digest
    text = bytearray(trace.init)
    tiktoken_checks = 0
    for index, op in enumerate(trace.ops):
        a = through_c.edit(index, op.remove, op.append)
        b = through_pyblood.edit(index, op.remove, op.append)
        assert a == b, f"patch {index} differs between consumers"
        _, keep, replacement = a
        del ids[keep:]
        ids.extend(replacement)
        assert len(ids) == op.tokens and workload.id_hash(ids) == op.digest, f"oracle mismatch at edit {index}"
        del text[len(text) - op.remove:]
        text += op.append
        if (index + 1) % 1000 == 0:
            expected = enc.encode_ordinary(text.decode())
            assert ids.tolist() == expected
            assert ids == through_c.snapshot() == through_pyblood.snapshot()
            tiktoken_checks += 1
    through_c.close()
    through_pyblood.close()
    engine.close()
    library.close()
    print(f"long session {name}: edits={len(trace.ops)} patches identical through C ABI and PyBlood; "
          f"oracle mismatches=0; final_tokens={len(ids)}; direct tiktoken comparisons={tiktoken_checks}")


def lifecycle(enc) -> None:
    engine = incremental_bpe.Engine()
    text = "fn main() {\n    let x = 1234567;\n}\n" * 120  # about 4 KiB
    want = array("I", enc.encode_ordinary(text + "tail"))

    def cycle() -> None:
        session = engine.open(text)
        session.edit(0, 0, "tail")
        session.close()

    for _ in range(1000):
        cycle()
    gc.collect()
    before = rss_kib()
    for _ in range(10_000):
        cycle()
    gc.collect()
    after = rss_kib()
    print(f"open/edit/close x10000 (4 KiB sessions): rss_before={before} KiB rss_after={after} KiB delta={after - before} KiB")
    assert after - before < 4096, "memory retained across open/close"

    # Failure paths must not retain memory either.
    session = engine.open(text)
    for _ in range(1000):
        for call in (lambda: session.edit(5, 0, "x"), lambda: session.edit(0, 10**9, "")):
            try:
                call()
            except incremental_bpe.IbpeError:
                pass
    before = rss_kib()
    for _ in range(10_000):
        try:
            session.edit(5, 0, "x")
        except incremental_bpe.IbpeError as error:
            assert error.status == incremental_bpe.STALE_REVISION
    after = rss_kib()
    print(f"10000 rejected edits: rss delta={after - before} KiB")
    assert after - before < 4096
    session.edit(0, 0, "tail")
    assert session.snapshot() == want
    session.close()
    engine.close()

    # The vocabulary is about 8 MB; a leaked engine would be obvious.
    for _ in range(3):
        incremental_bpe.Engine().close()
    before = rss_kib()
    for _ in range(50):
        other = incremental_bpe.Engine()
        survivor = other.open("kept")
        other.close()
        survivor.edit(0, 0, " after engine close")
        survivor.close()
    after = rss_kib()
    print(f"50 engine new/free cycles with a surviving session: rss delta={after - before} KiB")
    assert after - before < 16384, "vocabulary retained after engine close"


def concurrency(enc) -> None:
    engine = incremental_bpe.Engine()
    failures: list[str] = []

    def independent(worker: int) -> None:
        try:
            text = f"worker {worker}: caf\u00e9 \u4e16\u754c\n"
            session = engine.open(text)
            for step in range(2000):
                append = f" step-{step}  \n" if step % 7 else "it's 12345"
                remove = 4 if step % 11 == 0 and text.isascii() else 0
                text = text[: len(text) - remove] + append
                session.edit(step, remove, append)
                if step % 200 == 0:
                    assert session.snapshot().tolist() == enc.encode_ordinary(text)
            assert session.snapshot().tolist() == enc.encode_ordinary(text)
            session.close()
        except Exception as error:  # surfaced after join
            failures.append(f"{worker}: {error!r}")

    threads = [threading.Thread(target=independent, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures, failures
    print("8 threads, independent sessions, 2000 edits each: all match tiktoken")

    # Racing writers on one session: every edit is applied once or refused.
    # Large appends make each native call long enough to overlap.
    tail = "word " * 20_000
    session = engine.open("shared:")
    session.edit(0, 0, tail)
    tally = {"applied": 0, "busy": 0, "stale": 0}
    lock = threading.Lock()

    def racer() -> None:
        for _ in range(100):
            # Replace the tail with itself: each applied edit leaves the same text.
            status, revision = library.raw_revision(handle)
            if status == incremental_bpe.OK:
                status, _, _, _ = library.raw_edit(
                    handle, revision, len(tail), tail.encode(), out_buffer(), capacity)
            key = {
                incremental_bpe.OK: "applied", incremental_bpe.BUSY: "busy",
                incremental_bpe.STALE_REVISION: "stale",
            }[status]
            with lock:
                tally[key] += 1

    library = ibpe.Library()
    handle = library.open("cl100k_base", "shared:").handle
    assert library.raw_edit(handle, 0, 0, tail.encode(), (ctypes.c_uint32 * 50_000)(), 50_000)[0] == 0
    capacity = 50_000
    local = threading.local()

    def out_buffer():
        if not hasattr(local, "buffer"):
            local.buffer = (ctypes.c_uint32 * capacity)()
        return local.buffer

    threads = [threading.Thread(target=racer) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    want = enc.encode_ordinary("shared:" + tail)
    status, ids, _ = library.raw_snapshot(handle, len(want))
    assert status == 0 and list(ids[: len(want)]) == want
    assert library.raw_revision(handle) == (0, 1 + tally["applied"])
    assert tally["applied"] > 0 and tally["busy"] > 0, tally
    print(f"8 racing writers on one session: {tally}; revision and IDs match the applied edits")
    assert library.raw_close(handle) == 0
    session.close()
    engine.close()
    library.close()


def capacity() -> None:
    engine = incremental_bpe.Engine()
    sessions = []
    limit = 300_000
    status = None
    try:
        for _ in range(limit):
            sessions.append(engine.open("x"))
    except incremental_bpe.IbpeError as error:
        status = error.status
    opened = len(sessions)
    print(f"live sessions opened before refusal: {opened} (limit tried {limit}, refusal status {status})")
    for session in sessions:
        session.close()
    assert opened == 65534 and status == incremental_bpe.LIMIT, (opened, status)
    engine.open("again").close()
    engine.close()


def main() -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    print(f"wheel module: {Path(incremental_bpe.__file__).parent}")
    long_session(sys.argv[1] if len(sys.argv) > 1 else "real_64k", enc)
    lifecycle(enc)
    concurrency(enc)
    capacity()
    print("consumer test: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
