#!/usr/bin/env python3
"""Error-contract smoke test for the ctypes consumer against tiktoken."""
from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bindings"))

import tiktoken
from ibpe import (
    IbpeError, Library, STATUS_BUSY, STATUS_INVALID_BOUNDARY, STATUS_INVALID_HANDLE,
    STATUS_INVALID_UTF8, STATUS_NEED_SPACE, STATUS_OK, STATUS_STALE_REVISION,
    STATUS_UNSUPPORTED_PROFILE, STATUS_INVALID_TOKEN,
)


def expect_error(status: int, call) -> None:
    try:
        call()
    except IbpeError as error:
        assert error.status == status, (error, status)
        return
    raise AssertionError(f"expected status {status}")


def main() -> int:
    lib = Library()
    enc = tiktoken.get_encoding("cl100k_base")
    full = lambda text: enc.encode_ordinary(text)

    for profile in ("cl100k_base", "o200k_base"):
        ref = tiktoken.get_encoding(profile)
        with lib.open(profile, "one two") as doc:
            doc.edit(0, 0, " three")
            doc.compact()
            assert doc.snapshot().tolist() == ref.encode_ordinary("one two three")
            assert lib.decode_bytes(profile, doc.snapshot()) == b"one two three"
            assert lib.decode_bytes(profile, [94]) == bytes([161])
            assert lib.decode_bytes(profile, []) == b""
            assert lib.decode_bytes(profile, [ref.eot_token]) == b"<|endoftext|>"
            expect_error(STATUS_INVALID_TOKEN, lambda: lib.decode_bytes(profile, [2**32 - 1]))

    s = lib.open("cl100k_base", "Hello, world! caf\u00e9")
    ids = lambda session: list(session.snapshot())
    old = ids(s)
    assert old == full("Hello, world! caf\u00e9")

    # One byte of a two-byte scalar is not a boundary; nothing may change.
    expect_error(STATUS_INVALID_BOUNDARY, lambda: s.edit(0, 1, ""))
    expect_error(STATUS_INVALID_BOUNDARY, lambda: s.edit(0, 10_000, ""))
    assert ids(s) == old and s.current_revision() == 0

    revision, keep, replacement = s.edit(0, 0, " 12345")
    rebuilt = old[:keep] + list(replacement)
    assert revision == 1 and rebuilt == full("Hello, world! caf\u00e9 12345") == ids(s)
    expect_error(STATUS_STALE_REVISION, lambda: s.edit(0, 0, "x"))
    expect_error(STATUS_INVALID_UTF8, lambda: s.edit(1, 0, b"\xff"))
    assert ids(s) == rebuilt and s.current_revision() == 1

    # A replacement buffer that is too small reports the size and changes nothing.
    empty = (ctypes.c_uint32 * 1)()
    status, _, _, needed = lib.raw_edit(s.handle, 1, 0, b" def ghi jkl", empty, 0)
    assert status == STATUS_NEED_SPACE and needed > 1
    status, _, _, again = lib.raw_edit(s.handle, 1, 0, b" def ghi jkl", empty, 1)
    assert status == STATUS_NEED_SPACE and again == needed
    assert ids(s) == rebuilt and s.current_revision() == 1
    status, _, count = lib.raw_snapshot(s.handle, 0)
    assert status == STATUS_NEED_SPACE and count == len(rebuilt)

    # Double close, stale handles and wrong handle types.
    handle = s.handle
    s.close()
    assert lib.raw_close(handle) == STATUS_INVALID_HANDLE
    assert lib.raw_revision(handle)[0] == STATUS_INVALID_HANDLE
    assert lib.raw_snapshot(handle, 0)[0] == STATUS_INVALID_HANDLE
    assert lib.raw_edit(handle, 1, 0, b"x", empty, 1)[0] == STATUS_INVALID_HANDLE
    assert lib.raw_close(0) == STATUS_INVALID_HANDLE
    engine = lib.engine()
    assert lib.raw_close(engine) == STATUS_INVALID_HANDLE
    live = lib.open("cl100k_base", "x")
    assert lib.raw_open(live.handle, b"x", 1)[0] == STATUS_INVALID_HANDLE
    assert lib.raw_engine_free(live.handle) == STATUS_INVALID_HANDLE
    assert ids(live) == full("x")

    assert lib.raw_engine_new(b"unknown")[0] == STATUS_UNSUPPORTED_PROFILE
    assert lib.raw_open(engine, b"\xff", 8)[0] == STATUS_INVALID_UTF8
    assert lib.raw_open(engine, b"a b c d", 0)[0] == STATUS_NEED_SPACE

    # Empty sessions, and sessions that outlive their engine.
    with lib.open("cl100k_base", "") as empty_session:
        assert ids(empty_session) == []
        empty_session.edit(0, 0, "after")
        assert ids(empty_session) == full("after")
    assert lib.raw_engine_free(engine) == STATUS_OK
    assert lib.raw_engine_free(engine) == STATUS_INVALID_HANDLE
    assert lib.raw_open(engine, b"x", 1)[0] == STATUS_INVALID_HANDLE
    live.edit(0, 0, " still works")
    assert ids(live) == full("x still works")
    live.close()

    # A trap (NULL with a non-zero length) must surface as a trap, not as OK.
    probe = (
        "import ctypes, sys; sys.path.insert(0, sys.argv[1]); from ibpe import Library\n"
        "lib = Library(); out = (ctypes.c_uint64 * 1)()\n"
        "lib._lib.ibpe_engine_new(None, 5, out, 1)\n"
        "try:\n    lib._trap_check()\n"
        "except RuntimeError as e:\n    print('trapped', e)\n    lib.open('cl100k_base', 'ok').close(); sys.exit(0)\n"
        "sys.exit(1)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe, str(Path(__file__).resolve().parent.parent / "bindings")],
        capture_output=True, text=True,
    )
    assert result.returncode == 0 and "trapped" in result.stdout, (result.returncode, result.stdout, result.stderr)

    print(f"ctypes smoke: ok (abi {lib.abi_version()}; trap surfaced: {result.stdout.strip().splitlines()[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
