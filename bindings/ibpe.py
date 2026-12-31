"""ctypes consumer for version 3 of the incremental BPE C ABI.

The library is loaded from IBPE_LIBRARY or ``dist/libibpe.so`` beside the
project root. Every call checks Blood's per-thread trap code so an unexpected
trap is never mistaken for a valid status.

The library keeps the authoritative token IDs. A caller that wants a local
copy applies each patch as ``del ids[keep_ids:]; ids.extend(replacement)``.
IDs come back as ``array("I")``.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from array import array
from threading import Lock
from pathlib import Path

ABI_VERSION = 3

STATUS_OK = 0
STATUS_NEED_SPACE = 1
STATUS_UNSUPPORTED_PROFILE = 2
STATUS_INVALID_UTF8 = 3
STATUS_INVALID_HANDLE = 4
STATUS_STALE_REVISION = 5
STATUS_INVALID_BOUNDARY = 6
STATUS_INTERNAL = 7
STATUS_BUSY = 8
STATUS_LIMIT = 9
STATUS_INVALID_TOKEN = 10

STATUS_NAMES = {
    STATUS_OK: "ok",
    STATUS_NEED_SPACE: "need_space",
    STATUS_UNSUPPORTED_PROFILE: "unsupported_profile",
    STATUS_INVALID_UTF8: "invalid_utf8",
    STATUS_INVALID_HANDLE: "invalid_handle",
    STATUS_STALE_REVISION: "stale_revision",
    STATUS_INVALID_BOUNDARY: "invalid_boundary",
    STATUS_INTERNAL: "internal",
    STATUS_BUSY: "busy",
    STATUS_LIMIT: "limit",
    STATUS_INVALID_TOKEN: "invalid_token",
}


class IbpeError(Exception):
    def __init__(self, status: int):
        self.status = status
        super().__init__(f"IbpeError({status}: {STATUS_NAMES.get(status, 'unknown')})")


def default_library_path() -> Path:
    env = os.environ.get("IBPE_LIBRARY")
    if env:
        return Path(env)
    lib = "ibpe.dll" if sys.platform == "win32" else "libibpe.dylib" if sys.platform == "darwin" else "libibpe.so"
    return Path(__file__).resolve().parent.parent / "dist" / lib


def _bytes_arg(data: bytes):
    # A c_char_p view of the bytes object; no copy. (NULL, 0) means empty.
    if not data:
        return None, 0
    return ctypes.cast(ctypes.c_char_p(data), ctypes.POINTER(ctypes.c_uint8)), len(data)


class Library:
    def __init__(self, path: str | os.PathLike[str] | None = None):
        self.path = Path(path) if path is not None else default_library_path()
        lib = ctypes.CDLL(str(self.path))
        self._lib = lib
        self._engines: dict[bytes, int] = {}
        self._lock = Lock()

        u8p = ctypes.POINTER(ctypes.c_uint8)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        u64 = ctypes.c_uint64
        size_t = ctypes.c_size_t

        signatures = {
            "ibpe_abi_version": [],
            "ibpe_engine_new": [u8p, size_t, u64p, size_t],
            "ibpe_engine_free": [u64],
            "ibpe_open": [u64, u8p, size_t, u32p, size_t, u64p, size_t],
            "ibpe_snapshot": [u64, u32p, size_t, u64p, size_t],
            "ibpe_revision": [u64, u64p, size_t],
            "ibpe_edit": [u64, u64, u64, u8p, size_t, u32p, size_t, u64p, size_t],
            "ibpe_close": [u64],
            "ibpe_compact": [u64],
            "ibpe_decode": [u64, u32p, size_t, u8p, size_t, u64p, size_t],
        }
        for name, argtypes in signatures.items():
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_uint32
        lib.blood_last_trap_code.argtypes = []
        lib.blood_last_trap_code.restype = ctypes.c_int32
        lib.blood_last_trap_msg.argtypes = []
        lib.blood_last_trap_msg.restype = ctypes.c_char_p

        version = lib.ibpe_abi_version()
        self._trap_check()
        if version != ABI_VERSION:
            raise RuntimeError(f"{self.path} has ABI {version}, expected {ABI_VERSION}")

    def _trap_check(self) -> None:
        code = self._lib.blood_last_trap_code()
        if code != 0:
            msg = self._lib.blood_last_trap_msg()
            raise RuntimeError(f"Blood trap {code}: {msg.decode('utf-8', 'replace') if msg else ''}")

    def abi_version(self) -> int:
        version = self._lib.ibpe_abi_version()
        self._trap_check()
        return int(version)

    def raw_engine_new(self, profile: bytes) -> tuple[int, int]:
        meta = (ctypes.c_uint64 * 1)()
        p_ptr, p_len = _bytes_arg(profile)
        status = self._lib.ibpe_engine_new(p_ptr, p_len, meta, 1)
        self._trap_check()
        return status, meta[0]

    def raw_engine_free(self, engine: int) -> int:
        status = self._lib.ibpe_engine_free(engine)
        self._trap_check()
        return status

    def engine(self, profile: str | bytes = "cl100k_base") -> int:
        with self._lock:
            key = profile.encode() if isinstance(profile, str) else bytes(profile)
            if key not in self._engines:
                status, handle = self.raw_engine_new(key)
                if status != STATUS_OK:
                    raise IbpeError(status)
                self._engines[key] = handle
            return self._engines[key]

    def raw_open(self, engine: int, text: bytes, capacity: int):
        """Return (status, handle, ids_or_None, token_count)."""
        t_ptr, t_len = _bytes_arg(text)
        ids = (ctypes.c_uint32 * capacity)() if capacity else None
        meta = (ctypes.c_uint64 * 2)()
        status = self._lib.ibpe_open(engine, t_ptr, t_len, ids, capacity, meta, 2)
        self._trap_check()
        if status == STATUS_OK:
            return status, meta[0], ids, meta[1]
        return status, 0, None, meta[1]

    def decode_bytes(self, profile: str, ids) -> bytes:
        handle = self.engine(profile)
        try:
            buf = array("I", iter(ids))
        except OverflowError as exc:
            raise IbpeError(STATUS_INVALID_TOKEN) from exc
        tokens = (ctypes.c_uint32 * len(buf)).from_buffer(buf)
        meta = (ctypes.c_uint64 * 1)()
        data = (ctypes.c_uint8 * (4 * len(buf)))()
        while True:
            status = self._lib.ibpe_decode(handle, tokens, len(buf), data, len(data), meta, 1)
            self._trap_check()
            if status == STATUS_BUSY:
                time.sleep(0)
            elif status == STATUS_NEED_SPACE:
                data = (ctypes.c_uint8 * meta[0])()
            elif status != STATUS_OK:
                raise IbpeError(status)
            else:
                return bytes(memoryview(data)[:meta[0]])

    def raw_snapshot(self, handle: int, capacity: int):
        """Return (status, ids_or_None, token_count)."""
        ids = (ctypes.c_uint32 * capacity)() if capacity else None
        meta = (ctypes.c_uint64 * 1)()
        status = self._lib.ibpe_snapshot(handle, ids, capacity, meta, 1)
        self._trap_check()
        if status == STATUS_OK:
            out = array("I")
            if meta[0]:
                out.frombytes(memoryview(ids).cast("B")[: 4 * meta[0]])
            return status, out, meta[0]
        return status, None, meta[0]

    def raw_revision(self, handle: int) -> tuple[int, int]:
        meta = (ctypes.c_uint64 * 1)()
        status = self._lib.ibpe_revision(handle, meta, 1)
        self._trap_check()
        return status, meta[0]

    def raw_edit(self, handle: int, revision: int, remove_bytes: int, append: bytes, out, capacity: int, meta=None):
        """Return (status, revision, keep_ids, replacement_count)."""
        a_ptr, a_len = _bytes_arg(append)
        if meta is None:
            meta = (ctypes.c_uint64 * 4)()
        status = self._lib.ibpe_edit(
            handle, revision, remove_bytes, a_ptr, a_len, out, capacity, meta, 4,
        )
        self._trap_check()
        return status, meta[0], meta[1], meta[2]

    def raw_close(self, handle: int) -> int:
        status = self._lib.ibpe_close(handle)
        self._trap_check()
        return status

    def open(self, profile: str | bytes, text: str | bytes) -> "Session":
        engine = self.engine(profile)
        text_b = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        while True:
            status, handle, _, count = self.raw_open(engine, text_b, len(text_b))
            if status != STATUS_BUSY:
                break
            time.sleep(0)
        if status != STATUS_OK:
            raise IbpeError(status)
        return Session(self, handle, count)

    def close(self) -> None:
        with self._lock:
            for handle in self._engines.values():
                self.raw_engine_free(handle)
            self._engines.clear()


class Session:
    def __init__(self, library: Library, handle: int, initial_tokens: int = 0):
        self._lib = library
        self._handle = handle
        self.revision = 0
        self._closed = False
        self._lock = Lock()
        self._known_count = initial_tokens
        self._out = (ctypes.c_uint32 * 256)()
        self._meta = (ctypes.c_uint64 * 4)()

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def closed(self) -> bool:
        return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise IbpeError(STATUS_INVALID_HANDLE)

    def snapshot(self) -> array:
        """Materialize every token ID from the library."""
        with self._lock:
            self._require_open()
            status, ids, count = self._lib.raw_snapshot(self._handle, self._known_count)
            while status == STATUS_NEED_SPACE:
                status, ids, count = self._lib.raw_snapshot(self._handle, count)
            if status != STATUS_OK:
                raise IbpeError(status)
            self._known_count = count
            return ids

    def compact(self) -> None:
        with self._lock:
            self._require_open()
            status = self._lib._lib.ibpe_compact(self._handle)
            self._lib._trap_check()
            if status != STATUS_OK:
                raise IbpeError(status)
            self._out = (ctypes.c_uint32 * 256)()

    def current_revision(self) -> int:
        with self._lock:
            self._require_open()
            status, revision = self._lib.raw_revision(self._handle)
            if status != STATUS_OK:
                raise IbpeError(status)
            return revision

    def edit(self, revision: int, remove_bytes: int, append: str | bytes) -> tuple[int, int, array]:
        """Return (next_revision, keep_ids, replacement_ids)."""
        with self._lock:
            self._require_open()
            append_b = append.encode("utf-8") if isinstance(append, str) else bytes(append)
            # Size the output buffer to the append up front: replacement IDs
            # number at most one per suffix byte, so an append-sized buffer
            # almost always avoids a NEED_SPACE refusal, which would repeat
            # the whole encode. The restart piece before the edit can still
            # overflow it for tiny appends; the retry below handles that.
            if len(append_b) > len(self._out):
                self._out = (ctypes.c_uint32 * len(append_b))()
            while True:
                status, next_revision, keep, count = self._lib.raw_edit(
                    self._handle, revision, remove_bytes, append_b, self._out, len(self._out), self._meta,
                )
                if status != STATUS_NEED_SPACE:
                    break
                self._out = (ctypes.c_uint32 * max(count, 2 * len(self._out)))()
            if status != STATUS_OK:
                raise IbpeError(status)
            self.revision = next_revision
            self._known_count = self._meta[3]
            replacement = array("I")
            if count:
                replacement.frombytes(memoryview(self._out).cast("B")[: 4 * count])
            return next_revision, keep, replacement

    def close(self) -> None:
        with self._lock:
            self._require_open()
            status = self._lib.raw_close(self._handle)
            if status != STATUS_OK:
                raise IbpeError(status)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._closed:
            self.close()
        return False
