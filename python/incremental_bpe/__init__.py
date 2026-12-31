"""Revisioned suffix edits and ordinary BPE encoding over UTF-8 text."""
from __future__ import annotations

import re
import time
from array import array
from bisect import bisect_right
from collections.abc import Iterable
from importlib.util import find_spec
from threading import Lock, RLock

_PORTABLE = find_spec(__name__ + "._portable") is not None
if _PORTABLE:
    class BloodTrapError(RuntimeError):
        """Reserved for native runtime errors."""
else:
    from . import _native
    BloodTrapError = _native.BloodTrapError

__all__ = ["Engine", "Session", "IbpeError", "BloodTrapError"]

ABI_VERSION = 3

OK = 0
NEED_SPACE = 1
UNSUPPORTED_PROFILE = 2
INVALID_UTF8 = 3
INVALID_HANDLE = 4
STALE_REVISION = 5
INVALID_BOUNDARY = 6
INTERNAL = 7
BUSY = 8
LIMIT = 9
INVALID_TOKEN = 10

_NAMES = {
    OK: "ok", NEED_SPACE: "need_space", UNSUPPORTED_PROFILE: "unsupported_profile",
    INVALID_UTF8: "invalid_utf8", INVALID_HANDLE: "invalid_handle",
    STALE_REVISION: "stale_revision", INVALID_BOUNDARY: "invalid_boundary",
    INTERNAL: "internal", BUSY: "busy", LIMIT: "limit", INVALID_TOKEN: "invalid_token",
}

class IbpeError(Exception):
    def __init__(self, status: int):
        self.status = status
        super().__init__(f"IbpeError({status}: {_NAMES.get(status, 'unknown')})")


def _zeros(count: int) -> array:
    return array("I", [0]) * count


_SPECIAL = {
    "cl100k_base": {"<|endoftext|>": 100257, "<|fim_prefix|>": 100258,
                    "<|fim_middle|>": 100259, "<|fim_suffix|>": 100260,
                    "<|endofprompt|>": 100276},
    "o200k_base": {"<|endoftext|>": 199999, "<|endofprompt|>": 200018},
}


def _check_text(text):
    if not isinstance(text, (str, bytes)):
        raise TypeError("expected str or UTF-8 bytes")


def _unicode(text: str | bytes) -> str:
    _check_text(text)
    if isinstance(text, str):
        return text
    try:
        return text.decode("utf-8")
    except UnicodeDecodeError as e:
        raise IbpeError(INVALID_UTF8) from e


def _validate_edit(revision, remove):
    if type(revision) is not int or type(remove) is not int:
        raise TypeError("revision and remove_bytes must be integers")
    if not 0 <= revision < 2**64:
        raise IbpeError(STALE_REVISION)
    if not 0 <= remove < 2**64:
        raise IbpeError(INVALID_BOUNDARY)


# Split after an ASCII letter before an ASCII nonletter. The leading
# fragment stays with Blood, which knows the previous document boundary.
_BULK_CUT = re.compile(rb"[a-zA-Z](?=[^a-zA-Z\x80-\xff])")
_CL100K_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"


def _bulk_encoder(path):
    import hashlib
    from importlib.metadata import version
    from pathlib import Path

    if not hasattr(_native, "edit_bulk"):
        raise RuntimeError("reinstall a native wheel with bulk edit support")
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != _CL100K_SHA256:
        raise ValueError("bulk_vocab must be the pinned cl100k_base.tiktoken file")
    import gigatoken
    if version("gigatoken") != "0.11.0":
        raise RuntimeError("bulk edits require gigatoken==0.11.0")
    encode = gigatoken.Tokenizer.from_tiktoken(
        str(path), pretokenizer="cl100k", special_tokens={}).encode
    # GigaToken 0.11.0 takes an exclusive borrow during encode. Sessions
    # have separate locks, so protect this shared encoder at engine scope.
    lock = Lock()

    def encode_bulk(data):
        with lock:
            return encode(data)

    return encode_bulk


class _Codec:
    """A strong local reference keeps the engine live across overlapping calls."""

    def __init__(self, profile, backend, allowed, max_bytes, incremental):
        self.limit = max_bytes
        self.incremental = incremental
        self.handle = None
        if profile not in _SPECIAL:
            raise IbpeError(UNSUPPORTED_PROFILE)
        if allowed == "all":
            allowed = _SPECIAL[profile]
        elif isinstance(allowed, str):
            raise ValueError("pass a collection of marker strings or 'all'")
        self.allowed = frozenset(allowed)
        if self.allowed.difference(_SPECIAL[profile]):
            raise ValueError("unknown special token for this profile")
        self.markers = _SPECIAL[profile]
        self.pattern = re.compile("|".join(map(re.escape, sorted(self.allowed)))) if self.allowed else None
        self.bulk = None
        self.reference = None
        if backend == "tiktoken":
            if _PORTABLE:
                from ._portable import load
                self.reference = load(profile)
            else:
                import tiktoken
                self.reference = tiktoken.get_encoding(profile)
        elif backend == "blood" and not _PORTABLE:
            if _native.abi_version() != ABI_VERSION or not hasattr(_native, "compact"):
                raise RuntimeError("native library mismatch, reinstall the complete wheel")
            meta = array("Q", [0])
            status = _native.engine_new(profile, meta)
            if status != OK:
                raise IbpeError(status)
            self.handle = meta[0]
        else:
            raise ValueError("unsupported backend for this build")

    def __del__(self):
        if getattr(self, "handle", None) is not None:
            status = _native.engine_free(self.handle)
            if status != OK:
                raise IbpeError(status)

    def check_size(self, text):
        _check_text(text)
        if self.limit is None:
            return 0
        size = len(text.encode()) if isinstance(text, str) else len(text)
        if size > self.limit:
            raise IbpeError(LIMIT)
        return size

    def start(self, text):
        size = self.check_size(text)
        meta = array("Q", [0, 0])
        ids = _zeros(len(text))
        while True:
            status = _native.open(self.handle, text, ids, meta)
            if status == BUSY:
                time.sleep(0)
            elif status == NEED_SPACE:
                ids = _zeros(meta[1])
            elif status != OK:
                raise IbpeError(status)
            else:
                return Session(meta[0], meta[1], self.limit, size, self.bulk), ids

    def ordinary(self, text):
        if self.reference is not None:
            value = _unicode(text)
            value.encode()  # reject unpaired surrogates before tiktoken can replace them
            return array("I", self.reference.encode_ordinary(value))
        session, ids = self.start(text)
        with session:
            del ids[session.token_count:]
            return ids

    def encode(self, text):
        self.check_size(text)
        if not self.pattern:
            return self.ordinary(text)
        text = _unicode(text)
        ids = array("I")
        pos = 0
        for match in self.pattern.finditer(text):
            if match.start() > pos:
                ids.extend(self.ordinary(text[pos:match.start()]))
            ids.append(self.markers[match.group()])
            pos = match.end()
        if pos < len(text):
            ids.extend(self.ordinary(text[pos:]))
        return ids

    def decode_bytes(self, ids):
        if isinstance(ids, (str, bytes, bytearray)):
            raise TypeError("expected an iterable of integer token IDs")
        try:
            # Always copy so a caller cannot mutate the native input during decode.
            buf = array("I", iter(ids))
            if self.reference is not None:
                return self.reference.decode_bytes(buf.tolist())
        except (OverflowError, KeyError) as e:
            raise IbpeError(INVALID_TOKEN) from e
        data = bytearray(4 * len(buf))
        meta = array("Q", [0])
        while True:
            status = _native.decode(self.handle, buf, data, meta)
            if status == BUSY:
                time.sleep(0)
            elif status == NEED_SPACE:
                data = bytearray(meta[0])
            elif status != OK:
                raise IbpeError(status)
            else:
                return bytes(memoryview(data)[:meta[0]])


class Engine:
    """Share one vocabulary across calls. Special markers are ordinary by default."""

    def __init__(self, profile: str = "cl100k_base", *, backend: str = "auto",
                 allowed_special: Iterable[str] = (), max_bytes: int | None = None,
                 incremental: bool = True, bulk_vocab: str | None = None):
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
            raise ValueError("max_bytes must be a nonnegative integer or None")
        if type(incremental) is not bool:
            raise TypeError("incremental must be a boolean")
        if backend == "auto":
            backend = "tiktoken" if _PORTABLE else "blood"
        self._bulk_vocab = str(bulk_vocab) if bulk_vocab is not None else None
        self._profile = profile
        self._backend = backend
        self._lock = Lock()
        self._codec = _Codec(profile, backend, allowed_special, max_bytes, incremental)
        if bulk_vocab is not None:
            if (backend != "blood" or profile != "cl100k_base"
                    or not incremental or self._codec.allowed):
                raise ValueError("bulk edits require ordinary incremental Blood cl100k_base")
            self._codec.bulk = _bulk_encoder(bulk_vocab)

    @property
    def profile(self) -> str:
        return self._profile

    @property
    def backend(self) -> str:
        return self._backend

    def _acquire(self) -> _Codec:
        with self._lock:
            if self._codec is None:
                raise IbpeError(INVALID_HANDLE)
            return self._codec

    def open(self, text: str | bytes = "", *, isolated: bool = False) -> Session:
        codec = self._acquire()
        if isolated:
            from ._isolated import IsolatedSession
            codec.check_size(text)
            value = _unicode(text)
            value.encode()
            return IsolatedSession(dict(profile=self.profile, backend=self.backend,
                                        allowed_special=sorted(codec.allowed), max_bytes=codec.limit,
                                        incremental=codec.incremental, bulk_vocab=self._bulk_vocab), value)
        if codec.reference is not None or codec.pattern or not codec.incremental:
            return _SegmentSession(codec, text)
        return codec.start(text)[0]

    def encode(self, text: str | bytes) -> array:
        return self._acquire().encode(text)

    def encode_batch(self, texts: Iterable[str | bytes]) -> list[array]:
        if isinstance(texts, (str, bytes)):
            raise TypeError("pass an iterable of prompts")
        codec = self._acquire()
        return [codec.encode(text) for text in texts]

    def count(self, text: str | bytes) -> int:
        return len(self.encode(text))

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        return self._acquire().decode_bytes(ids)

    def decode(self, ids: Iterable[int], errors: str = "replace") -> str:
        return self.decode_bytes(ids).decode("utf-8", errors)

    def close(self) -> None:
        with self._lock:
            if self._codec is None:
                raise IbpeError(INVALID_HANDLE)
            self._codec = None

    def __enter__(self) -> Engine:
        self._acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._codec is not None:
            self.close()


class Session:
    def __init__(self, handle: int, initial_tokens: int = 0, limit=None, size=0, bulk=None):
        self._bulk = bulk
        self._limit = limit
        self._size = size
        self._handle: int | None = handle
        self._revision = 0
        self._known_count = initial_tokens
        # Guard the reused output buffers through the Python-side copy.
        self._lock = RLock()
        self._out = _zeros(256)
        self._meta = array("Q", [0, 0, 0, 0])
        self._snap_meta = array("Q", [0])

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def token_count(self) -> int:
        with self._lock:
            self._require_open()
            return self._known_count

    def __del__(self):
        if getattr(self, "_handle", None) is not None:
            self.close()

    def _require_open(self) -> int:
        if self._handle is None:
            raise IbpeError(INVALID_HANDLE)
        return self._handle

    def edit(self, revision: int, remove_bytes: int, append: str | bytes) -> tuple[int, int, array]:
        """Return (next_revision, keep_ids, replacement_ids)."""
        with self._lock:
            handle = self._require_open()
            _validate_edit(revision, remove_bytes)
            _check_text(append)
            if self._limit is not None:
                if revision != self._revision:
                    raise IbpeError(STALE_REVISION)
                if remove_bytes > self._size:
                    raise IbpeError(INVALID_BOUNDARY)
                size = self._size - remove_bytes + len(_unicode(append).encode())
                if size > self._limit:
                    raise IbpeError(LIMIT)
            # Size the output buffer to the append up front: replacement IDs
            # number at most one per suffix byte, so an append-sized buffer
            # almost always avoids a NEED_SPACE refusal, which would repeat
            # the whole encode. The restart piece before the edit can still
            # overflow it for tiny appends; the retry below handles that.
            if isinstance(append, str):
                append = append.encode()
            hint = len(append)
            if hint > len(self._out):
                self._out = _zeros(hint)
            meta = self._meta
            encoded = None
            if self._bulk is not None and hint >= 512:
                match = _BULK_CUT.search(append, 0, 128)
                if match is not None:
                    cut = match.end()
                    encoded = self._bulk(append[cut:])
            while True:
                if encoded is None:
                    status = _native.edit(handle, revision, remove_bytes, append, self._out, meta)
                else:
                    status = _native.edit_bulk(handle, revision, remove_bytes, append, cut,
                                               encoded, self._out, meta)
                if status != NEED_SPACE:
                    break
                # The refused edit changed nothing; grow the buffer and repeat it.
                self._out = _zeros(max(meta[2], 2 * len(self._out)))
            if status != OK:
                raise IbpeError(status)
            next_rev = meta[0]
            count = meta[2]
            if self._limit is not None:
                self._size = size
            self._revision = next_rev
            self._known_count = meta[3]
            tail = self._out[:count]
            if len(self._out) > 65536 and self._known_count < len(self._out) // 8:
                self._out = _zeros(256)
            return next_rev, meta[1], tail

    def compact(self) -> None:
        """Release spare session capacity without changing revision or IDs."""
        with self._lock:
            status = _native.compact(self._require_open())
            if status != OK:
                raise IbpeError(status)
            self._out = _zeros(256)

    def snapshot_with_revision(self) -> tuple[int, array]:
        """Read the revision and corresponding IDs atomically."""
        with self._lock:
            return self._revision, self.snapshot()

    def snapshot(self) -> array:
        with self._lock:
            handle = self._require_open()
            meta = self._snap_meta
            ids = _zeros(self._known_count)
            while True:
                status = _native.snapshot(handle, ids, meta)
                if status == OK:
                    count = meta[0]
                    self._known_count = count
                    return ids[:count] if count < len(ids) else ids
                if status != NEED_SPACE:
                    raise IbpeError(status)
                ids = _zeros(meta[0])

    def close(self) -> None:
        with self._lock:
            handle = self._require_open()
            status = _native.close(handle)
            if status != OK:
                raise IbpeError(status)
            self._handle = None
            self._bulk = None
            self._out = array('I')

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._handle is not None:
            self.close()


# Neither vocabulary can merge across a single space between ASCII
# alphanumerics. The space starts the next piece. A newline following an
# ASCII alphanumeric also starts a new piece. No recognized marker contains
# these separators. Keep the byte following the cut when reusing a prefix.
_FENCE = re.compile(rb"(?<=[A-Za-z0-9])(?: (?=[A-Za-z0-9])|\n)")
_BLOCK = 512


class _SegmentSession(Session):
    """Store sparse byte/ID checkpoints for portable and marker-aware edits."""

    def __init__(self, codec, text):
        self._lock = RLock()
        self._revision = 0
        self._codec = codec
        codec.check_size(text)
        self._text = bytearray(_unicode(text), "utf-8")
        self._ids, cuts = self._encode_suffix(self._text, 0, 0)
        self._cuts = [(0, 0), *cuts]
        self._known_count = len(self._ids)
        self._handle = id(self)

    def _encode_suffix(self, data, offset, first):
        ids = array("I")
        cuts = []
        pos = 0
        if self._codec.incremental:
            while pos + _BLOCK < len(data):
                match = _FENCE.search(data, pos + _BLOCK)
                if not match:
                    break
                end = match.start()
                ids.extend(self._codec.encode(data[pos:end].decode()))
                cuts.append((offset + end, first + len(ids)))
                pos = end
        if pos < len(data):
            ids.extend(self._codec.encode(data[pos:].decode()))
        return ids, cuts

    def edit(self, revision: int, remove_bytes: int, append: str | bytes) -> tuple[int, int, array]:
        with self._lock:
            self._require_open()
            _validate_edit(revision, remove_bytes)
            tail = _unicode(append).encode()
            if revision != self._revision:
                raise IbpeError(STALE_REVISION)
            cut = len(self._text) - remove_bytes
            if cut < 0 or (remove_bytes and self._text[cut] & 0xC0 == 0x80):
                raise IbpeError(INVALID_BOUNDARY)
            if self._codec.limit is not None and cut + len(tail) > self._codec.limit:
                raise IbpeError(LIMIT)

            # Both guard bytes must survive rollback. Stage all encoding
            # before committing any part of a possibly rejected operation.
            n = max(1, bisect_right(self._cuts, cut - 2, key=lambda c: c[0]))
            offset, first = self._cuts[n - 1]
            new, cuts = self._encode_suffix(self._text[offset:cut] + tail, offset, first)
            keep = first
            for token in new:
                if keep >= self._known_count or self._ids[keep] != token:
                    break
                keep += 1
            patch = new[keep - first:]
            self._text[cut:] = tail
            self._ids[keep:] = patch
            self._cuts[n:] = cuts
            self._known_count = len(self._ids)
            self._revision += 1
            return self._revision, keep, patch

    def compact(self) -> None:
        with self._lock:
            self._require_open()
            self._text = self._text.copy()
            self._ids = self._ids[:]
            self._cuts = self._cuts.copy()

    def snapshot(self) -> array:
        with self._lock:
            self._require_open()
            return self._ids[:]

    def close(self) -> None:
        with self._lock:
            self._require_open()
            self._handle = self._codec = None
            self._text.clear()
            self._ids = array("I")
            self._cuts.clear()
