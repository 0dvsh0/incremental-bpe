#!/usr/bin/env python3
"""Generate the held-out benchmark workload (separate seed from T3 campaign).

Binary format (little-endian), consumed by bench_runner.blood and
scripts/bench_python.py:

    "IBWK" u32 version=2 u32 session_count
    per session:
        u16 name_len, name bytes
        u32 init_len, init bytes
        u32 init_token_count, u64 init_id_hash
        u32 max_text_bytes
        u32 op_count
        per op: u64 remove_bytes, u32 append_len, append bytes,
                u32 token_count, u64 id_hash   (state after the op)

id_hash is sum((id + 1) * P**i) mod 2**64 with P = 0x100000001b3.

Oracle: tiktoken cl100k_base.encode_ordinary for every state of the small
sessions. tiktoken takes ~80 ms per 1 MiB and >1 s per 64 KiB unbroken word,
so large and pathological sessions use GigaToken for each state and compare it
with tiktoken every TIKTOKEN_EVERY states and at the end. Any disagreement
aborts generation.

Sessions "real_*" replay source text of the local CPython standard library
(PSF License) as a typing stream. Run from the project root on Linux:

    python scripts/generate_workload.py /path/to/cl100k_base.tiktoken
"""

from __future__ import annotations

import hashlib
import json
import platform
import random
import string
import struct
import sys
import sysconfig
from pathlib import Path

import gigatoken
import numpy as np
import tiktoken

ENC_NAME = "cl100k_base"
VERSION = 2
SEED = 20261231
TIKTOKEN_EVERY = 250
HASH_PRIME = 0x100000001B3

_weights = np.full(1 << 21, HASH_PRIME, dtype=np.uint64)
_weights[0] = 1
np.multiply.accumulate(_weights, out=_weights)


def id_hash(ids: np.ndarray) -> int:
    n = len(ids)
    return int(((ids.astype(np.uint64) + 1) * _weights[:n]).sum(dtype=np.uint64))


def valid_cut_le(data: bytes, cut: int) -> int:
    cut = max(0, min(cut, len(data)))
    while cut > 0 and cut < len(data) and (data[cut] & 0xC0) == 0x80:
        cut -= 1
    return cut


FRAGMENTS = [
    "fn", "let", "mut", "value", "return", "if", "else", "match", "Some",
    "None", "Result", "token", "session", "append", "rollback", "edit",
    "revision", "patch", "alpha", "bravo", "caf\u00e9", "na\u00efve",
    "\u4e16\u754c", "\u3053\u3093\u306b\u3061\u306f", "\u041f\u0440\u0438\u0432\u0435\u0442",
    "\U0001f680", "don't", "it's", "we'll", "1234", "56789", "0x2a",
    "::", "->", "=>", "//", "/*", "*/", "(", ")", "{", "}", "[", "]",
    ";", ",", ".", "_", " ", "\n", "\t", "\r\n", "  ", "    ",
]


def make_append(rng: random.Random, target: int, style: str) -> bytes:
    """Return UTF-8 bytes of exactly target bytes."""
    if style == "letters_a":
        return b"a" * target
    if style == "letters":
        return "".join(rng.choice(string.ascii_lowercase) for _ in range(target)).encode()
    if style == "spaces":
        return "".join(rng.choice("    \t\n") for _ in range(target)).encode()
    parts: list[str] = []
    size = 0
    if target >= 16 and rng.random() < 0.35:
        frag = rng.choice(FRAGMENTS[20:28])
        parts.append(frag)
        size += len(frag.encode("utf-8"))
    while True:
        frag = rng.choice(FRAGMENTS)
        length = len(frag.encode("utf-8"))
        if size + length > target:
            break
        parts.append(frag)
        size += length
        if size >= target - 4 and rng.random() < 0.4:
            break
    raw = "".join(parts).encode("utf-8")
    return raw + b" " * (target - len(raw))


def coding_document(target_bytes: int, variant: int) -> bytes:
    """Held-out synthetic coding text of exactly target_bytes UTF-8 bytes."""
    chunks = [
        "fn replay_{i}(session: Session, edit: Edit) -> Option<Patch> {\n",
        "    // step {i}: check revision and rebuild token IDs {tag}\n",
        "    let keep = session.text.len() - edit.remove;\n",
        "    if edit.revision != session.revision { return .None }\n",
        "    let ids = session.ids[0..keep] + edit.replacement;\n",
        "    .Some(Patch { revision: edit.revision + 1, ids })\n",
        "}\n",
    ]
    tags = ["caf\u00e9", "\u4e16\u754c", "\U0001f680", "na\u00efve", "ok"]
    parts: list[bytes] = []
    i = 0
    size = 0
    while True:
        tag = tags[(i + variant) % len(tags)]
        piece = "".join(c.replace("{i}", str(i)).replace("{tag}", tag) for c in chunks).encode("utf-8")
        if size + len(piece) > target_bytes:
            break
        parts.append(piece)
        size += len(piece)
        i += 1
    raw = b"".join(parts)
    rem = target_bytes - len(raw)
    raw += (b"\n" + b"#" * rem)[:rem]
    assert len(raw) == target_bytes
    return raw


def stdlib_stream(minimum: int) -> tuple[bytes, list[str]]:
    """Concatenated CPython stdlib sources, in name order."""
    root = Path(sysconfig.get_paths()["stdlib"])
    parts: list[bytes] = []
    used: list[str] = []
    size = 0
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if "site-packages" in rel or "dist-packages" in rel or rel.startswith("test/"):
            continue
        data = path.read_bytes()
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        parts.append(data)
        used.append(rel)
        size += len(data)
        if size >= minimum:
            return b"".join(parts), used
    raise SystemExit(f"stdlib has only {size} bytes of source")


def synthetic_ops(
    init: bytes, count: int, rng: random.Random, style: str, rollback_prob: float,
) -> list[tuple[int, bytes]]:
    base_len = len(init)
    text = bytearray(init)
    ops: list[tuple[int, bytes]] = []
    for _ in range(count):
        if len(text) >= 2 * base_len:
            ops.append((len(text) - base_len, b""))
            del text[base_len:]
            continue
        if rng.random() < rollback_prob and len(text) > base_len:
            cut = valid_cut_le(text, max(base_len, len(text) - rng.choice([8, 64, 256])))
            if cut < len(text):
                ops.append((len(text) - cut, b""))
                del text[cut:]
                continue
        append = make_append(rng, rng.choice([8, 64, 256]), style)
        ops.append((0, append))
        text += append
    return ops


def stream_ops(stream: bytes, start: int, count: int, rng: random.Random) -> list[tuple[int, bytes]]:
    """Type the rest of a real source stream in 8/64/256-byte appends."""
    init_len = start
    text = bytearray(stream[:start])
    pos = start
    ops: list[tuple[int, bytes]] = []
    for _ in range(count):
        if rng.random() < 0.05 and len(text) > init_len:
            cut = valid_cut_le(text, max(init_len, len(text) - rng.choice([8, 64, 256])))
            if cut < len(text):
                ops.append((len(text) - cut, b""))
                del text[cut:]
                continue
        end = valid_cut_le(stream, pos + rng.choice([8, 64, 256]))
        assert end > pos, "source stream exhausted"
        append = stream[pos:end]
        pos = end
        ops.append((0, append))
        text += append
    return ops


def short_ops(rng: random.Random, count: int) -> tuple[bytes, list[tuple[int, bytes]]]:
    init = b"Fix the failing tokenizer test."
    base_len = len(init)
    text = bytearray(init)
    ops: list[tuple[int, bytes]] = []
    for _ in range(count):
        if len(text) >= 900:
            ops.append((len(text) - base_len, b""))
            del text[base_len:]
            continue
        r = rng.random()
        if r >= 0.62 and len(text) > base_len:
            cut = valid_cut_le(text, max(base_len, len(text) - rng.choice([8, 64, 256])))
            if cut < len(text):
                ops.append((len(text) - cut, b""))
                del text[cut:]
                continue
        size = 8 if r < 0.42 else 64 if r < 0.57 else 256 if r < 0.62 else 8
        append = make_append(rng, size, "mixed")
        ops.append((0, append))
        text += append
    return init, ops


class Writer:
    def __init__(self, path: Path, tiktoken_file: str):
        self.path = path
        self.tik = tiktoken.get_encoding(ENC_NAME)
        self.giga = gigatoken.Tokenizer.from_tiktoken(tiktoken_file, pretokenizer="cl100k", special_tokens={})
        self.out = bytearray(b"IBWK" + struct.pack("<II", VERSION, 0))
        self.sessions: list[dict] = []

    def _tiktoken(self, text: bytes) -> np.ndarray:
        return self.tik.encode_to_numpy(text.decode("utf-8"), disallowed_special=())

    def add(self, name: str, init: bytes, ops: list[tuple[int, bytes]], large: bool) -> None:
        text = bytearray(init)
        checked = 0

        def oracle(index: int) -> tuple[int, int]:
            nonlocal checked
            raw = bytes(text)
            if not large:
                ids = self._tiktoken(raw)
                checked += 1
            else:
                ids = self.giga.encode(raw.decode("utf-8"))
                if index % TIKTOKEN_EVERY == 0 or index == len(ops):
                    if not np.array_equal(ids, self._tiktoken(raw)):
                        raise SystemExit(f"oracle disagreement in {name} state {index}")
                    checked += 1
            return len(ids), id_hash(ids)

        nb = name.encode("ascii")
        self.out += struct.pack("<H", len(nb)) + nb
        self.out += struct.pack("<I", len(init)) + init
        tokens, digest = oracle(0)
        self.out += struct.pack("<IQ", tokens, digest)
        max_offset = len(self.out)
        max_bytes = len(init)
        self.out += struct.pack("<II", 0, len(ops))
        rollbacks = 0
        appended = 0
        for index, (remove, append) in enumerate(ops, 1):
            del text[len(text) - remove:]
            text += append
            max_bytes = max(max_bytes, len(text))
            rollbacks += remove > 0
            appended += len(append)
            tokens, digest = oracle(index)
            self.out += struct.pack("<QI", remove, len(append)) + append + struct.pack("<IQ", tokens, digest)
        struct.pack_into("<I", self.out, max_offset, max_bytes)
        self.sessions.append({
            "name": name, "init_bytes": len(init), "ops": len(ops), "rollback_ops": rollbacks,
            "appended_bytes": appended, "final_bytes": len(text), "max_text_bytes": max_bytes,
            "final_tokens": tokens, "oracle": "gigatoken+tiktoken sample" if large else "tiktoken",
            "tiktoken_checked_states": checked,
        })
        print(f"session {name}: init={len(init)} ops={len(ops)} final_bytes={len(text)} "
              f"final_tokens={tokens} tiktoken_states={checked}", flush=True)

    def close(self) -> None:
        struct.pack_into("<I", self.out, 8, len(self.sessions))
        self.path.write_bytes(self.out)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out_path = root / "fixtures" / f"workload_seed{SEED}.bin"
    writer = Writer(out_path, sys.argv[1])
    rng = random.Random(SEED)

    for name, size, variant in [("coding_4k", 4096, 0), ("coding_64k", 65536, 1), ("coding_1m", 1 << 20, 2)]:
        init = coding_document(size, variant)
        writer.add(name, init, synthetic_ops(init, 10000, rng, "mixed", 0.05), large=size > 65536)

    stream, files = stdlib_stream((1 << 20) + 3_000_000)
    for name, size in [("real_64k", 65536), ("real_1m", 1 << 20)]:
        start = valid_cut_le(stream, size)
        writer.add(name, stream[:start], stream_ops(stream, start, 10000, rng), large=size > 65536)

    init, ops = short_ops(rng, 10000)
    writer.add("short_prompt", init, ops, large=False)

    for name, init, style in [
        ("pathological_periodic", b"a" * 65536, "letters_a"),
        ("pathological_word",
         "".join(rng.choice(string.ascii_lowercase) for _ in range(65536)).encode(), "letters"),
        ("pathological_whitespace", make_append(rng, 65536, "spaces"), "spaces"),
    ]:
        writer.add(name, init, synthetic_ops(init, 1000, rng, style, 0.10), large=True)

    writer.close()
    meta = {
        "encoding": ENC_NAME,
        "seed": SEED,
        "format_version": VERSION,
        "tiktoken_version": tiktoken.__version__,
        "gigatoken_version": "0.11.0",
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "file": out_path.name,
        "file_bytes": out_path.stat().st_size,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "stdlib_files": len(files),
        "stdlib_first": files[0],
        "stdlib_last": files[-1],
        "rights": "Synthetic text authored for this project; real_* sessions contain CPython "
                  "standard library source (PSF License). Vocabulary via tiktoken (MIT).",
        "sessions": writer.sessions,
        "total_ops": sum(s["ops"] for s in writer.sessions),
    }
    (out_path.with_suffix(".meta.json")).write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"workload: sessions={len(writer.sessions)} ops={meta['total_ops']} "
          f"bytes={meta['file_bytes']} sha256={meta['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
