#!/usr/bin/env python3
"""Generate tiktoken oracle hashes for the adversarial differential runner.

Consumed by fuzz_runner.blood. Little-endian layout:

    "IBOR" u32 version=1
    u32 atom_count, per atom: u8 len, bytes
    u32 max_len
    u64 hash for every atom string of length 0..max_len (length first, then
        base-atom_count order with the last position changing fastest)
    u32 random_count, per case: u16 len, bytes, u64 hash
    u32 long_count, per case: u32 len, bytes, u64 hash
    u32 scalar_count, u64 hash per Unicode scalar (surrogates skipped) of
        TEMPLATE with "{c}" replaced by that scalar

Hashes are FNV-1a64 over the tiktoken cl100k_base encode_ordinary IDs.

    python scripts/generate_oracle.py OUTPUT.bin
"""

from __future__ import annotations

import hashlib
import itertools
import random
import struct
import sys
from pathlib import Path

import tiktoken

SEED = 20270101
MAX_LEN = 4
RANDOM_CASES = 400_000
ATOMS = [
    "a", "s", "t", "l", "r", "e", "L", "S", "'", " ", "\t", "\n", "\r", "1",
    "!", "/", "\u00e9", "\u00a0", "\u3000", "\u0301", "\u017f", "\u4e16",
    "\U0001f680", "\u0085",
]
TEMPLATE = "a{c}b {c} 1{c}2 '{c}s {c}{c}  {c}\n{c}!{c}\r\n{c}"
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = (1 << 64) - 1


def fnv1a64(ids: list[int]) -> int:
    h = FNV_OFFSET
    for token in ids:
        h = ((h ^ token) * FNV_PRIME) & MASK64
    return h


def long_cases(rng: random.Random) -> list[str]:
    """Single long pieces that exercise magi's >128 and >=8192 byte paths."""
    units = ["a", "ab", "abc", "the", " ", "\n", "\r\n", "!", "=-", "\u00e9",
             "\u4e16\u754c", "\U0001f680", "x_", "'"]
    cases: list[str] = []
    for unit in units:
        for size in (127, 128, 129, 600, 4097, 8191, 8192, 8193, 12000):
            reps = max(1, size // len(unit.encode("utf-8")))
            cases.append(unit * reps)
    letters = "abcdefghijklmnopqrstuvwxyz"
    for size in (129, 1000, 4096, 8192, 9000, 20000):
        for _ in range(4):
            cases.append("".join(rng.choice(letters) for _ in range(size)))
        cases.append("".join(rng.choice("!?.,;:-=+*()[]{}<>") for _ in range(size)))
        cases.append("".join(rng.choice(" \t") for _ in range(size)))
        cases.append("".join(rng.choice("abc\u00e9\u00e8\u4e16\u754c") for _ in range(size // 2)))
    return cases


def main() -> int:
    out = Path(sys.argv[1])
    enc = tiktoken.get_encoding("cl100k_base")
    rng = random.Random(SEED)
    buf = bytearray(b"IBOR")
    buf += struct.pack("<I", 1)
    buf += struct.pack("<I", len(ATOMS))
    for atom in ATOMS:
        raw = atom.encode("utf-8")
        buf += struct.pack("<B", len(raw)) + raw
    buf += struct.pack("<I", MAX_LEN)

    exhaustive = 0
    for length in range(MAX_LEN + 1):
        for combo in itertools.product(ATOMS, repeat=length):
            buf += struct.pack("<Q", fnv1a64(enc.encode_ordinary("".join(combo))))
            exhaustive += 1

    buf += struct.pack("<I", RANDOM_CASES)
    for _ in range(RANDOM_CASES):
        text = "".join(rng.choice(ATOMS) for _ in range(rng.randrange(5, 25)))
        raw = text.encode("utf-8")
        buf += struct.pack("<H", len(raw)) + raw
        buf += struct.pack("<Q", fnv1a64(enc.encode_ordinary(text)))

    cases = long_cases(rng)
    buf += struct.pack("<I", len(cases))
    for text in cases:
        raw = text.encode("utf-8")
        buf += struct.pack("<I", len(raw)) + raw
        buf += struct.pack("<Q", fnv1a64(enc.encode_ordinary(text)))

    scalars = [chr(cp) for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF]
    buf += struct.pack("<I", len(scalars))
    for c in scalars:
        buf += struct.pack("<Q", fnv1a64(enc.encode_ordinary(TEMPLATE.replace("{c}", c))))

    out.write_bytes(buf)
    print(
        f"oracle: tiktoken={tiktoken.__version__} exhaustive={exhaustive} "
        f"random={RANDOM_CASES} long={len(cases)} scalars={len(scalars)} "
        f"bytes={len(buf)} sha256={hashlib.sha256(buf).hexdigest()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
