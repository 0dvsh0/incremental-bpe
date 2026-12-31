"""Reader for fixtures/workload_seed*.bin (see generate_workload.py)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HASH_PRIME = 0x100000001B3
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "workload_seed20261231.bin"

_weights = np.full(1 << 21, HASH_PRIME, dtype=np.uint64)
_weights[0] = 1
np.multiply.accumulate(_weights, out=_weights)


def id_hash(ids) -> int:
    array = np.asarray(ids, dtype=np.uint64)
    return int(((array + 1) * _weights[: len(array)]).sum(dtype=np.uint64))


@dataclass
class Op:
    remove: int
    append: bytes
    tokens: int
    digest: int


@dataclass
class Trace:
    name: str
    init: bytes
    init_tokens: int
    init_digest: int
    ops: list[Op]


def load(path: Path = DEFAULT_PATH) -> dict[str, Trace]:
    data = Path(path).read_bytes()
    pos = 0

    def take(fmt: str):
        nonlocal pos
        values = struct.unpack_from(fmt, data, pos)
        pos += struct.calcsize(fmt)
        return values

    def raw(count: int) -> bytes:
        nonlocal pos
        pos += count
        return data[pos - count: pos]

    assert raw(4) == b"IBWK"
    version, sessions = take("<II")
    assert version == 2
    traces: dict[str, Trace] = {}
    for _ in range(sessions):
        name = raw(take("<H")[0]).decode("ascii")
        init = raw(take("<I")[0])
        init_tokens, init_digest = take("<IQ")
        _max_bytes, op_count = take("<II")
        ops = []
        for _ in range(op_count):
            remove, length = take("<QI")
            append = raw(length)
            tokens, digest = take("<IQ")
            ops.append(Op(remove, append, tokens, digest))
        traces[name] = Trace(name, init, init_tokens, init_digest, ops)
    assert pos == len(data)
    return traces
