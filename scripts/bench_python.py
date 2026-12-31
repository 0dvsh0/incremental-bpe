#!/usr/bin/env python3
"""One (engine, session, mode) measurement from a Python consumer.

    python bench_python.py ENGINE SESSION MODE

ENGINE: tiktoken | gigatoken | bpe-openai | hf | ibpe-pyblood | ibpe-ctypes
MODE:   update    latency of bringing the caller's IDs up to date after an edit
        frontend  CPU per turn of a synthetic frontend: JSON-decode the full
                  transcript, then tokenize (or find the edit and apply it)

Full encoders re-encode the whole text. Slow ones measure every STRIDE-th
state. Caller-side text maintenance is never timed. Every measured state is
checked against the workload oracle. Prints one JSON object.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "bindings"))

import numpy as np

import workload

TIKTOKEN_FILE = os.environ.get("IBPE_TIKTOKEN_FILE", "cl100k_base.tiktoken")
HF_FILE = os.environ.get("IBPE_HF_FILE", "hf_cl100k.json")
LARGE = {"coding_1m", "real_1m", "real_64k"}
FRONTEND_STRIDE = 20  # edits per turn, about 2 KiB of new text
FRONTEND_TURNS = 200


def full_encoder(engine: str):
    if engine == "tiktoken":
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return lambda text: enc.encode_to_numpy(text, disallowed_special=())
    if engine == "gigatoken":
        import gigatoken
        enc = gigatoken.Tokenizer.from_tiktoken(TIKTOKEN_FILE, pretokenizer="cl100k", special_tokens={})
        return enc.encode
    if engine == "bpe-openai":
        import bpe_openai
        enc = bpe_openai.get_encoding("cl100k_base")
        return lambda text: enc.encode_to_numpy(text, disallowed_special=())
    if engine == "hf":
        from tokenizers import Tokenizer
        enc = Tokenizer.from_file(HF_FILE)
        if hasattr(enc, "compile"):
            enc = enc.compile()  # tokenizers >= 1.0
        return lambda text: np.asarray(enc.encode(text, add_special_tokens=False).ids, dtype=np.uint32)
    raise SystemExit(f"unknown engine {engine}")


def stride_for(engine: str, session: str) -> int:
    if engine in ("tiktoken", "hf") and session in LARGE:
        return 50  # 80-170 ms per encode
    if engine in ("tiktoken", "hf") and session == "coding_64k":
        return 10
    if engine in ("tiktoken", "hf") and session.startswith("pathological"):
        return 50
    return 1


def first_difference(old: np.ndarray, new: np.ndarray) -> int:
    n = min(len(old), len(new))
    differs = old[:n] != new[:n]
    index = int(differs.argmax()) if n else 0
    return index if n and differs[index] else n


def summary(samples: list[int]) -> dict:
    values = sorted(samples)
    pick = lambda p: values[max((len(values) * p + 99) // 100, 1) - 1]
    return {
        "n": len(values), "p50_ns": pick(50), "p95_ns": pick(95), "p99_ns": pick(99),
        "max_ns": values[-1], "mean_ns": sum(values) // len(values),
    }


def check(ids, op: workload.Op, where: str, hashed: bool) -> None:
    if len(ids) != op.tokens or (hashed and workload.id_hash(ids) != op.digest):
        raise SystemExit(f"oracle mismatch: {where}")


def update_full(engine: str, trace: workload.Trace) -> dict:
    encode = full_encoder(engine)
    stride = stride_for(engine, trace.name)
    text = bytearray(trace.init)
    initial = trace.init.decode()
    started = time.perf_counter_ns()
    previous = np.asarray(encode(initial))
    open_ns = time.perf_counter_ns() - started
    encode_only: list[int] = []
    with_patch: list[int] = []
    for index, op in enumerate(trace.ops, 1):
        del text[len(text) - op.remove:]
        text += op.append
        if index % stride:
            continue
        current = text.decode()
        t0 = time.perf_counter_ns()
        ids = encode(current)
        t1 = time.perf_counter_ns()
        keep = first_difference(previous, ids)
        replacement = ids[keep:]
        t2 = time.perf_counter_ns()
        encode_only.append(t1 - t0)
        with_patch.append(t2 - t0)
        check(ids, op, f"{engine} {trace.name} state {index}", True)
        previous = ids
        del replacement
    return {
        "open_ns": open_ns, "stride": stride,
        "encode": summary(encode_only), "update": summary(with_patch),
    }


def ibpe_session(engine: str, data: bytes):
    if engine == "ibpe-pyblood":
        import incremental_bpe
        owner = incremental_bpe.Engine()
        return owner, lambda: owner.open(data), incremental_bpe.IbpeError
    import ibpe
    library = ibpe.Library()
    library.engine()
    return library, lambda: library.open("cl100k_base", data), ibpe.IbpeError


def update_incremental(engine: str, trace: workload.Trace) -> dict:
    started = time.perf_counter_ns()
    owner, open_session, error = ibpe_session(engine, trace.init)
    engine_ns = time.perf_counter_ns() - started
    started = time.perf_counter_ns()
    session = open_session()
    open_ns = time.perf_counter_ns() - started
    ids = session.snapshot()
    samples: list[int] = []
    for index, op in enumerate(trace.ops):
        remove, append = op.remove, op.append
        t0 = time.perf_counter_ns()
        _, keep, replacement = session.edit(index, remove, append)
        del ids[keep:]
        ids.extend(replacement)
        samples.append(time.perf_counter_ns() - t0)
        check(ids, op, f"{engine} {trace.name} edit {index}", index % 100 == 99 or index + 1 == len(trace.ops))
    snapshots: list[int] = []
    for _ in range(20):
        t0 = time.perf_counter_ns()
        full = session.snapshot()
        snapshots.append(time.perf_counter_ns() - t0)
    assert full == ids
    rejected: list[int] = []
    for _ in range(10_000):
        t0 = time.perf_counter_ns()
        try:
            session.edit(0, 0, b"x")
        except error:
            pass
        rejected.append(time.perf_counter_ns() - t0)
    assert session.snapshot() == ids
    session.close()
    owner.close()
    return {
        "engine_new_ns": engine_ns, "open_ns": open_ns, "stride": 1, "update": summary(samples),
        "snapshot": summary(snapshots), "stale_rejection": summary(rejected),
    }


def common_prefix_bytes(old: bytes, new: bytes) -> int:
    if new.startswith(old):
        return len(old)
    n = min(len(old), len(new))
    cut = first_difference(np.frombuffer(old, np.uint8), np.frombuffer(new, np.uint8)) if n else 0
    while cut > 0 and cut < len(new) and (new[cut] & 0xC0) == 0x80:
        cut -= 1
    return cut


def frontend(engine: str, trace: workload.Trace) -> dict:
    text = bytearray(trace.init)
    bodies: list[tuple[str, workload.Op]] = []
    for index, op in enumerate(trace.ops, 1):
        del text[len(text) - op.remove:]
        text += op.append
        if index % FRONTEND_STRIDE == 0 and len(bodies) < FRONTEND_TURNS:
            body = json.dumps({"session_id": "s-1", "model": "m", "stream": True,
                               "messages": [{"role": "user", "content": text.decode()}]})
            bodies.append((body, op))
    parse_only: list[int] = []
    for body, _ in bodies:
        t0 = time.process_time_ns()
        json.loads(body)["messages"][0]["content"]
        parse_only.append(time.process_time_ns() - t0)

    turns: list[int] = []
    if engine.startswith("ibpe"):
        owner, open_session, _ = ibpe_session(engine, trace.init)
        session = open_session()
        ids = session.snapshot()
        previous = trace.init
        for revision, (body, op) in enumerate(bodies):
            t0 = time.process_time_ns()
            current = json.loads(body)["messages"][0]["content"].encode()
            cut = common_prefix_bytes(previous, current)
            _, keep, replacement = session.edit(revision, len(previous) - cut, current[cut:])
            del ids[keep:]
            ids.extend(replacement)
            turns.append(time.process_time_ns() - t0)
            previous = current
            check(ids, op, f"frontend {engine} turn {revision}", True)
        session.close()
        owner.close()
    else:
        encode = full_encoder(engine)
        encode(trace.init.decode())
        for turn, (body, op) in enumerate(bodies):
            t0 = time.process_time_ns()
            ids = encode(json.loads(body)["messages"][0]["content"])
            turns.append(time.process_time_ns() - t0)
            check(ids, op, f"frontend {engine} turn {turn}", True)
    return {"turn_cpu": summary(turns), "json_only_cpu": summary(parse_only)}


def main() -> int:
    engine, session, mode = sys.argv[1:4]
    trace = workload.load()[session]
    try:
        if mode == "frontend":
            result = frontend(engine, trace)
        elif engine.startswith("ibpe"):
            result = update_incremental(engine, trace)
        else:
            result = update_full(engine, trace)
        result["status"] = "ok"
    except ValueError as error:
        result = {"status": "unsupported", "detail": str(error)}
    result.update({"engine": engine, "session": session, "mode": mode})
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
