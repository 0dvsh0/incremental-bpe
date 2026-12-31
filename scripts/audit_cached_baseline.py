"""T5 control: does a simple prefix cache around GigaToken explain the gain?

Benchmark-only, single client, valid cl100k_base ordinary suffix edits. No public
ABI, concurrency, bounded-buffer retries or production lifecycle guarantees.
Requires the installed incremental-bpe wheel plus the baseline dependencies.
"""
import argparse
from array import array
import json
import re
import time

import bench_python as original
import incremental_bpe
import workload


class CachedGiga:
    # In the pinned cl100k pattern the ASCII space between these letters
    # starts the next piece. Keep BOTH guard bytes on the right of a cut.
    boundary = re.compile(rb"[A-Za-z] [A-Za-z]")

    def __init__(self, encode, block):
        self.encode = encode
        self.block = block
        self.text = bytearray()
        self.cuts = [(0, 0)]
        self.revision = 0

    def edit(self, rev, remove, append):
        if rev != self.revision or not 0 <= remove <= len(self.text):
            raise ValueError("invalid edit")
        kept = len(self.text) - remove
        if 0 < kept < len(self.text) and self.text[kept] & 0xC0 == 0x80:
            raise ValueError("invalid UTF-8 cut")
        append.decode("utf8")
        while len(self.cuts) > 1 and self.cuts[-1][0] + 2 > kept:
            self.cuts.pop()
        del self.text[kept:]
        self.text.extend(append)
        offset, keep_ids = self.cuts[-1]
        replacement = array("I")
        while offset + self.block < len(self.text):
            match = self.boundary.search(self.text, offset + self.block - 1)
            if match is None:
                break
            end = match.start() + 1
            replacement.frombytes(memoryview(self.encode(self.text[offset:end].decode())).cast("B"))
            self.cuts.append((end, keep_ids + len(replacement)))
            offset = end
        if offset < len(self.text):
            replacement.frombytes(memoryview(self.encode(self.text[offset:].decode())).cast("B"))
        self.revision += 1
        return self.revision, keep_ids, replacement

    def open(self, initial):
        _, _, ids = self.edit(0, 0, initial)
        self.revision = 0
        return ids


def bodies(trace):
    text = bytearray(trace.init)
    out = []
    for i, op in enumerate(trace.ops, 1):
        del text[len(text) - op.remove:]
        text.extend(op.append)
        if i % original.FRONTEND_STRIDE == 0:
            out.append((json.dumps({"session_id": "s-1", "model": "m", "stream": True,
                                    "messages": [{"role": "user", "content": text.decode()}]}), op))
            if len(out) == original.FRONTEND_TURNS:
                break
    return out


def measure(trace, kind, engine, encode, args, turns=None):
    frontend = turns is not None
    clock = time.process_time_ns if frontend else time.perf_counter_ns
    start = clock()
    if kind == "cached-giga":
        session = CachedGiga(encode, args.block)
        ids = session.open(trace.init)
    elif kind == "ibpe":
        session = engine.open(trace.init)
        ids = session.snapshot()
    else:
        session = None
        ids = encode(trace.init.decode())
    opened = clock() - start
    assert workload.id_hash(ids) == trace.init_digest
    times = []
    previous = trace.init
    inputs = turns if frontend else ((None, op) for op in trace.ops)
    for rev, (body, op) in enumerate(inputs):
        start = clock()
        if session is None:
            ids = encode(json.loads(body)["messages"][0]["content"])
        else:
            if frontend:
                current = json.loads(body)["messages"][0]["content"].encode()
                cut = original.common_prefix_bytes(previous, current)
                remove, append = len(previous) - cut, current[cut:]
                previous = current
            else:
                remove, append = op.remove, op.append
            after, keep, patch = session.edit(rev, remove, append)
            del ids[keep:]
            ids.extend(patch)
        times.append(clock() - start)
        if session is not None:
            assert after == rev + 1
        original.check(ids, op, f"{trace.name} {kind} {rev}",
                       args.verify or frontend or (rev + 1) % 100 == 0 or rev + 1 == len(trace.ops))
    if kind == "ibpe":
        assert session.snapshot() == ids
        session.close()
    return {"session": trace.name, "engine": kind, "metric": "frontend_cpu" if frontend else "update_wall",
            "open_with_ids_ns": opened, **original.summary(times)}


def main():
    if not __debug__:
        raise SystemExit("Assertions are required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, default=512)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--verify", action="store_true", help="Check every cached update digest outside timing")
    args = parser.parse_args()
    if min(args.block, args.runs) < 1:
        parser.error("positive block and run counts required")
    traces = workload.load()
    encode = original.full_encoder("gigatoken")
    assert encode("check").dtype.name == "uint32" and array("I").itemsize == 4
    with incremental_bpe.Engine() as engine:
        for name in ("coding_1m", "real_1m"):
            trace = traces[name]
            if args.verify:
                result = measure(trace, "cached-giga", engine, encode, args)
                print(json.dumps({"verified": name, "edits": result["n"], "block": args.block}), flush=True)
                continue
            jobs = [("ibpe", None), ("cached-giga", None)]
            if name == "real_1m":
                turns = bodies(trace)
                jobs += [(kind, turns) for kind in ("ibpe", "cached-giga", "full-giga")]
            for run in range(args.runs):
                for kind, turns_arg in jobs[::1 if run % 2 == 0 else -1]:
                    record = measure(trace, kind, engine, encode, args, turns_arg)
                    print(json.dumps({"run": run, "block": args.block, **record}), flush=True)


if __name__ == "__main__":
    main()
