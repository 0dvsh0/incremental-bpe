"""Run with the candidate wheel installed, from the root of the pinned checkout."""
import argparse
import json
from pathlib import Path
import sys
import time

if not __debug__:
    raise SystemExit("Assertions must be enabled")
sys.path.insert(0, str(Path.cwd() / "scripts"))
import incremental_bpe
import serving_replay as sr
from audit_cached_baseline import CachedGiga
import bench_python as base
import workload

from array import array

# Same cuts and validation as scripts/audit_cached_baseline.py, with bytes input.
class BytesCache(CachedGiga):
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
            replacement.frombytes(memoryview(self.encode(bytes(self.text[offset:end]))).cast("B"))
            self.cuts.append((end, keep_ids + len(replacement)))
            offset = end
        if offset < len(self.text):
            replacement.frombytes(memoryview(self.encode(bytes(self.text[offset:]))).cast("B"))
        self.revision += 1
        return self.revision, keep_ids, replacement


def pair(trace, turns, engine, encode, block, run):
    cache = (BytesCache if args.bytes_control else CachedGiga)(encode, block)
    with engine.open(trace.init) as native:
        a = native.snapshot()
        b = cache.open(trace.init)
        assert a == b and workload.id_hash(a) == trace.init_digest
        order = [(native, a, "ibpe"), (cache, b, "cached-giga")]
        if run % 2:
            order.reverse()
        samples = {"ibpe": [], "cached-giga": []}
        for i, (body, op) in enumerate(turns):
            for session, ids, name in order:
                start = time.process_time_ns()
                req = json.loads(body)
                rev, keep, tail = session.edit(req["revision"], req["remove_bytes"],
                                               req["append"].encode())
                del ids[keep:]
                ids.extend(tail)
                elapsed = time.process_time_ns() - start
                assert rev == i + 1 and len(ids) == op.tokens
                samples[name].append(elapsed)
            order.reverse()
            if run == -1:
                assert a == b
                base.check(a, op, trace.name, True)
        assert a == b == native.snapshot()
        base.check(a, turns[-1][1], trace.name, True)
    if run >= 0:
        for name, times in samples.items():
            print(json.dumps(dict(engine=name, trace=trace.name, metric="revisioned_cpu",
                                  run=run, block=block, bulk=args.bulk, later=args.later, bytes_control=args.bytes_control, **base.summary(times))), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--later",action="store_true")
    parser.add_argument("--bulk",action="store_true")
    parser.add_argument("--bytes-control",action="store_true")
    parser.add_argument("--runs",type=int,default=8)
    args = parser.parse_args()
    traces = workload.load()
    encode = base.full_encoder("gigatoken")
    with incremental_bpe.Engine(backend="blood", bulk_vocab=base.TIKTOKEN_FILE if args.bulk else None) as engine:
        for key in ("coding_1m", "real_1m"):
            trace = traces[key]
            if args.later:
                init = bytearray(trace.init)
                for op in trace.ops[:4000]:
                    del init[len(init)-op.remove:]
                    init.extend(op.append)
                trace = workload.Trace(key, bytes(init), op.tokens, op.digest, trace.ops[4000:])
            turns = sr.requests(trace)
            assert len(turns) == 200
            blocks = [256, 512, 1024]
            for run in range(-1, args.runs):
                for block in blocks:
                    pair(trace, turns, engine, encode, block, run)
                blocks = blocks[1:] + blocks[:1]
