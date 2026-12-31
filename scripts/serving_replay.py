"""Compare two stateful backends on identical revisioned JSON requests."""
import argparse
from array import array
import json
import time

import incremental_bpe
import bench_python as baseline
from audit_cached_baseline import CachedGiga
import workload


def requests(trace):
    previous = trace.init
    current = bytearray(previous)
    rows = []
    for index, op in enumerate(trace.ops, 1):
        del current[len(current) - op.remove:]
        current.extend(op.append)
        if index % baseline.FRONTEND_STRIDE:
            continue
        text = bytes(current)
        cut = baseline.common_prefix_bytes(previous, text)
        body = json.dumps({"op": "edit", "revision": len(rows),
                           "remove_bytes": len(previous) - cut,
                           "append": text[cut:].decode()}).encode()
        rows.append((body, op))
        previous = text
        if len(rows) == baseline.FRONTEND_TURNS:
            break
    return rows


def measure(trace, rows, provider, engine, encode):
    if provider == "ibpe":
        session = engine.open(trace.init)
        ids = session.snapshot()
    else:
        session = CachedGiga(encode, 512)
        ids = session.open(trace.init)
    assert isinstance(ids, array) and workload.id_hash(ids) == trace.init_digest
    times = []
    for index, (body, op) in enumerate(rows):
        start = time.process_time_ns()
        request = json.loads(body)
        assert request["op"] == "edit"
        revision, keep, tail = session.edit(request["revision"], request["remove_bytes"],
                                            request["append"].encode())
        del ids[keep:]
        ids.extend(tail)
        times.append(time.process_time_ns() - start)
        assert revision == index + 1
        baseline.check(ids, op, trace.name, True)
    if provider == "ibpe":
        assert session.snapshot() == ids
        session.close()
    return dict(engine=provider, trace=trace.name, metric="revisioned_cpu",
                request_bytes=sum(len(body) for body, _ in rows), **baseline.summary(times))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    traces = workload.load()
    encode = baseline.full_encoder("gigatoken")
    with incremental_bpe.Engine(backend="blood") as engine:
        for name in ["coding_1m", "real_1m"]:
            trace = traces[name]
            turns = requests(trace)
            for run in range(args.runs):
                providers = ["ibpe", "cached-giga"]
                for provider in providers[::1 if run % 2 == 0 else -1]:
                    print(json.dumps(dict(run=run, **measure(trace, turns, provider, engine, encode))))
