"""Compare two stateful backends on identical revisioned JSON requests."""
import argparse
from array import array
import json
import time

import incremental_bpe
import bench_python as baseline
from audit_cached_baseline import CachedGiga
import workload

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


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


def measure_interleaved(trace, rows, engine, encode, first, second="cached-giga"):
    """Both providers on identical turns, alternating who goes first each turn.

    The sequential `measure` runs one provider for all 200 turns, then the
    other, with a full-ID digest check after every turn. That digest stream
    (outside the timer) evicts each encoder's lookup tables before the next
    turn, which penalizes the random-access Blood fast path far more than
    the Rust-backed cache. Here both providers stay live and take turns on
    the same requests (each timing its own JSON parse + edit + apply, as in
    `measure`), the running order alternates every turn, and digest checks
    run outside the timed steps only every 20 turns plus at the end.
    """
    providers = ["ibpe", second] if first == "ibpe" else [second, "ibpe"]
    sessions = {}
    ids = {}
    ses = engine.open(trace.init)
    sessions["ibpe"] = ses
    ids["ibpe"] = ses.snapshot()
    cache = CachedGiga(encode, 512)
    sessions[second] = cache
    ids[second] = cache.open(trace.init)
    assert workload.id_hash(ids["ibpe"]) == trace.init_digest
    assert workload.id_hash(ids[second]) == trace.init_digest
    times = {"ibpe": [], second: []}
    for index, (body, op) in enumerate(rows):
        order = providers if index % 2 == 0 else providers[::-1]
        for provider in order:
            session = sessions[provider]
            start = time.process_time_ns()
            request = json.loads(body)
            assert request["op"] == "edit"
            revision, keep, tail = session.edit(request["revision"], request["remove_bytes"],
                                                request["append"].encode())
            del ids[provider][keep:]
            ids[provider].extend(tail)
            times[provider].append(time.process_time_ns() - start)
            assert revision == index + 1
        if index % 20 == 19 or index == len(rows) - 1:
            baseline.check(ids["ibpe"], op, trace.name, True)
            baseline.check(ids[second], op, trace.name, True)
    assert sessions["ibpe"].snapshot() == ids["ibpe"]
    sessions["ibpe"].close()
    assert ids["ibpe"] == ids[second]
    request_bytes = sum(len(body) for body, _ in rows)
    return [dict(engine=provider, trace=trace.name, metric="revisioned_cpu",
                 request_bytes=request_bytes, **baseline.summary(times[provider]))
            for provider in ("ibpe", second)]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--interleaved", action="store_true",
                        help="alternate providers turn by turn (see measure_interleaved)")
    parser.add_argument("--second", choices=["cached-giga", "cached-magi"], default="cached-giga",
                        help="interleaved control: GigaToken-backed cache (default) or "
                             "same-encoder cache around incremental_bpe.Engine.encode")
    args = parser.parse_args()
    traces = workload.load()
    encode = baseline.full_encoder("gigatoken")
    with incremental_bpe.Engine(backend="blood") as engine:
        if args.second == "cached-magi":
            if _np is None:
                raise SystemExit("cached-magi control requires numpy")
            encode = lambda text: _np.asarray(engine.encode(text), dtype=_np.uint32)  # noqa: E731
        for name in ["coding_1m", "real_1m"]:
            trace = traces[name]
            turns = requests(trace)
            for run in range(args.runs):
                if args.interleaved:
                    first = "ibpe" if run % 2 == 0 else args.second
                    for record in measure_interleaved(trace, turns, engine, encode, first, args.second):
                        print(json.dumps(dict(run=run, **record)))
                else:
                    providers = ["ibpe", "cached-giga"]
                    for provider in providers[::1 if run % 2 == 0 else -1]:
                        print(json.dumps(dict(run=run, **measure(trace, turns, provider, engine, encode))))
