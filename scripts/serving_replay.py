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


def _check(ids, op, where, index, total, every_turn):
    """Correctness outside the timed region.

    Always check counts. Full digests read the entire ID array between
    turns, potentially changing the next measurement. Use --check-every-turn
    to replay the T8 sequential protocol or the light default for both orders.
    """
    if every_turn:
        baseline.check(ids, op, where, True)
    else:
        assert len(ids) == op.tokens, where
        if index % 50 == 49 or index == total - 1:
            baseline.check(ids, op, where, True)


def measure(trace, rows, provider, engine, encode, every_turn=False):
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
        _check(ids, op, trace.name, index, len(rows), every_turn)
    if provider == "ibpe":
        assert session.snapshot() == ids
        session.close()
    return dict(engine=provider, trace=trace.name, metric="revisioned_cpu",
                request_bytes=sum(len(body) for body, _ in rows), **baseline.summary(times))


def measure_interleaved(trace, rows, engine, encode, first, second="cached-giga", every_turn=False):
    """Both providers on identical turns, alternating who goes first each turn.

    Sequential mode runs one provider for all 200 turns, then the
    other. Here both providers stay live and take turns on
    the same requests (each timing its own JSON parse + edit + apply, as in
    `measure`), the running order alternates every turn, and correctness
    checks run outside the timed steps via `_check` (token count per turn,
    digest every 50 turns and at the end, unless `--check-every-turn`).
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
        _check(ids["ibpe"], op, trace.name, index, len(rows), every_turn)
        _check(ids[second], op, trace.name, index, len(rows), every_turn)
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
                        help="control for either run order: GigaToken-backed cache (default) or "
                             "same-encoder cache around incremental_bpe.Engine.encode")
    parser.add_argument("--bulk", action="store_true",
                        help="use GigaToken for eligible Blood suffixes (requires IBPE_TIKTOKEN_FILE)")
    parser.add_argument("--check-every-turn", action="store_true",
                        help="full digest check after every turn (original T8 behavior; "
                             "default is token-count per turn + digest every 50 turns)")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.bulk and args.second != "cached-giga":
        parser.error("--bulk must be compared with cached-giga")
    traces = workload.load()
    options = {"bulk_vocab": baseline.TIKTOKEN_FILE} if args.bulk else {}
    with incremental_bpe.Engine(backend="blood", **options) as engine:
        if args.second == "cached-magi":
            if _np is None:
                raise SystemExit("cached-magi control requires numpy")
            encode = lambda text: _np.asarray(engine.encode(text), dtype=_np.uint32)  # noqa: E731
        else:
            encode = baseline.full_encoder("gigatoken")
        for name in ["coding_1m", "real_1m"]:
            trace = traces[name]
            turns = requests(trace)
            for run in range(args.runs):
                config = dict(run=run, bulk=args.bulk, interleaved=args.interleaved,
                              digest_every=1 if args.check_every_turn else 50)
                if args.interleaved:
                    first = "ibpe" if run % 2 == 0 else args.second
                    for record in measure_interleaved(trace, turns, engine, encode, first, args.second,
                                                      args.check_every_turn):
                        print(json.dumps({**config, **record}))
                else:
                    providers = ["ibpe", args.second]
                    for provider in providers[::1 if run % 2 == 0 else -1]:
                        record = measure(trace, turns, provider, engine, encode, args.check_every_turn)
                        print(json.dumps({**config, **record}))
