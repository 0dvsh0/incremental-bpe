"""Offline regression checks for the installed ABI 3 wheel. Run in a fresh process.

python -I evidence/release-review/check_release.py
Use --ctypes for the companion bindings. Use --campaign for the wheel fixture replay.
"""
import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import sys


ROOT = Path(__file__).resolve().parents[2]


def parallel(engine, open_one, n, workers):
    # Keep all sessions alive until every worker has returned. Simultaneously
    # live sessions must have distinct handles. Compare after all writers stop.
    inputs = [str(i) for i in range(n)]
    reference = []
    for text in inputs:
        with open_one(text) as one:
            reference.append(one.snapshot())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        sessions = list(pool.map(open_one, inputs))
    live = {s._handle: s for s in sessions}
    wrong = 0
    errors = 0
    for session, expected in zip(sessions, reference):
        try:
            wrong += session.snapshot() != expected
        except Exception:
            errors += 1
    print(json.dumps(dict(opens=n, workers=workers, switch_interval=sys.getswitchinterval(),
                          unique_handles=len(live), wrong=wrong, errors=errors)), flush=True)
    # Never attempt to close an alias twice. A bug can leave undiscoverable
    # handles, so run this test in a dedicated, short-lived process.
    for s in live.values():
        if s._handle:
            s.close()
    return len(live) == n and not wrong and not errors


def independent_patches(open_one):
    with open_one("hello") as a:
        assert a.snapshot().tolist() == [15339]
        _, _, returned = a.edit(0, 0, "")
        assert not returned
        returned.append(42)
    try:
        with open_one("test") as b:
            ids = b.snapshot()
            _, keep, patch = b.edit(0, 0, "")
            ok = not patch and ids[:keep] + patch == b.snapshot()
            print(json.dumps(dict(independent_empty_patches=ok, received=patch.tolist())))
            return ok
    finally:
        del returned[:]


def campaign(profile):
    # The native campaign runner calls edit_counted. Replay the full token
    # vectors through the optimized Python ABI, including rejected edits.
    import incremental_bpe as m
    data = (ROOT / "fixtures/campaign_seed20261230.bin").read_bytes()
    pos = 0

    def take(n):
        nonlocal pos
        pos += n
        assert pos <= len(data)
        return data[pos - n:pos]

    def number(code="I"):
        return struct.unpack("<" + code, take(struct.calcsize("<" + code)))[0]

    assert take(4) == b"IBPE" and number() == 1
    total = [0, 0, 0]
    oracle = None
    if profile != "cl100k_base":
        import tiktoken
        oracle = tiktoken.get_encoding(profile)
    with m.Engine(profile) as engine:
        for _ in range(number()):
            name = take(number("H")).decode()
            text = take(number())
            with engine.open(text) as session:
                ids, rev = session.snapshot(), 0
                if oracle:
                    assert ids.tolist() == oracle.encode_ordinary(text.decode())
                for i in range(number()):
                    kind, remove, append = number("B"), number("Q"), take(number())
                    total[kind] += 1
                    if kind:
                        try:
                            session.edit(rev + int(kind == 2), remove, append)
                        except m.IbpeError as err:
                            assert err.status == (m.STALE_REVISION if kind == 2 else m.INVALID_BOUNDARY)
                        else:
                            raise AssertionError((name, i, "accepted invalid edit"))
                    else:
                        expected = array("I", take(number() * 4))
                        if oracle:
                            text = text[:len(text) - remove] + append
                            expected = array("I", oracle.encode_ordinary(text.decode()))
                        after, keep, patch = session.edit(rev, remove, append)
                        assert after == rev + 1 and keep <= len(ids)
                        del ids[keep:]
                        ids.extend(patch)
                        assert ids == expected, (name, i, "wrong IDs")
                        rev = after
                    assert session.revision == rev and session.snapshot() == ids, (name, i, "wrong state")
    assert pos == len(data) and total == [100000, 342, 342]
    print(json.dumps(dict(profile=profile, success=total[0], boundary=total[1], stale=total[2], mismatches=0)))


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("cl100k_base", "o200k_base"), default="cl100k_base")
    parser.add_argument("--opens", type=int, default=16000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--interval", type=float)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ctypes", action="store_true")
    mode.add_argument("--campaign", action="store_true")
    args = parser.parse_args()
    if args.campaign:
        campaign(args.profile)
        return
    if args.interval:
        sys.setswitchinterval(args.interval)
    if args.ctypes:
        sys.path.insert(0, str(ROOT / "bindings"))
        import ibpe
        engine = ibpe.Library()
        open_one = lambda text: engine.open("cl100k_base", text)
    else:
        import incremental_bpe
        engine = incremental_bpe.Engine()
        open_one = engine.open
    try:
        owned = independent_patches(open_one)
        safe = parallel(engine, open_one, args.opens, args.workers)
        if not (safe and owned):
            raise SystemExit(1)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
