"""Measure a local JSONL trace or a generated example without logging text or IDs."""
import argparse
import json
import math
from pathlib import Path
try:
    import resource
except ImportError:
    resource = None
from statistics import median
from time import perf_counter_ns as clock

import tiktoken
from incremental_bpe import Engine


def prompts(path):
    if path:
        with path.open(encoding="utf-8") as trace:
            for line in trace:
                req = json.loads(line)
                yield req["remove_bytes"], req["append"]
    else:
        yield 0, "def hello(): return '世界'\n" * 2048
        for i in range(256):
            yield int(i % 7 == 6), f"line {i} 🌱\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, help='UTF-8 JSONL rows with remove_bytes and append')
    parser.add_argument("--profile", choices=["cl100k_base", "o200k_base"], default="cl100k_base")
    args = parser.parse_args()
    enc = tiktoken.get_encoding(args.profile)
    rows = prompts(args.trace)
    remove, text = next(rows)
    if remove != 0:
        raise ValueError("first row must append to an empty document")
    start = clock()
    with Engine(args.profile) as engine:
        setup = clock() - start
        start = clock()
        with engine.open(text) as session:
            ids = session.snapshot()
            opened = clock() - start
            if ids.tolist() != enc.encode_ordinary(text):
                raise RuntimeError("initial IDs differ")
            updates, full = [], []
            data = text.encode()
            for revision, (remove, append) in enumerate(rows):
                if type(remove) is not int or not 0 <= remove <= len(data):
                    raise ValueError(f"invalid removal at revision {revision}")
                data = data[:len(data) - remove] + append.encode()
                text = data.decode()
                start = clock()
                rev, keep, patch = session.edit(revision, remove, append)
                del ids[keep:]
                ids.extend(patch)
                updates.append(clock() - start)
                start = clock()
                oracle = enc.encode_ordinary(text)
                full.append(clock() - start)
                if rev != revision + 1 or ids.tolist() != oracle or ids != session.snapshot():
                    raise RuntimeError(f"parity failed at revision {revision}")
            if not updates:
                raise ValueError("include at least one update after initialization")

            def summary(samples):
                return {"median_ns": median(samples), "p95_ns": sorted(samples)[math.ceil(.95 * len(samples))-1]}

            print(json.dumps(dict(profile=args.profile, backend=engine.backend, edits=len(updates),
                                  engine_ns=setup, open_with_snapshot_ns=opened, patch=summary(updates),
                                  tiktoken_full=summary(full), mismatches=0,
                                  process_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None)))


if __name__ == "__main__":
    main()
