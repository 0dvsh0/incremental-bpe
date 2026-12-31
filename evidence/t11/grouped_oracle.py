"""Compare every grouped request directly with tiktoken, outside timing."""
from pathlib import Path
import sys, os
import json
import tiktoken
import incremental_bpe
if not __debug__:
    raise SystemExit("Assertions required")
sys.path.insert(0, str(Path.cwd() / "scripts"))
import serving_replay as sr
import workload
from audit_cached_baseline import CachedGiga
from bench_python import full_encoder
from array import array

ref = tiktoken.get_encoding("cl100k_base")
encode = full_encoder("gigatoken")
traces = workload.load()
with incremental_bpe.Engine(backend="blood", bulk_vocab=os.environ["IBPE_TIKTOKEN_FILE"]) as engine:
    for name in ("coding_1m", "real_1m"):
        trace = traces[name]
        turns = sr.requests(trace)
        text = trace.init
        with engine.open(text) as doc:
            states = [(doc, doc.snapshot())]
            original = doc._bulk
            sizes = []
            def counted(data):
                sizes.append(len(data))
                return original(data)
            doc._bulk = counted
            for block in (256, 512, 1024):
                cache = CachedGiga(encode, block)
                states.append((cache, cache.open(text)))
            for i, (body, op) in enumerate(turns):
                req = json.loads(body)
                width, tail = req["remove_bytes"], req["append"].encode()
                text = text[:len(text) - width] + tail
                oracle = array("I")
                oracle.frombytes(ref.encode_to_numpy(text.decode(), disallowed_special=()).tobytes())
                assert workload.id_hash(oracle) == op.digest
                for session, ids in states:
                    rev, keep, patch = session.edit(req["revision"], width, tail)
                    assert rev == i+1 and 0 <= keep <= len(ids)
                    del ids[keep:]
                    ids.extend(patch)
                    assert ids == oracle, (name, i, type(session))
            assert len(turns) == 200 and doc.snapshot() == oracle
            print(name, len(turns), "grouped edits, hybrid and three cached controls matched tiktoken", len(sizes), "bulk calls", flush=True)
