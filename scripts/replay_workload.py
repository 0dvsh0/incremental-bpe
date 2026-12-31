"""Replay every held-out digest and 128 independent tiktoken checks."""
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))


def wheel():
    import incremental_bpe
    import numpy as np
    import tiktoken
    import workload

    enc = tiktoken.get_encoding("cl100k_base")
    rng = random.Random(40231)
    print("consumer", incremental_bpe.__file__, "tiktoken", tiktoken.__version__)
    with incremental_bpe.Engine() as engine:
        for name, t in workload.load().items():
            picks = set()
            if name.endswith("_1m"):
                # Stratify by operation and exclude the original every-250th checks.
                for rollback in (True, False):
                    eligible = [i for i, op in enumerate(t.ops, 1) if i % 250 and bool(op.remove) == rollback]
                    picks.update(rng.sample(eligible, 32))
            text = bytearray(t.init)
            with engine.open(t.init) as session:
                ids = session.snapshot()
                assert len(ids) == t.init_tokens and workload.id_hash(ids) == t.init_digest
                for i, op in enumerate(t.ops, 1):
                    del text[len(text) - op.remove:]
                    text.extend(op.append)
                    rev, keep, new = session.edit(i - 1, op.remove, op.append)
                    assert rev == i and 0 <= keep <= len(ids), (name, i)
                    del ids[keep:]
                    ids.extend(new)
                    assert len(ids) == op.tokens and workload.id_hash(ids) == op.digest, (name, i)
                    if i in picks:
                        truth = enc.encode_ordinary(text.decode())
                        assert np.array_equal(ids, truth) and session.snapshot() == ids, (name, i)
                assert session.snapshot() == ids
            print(name, len(t.ops), "edit digests OK, additional full tiktoken matches", len(picks), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    wheel()
