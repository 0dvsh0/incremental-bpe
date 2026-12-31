"""Exercise rollback, retries and exact edits near the two fast-piece limits."""
from pathlib import Path
import sys
import random
import string
import tiktoken
import incremental_bpe

if not __debug__:
    raise SystemExit("Assertions must be enabled")
sys.path.insert(0, str(Path.cwd() / "bindings"))
import ibpe

rng = random.Random(20261231)
ref = tiktoken.get_encoding("cl100k_base")
lib = ibpe.Library()
steps = 0
with incremental_bpe.Engine(backend="blood") as engine:
    for n in (23, 24, 25, 64, 126, 127, 128, 129, 130, 255, 256, 257, 513, 2049):
        for _ in range(12):
            word = "".join(rng.choices(string.ascii_letters, k=n))
            for chunk in (word, "界" * (n // 3) + "z" * (n % 3), "!" * n, " " * n):
                assert len(chunk.encode()) == n
                text = "alpha 42\n"
                ids = ref.encode_ordinary(text)
                with lib.open("cl100k_base", text) as raw, engine.open(text) as doc:
                    assert list(doc.snapshot()) == list(raw.snapshot()) == ids
                    for i, (remove, part) in enumerate([
                            (0, "xyz\n" + chunk + "\n" + word + "é"),
                            (1, "Q"), (0, "\U00010400"), (2, "W"), (n, word),
                            (n + 2, "\nZ"), (1, "a" * 129 + "\n!"), (130, "猫")]):
                        doc.compact()
                        raw.compact()
                        width = len(text[len(text)-remove:].encode())
                        text = text[:len(text)-remove] + part
                        expected = ref.encode_ordinary(text)
                        status = lib.raw_edit(raw.handle, i, width, part.encode(), None, 0)[0]
                        assert status == ibpe.STATUS_NEED_SPACE, (n, i, status)
                        assert raw.current_revision() == i and list(raw.snapshot()) == ids
                        for session in (doc, raw):
                            rev, keep, tail = session.edit(i, width, part.encode())
                            assert rev == i + 1 and 0 <= keep <= len(ids)
                            assert ids[:keep] + list(tail) == list(session.snapshot()) == expected
                        assert lib.raw_edit(raw.handle, i, 0, b"x", None, 0)[0] == ibpe.STATUS_STALE_REVISION
                        assert raw.current_revision() == i + 1 and list(raw.snapshot()) == expected
                        ids = expected
                        steps += 1
lib.close()
print(dict(steps=steps, need_space=steps, stale=steps, mismatches=0))
