"""Exercise the installed package. Set IBPE_EDITS to expand the oracle run."""
import json
import os
import random
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import incremental_bpe as bpe

PROFILES = ("cl100k_base", "o200k_base")


class PublicAPI(unittest.TestCase):
    def test_codec(self):
        for profile, hello, end in zip(PROFILES, (15339, 24912), (100257, 199999)):
            with self.subTest(profile=profile), bpe.Engine(profile) as engine:
                self.assertEqual(engine.backend, os.getenv("IBPE_BACKEND", engine.backend))
                self.assertEqual(engine.encode("hello").tolist(), [hello])
                self.assertEqual(engine.decode([end]), "<|endoftext|>")
                self.assertNotEqual(engine.encode("<|endoftext|>").tolist(), [end])
                texts = ["", "hello", "\0", "👩🏽‍💻", "é", "你好", "مرحبا", "🌊" * 1024, " " * 129]
                for text, ids in zip(texts, engine.encode_batch(texts), strict=True):
                    self.assertEqual(engine.count(text), len(ids))
                    self.assertEqual(engine.encode(text.encode()), ids)
                    self.assertEqual(engine.decode_bytes(ids), text.encode())
                    self.assertEqual(engine.decode(ids), text)
                self.assertEqual(engine.decode_bytes([94]), b"\xa1")
                self.assertEqual(engine.decode([94]), "\ufffd")
                with self.assertRaises(UnicodeDecodeError):
                    engine.decode([94], "strict")
                for bad in [-1, 2**32, 2**32 - 1, end - 1]:
                    self.reject(bpe.INVALID_TOKEN, engine.decode, [bad])
                self.reject(bpe.INVALID_UTF8, engine.open, b"\x80")
        self.reject(bpe.UNSUPPORTED_PROFILE, bpe.Engine, "unknown")

    def reject(self, code, call, *args):
        with self.assertRaises(bpe.IbpeError) as error:
            call(*args)
        self.assertEqual(error.exception.status, code)

    def test_markers(self):
        for profile, end in zip(PROFILES, (100257, 199999)):
            with bpe.Engine(profile, allowed_special={"<|endoftext|>"}) as engine:
                with engine.open("hi<|endof") as s:
                    ids = s.snapshot()
                    rev, keep, tail = s.edit(0, 0, "text|><|endofprompt|>")
                    self.assertIn(end, tail)
                    self.assertEqual(ids[:keep] + tail, s.snapshot())
                    self.assertGreater(s.token_count, 3)
                    s.edit(rev, len("><|endofprompt|>"), "")
                    self.assertNotIn(end, s.snapshot())
            with self.assertRaises(ValueError):
                bpe.Engine(profile, allowed_special=["<|bogus|>"])

    def test_lifetime(self):
        for profile in PROFILES:
            for allowed in [(), "all"]:
                with bpe.Engine(profile, allowed_special=allowed) as engine:
                    s = engine.open("café")
                    expected = engine.encode("café!")
                self.reject(bpe.INVALID_HANDLE, engine.open, "x")
                self.reject(bpe.INVALID_HANDLE, engine.close)
                with s:
                    original = s.snapshot()
                    for code, args in [(bpe.INVALID_UTF8, (0, 0, b"\xff")),
                                       (bpe.STALE_REVISION, (1, 0, "")),
                                       (bpe.INVALID_BOUNDARY, (0, -1, "")),
                                       (bpe.INVALID_BOUNDARY, (0, 1, "")),
                                       (bpe.INVALID_BOUNDARY, (0, 6, ""))]:
                        self.reject(code, s.edit, *args)
                        self.assertEqual((s.revision, s.snapshot()), (0, original))
                    s.edit(0, 0, "!")[2].append(42)
                    self.assertEqual(s.snapshot(), expected)
                    s.edit(1, 0, "")[2].append(42)
                    self.assertFalse(s.edit(2, 0, "")[2])
                self.reject(bpe.INVALID_HANDLE, s.close)
                self.reject(bpe.INVALID_HANDLE, s.snapshot)

    def test_races(self):
        for profile in PROFILES:
            with bpe.Engine(profile) as engine, engine.open() as s:
                barrier = Barrier(8)

                def edit(i):
                    barrier.wait()
                    try:
                        s.edit(0, 0, str(i))
                        return i
                    except bpe.IbpeError as e:
                        self.assertEqual(e.status, bpe.STALE_REVISION)

                with ThreadPoolExecutor(8) as pool:
                    winner, = [w for w in pool.map(edit, range(8)) if w is not None]
                    self.assertEqual(s.snapshot(), engine.encode(str(winner)))

                    def open_or_close(i):
                        barrier.wait()
                        if i == 0:
                            engine.close()
                            return
                        try:
                            session = engine.open(str(i))
                        except bpe.IbpeError as e:
                            self.assertEqual(e.status, bpe.INVALID_HANDLE)
                        else:
                            with session:
                                self.assertEqual(session.token_count, 1)

                    list(pool.map(open_or_close, range(8)))

    def test_isolation(self):
        for profile in PROFILES:
            with bpe.Engine(profile, max_bytes=1200000) as e:
                with e.open("first", isolated=True) as s:
                    child = s._child
                    ids = s.snapshot()
                    tail = " hi" * 350000
                    rev, keep, patch = s.edit(0, 0, tail)
                    self.assertEqual(ids[:keep] + patch, e.encode("first" + tail))
                    self.reject(bpe.STALE_REVISION, s.edit, 0, 0, "")
                    self.reject(bpe.LIMIT, s.edit, 1, 0, "a" * 200000)
                    s.edit(1, len(tail), " ok")
                    s.compact()
                    self.assertEqual(s.snapshot_with_revision(), (2, e.encode("first ok")))
                self.assertEqual(child.poll(), 0)
                self.reject(bpe.INVALID_HANDLE, s.snapshot)
        with bpe.Engine() as e, e.open("a", isolated=True) as s:
            s._child.terminate()
            s._child.wait(timeout=10)
            with self.assertRaises(RuntimeError):
                s.snapshot()
            self.reject(bpe.INVALID_HANDLE, s.edit, 0, 0, "b")

    def test_limits_and_compaction(self):
        for profile in PROFILES:
            for markers in [(), "all"]:
                with bpe.Engine(profile, max_bytes=8, allowed_special=markers) as e:
                    self.reject(bpe.LIMIT, e.open, "x" * 9)
                    with e.open("abc") as s:
                        self.reject(bpe.LIMIT, s.edit, 0, 0, "123456")
                        self.assertEqual(s.snapshot_with_revision(), (0, e.encode("abc")))
                        s.edit(0, 1, "123456")
                        s.compact()
                        self.assertEqual(s.snapshot_with_revision(), (1, e.encode("ab123456")))
                        s.edit(1, 8, "")
                        s.compact()
                        self.assertEqual(s.snapshot_with_revision(), (2, e.encode("")))
                    self.reject(bpe.INVALID_HANDLE, s.compact)

    def test_incremental_fences(self):
        for profile in PROFILES:
            for allowed in [(), "all"]:
                text = ("a Z 99 abc\n<|endoftext|>" * 1200) + " a b"
                with bpe.Engine(profile, allowed_special=allowed) as e, e.open(text) as s:
                    if hasattr(s, "_cuts"):
                        self.assertGreater(len(s._cuts), 20)
                        old = s._codec.encode
                        from unittest.mock import patch
                        with patch.object(s._codec, "encode", wraps=old) as calls:
                            s.edit(0, 0, "c")
                        self.assertLess(sum(len(c.args[0]) for c in calls.call_args_list), 1024)
                        text += "c"
                        fence = s._cuts[3][0]
                        s.edit(1, len(text) - fence - 1, "9<|endoftext|>")
                        text = text[:fence + 1] + "9<|endoftext|>"
                    else:
                        s.edit(0, 1, "c")
                        text = text[:-1] + "c"
                    self.assertEqual(s.snapshot(), e.encode(text))
                with bpe.Engine(profile, incremental=False, allowed_special=allowed) as ref:
                    with ref.open(text) as doc:
                        doc.edit(0, 0, "x")
                        self.assertEqual(doc.snapshot(), ref.encode(text + "x"))

    def test_cli(self):
        requests = [{"op": "edit", "revision": 0, "remove_bytes": 0, "append": "hello"},
                    {"op": "edit", "revision": 0, "remove_bytes": 0, "append": "x"},
                    {}, {"op": "snapshot"}, {"op": "decode", "ids": [15339]}]
        data = "".join(json.dumps(r) + "\n" for r in requests)
        out = subprocess.check_output([sys.executable, "-I", "-m", "incremental_bpe"],
                                      input=data.encode())
        a, b, c, d, e = map(json.loads, out.splitlines())
        self.assertEqual(a["replacement_ids"], [15339])
        self.assertEqual(b["status"], bpe.STALE_REVISION)
        self.assertIn("error", c)
        self.assertEqual(d, {"revision": 1, "ids": [15339]})
        self.assertEqual(e, {"text": "hello"})


@unittest.skipUnless(os.getenv("IBPE_TIKTOKEN_FILE") and not bpe._PORTABLE,
                     "requires local cl100k vocabulary and native wheel")
class GroupedEdits(unittest.TestCase):
    def setUp(self):
        import importlib.util
        if importlib.util.find_spec("gigatoken") is None:
            self.skipTest("requires gigatoken 0.11.0")
        self.path = os.environ["IBPE_TIKTOKEN_FILE"]

    def test_refusals(self):
        for opts in (dict(profile="o200k_base"), dict(allowed_special="all"),
                     dict(incremental=False)):
            with self.assertRaises(ValueError):
                bpe.Engine(bulk_vocab=self.path, **opts)
        with self.assertRaises(ValueError):
            bpe.Engine(bulk_vocab=__file__)
        with bpe.Engine(bulk_vocab=self.path, max_bytes=2048) as e, e.open("\u00e9") as s:
            before = s.snapshot()
            for status, rev, n, data in [
                    (bpe.STALE_REVISION, 1, 0, b"ab " * 200),
                    (bpe.INVALID_BOUNDARY, 0, 1, b"ab " * 200),
                    (bpe.INVALID_UTF8, 0, 0, b"ab " * 200 + b"\xff"),
                    (bpe.LIMIT, 0, 0, b"ab " * 800)]:
                with self.assertRaises(bpe.IbpeError) as exc:
                    s.edit(rev, n, data)
                self.assertEqual(exc.exception.status, status)
                self.assertEqual(s.snapshot_with_revision(), (0, before))
            # Force invalid IDs to prove the accelerated path actually ran.
            saved = s._bulk
            s._bulk = lambda text: bpe.array("I", [100256])
            with self.assertRaises(bpe.IbpeError) as exc:
                s.edit(0, 0, "ab " * 200)
            self.assertEqual(exc.exception.status, bpe.INTERNAL)
            self.assertEqual(s.snapshot_with_revision(), (0, before))
            s._bulk = saved
            s.edit(0, 0, "ab " * 200)
            self.assertEqual(s.snapshot(), e.encode("\u00e9" + "ab " * 200))

    def test_shared_bulk_encoder(self):
        import tiktoken
        ref = tiktoken.get_encoding("cl100k_base")
        ready = Barrier(8)
        with bpe.Engine(bulk_vocab=self.path) as engine:
            def writer(n):
                data = ("key %d x=y+1\n" % n) * 300
                expected = ref.encode_ordinary(data)
                with engine.open() as s:
                    ready.wait(timeout=20)
                    for i in range(30):
                        s.edit(i, len(data) if i else 0, data)
                        self.assertEqual(s.snapshot().tolist(), expected)
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(writer, range(8)))

    def test_unicode_fallback(self):
        import tiktoken
        ref = tiktoken.get_encoding("cl100k_base")
        with bpe.Engine(bulk_vocab=self.path) as engine:
            for cp in (0x88f, 0xc5c, 0xcdc, 0xa7ce, 0x10940, 0x11de0, 0x332d8):
                data = "a " * 260 + chr(cp) + "_a"
                with engine.open() as session:
                    session.edit(0, 0, data)
                    self.assertEqual(session.snapshot().tolist(), ref.encode_ordinary(data))

    def test_mixed_edits(self):
        import tiktoken
        ref = tiktoken.get_encoding("cl100k_base")
        rng = random.Random(31071)
        atoms = ["'re", "'S", "  ", "X", "\u00e9", "\n", "\t", "1234", "__", "\u4e2d", "a ",
                 "a1", "a?", "\u0301", "<|endoftext|>", "rocket \U0001f680", "\x00"]
        text = "can't"
        with bpe.Engine(bulk_vocab=self.path) as e, e.open(text) as s:
            ids = s.snapshot()
            for i in range(400):
                if i % 8 == 0:
                    s.compact()
                stop = rng.randrange(len(text) + 1) if i % 3 else len(text)
                part = "".join(rng.choices(atoms, k=[1, 230, 400, 0][i % 4]))
                tail = part.encode() if i % 5 else part
                rev, keep, patch = s.edit(i, len(text[stop:].encode()), tail)
                text = text[:stop] + part
                self.assertEqual(rev, i+1)
                self.assertLessEqual(keep, len(ids))
                ids = ids[:keep] + patch
                self.assertEqual(ids, s.snapshot())
                self.assertEqual(ids.tolist(), ref.encode_ordinary(text), i)


class Differential(unittest.TestCase):
    def test_tiktoken(self):
        import tiktoken
        rng = random.Random(20261230)
        atoms = [" ", "\n", "\r\n", "\t", "0", "1234", "Aa", "Z", "'s", "'LL", "'re",
                 "é", "\u0301", "\u200d", "अनु", "اب", "中", "😎", "___", "///", "a b",
                 " x ", "<|endoftext|>", "<|endofprompt|>", "<|fim_prefix|>", "\x00", "\u00a0"]
        for profile in PROFILES:
            enc = tiktoken.get_encoding(profile)
            for allowed in (set(), {"<|endoftext|>"}, "all"):
                with bpe.Engine(profile, allowed_special=allowed) as engine:
                    text = "hello 世界 " + "".join(sorted(enc.special_tokens_set))
                    with engine.open(text) as session:
                        ids = session.snapshot()
                        oracle = lambda: enc.encode(text, allowed_special=allowed, disallowed_special=())
                        self.assertEqual(ids.tolist(), oracle())
                        n = int(os.environ.get("IBPE_EDITS", 500)) if not allowed else 250
                        for rev in range(n):
                            cut = max(0, len(text) - rng.randrange(8))
                            append = "".join(rng.choices(atoms, k=rng.randrange(5)))
                            new_rev, keep, tail = session.edit(rev, len(text[cut:].encode()), append)
                            text = text[:cut] + append
                            self.assertLessEqual(keep, len(ids))
                            del ids[keep:]
                            ids.extend(tail)
                            self.assertEqual(new_rev, rev + 1)
                            self.assertEqual(ids.tolist(), oracle(), (profile, rev, repr(text)))
                            self.assertEqual(session.snapshot(), ids)
                            self.assertEqual(session.token_count, len(ids))
                            if rev % 32 == 0:
                                self.assertEqual(engine.encode(text), ids)
                                self.assertEqual(engine.decode(ids), text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
