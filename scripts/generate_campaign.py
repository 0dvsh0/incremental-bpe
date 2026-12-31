#!/usr/bin/env python3
"""Generate a deterministic edit campaign with tiktoken oracle snapshots.

Output format (little-endian), consumed by campaign_runner.blood:

    "IBPE" u32 version=1 u32 session_count
    per session:
        u16 name_len, name bytes, u32 init_len, init bytes, u32 op_count
        per op:
            u8 kind (0=valid edit, 1=invalid boundary, 2=stale revision)
            u64 remove_bytes
            u32 append_len, append bytes
            kind 0 only: u32 token_count, u32 tokens[token_count]

Run from the project root:

    python scripts/generate_campaign.py
"""

from __future__ import annotations

import hashlib
import json
import random
import struct
from pathlib import Path

import tiktoken

ENC_NAME = "cl100k_base"
VERSION = 1
SEED = 20261230
TARGET_VALID_EDITS = 100_000


def boundaries(data: bytes) -> list[int]:
    """Byte offsets that are valid UTF-8 boundaries in well-formed data."""
    out = [0]
    for i, b in enumerate(data):
        if (b & 0xC0) != 0x80:
            out.append(i)
    out.append(len(data))
    # Deduplicate while keeping order (len(data) already appears from the loop
    # when non-empty).
    uniq = []
    last = -1
    for x in out:
        if x != last:
            uniq.append(x)
            last = x
    return uniq


SMALL_ADVERSARIAL = [
    "a",
    "\u00e9",
    "\u00e9a",
    "a\u00e9",
    "  a  b  ",
    "a   ",
    "   ",
    "\r\n",
    "line\r\n",
    "it's",
    "don't",
    "123456",
    "1 22 333 4444",
    "!!!",
    "!!\r\n",
    "a\n\n\nb",
    "\U0001f642\U0001f44d",
    "\U0001f468\u200d\U0001f469\u200d\U0001f467",
    "e\u0301",
    "\u4e16\u754c",
    "caf\u00e9",
    "x\u0301\ny",
    "<|endoftext|>",
    "a<|endofprompt|>b",
    "    ",
    "\t\n \r\n",
    "foo_bar_baz",
    "a.b.c",
    "'s",
    "''",
    "a\u00a0b",
    "a\u200bb",
    "a\u3000b",
    "\u00e9\u00e8",
    "a\u0301\u0302",
    "\U0001f600a",
    "a\U0001f600",
    "don't we're they'll",
    "01234567890123456789",
    "word\u00a0\u00a0word",
    "  \r\n  \r\n  ",
    "\u00a0\u2003\t",
]

APPEND_VARIANTS = ["", "a", " ", "\n", "1", "\u00e9", "\U0001f680", "'s", "  b"]


FRAGMENTS = [
    "the", "quick", "brown", "fox", " jumps", " over", " lazy", " dog",
    "fn", "main", "()", " {", "\n", "    ", "let", " x", " =", " 42", ";",
    "\r\n", "\t", "// comment", "tokenizer", "incremental", "_bpe",
    "it's", "DON'T", "we'll", "I've", "'s", "'t", "123", "4567", "89",
    "!!!", "...", "???", "->", "=>", "::", "/*", "*/", "<|endoftext|>",
    "<|fim_prefix|>", "snake_case", "CamelCase", "path/to/file.rs",
    "caf\u00e9", "na\u00efve", "\u4e16\u754c", "\u3053\u3093\u306b\u3061\u306f",
    "\u041f\u0440\u0438\u0432\u0435\u0442", "\u0645\u0631\u062d\u0628\u0627",
    "\U0001f600", "\U0001f680", "\U0001f44d\U0001f3fd",
    "\U0001f469\u200d\U0001f4bb", "e\u0301", "a\u0301\u0302", "\u00a0",
    "\u200b", "\u3000", "\r", "\n\n", "   ", "\t\t",
]

ASCII_FRAGMENT_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.,;:!?()-+*/=<>[]{}'\" \t\n\r"


def synth_doc(kind: int, target_bytes: int, rng: random.Random) -> str:
    """Synthetic coding-session text of roughly target_bytes."""
    if kind == 0:
        unit = (
            "fn parse_{i}(input: [u8]) -> Option<u32> {{\n"
            "    // step {i}: {word} and {word2}\n"
            "    let value = input.len() * {n} + {m};\n"
            "    if value > {lim} {{ return .None }}\n"
            "    .Some(value)\n"
            "}}\r\n"
        )
        words = ["alpha", "bravo", "caf\u00e9", "\u4e16\u754c", "token", "merge"]
        parts = []
        i = 0
        size = 0
        while size < target_bytes:
            piece = unit.format(
                i=i,
                word=rng.choice(words),
                word2=rng.choice(words),
                n=rng.randrange(1000),
                m=rng.randrange(100),
                lim=rng.randrange(10000),
            )
            parts.append(piece)
            size += len(piece.encode("utf-8"))
            i += 1
        return "".join(parts)[:target_bytes] if target_bytes < 200 else "".join(parts)
    if kind == 1:
        unit = (
            "The report notes: na\u00efve caf\u00e9, \u4e16\u754c, \u041f\u0440\u0438\u0432\u0435\u0442, "
            "\U0001f680 \U0001f469\u200d\U0001f4bb, <|endoftext|>, 1234567890, it's "
            "\"quoted\" (nested [brackets]) -- don't split!!\r\n"
            "\tindented line with trailing spaces   \n\n"
        )
        parts = []
        size = 0
        while size < target_bytes:
            parts.append(unit)
            size += len(unit.encode("utf-8"))
        return "".join(parts)
    # kind == 2: long runs and repeated punctuation
    parts = []
    size = 0
    choices = [
        "a" * 180,
        " " * 170,
        "\n" * 90,
        "9" * 150,
        "!" * 140,
        "word " * 40,
        "\u00e9" * 60,
        "\U0001f680" * 30,
        "x_y_z " * 30,
    ]
    while size < target_bytes:
        piece = rng.choice(choices)
        parts.append(piece)
        size += len(piece.encode("utf-8"))
    return "".join(parts)


class CampaignWriter:
    def __init__(self, path: Path):
        self.f = path.open("wb")
        self.hash = hashlib.sha256()
        self.sessions = 0
        self.ops = 0
        self.valid_ops = 0
        self.invalid_ops = 0
        self.stale_ops = 0
        self.total_expected_tokens = 0
        self.session_meta = []
        self._write(b"IBPE")
        self._u32(VERSION)
        self._u32(0)  # session_count placeholder, patched at offset 8

    def _write(self, b: bytes) -> None:
        self.f.write(b)
        self.hash.update(b)

    def _u8(self, x: int) -> None:
        self._write(struct.pack("<B", x))

    def _u16(self, x: int) -> None:
        self._write(struct.pack("<H", x))

    def _u32(self, x: int) -> None:
        self._write(struct.pack("<I", x))

    def _u64(self, x: int) -> None:
        self._write(struct.pack("<Q", x))

    def write_session_header(self, name: str, init: bytes, op_count: int) -> None:
        nb = name.encode("ascii")
        self._u16(len(nb))
        self._write(nb)
        self._u32(len(init))
        self._write(init)
        self._u32(op_count)
        self.sessions += 1

    def write_op(
        self,
        kind: int,
        remove_bytes: int,
        append: bytes,
        expected_ids: list[int] | None = None,
    ) -> None:
        self._u8(kind)
        self._u64(remove_bytes)
        self._u32(len(append))
        self._write(append)
        self.ops += 1
        if kind == 0:
            assert expected_ids is not None
            self.valid_ops += 1
            self._u32(len(expected_ids))
            self._write(struct.pack(f"<{len(expected_ids)}I", *expected_ids))
            self.total_expected_tokens += len(expected_ids)
        elif kind == 1:
            self.invalid_ops += 1
        else:
            self.stale_ops += 1

    def close(self) -> dict:
        self.f.close()
        return {
            "sessions": self.sessions,
            "ops": self.ops,
            "valid_ops": self.valid_ops,
            "invalid_boundary_ops": self.invalid_ops,
            "stale_revision_ops": self.stale_ops,
            "expected_tokens": self.total_expected_tokens,
            "sha256": self.hash.hexdigest(),
            "session_meta": self.session_meta,
        }


def choose_fragment(rng: random.Random) -> bytes:
    r = rng.random()
    if r < 0.15:
        n = rng.randrange(0, 40)
        return "".join(rng.choice(ASCII_FRAGMENT_CHARS) for _ in range(n)).encode("utf-8")
    if r < 0.45:
        return "".join(rng.choice(FRAGMENTS) for _ in range(rng.randrange(2, 7))).encode("utf-8")
    f = rng.choice(FRAGMENTS)
    if rng.random() < 0.35:
        f = f + rng.choice(FRAGMENTS)
    return f.encode("utf-8")


def generate_random_ops(
    writer: CampaignWriter,
    enc: tiktoken.Encoding,
    rng: random.Random,
    name: str,
    init: str,
    valid_edits: int,
    invalid_every: int = 250,
) -> None:
    init_bytes = init.encode("utf-8")
    # Pre-generate operations and oracle snapshots, then write with op_count.
    ops: list[tuple[int, int, bytes, list[int] | None]] = []
    text = init_bytes
    revision = 0
    # Estimate op count including injected invalid/stale ops.
    for i in range(valid_edits):
        if invalid_every > 0 and i > 0 and i % invalid_every == 0:
            # Pick an invalid boundary inside a multibyte character if present,
            # otherwise remove too many bytes.
            bnds = boundaries(text)
            bad_remove = None
            for cut in bnds:
                if cut + 1 < len(text) and (text[cut + 1] & 0xC0) == 0x80:
                    bad_remove = len(text) - (cut + 1)
                    break
            if bad_remove is None:
                bad_remove = len(text) + 1
            app = choose_fragment(rng) if rng.random() < 0.5 else b""
            ops.append((1, bad_remove, app, None))
            # Expect InvalidBoundary: state unchanged.

            # Stale revision: use revision - 1 when possible, else revision + 1.
            stale_rev = revision - 1 if revision > 0 else revision + 1
            app2 = choose_fragment(rng) if rng.random() < 0.5 else b""
            ops.append((2, 0, app2, None))

        bnds = boundaries(text)
        # Removal: mostly a small suffix, sometimes large, sometimes zero.
        mode = rng.random()
        if mode < 0.20:
            keep = len(text)
        elif mode < 0.55:
            keep = rng.choice(bnds)
            if len(text) - keep > 96:
                # Prefer a cut near the end for small removals.
                near = [b for b in bnds if len(text) - 96 <= b <= len(text)]
                keep = rng.choice(near)
        elif mode < 0.85:
            keep = rng.choice(bnds)
        else:
            keep = rng.choice(bnds)
        remove_bytes = len(text) - keep

        if rng.random() < 0.10:
            append = b""
        else:
            append = choose_fragment(rng)
            if rng.random() < 0.25:
                append += choose_fragment(rng)

        new_text = text[:keep] + append
        new_str = new_text.decode("utf-8")
        ids = enc.encode_ordinary(new_str)
        ops.append((0, remove_bytes, append, ids))
        text = new_text
        revision += 1

    writer.write_session_header(name, init_bytes, len(ops))
    for kind, remove_bytes, append, ids in ops:
        writer.write_op(kind, remove_bytes, append, ids)
    writer.session_meta.append({
        "name": name,
        "init_bytes": len(init_bytes),
        "valid_edits": valid_edits,
        "ops": len(ops),
        "final_bytes": len(text),
    })


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    fixtures = root / "fixtures"
    fixtures.mkdir(exist_ok=True)
    out_path = fixtures / f"campaign_seed{SEED}.bin"
    meta_path = fixtures / f"campaign_seed{SEED}.meta.json"
    rng = random.Random(SEED)
    enc = tiktoken.get_encoding(ENC_NAME)

    writer = CampaignWriter(out_path)

    # 1) Exhaustive cuts on small adversarial strings with several appends.
    exhaustive_edits = 0
    for si, text in enumerate(SMALL_ADVERSARIAL):
        raw = text.encode("utf-8")
        bnds = boundaries(raw)
        for ci, cut in enumerate(bnds):
            for ai, append in enumerate(APPEND_VARIANTS):
                if cut == len(raw) and append == "":
                    continue  # no-op duplicate, covered by random sessions
                remove = len(raw) - cut
                new = raw[:cut] + append.encode("utf-8")
                ids = enc.encode_ordinary(new.decode("utf-8"))
                name = f"exh_{si:02d}_{ci:02d}_{ai:02d}"
                writer.write_session_header(name, raw, 1)
                writer.write_op(0, remove, append.encode("utf-8"), ids)
                writer.session_meta.append({
                    "name": name,
                    "init_bytes": len(raw),
                    "valid_edits": 1,
                    "ops": 1,
                    "final_bytes": len(new),
                })
                exhaustive_edits += 1

    # 2) Seeded random small/medium sessions.
    random_edits = 0
    small_initial = [
        b"Hello, world!",
        b"fn main() {\n    let x = 1;\n}\n",
        b"caf\xc3\xa9 na\xc3\xafve \xe4\xb8\x96\xe7\x95\x8c \xf0\x9f\x9a\x80",
        b"it's 1234567890 !!!\r\n  \t<|endoftext|>",
        b"a   b\n\n\nc\r\n\r\n",
        b"",
        b" ",
        b"x",
    ]
    # 40 small sessions x 1400 valid edits = 56,000
    for si in range(40):
        init = small_initial[si % len(small_initial)]
        if si % 4 == 0:
            init = synth_doc(si % 3, 128 + 16 * (si % 8), rng).encode("utf-8")[:300]
        # Ensure valid UTF-8 after slicing.
        while True:
            try:
                init_s = init.decode("utf-8")
                break
            except UnicodeDecodeError:
                init = init[:-1]
        edits = 1400
        generate_random_ops(writer, enc, rng, f"small_{si:02d}", init_s, edits)
        random_edits += edits

    # 3) Medium sessions 2..8 KiB, 800 edits each x 12 = 9,600
    for si in range(12):
        target = [2048, 3072, 4096, 6144, 8192][si % 5]
        init_s = synth_doc(si % 3, target, rng)
        if len(init_s.encode("utf-8")) > target + 400:
            # Re-slice at a valid UTF-8 boundary near target bytes.
            b = init_s.encode("utf-8")
            cut = boundaries(b)
            target_boundary = max(c for c in cut if c <= target)
            init_s = b[:target_boundary].decode("utf-8")
        edits = 800
        generate_random_ops(writer, enc, rng, f"medium_{si:02d}", init_s, edits)
        random_edits += edits

    # 4) Large sessions: 64 KiB x 60 edits x 2; 1 MiB x 6 edits x 2.
    for si in range(2):
        init_s = synth_doc(si % 3, 64 * 1024, rng)
        b = init_s.encode("utf-8")
        if len(b) > 70 * 1024:
            cut = boundaries(b)
            tb = max(c for c in cut if c <= 64 * 1024)
            init_s = b[:tb].decode("utf-8")
        edits = 60
        generate_random_ops(writer, enc, rng, f"large64k_{si:02d}", init_s, edits, invalid_every=0)
        random_edits += edits
    large_docs = [synth_doc(0, 1024 * 1024, rng), synth_doc(1, 1024 * 1024, rng)]
    for si, doc in enumerate(large_docs):
        b = doc.encode("utf-8")
        cut = boundaries(b)
        tb = max(c for c in cut if c <= 1024 * 1024)
        doc = b[:tb].decode("utf-8")
        edits = 6
        generate_random_ops(writer, enc, rng, f"large1m_{si:02d}", doc, edits, invalid_every=0)
        random_edits += edits

    # For remaining target, add a few more small sessions to reach >=100k valid.
    total_valid_so_far = exhaustive_edits + random_edits
    extra_sessions = 0
    while total_valid_so_far < TARGET_VALID_EDITS:
        need = TARGET_VALID_EDITS - total_valid_so_far
        edits = min(need, 1200)
        init_s = synth_doc(extra_sessions % 3, 256 + 32 * (extra_sessions % 8), rng)
        generate_random_ops(writer, enc, rng, f"extra_{extra_sessions:02d}", init_s, edits)
        total_valid_so_far += edits
        extra_sessions += 1

    # Patch session count at the file start after closing.
    meta = writer.close()
    # Patch session count at offset 8 (magic 4 + version 4).
    with out_path.open("r+b") as f:
        f.seek(8)
        f.write(struct.pack("<I", meta["sessions"]))

    meta.update({
        "encoding": ENC_NAME,
        "seed": SEED,
        "tiktoken_version": tiktoken.__version__,
        "exhaustive_edits": exhaustive_edits,
        "random_edits": random_edits,
        "extra_sessions": extra_sessions,
        "file": out_path.name,
        "file_bytes": out_path.stat().st_size,
        "target_valid_edits": TARGET_VALID_EDITS,
    })
    # Note: sha256 covers the placeholder session count; recompute file hash.
    h = hashlib.sha256()
    with out_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    meta["sha256"] = h.hexdigest()
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"campaign: sessions={meta['sessions']} ops={meta['ops']} valid={meta['valid_ops']} "
        f"invalid_boundary={meta['invalid_boundary_ops']} stale={meta['stale_revision_ops']} "
        f"expected_tokens={meta['expected_tokens']} bytes={meta['file_bytes']} sha256={meta['sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
