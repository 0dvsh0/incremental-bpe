#!/usr/bin/env python3
"""Generate immutable cl100k_base ordinary-encoding fixtures with tiktoken.

The Blood implementation is checked against these expected IDs. Every input is
synthetic and owned by this project; only the vocabulary comes from tiktoken
(OpenAI, MIT). Run from the project root:

    python scripts/generate_fixtures.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import tiktoken

ENC_NAME = "cl100k_base"


def curated_cases() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = []

    def add(name: str, text: str) -> None:
        cases.append((name, text))

    # Empty and whitespace edge cases.
    add("empty", "")
    add("space", " ")
    add("two_spaces", "  ")
    add("three_spaces", "   ")
    add("spaces_end_of_word", "a   b")
    add("spaces_end", "a   ")
    add("spaces_before_punct", "a   !")
    add("tab", "\t")
    add("tabs_mixed", "\t \t\t x")
    add("newline", "\n")
    add("crlf", "\r\n")
    add("crlf_lines", "one\r\ntwo\r\nthree\r\n")
    add("lf_lines", "one\ntwo\nthree\n")
    add("cr_only", "one\rtwo\r")
    add("blank_lines", "a\n\n\nb\n\n")
    add("trailing_newlines", "hello\n\n")

    # Every printable ASCII character as a single-character input.
    for code in range(32, 127):
        ch = chr(code)
        add(f"ascii_{code:03d}", ch)

    # ASCII controls and DEL.
    for code in [0, 1, 7, 8, 9, 10, 11, 12, 13, 27, 31, 127]:
        add(f"control_{code:03d}", "x" + chr(code) + "y")

    # Contractions and case variants.
    add("contractions", "it's we're I've they'll I'm he'd it'S WE'RE")
    add("contraction_upper", "IT'S DON'T WE'LL")
    add("apostrophe_only", "'")
    add("apostrophe_word", "rock 'n' roll")
    add("curly_apostrophe", "it\u2019s we\u2019re")

    # Digits and numbers.
    add("digits", "0123456789")
    add("number_1", "1")
    add("number_12", "12")
    add("number_123", "123")
    add("number_1234", "1234")
    add("number_long", "12345678901234567890123456789012345")
    add("number_with_commas", "1,234,567.89")
    add("version", "v0.0.27+2026-12-30")
    add("hex", "0xDEADBEEF")
    add("digits_letters", "abc123def4567ghi")

    # Code-like text.
    add("code_rust", "fn main() {\n    println!(\"hello, world\");\n}\n")
    add("code_python", "def add(a: int, b: int) -> int:\n    return a + b\n")
    add("code_blood", "pub fn main() -> u8 {\n    std.sys.Stdio.write_out(\"ok\")?\n    0\n}\n")
    add("code_json", "{\"key\": [1, 2, 3], \"ok\": true, \"name\": \"value\"}")
    add("code_diff", "diff --git a/x b/x\n@@ -1,2 +1,3 @@\n-old\n+new\n")
    add("markdown", "# Title\n\n- item one\n- item two\n\n`code` and **bold**.\n")
    add("math", "e = mc^2; a/b = c/d; x <= y && y != z;")
    add("paths", "C:\\Users\\name\\file.txt /usr/local/bin/tool ./relative/path")
    add("url", "https://example.com/a/b?c=d&e=f#frag")
    add("html", "<div class=\"x\" data-id='1'>text &amp; more</div>")
    add("xml_entities", "&lt;&gt;&amp;&quot;&apos;")
    add("tabs_indent", "if true {\n\tlet x = 1;\n\t\tlet y = 2;\n}\n")
    add("long_identifier", "this_is_a_very_long_identifier_name_that_keeps_going_" * 8)
    add("long_word", "a" * 300)
    add("long_word_mixed", "supercalifragilisticexpialidocious" * 6)
    add("long_number", "9" * 200)
    add("long_space_run", " " * 130)
    add("long_newline_run", "\n" * 130)
    add("repeated_punct", "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    add("repeated_dots", "........................................")
    add("repeated_dashes", "----------------------------------------")

    # Multilingual text and scripts.
    add("french", "Bonjour, \u00e9l\u00e8ve! O\u00f9 est la biblioth\u00e8que?")
    add("german", "Gr\u00fc\u00dfe aus M\u00fcnchen: Stra\u00dfe, \u00d6l, \u00dcbung.")
    add("spanish", "\u00bfD\u00f3nde est\u00e1 la estaci\u00f3n? \u00a1Muy bien!")
    add("russian", "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440! \u042d\u0442\u043e \u0442\u0435\u0441\u0442.")
    add("greek", "\u0393\u03b5\u03b9\u03ac \u03c3\u03bf\u03c5, \u03ba\u03cc\u03c3\u03bc\u03b5!")
    add("arabic", "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645")
    add("hebrew", "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd")
    add("hindi", "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e")
    add("thai", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e0a\u0e32\u0e27\u0e42\u0e25\u0e01")
    add("chinese", "\u4f60\u597d\uff0c\u4e16\u754c\uff01\u8fd9\u662f\u4e00\u4e2a\u6d4b\u8bd5\u3002")
    add("japanese", "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c\uff01\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3002")
    add("korean", "\uc548\ub155\ud558\uc138\uc694 \uc138\uacc4!")
    add("mixed_cjk", "Hello \u4e16\u754c \u3053\u3093\u306b\u3061\u306f \uc548\ub155 \u041f\u0440\u0438\u0432\u0435\u0442!")
    add("emoji", "Hello \U0001f600\U0001f680\U0001f30d \U0001f469\u200d\U0001f4bb!")
    add("emoji_zwj_family", "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466")
    add("flags", "\U0001f1fa\U0001f1f8 \U0001f1e9\U0001f1ea \U0001f1ef\U0001f1f5")
    add("skin_tones", "\U0001f44d\U0001f3fd \U0001f44b\U0001f3fb")

    # Combining marks and normalization-sensitive strings.
    add("combining_e", "e\u0301")
    add("precomposed_e", "\u00e9")
    add("combining_many", "a\u0300\u0301\u0302\u0303\u0304\u0305\u0306")
    add("combining_word", "cafe\u0301 na\u0308ive")
    add("decomposed_korean", "\u1112\u1161\u11ab\u1100\u1173\u11af")
    add("mixed_combining_emoji", "\U0001f469\U0001f3fd\u200d\U0001f680")

    # Strings that resemble tiktoken special tokens; ordinary encoding must not
    # treat them as special.
    add("special_endoftext", "<|endoftext|>")
    add("special_fim", "<|fim_prefix|><|fim_middle|><|fim_suffix|>")
    add("special_endofprompt", "<|endofprompt|>")
    add("special_like", "<|not_a_special_token|>")
    add("special_embedded", "before <|endoftext|> after")
    add("special_repeated", "<|endoftext|>" * 5)
    add("special_partial", "<|endoftex")

    # Prefix/suffix boundaries commonly exercised by incremental edits.
    add("join_letters", "Hello")
    add("join_words", "Hello world")
    add("join_space_word", "Hello ")
    add("join_punct", "Hello, ")
    add("join_number", "version 12")
    add("join_whitespace", "line   ")
    add("join_newline", "line\n")
    add("join_crlf", "line\r\n")
    add("join_underscore", "snake_")
    add("join_unicode_word", "caf\u00e9")
    add("join_emoji", "\U0001f600")
    add("join_contraction", "it'")
    add("join_contraction_s", "it's")

    # Longer documents assembled from earlier patterns.
    add(
        "document_mixed",
        "Project notes\r\n"
        "================\r\n\r\n"
        "The tokenizer must agree with tiktoken on every edit.\n"
        "Examples: na\u00efve, \u4e16\u754c, \U0001f680, 1234567890, <|endoftext|>.\n"
        "    indented_code(1, 2, 3)\n"
        "\t- tabbed item\n",
    )
    add(
        "document_code",
        "use std.collections;\n\n"
        "pub struct Entry { id: u64, name: str }\n\n"
        "pub fn find(entries: [Entry], id: u64) -> Option<Entry> {\n"
        "    for entry in entries {\n"
        "        if entry.id == id { return .Some(entry) }\n"
        "    }\n"
        "    .None\n"
        "}\n",
    )
    add(
        "document_unicode",
        "\u00c9l\u00e9phant \U0001f418 \u00e0 Paris \u2014 12:30.\n"
        "\u3053\u3093\u306b\u3061\u306f\u3001\u4e16\u754c\uff01\n"
        "\u0417\u0434\u0440\u0430\u0432\u0441\u0442\u0432\u0443\u0439, \u043c\u0438\u0440!\n"
        "e\u0301 vs \u00e9; \U0001f469\u200d\U0001f4bb\n",
    )
    return cases


def main() -> int:
    out_dir = Path(__file__).resolve().parent.parent / "fixtures"
    out_dir.mkdir(parents=True, exist_ok=True)

    enc = tiktoken.get_encoding(ENC_NAME)
    cases = curated_cases()
    names = [name for name, _ in cases]
    if len(names) != len(set(names)):
        raise SystemExit("duplicate fixture name")
    if len(cases) < 100:
        raise SystemExit(f"expected at least 100 fixtures, got {len(cases)}")

    tsv_lines = []
    manifest_cases = []
    for name, text in cases:
        raw = text.encode("utf-8")
        ids = enc.encode_ordinary(text)
        decoded = enc.decode(ids)
        if decoded != text:
            raise SystemExit(f"round-trip failure for {name!r}")
        hex_text = raw.hex() if raw else "-"
        ids_text = ",".join(str(i) for i in ids) if ids else "-"
        tsv_lines.append(f"{name}\t{hex_text}\t{ids_text}\t{len(raw)}\t{len(ids)}\t{len(text)}")
        manifest_cases.append(
            {
                "name": name,
                "text_utf8_hex": raw.hex(),
                "token_count": len(ids),
                "byte_length": len(raw),
            }
        )

    tsv = "\n".join(tsv_lines) + "\n"
    tsv_path = out_dir / "cl100k_fixtures.tsv"
    tsv_path.write_text(tsv, encoding="utf-8", newline="\n")

    manifest = {
        "encoding": ENC_NAME,
        "oracle": "tiktoken.encode_ordinary",
        "tiktoken_version": tiktoken.__version__,
        "python_version": sys.version.split()[0],
        "count": len(cases),
        "fixture_sha256": hashlib.sha256(tsv.encode("utf-8")).hexdigest(),
        "text_sha256": hashlib.sha256(
            "".join(text for _, text in cases).encode("utf-8")
        ).hexdigest(),
        "total_tokens": sum(len(enc.encode_ordinary(t)) for _, t in cases),
        "total_bytes": sum(len(t.encode("utf-8")) for _, t in cases),
        "cases": manifest_cases,
        "rights": "Synthetic inputs authored for this project; vocabulary via tiktoken (MIT).",
    }
    (out_dir / "cl100k_fixtures.meta.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"wrote {len(cases)} fixtures, {manifest['total_tokens']} tokens, "
        f"{manifest['total_bytes']} bytes, sha256={manifest['fixture_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
