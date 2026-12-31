# incremental-bpe

[![Release](https://img.shields.io/github/v/release/0dvsh0/incremental-bpe?sort=semver)](https://github.com/0dvsh0/incremental-bpe/releases/tag/v0.2.0)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11--3.14-blue)](https://www.python.org/)

Keep token IDs in sync with a UTF-8 document as its suffix changes. Each edit returns the number of IDs to keep and a replacement tail. This is useful for long, repeatedly edited prompts when the consumer can apply a patch directly.

**Version 0.2.0** supports ordinary and explicitly allowed special tokens in cl100k_base and o200k_base. Both profiles use the original vocabulary without normalization. Use one session per document. Avoid old 0.1.0 development builds due to shared output buffers across sessions.

## Installation

Download one wheel from [the GitHub release](https://github.com/0dvsh0/incremental-bpe/releases/tag/v0.2.0). Verify its SHA-256 against the release manifest. Install into a fresh CPython 3.11–3.14 environment.

| Host | Wheel suffix | Implementation |
| --- | --- | --- |
| Linux x86-64, glibc 2.36+ | `cp311-abi3-manylinux_2_36_x86_64.whl` | Blood with PyBlood abi3 |
| Linux ARM64, glibc 2.36+ | `cp311-abi3-manylinux_2_36_aarch64.whl` | Blood with PyBlood abi3 |
| macOS 15+, Apple Silicon | `cp311-abi3-macosx_15_0_arm64.whl` | Blood with PyBlood abi3 |
| Windows x64 | `py3-none-win_amd64.whl` | Blood DLL with PyBlood ctypes |
| Other hosts supported by tiktoken 0.12 | `py3-none-any.whl` | Portable incremental Python with tiktoken |

For example, on Linux x86-64 run the following from your downloads directory.

```sh
python -m pip install ./incremental_bpe-0.2.0-cp311-abi3-manylinux_2_36_x86_64.whl
```

The wheels share one package name. Choose one per environment. All wheels embed both vocabularies and can tokenize offline. The portable wheel pulls in tiktoken at installation. Native wheels have no Python runtime dependencies. Use a standard GIL build for abi3. See [building and validation](CONTRIBUTING.md) for the toolchain, tests and benchmarking commands.

## Start a session

```python
from incremental_bpe import Engine

with Engine("cl100k_base") as engine, engine.open("Hello café") as doc:
    ids = doc.snapshot()
    rev, keep, tail = doc.edit(doc.revision, len("é".encode()), "eteria!")
    del ids[keep:]
    ids.extend(tail)
    assert rev == 1 and ids == doc.snapshot()
    assert doc.token_count == len(ids)
    assert engine.decode(ids) == "Hello cafeteria!"
    print(engine.backend, engine.count("hello"), engine.encode_batch(["a", "b"]))
```

A suffix replacement can change a token that began before the edit. Always use the returned `keep`. Deleting the last character can remove more than one byte. Inputs are strings containing Unicode scalar values or valid UTF-8 bytes. There is no normalization. IDs are independent `array("I")` values, usable with `numpy.frombuffer(ids, dtype=numpy.uint32)`.

- `Engine(profile="cl100k_base", backend="auto", allowed_special=())` also supports `o200k_base`. Check `engine.backend` or request `backend="blood"` to require native execution. For an independent full-encode fallback use `Engine(backend="tiktoken", incremental=False)`. With the native distribution, install `tiktoken==0.12.0` and populate its own vocabulary cache for this option.
- `encode`, `count`, and ordered `encode_batch` are convenience operations. Ordinary encoding treats marker spellings as plain text, equivalent to `tiktoken.encode_ordinary`. Pass a set such as `{"<|endoftext|>"}` to recognize specific markers. Other markers stay ordinary. Reserve `allowed_special="all"` for trusted templates. This API does not apply a model's chat template or implement tiktoken's disallowed-marker checks.
- `decode_bytes(ids)` preserves arbitrary token fragments. `decode(ids, errors="replace")` decodes UTF-8 and can use `errors="strict"`. Reject unknown IDs with status 10.
- `open(text="")` starts at revision zero. `edit(revision, remove_bytes, append)` advances the revision once on success, including no-ops. Read `snapshot()` for a copy. Use `snapshot_with_revision()` to read the pair atomically. Concurrent edits using the same expected revision have one winner.
- Use context managers. A shared Python engine accepts concurrent opens. Closing it prevents new calls while in-flight calls can finish. Live sessions survive engine closure. A session serializes edits, snapshots and close. Close sessions promptly, particularly after large documents. Native handle capacity is finite and session scratch storage can retain its high-water allocation. Create engines within each worker process.

## Benchmarks

Measured on Linux x86-64 (WSL2 Ubuntu 24.04, Intel Core i3-12100F), Blood 0.0.27, CPython 3.12.3, single-threaded, over a held-out workload (seed `20261231`, 63,000 edits, 9 traces; `coding_*` synthetic, `real_*` CPython stdlib source). Five alternating runs per configuration; cells are medians across runs and improvements are paired within each run (`1 − candidate / baseline`). Correctness is checked before timing — **0 mismatches** across the 63,000-edit replay and 100,000-edit campaigns per profile. Tables cover `cl100k_base` ordinary encoding; `o200k_base` is correctness-tested but not in these performance tables. Reproduce a comparison with the commands in [CONTRIBUTING.md](CONTRIBUTING.md#reproduce-a-cached-comparison) and `python scripts/pilot.py`.

**Headline:** at 1 MiB, a single-edit update is **99.8% lower p95 than full re-encoding** with GigaToken, and **25–34% lower p95 than a 512-byte prefix cache** over GigaToken. The cache wins when requests group many edits (see below) — measure your own request shape before switching.

### Python update latency vs. full re-encoding

Bringing caller-owned IDs up to date after one suffix edit (`cp311-abi3` + `VocabView` build). The baseline re-encodes the full prompt with GigaToken 0.11.0 and diffs it.

| Workload | incremental-bpe p50 / p95 | GigaToken full re-encode p50 / p95 | p95 reduction (paired) |
| --- | --- | --- | --- |
| Short prompt | 0.93 µs / 8.3 µs | 2.9 µs / 8.3 µs | +2.5% — parity |
| `coding_4k` (4 KiB) | 3.0 µs / 15.1 µs | 20.2 µs / 31.0 µs | **+50.5%** |
| `coding_64k` (64 KiB) | 3.1 µs / 15.9 µs | 304 µs / 584 µs | **+97.3%** |
| `real_64k` (64 KiB) | 1.7 µs / 6.5 µs | 1.19 ms / 2.09 ms | **+99.7%** |
| `coding_1m` (1 MiB) | 4.4 µs / 25.3 µs | 6.00 ms / 9.45 ms | **+99.8%** |
| `real_1m` (1 MiB) | 2.0 µs / 8.1 µs | 3.34 ms / 4.34 ms | **+99.8%** |
| Pathological single word | 2.42 ms / 3.83 ms | 6.19 ms / 9.47 ms | **+59.5%** |

At the native layer (same Blood encoder, patch vs. full encode + diff, independently rerun) p95 was 10.6 µs vs. 27.30 ms on `coding_1m` and 6.5 µs vs. 16.78 ms on `real_1m` — **99.96% lower** in both cases. On long sessions the incremental path rescans ≈109 bytes per edit, skipping 99.99% of the input. In the same matrix, full re-encoding of `real_1m` measured 157.03 ms p95 with `tiktoken` and 116.94 ms with Hugging Face `tokenizers`.

### Vs. a prefix cache (released v0.2.0 wheel)

Full re-encoding is not the bar a production system has to beat — a cached tokenizer is. The downloaded v0.2.0 wheel was compared against an experimental 512-byte-spaced prefix cache over GigaToken (negative means the candidate is slower):

| 1 MiB workload and request shape | incremental-bpe | Control | Paired reduction |
| --- | ---: | ---: | ---: |
| Synthetic, single edit p95 vs. cached | 20.91 µs | 31.63 µs (cache) | **+34.15%** |
| CPython source, single edit p95 vs. cached | 8.23 µs | 10.63 µs (cache) | **+25.49%** |
| CPython source, full-transcript frontend CPU/turn vs. full encode | 2.178 ms | 4.490 ms (full GigaToken) | **+51.18%** |
| CPython source, full-transcript frontend CPU/turn vs. cached | 2.178 ms | 2.198 ms (cache) | +1.24% — parity |
| CPython source, grouped revision CPU (20 edits/request) vs. cached | 58.80 µs | 38.55 µs (cache) | **−50.40% — cache wins** |
| Synthetic, grouped revision CPU (20 edits/request) vs. cached | 157.99 µs | 87.52 µs (cache) | **−81.41% — cache wins** |

### Caveats

- Best fit: long, warm sessions (≥64 KiB) that currently re-encode the whole prompt per edit. Short prompts are at parity; use stateless encoding there.
- **Keep an existing prefix cache when requests group many edits** (20 edits per JSON request here): the cache was 1.5–1.8× faster on turn CPU in that shape.
- Difficult inputs fall back to a full rescan — single huge words, long whitespace runs, periodic text — and the incremental overhead can then make it slower than a plain full encode at the native layer.
- State has a cost: measured session memory was 5.3–8.0× the initial text size (≈5.6–8.4 MB per 1 MiB session). Use `max_bytes`, `compact()`, or an isolated session (below) where the OS must reclaim memory on close.
- Correctness behind the timing: 100,000 valid campaign edits plus 342 invalid cuts and 342 stale revisions per profile, 0 mismatches; hosted CI on CPython 3.11–3.14 across Windows x64, macOS Apple Silicon, Linux x86-64 and ARM64.

### Grouped-edit fix (after v0.2.0, on `main`)

The grouped-edit rows above exposed three avoidable defects, now fixed on `main` for the next release (v0.2.0 wheels do not contain the fix):

- The fast path used to abandon the whole suffix to the general encoder at the first piece over 24 bytes — on grouped coding turns that was **every** turn. It now encodes pieces up to 128 bytes on the fast path and *resumes* the general encoder from the first longer piece instead of re-encoding completed pieces.
- The Python and ctypes wrappers now size the replacement buffer to the append up front, instead of a 256-ID buffer that forced a refused first edit and a full re-encode on the first large edit of a session.

In the original generic-CPU runs, mean native grouped-edit time fell from 110 to 58 µs on `coding_1m` and from 32.5 to 20.8 µs on `real_1m`. Both 100,000-edit correctness campaigns passed.

The two Python controls answer different questions. The interleaved comparison reported about 43% lower grouped CPU against a prefix cache that calls `Engine.encode` for each chunk. Each call includes starting and closing a native session. Against the GigaToken-backed cache, the sequential comparison still used 57% more CPU on synthetic edits and 24% more on CPython source. Neither comparison isolates raw encoder speed. Keep a deployed GigaToken cache for batched requests until representative replay supports a switch. Sending 20 individual requests changes total transport and parsing costs.

### Optional grouped edits on main

The native Python wheel can use GigaToken 0.11.0 for large ordinary `cl100k_base` appends. Build the current checkout following [CONTRIBUTING.md](CONTRIBUTING.md). The published v0.2.0 wheels predate this feature. Install `gigatoken==0.11.0` separately and point `IBPE_TIKTOKEN_FILE` at a trusted local copy of the original `cl100k_base.tiktoken` file. The loader checks its SHA-256. The default engine remains standalone.

```python
import os
from incremental_bpe import Engine

with Engine(backend="blood", bulk_vocab=os.environ["IBPE_TIKTOKEN_FILE"]) as engine:
    with engine.open("start") as doc:
        ids = doc.snapshot()
        rev, keep, tail = doc.edit(0, 0, " testing grouped edits. " * 100)
        ids[keep:] = tail
        assert ids == doc.snapshot()
```

For appends of at least 512 bytes, the adapter looks for a safe split near the beginning and sends the rest to GigaToken in one call. Blood handles the join with the old document, validates the edit and commits the patch with sparse restart points. Inputs without a suitable split and Unicode ranges with known tokenizer disagreements take the Blood path. Small edits also run in Blood. Marker-enabled sessions, portable Python, full re-encoding and o200k do not support this option.

In a local Linux x86-64 replay of 20 edits per request, the hybrid saved 38.2% mean CPU on synthetic coding text and 18.7% on CPython source against the 512-byte GigaToken cache. The eight-run paired medians cover warm sessions with alternating provider order and 200 revisioned requests per run. A separate sequential run with a digest after every turn showed only 3.9% lower source CPU and 2.1% higher source p95. The standalone Blood path remained slower on grouped edits. One engine serializes access to its shared GigaToken encoder. Concurrent throughput has yet to be measured. The benchmark data, correctness checks and replay commands are in the [grouped-edit evaluation](evidence/t11/README.md).

The optional C entry point `ibpe_edit_bulk` accepts **trusted canonical token IDs only**. It checks the cut, ID range and aggregate byte length when consuming the supplied span. It cannot certify that the IDs are the correct BPE encoding of the bytes. Use `ibpe_edit` for untrusted input. Never take token IDs for the bulk call from an external client.

## Controlling memory

Use `Engine(max_bytes=1048576)` to reject documents above 1 MiB before committing the edit. The default is unlimited. A byte limit covers document size, not process RSS. The same limit is available as `--max-bytes` on the CLI. Use `doc.compact()` after a large rollback to discard spare capacity while keeping revision and IDs. In-process allocators can retain freed pages for reuse.

For documents that need a separate memory lifetime, use `with engine.open(text, isolated=True) as doc:`. This starts a local Python worker with its own vocabulary and communicates over private pipes. Closing the session waits for process exit. This trades startup and per-call overhead for memory reclamation. A terminated worker invalidates the session. Recover from the authoritative text. This option requires the installed package in the current interpreter and permission to start subprocesses.

## Errors and recovery

Catch `IbpeError` and inspect `.status`. Codes 2–6 mean unsupported profile, invalid UTF-8, invalid handle, stale revision and invalid byte cut. Ordinary rejected edits leave committed state unchanged. For stale edits, reconcile the authoritative document before retrying. Codes 7–10 mean internal failure, busy, capacity limit and invalid token ID. Python type errors and invalid Unicode strings may raise standard Python exceptions. On an unexpected runtime trap, mismatch or uncertain delivery, discard the affected state and re-encode the retained full document with the reference encoder. Never blindly replay an edit after a lost response.

## JSON Lines and C

Run `incremental-bpe` or `python -m incremental_bpe`. Each process owns one initially empty document. Send one UTF-8 object per line. Each line receives a JSON response.

```jsonl
{"op":"edit","revision":0,"remove_bytes":0,"append":"hello"}
{"op":"snapshot"}
{"op":"count","text":"hello"}
{"op":"encode","text":"hello"}
{"op":"decode","ids":[15339]}
```

The example assumes the default cl100k profile. Select the other profile with `--profile o200k_base`. Send `{"op":"compact"}` to release spare session buffers. The command reads trusted local input over stdio. Limit request size and concurrency in your application.

Extract the matching C bundle for `dist/ibpe.h`, the platform shared library and `bindings/ibpe.py`. This build extends ABI 3 with `ibpe_decode`, `ibpe_compact` and a second profile. Use the matching header, adapter and library. The C API uses ordinary encoding. Each call must own its writable buffers exclusively. Check the runtime trap code before interpreting status. Status 1 requests more capacity without committing. Metadata lengths in u64 elements are 1 for engine creation, snapshot, decode and revision, 2 for open (handle, count), 4 for edit (revision, keep, replacement length, total). On status 1 with adequate metadata, read the required capacity at index 1 for open, 2 for edit or 0 for snapshot and decode. Retry status 8 with bounded backoff. Coordinate engine teardown with callers in raw C and ctypes.

## Where to evaluate it

Ordinary native cl100k edits use a fast piece scanner with a general encoder fallback. Native o200k edits restart at a preserved space between ASCII letters or rescan the entire document. Marker-enabled and portable sessions use sparse checkpoints before stable separators. Both preserve the unaffected prefix when a safe checkpoint survives and rescan from zero if necessary. Long unbroken pieces, short requests, full snapshots and repeated JSON parsing can erase the benefit. The largest benefit is avoiding full re-encoding. In local CPython source replays with 20 edits combined per revisioned JSON request, a cached GigaToken control used less CPU. Measure your own request shape against the deployed cache.

With tiktoken installed, run `python scripts/pilot.py` on Linux from the source tree. Add `--profile o200k_base` or `--trace local.jsonl` to replay authorized data locally. Supply only `remove_bytes` and `append` fields for initial content and each update. The pilot checks every ID and prints aggregate latency and peak process RSS including the oracle. It stops on a mismatch. Avoid committing traces. Use the [validation guide](CONTRIBUTING.md) for larger campaigns.

Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [third-party notices](licenses/).
