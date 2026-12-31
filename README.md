# incremental-bpe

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
