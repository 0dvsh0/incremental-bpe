# incremental-bpe

Keep token IDs in sync with a UTF-8 document as its suffix changes. Each edit returns the number of IDs to keep and a replacement tail. This is useful for long, repeatedly edited prompts when the consumer can apply a patch directly.

**0.2.0rc1 · evaluation release.** Use one session per document. Start with offline replay and retain the original text and a reference encoder. Avoid the previous 0.1.0 builds, which could mix up concurrent opens and leak mutations between empty results.

## Install one wheel

Use a fresh CPython 3.11–3.14 environment. From the release directory, verify the files with `sha256sum -c SHA256SUMS` on Linux. Install one of the following local files.

| Build | Command | Behavior |
| --- | --- | --- |
| Linux x86-64, glibc 2.36+, standard GIL builds | `python -m pip install ./incremental_bpe-0.2.0rc1-cp311-abi3-manylinux_2_36_x86_64.whl` | Native Blood, embedded tables, no Python runtime dependencies or network access |
| Portable Python | `python -m pip install ./incremental_bpe-0.2.0rc1-py3-none-any.whl` | Reference implementation with tiktoken 0.12.x, full re-encode on each edit |

The two wheels install the same import name. Change wheels in a new environment. The portable build needs a compatible tiktoken installation and may download vocabulary data at first use. Populate `TIKTOKEN_CACHE_DIR` on a connected host before running offline. Build from source with [CONTRIBUTING.md](CONTRIBUTING.md). No public package index installation is assumed.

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

- `Engine(profile="cl100k_base", backend="auto", allowed_special=())` also supports `o200k_base`. Check `engine.backend` or request `backend="blood"` to require native execution. To run the independent full-encode path with the native wheel, install `tiktoken==0.12.0` and choose `backend="tiktoken"`.
- `encode`, `count`, and ordered `encode_batch` are convenience operations. Ordinary encoding treats marker spellings as plain text, equivalent to `tiktoken.encode_ordinary`. Pass a set such as `{"<|endoftext|>"}` to recognize specific markers. Other markers stay ordinary. Reserve `allowed_special="all"` for trusted templates. This API does not apply a model's chat template or implement tiktoken's disallowed-marker checks.
- `decode_bytes(ids)` preserves arbitrary token fragments. `decode(ids, errors="replace")` decodes UTF-8 and can use `errors="strict"`. Reject unknown IDs with status 10.
- `open(text="")` starts at revision zero. `edit(revision, remove_bytes, append)` advances the revision once on success, including no-ops. Read `snapshot()` for a copy. Use a single writer if you need a snapshot and revision from the same instant. Concurrent edits using the same expected revision have one winner.
- Use context managers. A shared Python engine accepts concurrent opens. Closing it prevents new calls while in-flight calls can finish. Live sessions survive engine closure. A session serializes edits, snapshots and close. Close sessions promptly, particularly after large documents. Native handle capacity is finite and session scratch storage can retain its high-water allocation. Create engines within each worker process.

## Errors and recovery

Catch `IbpeError` and inspect `.status`. Codes 2–6 mean unsupported profile, invalid UTF-8, invalid handle, stale revision and invalid byte cut. Ordinary rejected edits leave committed state unchanged. For stale edits, reconcile the authoritative document before retrying. Codes 7–10 mean internal failure, busy, capacity limit and invalid token ID. Python type errors and invalid Unicode strings may raise standard Python exceptions. On an unexpected runtime trap, mismatch or uncertain delivery, discard the affected state and re-encode the retained full document with the reference encoder. Never blindly replay an edit after a lost response.

## JSON Lines and C

Run `incremental-bpe --profile o200k_base` or `python -m incremental_bpe`. Each process owns one initially empty document. Send one UTF-8 object per line. Each line receives a JSON response.

```jsonl
{"op":"edit","revision":0,"remove_bytes":0,"append":"hello"}
{"op":"snapshot"}
{"op":"count","text":"hello"}
{"op":"encode","text":"hello"}
{"op":"decode","ids":[15339]}
```

The final example assumes the default cl100k profile. The command reads trusted local input over stdio. Limit request size and concurrency in your application.

Extract the Linux C bundle for `dist/ibpe.h`, `dist/libibpe.so` and `bindings/ibpe.py`. ABI 3 adds `ibpe_decode` and a second profile in this release. Use the matching header, adapter and library. The C API uses ordinary encoding. Each call must own its writable buffers exclusively. Check the runtime trap code before interpreting status. Status 1 requests more capacity without committing. Metadata lengths in u64 elements are 1 for engine creation, snapshot, decode and revision, 2 for open (handle, count), 4 for edit (revision, keep, replacement length, total). On status 1 with adequate metadata, read the required capacity at index 1 for open, 2 for edit or 0 for snapshot and decode. Retry status 8 with bounded backoff. Coordinate engine teardown with callers in raw C and ctypes.

## Where to evaluate it

Ordinary native cl100k edits use a fast piece scanner with a general encoder fallback. Native o200k edits restart at a preserved space between ASCII letters or rescan the entire document. Marker-enabled sessions and the portable backend always re-encode the complete text. Long unbroken pieces, short requests, full snapshots and repeated JSON parsing can erase the benefit. Earlier benchmarks concern different builds. Measure the installed candidate against your existing cache.

With tiktoken installed, run `python scripts/pilot.py` on Linux from the source tree. Add `--profile o200k_base` or `--trace local.jsonl` to replay authorized data locally. Supply only `remove_bytes` and `append` fields for initial content and each update. The pilot checks every ID and prints aggregate latency and peak process RSS including the oracle. It stops on a mismatch. Avoid committing traces. Use the [validation guide](CONTRIBUTING.md) for larger campaigns.

Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [third-party notices](licenses/).
