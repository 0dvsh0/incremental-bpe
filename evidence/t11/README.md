# T11 · Grouped suffix edits · 2026-12-31

**Decision.** Offer the hybrid mode for evaluation by callers that already use GigaToken. In the original 20-edit workload, the hybrid used less mean CPU in **48 of 48** paired comparisons. It won 46/48 with a faster byte-input control and 45/48 on a later window. The 512-byte configuration won 16/16 across both traces in each of those three comparisons. These tests measure single-client CPU for revisioned JSON updates. Whole-transcript JSON, production service latency, memory at scale and cross-platform distribution remain separate questions.

[Paired results for every configuration](matrix.md) · [Build and fixture identity](identity.txt) · [Installed tests](final-installed.log) · [Stress](final-stress.log) · [Grouped oracle](final-grouped.log) · [Full replay](final-replay.log)

## What changed

A 2 KiB suffix alone exposes encoder cost. The incoming session piece and pair memoization [lost all 42 initial comparisons](user.jsonl). The profile measured 49.6 µs for the session edit vs 7.3 µs for encoding just new synthetic text, and 20.5 vs 4.1 µs on source. These different operations diagnose cost, not a head-to-head performance claim. The standalone path now caps both cache payloads, resets offsets on reuse and drops the cache on compact. Its final 512-byte paired CPU losses were 31.3% and 43.5%. The smaller cache traded some synthetic throughput for bounded memory. Retain the standalone mode when an extra runtime dependency is unsuitable.

The opt-in path uses the same GigaToken 0.11.0 encoder and cl100k vocabulary as the comparison cache. The control finds spaced ASCII fences, decodes chunks to strings, and calls GigaToken for each chunk. The candidate locates an early stable cut after an ASCII letter followed by an ASCII nonletter. Blood retokenizes the join with the retained text. A single byte-input call encodes the rest. Blood checks the revision, UTF-8, cut, ID range and aggregate token lengths and stores restart points around 64 bytes apart where safe. It commits the document, IDs and revision together. The token source must be trusted to supply canonical IDs. Do not pass client-provided IDs to this internal integration.

A first prototype kept only the last restart point per group and [regressed on rollbacks](trial.jsonl). Sparse internal restarts reduced that penalty. Appends under 512 bytes, missing early cuts and excluded Unicode ranges use the original Blood encoding path. The fixed output buffer retry still works. The caller receives an independent patch. GigaToken access is locked per engine because concurrent calls through one encoder produced [an exclusive-borrow failure](stress.log). The added lock can constrain multi-session throughput. Concurrent correctness was tested, concurrent throughput was not measured.

## Reproduced correctness failures and checks

- [Unicode screen](scalars.py) found 4,657 scalar values where the pinned raw GigaToken encoder differed from tiktoken in fixed classification contexts. [Observed ranges](scalars.log). For instance `U+332D8` followed by `_a` returned a different token boundary. Blood matched the oracle. The hybrid conservatively falls back across the affected UTF-8 blocks. The installed integration suite tested every scalar in blocks, 2,000 additional seeded Unicode replacements, eight independent clients with 2,000 grouped edits and eight racing writers. These tests sample contexts. They cannot prove universal equality.
- [Rollback and ABI checks](edges.log) exercised rejected output capacity, an invalid split, a bad encoded length, 649 rollback positions and 500 large replacements on the pure cache path. The [Blood build](final-build.log) checks all 100,256 cached lengths against the pinned vocabulary offsets.
- The two 100,000-edit native campaigns, 63,000 replay digests and 5,376 boundary retries exercise the default engine. The [grouped oracle](grouped_oracle.py) checks the hybrid and the three original caches against a full tiktoken encode at every one of 400 turns. Randomized hybrid coverage is in [stress.py](stress.py) and the public package tests. The ordinary replay additionally compares 128 large snapshots directly with tiktoken.

## Measurement

Linux x86-64 under WSL2, i3-12100F, CPU 2, generic instructions, CPython 3.12.3, Blood 0.0.27 b574eb11, PyBlood 0.1.0, magi-tokenizer 0.2.1 at 2639b568feac4fc8a46ac62d315b0c5e5d5a79a9, tiktoken 0.12.0, NumPy 2.6.0. The tested candidate builds on commit 3fe5abc. The source hashes identify the code measured here. Its wheel still carries version 0.2.0. Identify it by its [hash](identity.txt) rather than substituting the older GitHub download. Synthetic coding text and CPython standard library source under PSF terms, seed 20261231, local vocabulary under the upstream notices. No private or production traces. The workload is the same as T10.

Each run measures 200 revisioned requests per trace. The timer covers JSON parsing, edit and patch application. It excludes open, request generation, correctness checks and transport. Each turn combines 20 consecutive edits. The main comparison preserves the T10 sensitivity harness and rotates 256, 512 and 1,024 byte minimum spacings. Providers alternate first position per turn. Eight measured runs balance starting order following a full untimed verification pass per spacing. The table shows medians of per-run means and the median of paired reductions, computed as `100 * (1 - candidate / cache)`. Positive values favor the candidate. p95 is a process CPU percentile, not wall time. Do not combine the six series into independent statistical trials.

| Series | Interpretation |
| --- | --- |
| [grouped](final-grouped.jsonl) | Original cached GigaToken. Turns from edits 1–4,000. |
| [bytes](final-bytes.jsonl) | Same cuts and validation, passing bytes directly. Source at 1,024 bytes won 6/8. |
| [pure](final-pure.jsonl) | Default Blood engine without the optional encoder. |
| [later](final-later.jsonl) | Reconstructed starting state after edit 4,000. Turns from edits 4,001–8,000. The narrowest win was 2.1% on source at 1,024 bytes with 5/8 wins. |
| [seq](final-seq.jsonl) | Original sequential harness with a full digest after every turn. Source won 6/8 on mean CPU, with 3.9% paired savings and **2.1% higher p95**. |
| [inter](final-inter.jsonl) | Alternating order with a digest every 50 turns plus the final state. The different hash cadence prevents attributing differences only to order. |

## Reproduce

From the project source directory, use the native build prerequisites in CONTRIBUTING.md and set `IBPE_TIKTOKEN_FILE` to the pinned local rank file. Use a populated tiktoken cache and the local seed fixture or regenerate it as described there. Set `OUT` to an empty output directory with a separate fresh Python 3.12 virtual environment at `VENV`. Replace CPU affinity only if the host requires it and record changes. The original host used the offline compiler store. Recomputing the included matrix alone needs only Python.

```sh
export BLOOD_CPU=generic BLOOD_OFFLINE=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
d="$PWD/evidence/t11"
python -I "$d/verify.py"
python scripts/build_release.py native --out "$OUT"
p="$VENV/bin/python"
uv pip install --python "$p" "$OUT"/*.whl gigatoken==0.11.0 numpy==2.6.0 tiktoken==0.12.0
export IBPE_LIBRARY="$OUT/libibpe.so"
IBPE_EDITS=5000 "$p" scripts/check_wheel.py blood --full
"$p" -I "$d/boundaries.py"
"$p" scripts/consumer_test.py real_64k
taskset -c 4-7 "$p" -I "$d/stress.py"
taskset -c 4 "$p" -I "$d/edges.py"
taskset -c 2 "$p" -I "$d/sensitivity.py" --bulk > "$OUT/final-grouped.jsonl"
taskset -c 2 "$p" -I "$d/sensitivity.py" --bulk --bytes-control > "$OUT/final-bytes.jsonl"
taskset -c 2 "$p" -I "$d/sensitivity.py" > "$OUT/final-pure.jsonl"
taskset -c 2 "$p" scripts/serving_replay.py --bulk --runs 8 --check-every-turn > "$OUT/final-seq.jsonl"
taskset -c 2 "$p" scripts/serving_replay.py --bulk --runs 8 --interleaved > "$OUT/final-inter.jsonl"
taskset -c 2 "$p" -I "$d/sensitivity.py" --bulk --later > "$OUT/final-later.jsonl"
"$p" -I "$d/grouped_oracle.py"
"$p" scripts/replay_workload.py
cp "$d/verify.py" "$OUT/"
"$p" -I "$OUT/verify.py"
```

Before public distribution, version the new build distinctly and rerun the platform matrix. Before a deployment, compare actual grouped workloads, cold costs, throughput with concurrent clients and memory against the service's existing cache. Keep authoritative text and full-encode recovery available.
