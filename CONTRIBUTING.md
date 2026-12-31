# Building and checking a release

Use CPython 3.11–3.14 in a fresh virtual environment. Keep release output outside the source tree or use a new empty directory. Release tooling stages only the files listed in `scripts/build_release.py`. Use the source archive for a public checkout. Development directories may contain benchmarks, private paths and old builds.

All portable builds require tiktoken 0.12.0 at build time to generate embedded vocabulary data. Use a populated TIKTOKEN_CACHE_DIR for offline builds. The packaged wheel no longer needs that cache.

## Portable build

```sh
python -m pip install build "setuptools>=77" wheel tiktoken==0.12.0
python scripts/build_release.py portable --out portable-wheel
python -m pip install portable-wheel/*.whl
python scripts/check_wheel.py tiktoken
```

In PowerShell, use the exact wheel filename. Use `python scripts/build_release.py source --out source-archive` for a source-only archive.

## Linux x86-64

Use Ubuntu 24.04 with Git, Clang 18, Python development headers, Blood 0.0.27 and its matching standard library. The [CI workflow](.github/workflows/ci.yml) pins the Linux compiler archive and its SHA-256. The committed lockfile pins magi-tokenizer 0.2.1. Allow network access on the first build for dependencies or use `BLOOD_OFFLINE=1` with a populated Blood cache. The following commands assume Bash and the project root.

```sh
python -m pip install pyblood==0.1.0 auditwheel patchelf abi3audit build "setuptools>=77" wheel tiktoken==0.12.0
python scripts/build_release.py all --out release
(cd release && sha256sum -c SHA256SUMS)
python -m venv /tmp/ibpe-check
source /tmp/ibpe-check/bin/activate
python -m pip install release/*abi3*.whl tiktoken==0.12.0
export IBPE_LIBRARY="$PWD/release/libibpe.so"
IBPE_EDITS=5000 python scripts/check_wheel.py blood --full
python scripts/pilot.py
python scripts/pilot.py --profile o200k_base
```

The native builder sets `BLOOD_CPU=generic`, runs Blood checks and both test modes, builds with PyBlood, checks manylinux compatibility and audits abi3 symbols. Use `native` in place of `all` to build the Linux artifacts only. The installed checks exercise both profiles, marker handling, rollback, subprocess CLI, races and the 100,000-edit campaign per profile. A separate fresh Python installation with only the native wheel can run `python -I tests/test_public.py PublicAPI` and `python -I evidence/release-review/check_release.py --campaign` without downloading reference data.

## Other native builds

Use the same release script on Linux ARM64, Apple Silicon (macOS 15 or later with Xcode command-line tools), or Windows x64 (Clang 16+, LLD and Visual Studio C++ build tools with the Windows SDK). Install Blood 0.0.27 and PyBlood 0.1.0, with the exact versions in [CI](.github/workflows/ci.yml). Linux uses auditwheel and patchelf. Linux and macOS use abi3audit. Windows uses PyBlood ctypes. Point IBPE_LIBRARY to the new ibpe.dll or libibpe.dylib for the ctypes checks. The release workflow runs the same installed API and campaign checks on each operating system. Windows support upstream is experimental.

## Reproduce a cached comparison

Use a dedicated environment. Set `IBPE_TIKTOKEN_FILE` to the official cl100k_base vocabulary used by tiktoken. The workload generator uses the local CPython standard library and synthetic text. Generated workload files are local only. A different Python installation can change the source text and timings.

```sh
python -m pip install gigatoken==0.11.0 numpy==2.6.0
export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python scripts/generate_workload.py "${IBPE_TIKTOKEN_FILE:?set the cl100k vocabulary file}"
python scripts/consumer_test.py coding_4k
python scripts/replay_workload.py
python scripts/audit_cached_baseline.py --verify
python scripts/audit_cached_baseline.py --block 512 --runs 5 > comparison.jsonl
python scripts/serving_replay.py --runs 5 > revisioned.jsonl
python scripts/serving_replay.py --runs 5 --interleaved --second cached-giga > grouped-giga.jsonl
python scripts/serving_replay.py --runs 5 --interleaved --second cached-magi > grouped-blood.jsonl
```

For the opt-in grouped path use a local native build, the pinned GigaToken version above and the same vocabulary as the baseline. Run the optional regression class explicitly. Confirm the tests executed without skips.

```sh
python -I tests/test_public.py GroupedEdits -v
python scripts/serving_replay.py --bulk --interleaved --runs 8 > bulk-paired.jsonl
python scripts/serving_replay.py --bulk --check-every-turn --runs 8 > bulk-sequential.jsonl
```

Grouped replay coalesces 20 edits per JSON request. The default checks token counts on each request and full digests every 50 requests and at the end. With `--check-every-turn` it hashes after each request, as in the old sequential protocol. Interleaving alternates provider order each turn. Compare identical modes and digest intervals. Both controls use a 512-byte minimum spacing. The Blood control pays for starting and closing a new session for each encoded chunk. On historical commit 3fe5abc, use interleaving for `--second cached-magi` since that checkout always labels the sequential control cached-giga.

Report paired results for the same workload and machine. Keep cold open, patch application and full frontend timing separate. Record the wheel hash, Python and compiler versions and input provenance. Include regressions and raw repeated runs. For a bug report, provide a minimal synthetic reproduction, expected and actual IDs, platform, profile and backend. Keep sensitive inputs and traces private.
