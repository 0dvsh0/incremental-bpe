# Building and checking a release

Use CPython 3.11 or later in a fresh virtual environment. Keep release output outside the source tree or use a new empty directory. Release tooling stages only the files listed in `scripts/build_release.py`. Use the source archive for a public checkout. Development directories may contain benchmarks, private paths and old builds.

## Portable build

```sh
python -m pip install build "setuptools>=77" wheel
python scripts/build_release.py portable --out portable-wheel
python -m pip install portable-wheel/*.whl
python scripts/check_wheel.py tiktoken
```

In PowerShell, use the exact wheel filename. Use `python scripts/build_release.py source --out source-archive` for a source-only archive.

## Linux x86-64

Use Ubuntu 24.04 with Git, Clang 18, Python development headers, Blood 0.0.27 and its matching standard library. The [CI workflow](.github/workflows/ci.yml) pins the Linux compiler archive and its SHA-256. The committed lockfile pins magi-tokenizer 0.2.1. Allow network access on the first build for dependencies or use `BLOOD_OFFLINE=1` with a populated Blood cache. The following commands assume Bash and the project root.

```sh
python -m pip install pyblood==0.1.0 auditwheel patchelf abi3audit build "setuptools>=77" wheel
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

The native builder sets `BLOOD_CPU=generic`, runs Blood checks and both test modes, builds with PyBlood, checks manylinux compatibility and audits abi3 symbols. Use `native` in place of `all` to build the Linux artifacts only. The installed checks exercise both profiles, marker handling, rollback, subprocess CLI, races and the synthetic 100,000-edit cl100k campaign. A separate fresh Python installation with only the native wheel can run `python -I tests/test_public.py PublicAPI` and `python -I evidence/release-review/check_release.py --campaign` without downloading reference data.

## Reproduce a cached comparison

Use a dedicated environment. Set `IBPE_TIKTOKEN_FILE` to the official cl100k_base vocabulary used by tiktoken. The workload generator uses the local CPython standard library and synthetic text. Generated workload files are local only. A different Python installation can change the source text and timings.

```sh
python -m pip install gigatoken==0.11.0 numpy==2.6.0
export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python scripts/generate_workload.py "${IBPE_TIKTOKEN_FILE:?set the cl100k vocabulary file}"
python scripts/consumer_test.py coding_4k
python scripts/audit_cached_baseline.py --verify
python scripts/audit_cached_baseline.py --block 512 --runs 5 > comparison.jsonl
```

Report paired results for the same workload and machine. Keep cold open, patch application and full frontend timing separate. Record the wheel hash, Python and compiler versions and input provenance. Include regressions and raw repeated runs. For a bug report, provide a minimal synthetic reproduction, expected and actual IDs, platform, profile and backend. Keep sensitive inputs and traces private.
