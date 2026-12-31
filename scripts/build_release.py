"""Build from a clean allowlist. Never package the developer checkout recursively."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
VERSION = PROJECT["version"]
LICENSES = ["LICENSE", "NOTICE", "licenses/BLOOD-LICENSE", "licenses/BLOOD-THIRD-PARTY-NOTICES.md",
            "licenses/BLOOD-UNICODE-LICENSE.txt", "licenses/MAGI-NOTICE", "licenses/PYBLOOD-LICENSE"]
CORE = LICENSES + ["README.md", "pyproject.toml", "python/incremental_bpe/__init__.py",
                   "python/incremental_bpe/__main__.py", "python/incremental_bpe/_isolated.py"]
SOURCE = CORE + [
    ".github/workflows/ci.yml", ".gitattributes", ".gitignore", "CONTRIBUTING.md", "package.lock", "package.blood",
    "c_abi.blood", "session.blood", "session_tests.blood", "fast_cl100k.blood", "fixtures_check.blood",
    "slow_session.blood", "wire.blood", "bench_runner.blood", "campaign_runner.blood", "fuzz_runner.blood",
    "bindings/ibpe.py", "tests/test_public.py", "scripts/build_release.py", "scripts/check_wheel.py",
    "scripts/generate_campaign.py", "scripts/generate_fixtures.py", "scripts/generate_oracle.py",
    "scripts/generate_workload.py", "scripts/smoke_ctypes.py", "scripts/consumer_test.py",
    "scripts/audit_cached_baseline.py", "scripts/bench_python.py", "scripts/workload.py",
    "scripts/replay_workload.py", "scripts/serving_replay.py", "scripts/portable_runtime.py", "scripts/pilot.py", "evidence/release-review/check_release.py",
    "fixtures/campaign_seed20261230.bin", "fixtures/campaign_seed20261230.meta.json",
    "fixtures/cl100k_fixtures.tsv", "fixtures/cl100k_fixtures.meta.json",
]


def run(cwd, *args):
    subprocess.run(args, cwd=cwd, check=True)


def stage(src, files):
    for path in files:
        (src / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, src / path)


def check_wheel(path):
    with ZipFile(path) as z:
        prefix = f"incremental_bpe-{VERSION}.dist-info/"
        metadata = z.read(prefix + "METADATA").decode()
        if "License-Expression: Apache-2.0" not in metadata:
            raise RuntimeError("license metadata missing")
        for name in LICENSES:
            if z.read(prefix + "licenses/" + name) != (ROOT / name).read_bytes():
                raise RuntimeError(f"license mismatch for {name}")
        for name in ("__main__.py", "__init__.py"):
            z.getinfo("incremental_bpe/" + name)
        z.getinfo(prefix + "entry_points.txt")


def portable(src, out):
    # Preserve the same Python API and metadata. Only the portable distribution
    # uses the reference backend by default and depends on tiktoken.
    stage(src, CORE)
    package = src / "python/incremental_bpe"
    # Retrieve the pinned reference vocabularies once at build time. No
    # remote requests, cache writes or plugin discovery at runtime.
    import tiktoken
    if tiktoken.__version__ != "0.12.0":
        raise RuntimeError("build with tiktoken==0.12.0")
    profiles = {}
    for profile in ["cl100k_base", "o200k_base"]:
        enc = tiktoken.get_encoding(profile)
        data = bytearray()
        for rank, (token, index) in enumerate(sorted(enc._mergeable_ranks.items(), key=lambda kv: kv[1])):
            if rank != index or not token:
                raise RuntimeError("unexpected vocabulary layout")
            data.append(len(token))
            data.extend(token)
        (package / (profile + ".ranks")).write_bytes(data)
        profiles[profile] = dict(count=len(enc._mergeable_ranks), pattern=enc._pat_str,
                                 special=enc._special_tokens)
    (package / "profiles.json").write_text(json.dumps(profiles), encoding="utf-8")
    shutil.copyfile(ROOT / "scripts/portable_runtime.py", package / "_portable.py")
    (package / "py.typed").touch()
    project = (src / "pyproject.toml").read_text().split("[project]", 1)[1].split("[tool.pyblood]")[0]
    (src / "pyproject.toml").write_text('''[build-system]
requires = ["setuptools>=77", "wheel"]
build-backend = "setuptools.build_meta"

[project]
dependencies = ["tiktoken>=0.12,<0.13"]
''' + project + '''
[tool.setuptools.packages.find]
where = ["python"]

[tool.setuptools.package-data]
incremental_bpe = ["*.ranks", "profiles.json", "py.typed"]
''')
    run(src, sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", out)


def native(src, out):
    if "blood 0.0.27 " not in subprocess.check_output(["blood", "--version"], text=True):
        raise RuntimeError("use Blood 0.0.27")
    os.environ["BLOOD_CPU"] = "generic"
    windows = sys.platform == "win32"
    mac = sys.platform == "darwin"
    if windows:
        # PyBlood's abi3 generator currently targets ELF and Mach-O. Its
        # ctypes generator uses the exact same exported Blood functions.
        manifest = src / "pyproject.toml"
        manifest.write_text(manifest.read_text().replace('backend = "abi3"', 'backend = "ctypes"'))
    for args in [("check",), ("test",), ("test", "--release")]:
        run(src, "blood", *args)
    raw = src.parent / "wheels"
    raw.mkdir()
    run(src, "pyblood", "build", "--out", raw)
    wheel, = raw.glob("*.whl")
    if sys.platform == "linux":
        run(src, "auditwheel", "show", wheel)
        run(src, "auditwheel", "repair", "--plat", "manylinux_2_36_" + platform.machine(), "-w", out, wheel)
    else:
        shutil.copy2(wheel, out)
    if not windows:
        repaired, = out.glob("*abi3*.whl")
        run(src, "abi3audit", "--strict", "-v", repaired)
    lib = "ibpe.dll" if windows else "libibpe.dylib" if mac else "libibpe.so"
    system = "windows" if windows else "macos" if mac else "linux"
    tag = system + "-" + platform.machine().lower().replace("amd64", "x86_64")
    dist = src / "dist"
    dist.mkdir(exist_ok=True)
    run(src, "blood", "build", ".", "--release", "--emit", "cdylib",
        "--emit-header", "dist/ibpe.h", "-o", "dist/" + lib)
    outputs = ["ibpe.h", lib] + (["ibpe.lib"] if windows else [])
    for name in outputs:
        shutil.copy2(dist / name, out / name)
    with tarfile.open(out / f"incremental_bpe-{VERSION}-c-{tag}.tar.gz", "w:gz") as tar:
        for name in outputs:
            tar.add(out / name, arcname=f"dist/{name}")
        for name in LICENSES + ["bindings/ibpe.py", "README.md"]:
            tar.add(src / name, arcname=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["portable", "source", "native", "all"])
    parser.add_argument("--out", type=Path, default=ROOT / "release")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("choose an empty output directory with --out")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"incremental_bpe-{VERSION}"
        if args.mode in ("portable", "all"):
            portable(Path(tmp) / "portable", out)
        if args.mode != "portable":
            stage(src, SOURCE)
            if args.mode in ("source", "all"):
                with tarfile.open(out / (src.name + "-source.tar.gz"), "w:gz") as tar:
                    tar.add(src, arcname=src.name)
            if args.mode in ("native", "all"):
                native(src, out)
        for wheel in out.glob("*.whl"):
            check_wheel(wheel)
        hashes = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
                  for path in sorted(out.iterdir())]
        (out / "SHA256SUMS").write_text("".join(hashes), newline="\n")
        print("".join(hashes))


if __name__ == "__main__":
    main()
