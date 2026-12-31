"""Validate completeness of the final matrix and print paired mean CPU savings."""
from pathlib import Path
from statistics import median
import json

if not __debug__:
    raise SystemExit("Enable assertions")
folder = Path(__file__).resolve().parent
print("| Series | Trace | Spacing (B) | Candidate (µs) | Cache (µs) | Mean CPU saving | Wins | p95 CPU saving |")
print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for label in ("grouped", "bytes", "pure", "seq", "inter", "later"):
    replay = label in ("seq", "inter")
    blocks = (512,) if replay else (256, 512, 1024)
    pairs = {}
    for line in (folder / f"final-{label}.jsonl").read_text().splitlines():
        r = json.loads(line)
        assert r["bulk"] == (label != "pure")
        assert r.get("bytes_control", False) == (label == "bytes")
        assert r.get("later", False) == (label == "later")
        if replay:
            assert r["digest_every"] == (1 if label == "seq" else 50)
            assert r["interleaved"] == (label == "inter")
        assert r["metric"] == "revisioned_cpu" and r["n"] == 200
        assert 0 < r["p50_ns"] <= r["p95_ns"] <= r["p99_ns"] <= r["max_ns"]
        assert 0 < r["mean_ns"] <= r["max_ns"]
        key = r["trace"], r.get("block", 512), r["run"], r["engine"]
        assert key not in pairs
        pairs[key] = r
    for trace in ("coding_1m", "real_1m"):
        for block in blocks:
            runs = [(pairs.pop((trace, block, i, "ibpe")),
                     pairs.pop((trace, block, i, "cached-giga"))) for i in range(8)]
            assert all(a.get("request_bytes") == b.get("request_bytes") for a, b in runs)
            times = [median(row[j]["mean_ns"] for row in runs) / 1000 for j in (0, 1)]
            delta = [100 * (1 - a["mean_ns"] / b["mean_ns"]) for a, b in runs]
            p95 = median(100 * (1 - a["p95_ns"] / b["p95_ns"]) for a, b in runs)
            print(f"| {label} | {trace} | {block} | {times[0]:.2f} | {times[1]:.2f} | "
                  f"{median(delta):+.1f}% | {sum(x > 0 for x in delta)}/8 | {p95:+.1f}% |")
    assert not pairs
