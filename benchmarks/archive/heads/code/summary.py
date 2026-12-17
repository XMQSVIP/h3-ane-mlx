"""Audit per-head decisions and compute deltas vs archived cold and warm H3 runs."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def csvfile(p, names, rows):
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(names)
        w.writerows(rows)


def group(data):
    n = len(data)
    flags = [v for e in data for v in e["heads"]]
    c = Counter(flags)
    rates = [v for e in data for v in e["fractions"]]
    return dict(
        count=n,
        total=len(flags),
        policies=[c[i] for i in range(4)],
        actually_dense=sum(v == 0 for v in rates),
        skip=sum(rates) / len(rates),
        minimum=min(e["skip"] for e in data),
        maximum=max(e["skip"] for e in data),
    )


def audit(rows, out, limits):
    table = []
    for n, r in enumerate(rows):
        assert (r["step"] - 1) * 50 + r["layer"] == n
        assert len(r["heads"]) == len(r["fractions"]) == len(r["probes"]) == 56
        for index, (flag, skip, probes) in enumerate(
            zip(r["heads"], r["fractions"], r["probes"], strict=True)
        ):
            assert 0 <= skip <= 1 and flag in range(4)
            if flag == 0:
                assert skip == 0
            else:
                assert probes[flag - 1] <= limits[r["step"] - 1] + 1e-7
            table.append([r["step"], r["layer"], index, flag, skip, *probes])
    csvfile(
        out / "逐头分配.csv",
        [
            "步",
            "层",
            "头",
            "档位",
            "实际跳过块比例",
            "轻度采样相对L2",
            "中度采样相对L2",
            "较强采样相对L2",
        ],
        table,
    )
    csvfile(
        out / "逐层汇总.csv",
        [
            "步",
            "层",
            "完整档头数",
            "轻度头数",
            "中度头数",
            "较强头数",
            "实际未跳块头数",
            "平均跳过块比例",
        ],
        [
            [
                r["step"],
                r["layer"],
                *r["counts"],
                sum(v == 0 for v in r["fractions"]),
                r["skip"],
            ]
            for r in rows
        ],
    )
    return {
        s: group([e for e in rows if e["step"] == s or s == 0])
        for s in range(4)
        if any(e["step"] == s or s == 0 for e in rows)
    }


def timing(folder, archived):
    d = read(folder / ("Z.json" if archived else "result.metrics.json"))
    assert d["status"] == "done" and d["delivered_frames"] == 120
    phases = {p["name"]: p["seconds"] for p in d["phases"]}
    steps = [x["seconds"] for x in read(folder / "steps.json")]
    assert len(steps) == 3
    return dict(
        total=d["total_seconds"],
        denoise=phases["joint_denoise"],
        video_vae=phases["video_vae_decode"],
        step1=steps[0],
        step2=steps[1],
        step3=steps[2],
        other=d["total_seconds"] - phases["joint_denoise"] - phases["video_vae_decode"],
    )


def compare(t):
    return {
        name: {
            k: dict(
                seconds=v - t["perhead"][k],
                reduction=1 - t["perhead"][k] / v,
                speedup=v / t["perhead"][k],
            )
            for k, v in ref.items()
        }
        for name, ref in t.items()
        if name != "perhead"
    }


if __name__ == "__main__":
    h, target, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True)
    records = read(target / "heads.json")
    assert len(records) == 150
    verify = read(target / "verify.json")
    profile = audit(records, out, verify["limits"])
    durations = {k: timing(h / k, True) for k in ["cold", "warm"]}
    durations["perhead"] = timing(target, False)
    report = dict(
        heads=profile, timing=durations, change=compare(durations), verification=verify
    )
    (out / "生成计时.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(profile))
    print(json.dumps(durations))
