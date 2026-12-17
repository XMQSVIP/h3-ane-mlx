"""Export the repeated attention timings without mixing coverage or warm-ups."""

import json
import statistics as st
import sys
from pathlib import Path

from summary import csvfile, read


def package(out):
    rows = []
    overview = []
    for i in (0, 1, 3):
        path = Path(f"paired_{i}.json")
        results = read(path)
        assert len(results) == 30 and len({v["mode"] for v in results}) == 5
        for j, d in enumerate(results):
            rows.append(
                [
                    i,
                    d["heads"],
                    d["iteration"],
                    j % 5 + 1,
                    d["mode"],
                    d["seconds"],
                    d.get("rel", ""),
                    d.get("worst_head", ""),
                ]
            )
        means = {}
        for mode in ("mlx", "flash", "uniform", "strict", "normal"):
            matching = [r for r in results if r["mode"] == mode]
            assert len(matching) == 6
            warm = matching[0]
            times = [r["seconds"] for r in matching if r["iteration"] > 0]
            assert len(times) == 5
            means[mode] = st.mean(times)
            overview.append(
                dict(
                    layer=i,
                    nheads=warm["heads"],
                    mode=mode,
                    mean=means[mode],
                    median=st.median(times),
                    minimum=min(times),
                    maximum=max(times),
                    rel=warm["rel"],
                    worst=warm["worst_head"],
                )
            )
        for r in overview[-5:]:
            for key in ("mlx", "flash", "uniform"):
                r["vs_" + key] = 1 - r["mean"] / means[key]
            print(
                i,
                r["mode"],
                *(
                    round(r[k], 6)
                    for k in (
                        "mean",
                        "vs_mlx",
                        "vs_flash",
                        "vs_uniform",
                        "rel",
                        "worst",
                    )
                ),
            )
        for name in ["strict", "normal"]:
            for r in overview[-5:]:
                if r["mode"] == name:
                    r["wins_flash"] = sum(
                        a["seconds"] < b["seconds"]
                        for a, b in zip(
                            [
                                v
                                for v in results
                                if v["mode"] == name and v["iteration"]
                            ],
                            [
                                v
                                for v in results
                                if v["mode"] == "flash" and v["iteration"]
                            ],
                            strict=True,
                        )
                    )
    csvfile(
        out / "算子交替计时.csv",
        [
            "层",
            "头数",
            "轮次_0为预热",
            "执行顺序",
            "策略",
            "秒",
            "相对L2",
            "最差单头相对L2",
        ],
        rows,
    )
    (out / "算子摘要.json").write_text(json.dumps(overview, indent=2))


if __name__ == "__main__":
    package(Path(sys.argv[1]))
