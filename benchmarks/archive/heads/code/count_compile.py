"""Read only device-compiler event counts during the video decode interval."""

import datetime
import json
import subprocess
import sys
from pathlib import Path


def stamp(t):
    return datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")


folder = Path(sys.argv[1])
archived = (folder / "Z.npz").is_file()
d = json.loads((folder / ("Z.json" if archived else "result.metrics.json")).read_text())
t0 = (folder / ("Z.npz" if archived else "latent.npz")).stat().st_mtime
t1 = t0 + next(p["seconds"] for p in d["phases"] if p["name"] == "video_vae_decode")
predicate = '(process == "ANECompilerService" AND eventMessage CONTAINS "compilation of network from file") OR (process=="aned" AND eventMessage CONTAINS "ANE_ProgramCreate, input buffer count: 1, output buffer count: 1")'
log = subprocess.check_output(
    [
        "/usr/bin/log",
        "show",
        "--style",
        "compact",
        "--start",
        stamp(t0),
        "--end",
        stamp(t1 + 1),
        "--predicate",
        predicate,
    ],
    text=True,
)
counts = dict(start=0, end=0, model=0)
for line in log.splitlines():
    if len(line) < 26 or not line[0].isdigit():
        continue
    t = datetime.datetime.fromisoformat(line[:23]).timestamp()
    if not t0 <= t <= t1:
        continue
    if "ProgramCreate" in line:
        counts["model"] += 1
    elif "Start of compilation" in line:
        counts["start"] += 1
    elif "End of compilation" in line:
        counts["end"] += 1
print(stamp(t0), stamp(t1), counts)
Path(folder.name + "_compile_counts.json").write_text(json.dumps(counts))
