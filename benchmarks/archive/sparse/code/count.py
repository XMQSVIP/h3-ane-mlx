import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

base = Path(__file__).resolve().parent


def fmt(t):
    return datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")


for n in sys.argv[1:]:
    d = json.load(open(base / (n + ".json")))
    query = '(process == "ANECompilerService" AND eventMessage CONTAINS "compilation of network from file") OR (process=="aned" AND eventMessage CONTAINS "ANE_ProgramCreate, input buffer count:")'
    log = subprocess.check_output(
        [
            "/usr/bin/log",
            "show",
            "--style",
            "compact",
            "--start",
            fmt(d["start"]),
            "--end",
            fmt(d["end"] + 1),
            "--predicate",
            query,
        ],
        text=True,
    )
    rows = []
    for line in log.splitlines():
        if not re.match(r"^\d{4}-\d{2}-\d{2} ", line):
            continue
        t = datetime.datetime.fromisoformat(line[:23]).timestamp()
        if not d["start"] <= t <= d["end"]:
            continue
        if "ProgramCreate" in line:
            status = line.split("input buffer count: ")[1]
        elif "Start of compilation" in line:
            status = "start"
        elif "End of compilation" in line:
            status = "end"
        else:
            continue
        rows.append([round(t - d["start"], 4), status])
    print(
        n,
        fmt(d["start"]),
        len([v for _, v in rows if v == "start"]),
        len([v for _, v in rows if v == "end"]),
        len([v for _, v in rows if v not in ("start", "end")]),
        rows[:3],
    )
    (base / (n + ".times.json")).write_text(json.dumps(rows, indent=1))
