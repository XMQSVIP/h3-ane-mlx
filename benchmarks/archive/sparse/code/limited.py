import os
import subprocess
import sys
from pathlib import Path

env = dict(os.environ, PYTHONPATH=str(Path.home() / "h3-ane-mlx"))
with open(sys.argv[1] + ".log", "x") as f:
    try:
        subprocess.run(
            [sys.executable, "-Bu", "bench.py", *sys.argv[1:]],
            check=True,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=62,
        )
    except subprocess.TimeoutExpired:
        print("timeout")
        raise
print(Path(sys.argv[1] + ".log").read_text()[-441:])
