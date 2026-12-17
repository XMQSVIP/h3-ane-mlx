"""Compile from installed weights in a staging directory. Publish only verified artifacts."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .paths import ASSETS, BASE, check_host, check_idle, inventory, valid_assets
from .verify import verify


def build():
    check_host()
    check_idle()
    if ASSETS.exists():
        if not valid_assets():
            raise RuntimeError(
                f"Assets changed. Move {ASSETS} aside before rebuilding."
            )
        verify(ASSETS)
        return
    BASE.mkdir(parents=True, exist_ok=True, mode=0o700)
    src = Path(__file__).resolve().parent / "sources"
    work = Path(tempfile.mkdtemp(prefix=".building-", dir=BASE))

    def run(*args):
        subprocess.run(args, cwd=work, check=True)

    try:
        run(
            "xcrun",
            "clang",
            "-O3",
            "-ffp-contract=off",
            "-mcpu=native",
            "-fblocks",
            "-dynamiclib",
            src / "stage.c",
            "-o",
            "stage.dylib",
        )
        for name in ("compute", "bridge"):
            run(
                "xcrun",
                "clang",
                "-O3",
                "-dynamiclib",
                "-fobjc-arc",
                "-framework",
                "Foundation",
                "-framework",
                "CoreML",
                src / (name + ".m"),
                "-o",
                name + ".dylib",
            )
        for attempt in range(5):
            try:
                run(sys.executable, "-B", src / "projections.py", str(attempt))
                break
            except subprocess.CalledProcessError as exc:
                if exc.returncode != 75 or attempt == 4:
                    raise
                print("Retrying unconfirmed Core ML projections in a fresh process.")
        run(sys.executable, "-B", src / "vae_export.py")
        verify(work)
        (work / "manifest.json").write_text(json.dumps(inventory(work), indent=2))
        if ASSETS.exists():
            raise FileExistsError(ASSETS)
        work.rename(ASSETS)
    finally:
        if work.exists():
            shutil.rmtree(work)
    print("Assets ready:", ASSETS)


if __name__ == "__main__":
    build()
