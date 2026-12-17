"""第一次安装时逐层核对原始 VAE 权重摘要和设备分配。"""

import ctypes
import hashlib
import json

from .paths import VAE


def verify(root):
    if not __debug__:
        raise RuntimeError("需要启用 Python 校验")
    for name in ("stage", "compute", "bridge"):
        ctypes.CDLL(str(root / (name + ".dylib")))
    count = 0
    for rows in (1344, 4096, 4480, 4800, 6864, 7216, 7616):
        for n in (21504, 28672):
            p = root / f"mm_{rows}_5376_{n}_row.json"
            assert json.loads(p.read_text()) == [
                ["ios17.matmul", "MLNeuralEngineComputeDevice"]
            ]
            assert (p.with_suffix(".mlmodelc") / "model.mil").is_file()
            count += 1
    with VAE.open("rb") as f:
        header_size = int.from_bytes(f.read(8), "little")
        table = json.loads(f.read(header_size))
        for i in range(36):
            p = root / "compiled" / f"ff{i}.json"
            plan = json.loads(p.read_text())
            assert (
                plan["index"] == i
                and len(plan["plan"]) == 5
                and all(x[1] == "MLNeuralEngineComputeDevice" for x in plan["plan"])
            )
            assert (
                p.with_suffix(".mlmodelc") / "weights/weight.bin"
            ).stat().st_size >= 100663296
            digests = []
            for name in ("w1.weight", "w1.bias", "w2.weight", "w2.bias"):
                item = table[f"decoder.transformer_blocks.{i}.ff.{name}"]
                assert item["dtype"] == "F16"
                start, end = item["data_offsets"]
                f.seek(8 + header_size + start)
                digests.append(hashlib.sha256(f.read(end - start)).hexdigest())
            assert digests == plan["weight_sha256"]
    print("已核对", count, "个去噪投影图、36 个解码图及 144 份原始权重。")
