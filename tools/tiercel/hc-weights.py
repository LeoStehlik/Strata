"""Write only Qwen4 HC projections from a Q8_0 backbone as BF16, for hc-pair.cpp."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal" / "tools"))
from gguf_reader import GGUFFile

BLOCK = np.dtype([("scale", "<f2"), ("codes", np.int8, (32,))])
TIMED = (0, 1, 38, 39, 40, 41, 78, 79)


def as_bf16(blocks):
    values = blocks["codes"] * blocks["scale"].astype(np.float32)[:, None]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite Q8_0 scale")
    bits = values.view(np.uint32)
    # Round to nearest, ties to even.
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")


def stream(gguf, pairs, out):
    tensors = {t.name: t for t in gguf.tensors}
    with gguf.path.open("rb") as f:
        for i in pairs:
            layer, sublayer = divmod(i, 2)
            kind = ("attn", "ffn")[sublayer]
            for part, size in (("down", 256), ("inject", 4)):
                name = f"blk.{layer}.hc_{kind}_{part}.weight"
                t = tensors.get(name)
                if t is None or t.type_name != "Q8_0" or t.shape != [8192, size]:
                    raise ValueError(f"{name} must be a Q8_0 tensor of shape [8192, {size}]")
                f.seek(gguf.data_start + t.offset)
                count = size * 8192 // 32
                blocks = np.fromfile(f, dtype=BLOCK, count=count)
                if len(blocks) != count:
                    raise ValueError(f"Truncated {name}")
                out.write(as_bf16(blocks).tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", type=Path)
    parser.add_argument("mode", choices=("check", "time"))
    args = parser.parse_args()
    stream(GGUFFile(args.backbone), TIMED if args.mode == "time" else range(80), sys.stdout.buffer)
