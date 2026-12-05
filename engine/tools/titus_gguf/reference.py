"""Check probe.cpp results against the Titus checkpoint's equations in NumPy."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np


def load_weights(path):
    with path.open("rb") as stream:
        header_size, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(header_size))
    weights = {}
    for key, tensor in header.items():
        if not (key.startswith("workspace_entry.") or ".mixer." in key):
            continue
        assert tensor["dtype"] == "F32", (key, tensor["dtype"])
        weights[key] = np.memmap(path, mode="r", dtype="<f4", shape=tuple(tensor["shape"]),
                                 offset=8 + header_size + tensor["data_offsets"][0])
    return weights


def rms(x):
    return np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(1e-6))


def expected(weights, base, prev, passes, extra, step):
    if step == 0:
        return base
    entry = step == -1
    prefix = "workspace_entry." if entry else f"core_steps.{step}.mixer."
    w = {k[len(prefix):]: value for k, value in weights.items() if k.startswith(prefix)}

    def gate(base_key, stem):
        offsets = w[stem + "_pass"][extra] + w[stem + "_rem"][passes - 2 - extra]
        return np.tanh(w[base_key] + offsets).reshape(4, 2048)

    n = len(base)
    ns = prev / rms(prev) * w["norm_s.weight" if entry else "norm.weight"].reshape(4, 2048)
    if entry:
        na = base / rms(base) * w["norm_a.weight"].reshape(4, 2048)
        inputs = np.concatenate((ns.reshape(n, -1), na.reshape(n, -1)), axis=1)
        delta = (inputs @ w["entry_a"].T @ w["entry_b"].T).reshape(n, 4, 2048)
        return (base + gate("g_state_base", "g_state") * (ns * (rms(base) / rms(ns)) - base)
                + gate("g_mix_base", "g_mix") * delta * (rms(base) / rms(delta)))
    delta = (ns.reshape(n, -1) @ w["mix_a"].T @ w["mix_b"].T).reshape(n, 4, 2048)
    return (base + gate("delta_kappa", "dkappa") * base
            + gate("gamma", "gamma") * delta * (rms(base) / rms(delta)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("probe_output", type=Path)
    args = parser.parse_args()
    weights = load_weights(args.checkpoint)
    largest = 0
    checks = 0
    with args.probe_output.open("rb") as records:
        for passes in (2, 3):
            for rows in (1, 17):
                index = np.arange(rows * 8192).reshape(rows, 4, 2048)
                base = ((index % 193) - 96).astype("f4") * np.float32(0.0125)
                prev = ((index % 241) - 120).astype("f4") * np.float32(0.009)
                for extra in range(passes - 1):
                    for step in (-1, 0, 3, 7, 11, 15):
                        want = expected(weights, base, prev, passes, extra, step)
                        got = np.fromfile(records, dtype="<f4", count=want.size).reshape(want.shape)
                        assert np.isfinite(got).all()
                        if step == 0:
                            np.testing.assert_array_equal(got, want)
                        else:
                            np.testing.assert_allclose(got, want, atol=2e-5, rtol=2e-5)
                        largest = max(largest, float(np.max(np.abs(got - want))))
                        checks += 1
        assert not records.read(1), "unconsumed probe output"
    print(f"{checks} comparisons passed, maximum absolute error {largest:.8g}")


if __name__ == "__main__":
    main()
