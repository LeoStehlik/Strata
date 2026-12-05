"""Check probe.cpp results against the Titus checkpoint's equations in NumPy."""
import argparse
import json
import struct
import sys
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


def round_bf16(x):
    """Round finite FP32 inputs to BF16 using round-to-nearest-even; keep an FP32 carrier."""
    bits = np.asarray(x, dtype="<f4").view("<u4")
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view("<f4")


def expected(weights, base, prev, passes, extra, step, *, bf16=False):
    if step == 0:
        return base
    if bf16:
        base, prev = round_bf16(base), round_bf16(prev)
    entry = step == -1
    prefix = "workspace_entry." if entry else f"core_steps.{step}.mixer."
    w = {k[len(prefix):]: value for k, value in weights.items() if k.startswith(prefix)}

    def gate(base_key, stem):
        value = (w[base_key] + w[stem + "_pass"][extra]) + w[stem + "_rem"][passes - 2 - extra]
        return np.tanh(value).reshape(4, 2048)

    n = len(base)
    ns = prev / rms(prev) * w["norm_s.weight" if entry else "norm.weight"].reshape(4, 2048)
    if entry:
        na = base / rms(base) * w["norm_a.weight"].reshape(4, 2048)
        inputs = np.concatenate((ns.reshape(n, -1), na.reshape(n, -1)), axis=1)
        delta = (inputs @ w["entry_a"].T @ w["entry_b"].T).reshape(n, 4, 2048)
        state = ns * rms(base) - base
        state_gain = gate("g_state_base", "g_state")
        delta_gain = gate("g_mix_base", "g_mix")
    else:
        delta = (ns.reshape(n, -1) @ w["mix_a"].T @ w["mix_b"].T).reshape(n, 4, 2048)
        state, state_gain, delta_gain = base, gate("delta_kappa", "dkappa"), gate("gamma", "gamma")
    matched = delta * (rms(base) / rms(delta))
    out = (base + state_gain * state) + delta_gain * (delta + (matched - delta))
    return round_bf16(out) if bf16 else out


def upstream_operators(repo, checkpoint, passes, *, bf16=False, device="cpu"):
    """Run the actual serving plugin on the selected PyTorch device. Only this optional check needs PyTorch."""
    sys.path.insert(0, str(repo.resolve() / "vllm_looped_qwen38"))
    import torch
    from safetensors.torch import load_file
    from vllm_looped_qwen38.layers import HCPreFoldedCrossPassMixer, HCPreFoldedWorkspaceEntry

    tensors = load_file(str(checkpoint))
    operators = {}
    for extra in range(passes - 1):
        slots = dict(p_idx=extra, rem_idx=passes - 2 - extra, per_pass=True,
                     max_slot=2, delta_rms_match=True)
        entry = HCPreFoldedWorkspaceEntry(2048, 4, 128)
        entry.load_from_ckpt(tensors, **slots)
        operators[extra, -1] = entry.to(device)
        for step in (3, 7, 11, 15):
            mixer = HCPreFoldedCrossPassMixer(2048, 4, 128)
            mixer.load_from_ckpt(tensors, step_idx=step, **slots)
            operators[extra, step] = mixer.to(device)

    @torch.inference_mode()
    def apply(base, prev, extra, step):
        if step == 0:
            return base
        n = len(base)
        op = operators[extra, step]
        a, b = torch.from_numpy(base.reshape(n, -1)), torch.from_numpy(prev.reshape(n, -1))
        if bf16:
            a, b = a.bfloat16(), b.bfloat16()
        return op(a.to(device), b.to(device)).float().cpu().numpy().reshape(base.shape)
    return apply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("probe_output", type=Path)
    parser.add_argument("--upstream", type=Path, help="checkout of jasontitus/loopedqwen")
    parser.add_argument("--activation-dtype", choices=("float32", "bfloat16"), default="bfloat16",
                        help="must match the activation dtype used to generate the probe output")
    parser.add_argument("--torch-device", choices=("cpu", "cuda"), default="cpu",
                        help="device for the upstream PyTorch operators (ROCm also uses cuda)")
    args = parser.parse_args()
    if args.torch_device != "cpu" and not args.upstream:
        parser.error("--torch-device cuda requires --upstream")
    bf16 = args.activation_dtype == "bfloat16"
    weights = load_weights(args.checkpoint)
    largest = 0
    checks = 0
    different = elements = 0
    with args.probe_output.open("rb") as records:
        for passes in (2, 3):
            upstream = upstream_operators(args.upstream, args.checkpoint, passes, bf16=bf16, device=args.torch_device) if args.upstream else None
            for rows in (1, 2, 17, 257):
                index = np.arange(rows * 8192).reshape(rows, 4, 2048)
                base = ((index % 193) - 96).astype("f4") * np.float32(0.0125)
                prev = ((index % 241) - 120).astype("f4") * np.float32(0.009)
                if rows == 2:
                    prev[:, 0] *= np.float32(0.0001)
                for extra in range(passes - 1):
                    for step in (-1, 0, 3, 7, 11, 15):
                        want = (upstream(base, prev, extra, step) if upstream
                                else expected(weights, base, prev, passes, extra, step, bf16=bf16))
                        got = np.fromfile(records, dtype="<f4", count=want.size).reshape(want.shape)
                        assert np.isfinite(got).all()
                        if step == 0:
                            np.testing.assert_array_equal(got, want)
                        elif bf16:
                            # A shift across a BF16 rounding midpoint is possible between different FP32 reductions.
                            np.testing.assert_array_equal(got, round_bf16(got))
                            np.testing.assert_allclose(got, want, atol=1e-7, rtol=2**-7)
                            different += np.count_nonzero(got != want)
                            elements += got.size
                        else:
                            np.testing.assert_allclose(got, want, atol=1e-6, rtol=1e-6)
                        largest = max(largest, float(np.max(np.abs(got - want))))
                        checks += 1
        assert not records.read(1), "unconsumed probe output"
    if bf16:
        assert different <= elements * 1e-4, f"{different}/{elements} active outputs differ in BF16"
        print(f"{elements - different}/{elements} active BF16 output elements are equal")
    print(f"{checks} comparisons passed, maximum absolute error {largest:.8g}")


if __name__ == "__main__":
    main()
