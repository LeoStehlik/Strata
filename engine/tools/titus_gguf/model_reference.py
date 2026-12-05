"""Generate full-vocabulary stock and Titus T2 logits on CPU from the same GGUF as Strata.

Uses the Qwen4Moe decoder in Transformers and the upstream Titus modules. The
GGUF loader maps tensor layouts only. Expert weights and PLE rows are read on
demand so a second full copy of the model is unnecessary.
"""
import argparse
import json
from pathlib import Path

import gguf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from reference import upstream_operators


def restore_gdn_heads(tensor, axis, width):
    # The GGUF packs value heads by repetition, while HF groups them by key head.
    ordered = tensor.movedim(axis, 0)
    return (ordered.reshape(2, 16, width, *ordered.shape[1:]).transpose(0, 1)
            .reshape_as(ordered).movedim(0, axis).contiguous())


def set_weight(layer, name, value):
    path, _, leaf = name.rpartition(".")
    target = layer.get_submodule(path) if path else layer
    if getattr(target, leaf).shape != value.shape:
        raise ValueError(f"{name}: expected {getattr(target, leaf).shape}, got {value.shape}")
    setattr(target, leaf, nn.Parameter(value, requires_grad=False))


class Weights:
    def __init__(self, paths, dtype=torch.float32):
        self.dtype = dtype
        self.readers = [gguf.GGUFReader(path) for path in paths]
        self.tensors = {tensor.name: tensor for reader in self.readers for tensor in reader.tensors}
        if "blk.0.hc_attn_down.weight" not in self.tensors or "per_layer_token_embd.weight" not in self.tensors:
            raise ValueError("Supply the prepared 40-layer trunk and its PLE shard, or their merged GGUF.")

    def get(self, name, rows=slice(None)):
        tensor = self.tensors[name]
        data = gguf.quants.dequantize(tensor.data[rows], tensor.tensor_type)
        return torch.from_numpy(np.array(data, dtype=np.float32, copy=True, order="C"))

    def field(self, name):
        for reader in self.readers:
            if name in reader.fields:
                return torch.tensor(reader.fields[name].contents(), dtype=torch.long)
        raise KeyError(name)

    def hyperconnection(self, layer, prefix, source, combine=True):
        pairs = [("hc_norm", "norm"), ("input_mix_weight_down", "down"), ("input_mix_weight_up", "up")]
        if combine:
            pairs.append(("block_inject_weight", "inject"))
        for target, key in pairs:
            value = self.get(source + key + ".weight")
            # HF stores the additive offset of this unit-offset RMSNorm.
            set_weight(layer, prefix + target + ".weight", value - 1 if key == "norm" else value)


class PLETable(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights
        self.register_buffer("weight", torch.empty(0, dtype=weights.dtype))  # HF takes its dtype.

    def forward(self, ids):
        rows = self.weights.get("per_layer_token_embd.weight", ids.numpy().ravel())
        return rows.to(self.weights.dtype).reshape(*ids.shape, -1)


class ExpertRows:
    def __init__(self, weights, prefix, projections):
        self.weights = weights
        self.prefix = prefix
        self.projections = projections

    def __getitem__(self, index):
        matrices = [self.weights.get(self.prefix + "ffn_" + key + "_exps.weight", int(index)).to(self.weights.dtype)
                    for key in self.projections]
        return torch.cat(matrices) if len(matrices) > 1 else matrices[0]


def decoder_layer(config, weights, index):
    with torch.device("meta"):
        layer = hf.Qwen4MoeTextDecoderLayer(config, index)
    layer.eval()
    source = f"blk.{index}."
    weights.hyperconnection(layer, "attn_hyper_connection.", source + "hc_attn_")
    weights.hyperconnection(layer, "mlp_hyper_connection.", source + "hc_ffn_")
    set_weight(layer, "mlp.gate.weight", weights.get(source + "ffn_gate_inp.weight"))
    set_weight(layer, "mlp.shared_expert_gate.weight", weights.get(source + "ffn_gate_inp_shexp.weight").reshape(1, -1))
    for key in ("gate", "up", "down"):
        set_weight(layer, f"mlp.shared_expert.{key}_proj.weight", weights.get(source + f"ffn_{key}_shexp.weight"))
    for name, keys in (("gate_up_proj", ("gate", "up")), ("down_proj", ("down",))):
        delattr(layer.mlp.experts, name)
        setattr(layer.mlp.experts, name, ExpertRows(weights, source, keys))
    if layer.layer_type == "linear_attention":
        for name, key in (("in_proj_qkv.weight", "attn_qkv.weight"), ("conv1d.weight", "ssm_conv1d.weight")):
            packed = weights.get(source + key)
            unpacked = torch.cat((packed[:4096], restore_gdn_heads(packed[4096:], 0, 128)))
            set_weight(layer.linear_attn, name, unpacked.unsqueeze(1) if name == "conv1d.weight" else unpacked)
        for name, key, width in (("in_proj_z.weight", "attn_gate.weight", 128), ("in_proj_b.weight", "ssm_beta.weight", 1),
                                 ("in_proj_a.weight", "ssm_alpha.weight", 1), ("dt_bias", "ssm_dt.bias", 1)):
            set_weight(layer.linear_attn, name, restore_gdn_heads(weights.get(source + key), 0, width))
        set_weight(layer.linear_attn, "A_log", (-restore_gdn_heads(weights.get(source + "ssm_a"), 0, 1)).log())
        set_weight(layer.linear_attn, "out_proj.weight", restore_gdn_heads(weights.get(source + "ssm_out.weight"), 1, 128))
        set_weight(layer.linear_attn, "norm.weight", weights.get(source + "ssm_norm.weight"))
    else:
        for name, key in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output"),
                          ("q_norm", "attn_q_norm"), ("k_norm", "attn_k_norm"),
                          ("indexer.q_layernorm", "indexer.q_norm"), ("indexer.k_layernorm", "indexer.k_norm")):
            value = weights.get(source + key + ".weight")
            set_weight(layer.self_attn, name + ".weight", value - 1 if "norm" in name else value)
        set_weight(layer.self_attn, "indexer.index_qk_proj.weight",
                   torch.cat([weights.get(source + "indexer." + key + "_proj.weight") for key in ("q", "k")]))
    if layer.ple:
        embedding = layer.ple.ple_embedding
        embedding.ngram_embedding = PLETable(weights)
        for name, key in (("layer_multipliers", "layer_multipliers"), ("ngram_heads_offsets", "head_offsets"),
                          ("ngram_heads_vocab_sizes", "head_vocab_sizes")):
            setattr(embedding, name, weights.field("qwen4exp.ple." + key))
        for name, key in (("norm_query", "norm_query"), ("norm_key", "norm_key"), ("norm_conv", "norm_conv"),
                          ("key_proj", "key"), ("value_proj", "value"), ("conv1d", "conv1d")):
            value = weights.get(source + "ple_" + key + ".weight")
            if name.startswith("norm"):
                value = value - 1
            if name == "conv1d":
                value = value.unsqueeze(1)
            set_weight(layer.ple, name + ".weight", value)
    if any(parameter.is_meta for parameter in layer.parameters()):
        raise RuntimeError(f"unloaded parameter in layer {index}")
    if weights.dtype != torch.float32:
        # The GatedDeltaNet decay uses the FP32 log parameter even with BF16 residuals.
        for name, parameter in layer.named_parameters():
            if not name.endswith("A_log"):
                parameter.data = parameter.data.to(weights.dtype)
    return layer


@torch.inference_mode()
def run(args):
    config = Qwen4MoeTextConfig.from_dict(json.loads(args.config.read_text())["text_config"])
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    weights = Weights(args.gguf, dtype)
    operators = upstream_operators(args.upstream, args.adapter, 2, bf16=dtype == torch.bfloat16)
    ids = torch.tensor(json.loads(args.ids.read_text()), dtype=torch.long).reshape(1, -1)
    if not 1 <= args.last_positions <= ids.shape[1]:
        raise ValueError("--last-positions must be between 1 and the input length")
    embedding = weights.get("token_embd.weight", ids[0].numpy()).to(dtype).unsqueeze(0)
    positions = torch.arange(ids.shape[1]).expand(3, 1, -1)
    rotary = hf.Qwen4MoeTextRotaryEmbedding(config=config)(embedding, positions)
    mask = hf.create_compression_mask(config=config, inputs_embeds=embedding, attention_mask=None, cache=None)

    def block(index, residual):
        layer = decoder_layer(config, weights, index)
        return layer(residual, position_embeddings=rotary, attention_mask=mask, ple_input_ids=ids)

    def apply(step, residual, previous):
        shape = residual.shape
        y = operators(residual.reshape(-1, 4, 2048).float().numpy(),
                      previous.reshape(-1, 4, 2048).float().numpy(), 0, step)
        return torch.from_numpy(y).to(dtype).reshape(shape)

    hidden = embedding.repeat(1, 1, 4)
    for index in range(12):
        hidden = block(index, hidden)
    anchor = hidden
    for index in range(12, 28):
        hidden = block(index, hidden)
    first_exit = hidden
    looped = apply(-1, anchor, first_exit)
    for index in range(12, 28):
        if index in (15, 19, 23, 27):
            looped = apply(index - 12, looped, first_exit)
        looped = block(index, looped)

    with torch.device("meta"):
        final = hf.Qwen4MoeTextGatedResidual(config, use_combine=False)
    weights.hyperconnection(final, "", "output_hc_", combine=False)
    final.to(dtype)
    args.output.mkdir(parents=True, exist_ok=True)
    for arm, hidden in (("stock", first_exit), ("t2", looped)):
        for index in range(28, 40):
            hidden = block(index, hidden)
        last = final(hidden)[0, -args.last_positions:]
        logits = torch.cat([F.linear(last, weights.get("output.weight", slice(row, row + 512)).to(dtype))
                            for row in range(0, config.vocab_size, 512)], dim=-1)
        np.save(args.output / (arm + "-logits.npy"), logits.float().numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, action="append", required=True, help="prepared trunk and PLE shard (repeat), or their merged GGUF")
    parser.add_argument("--config", type=Path, required=True, help="original Qwen4-35B-A3B config.json")
    parser.add_argument("--upstream", type=Path, required=True, help="pinned jasontitus/loopedqwen checkout")
    parser.add_argument("--adapter", type=Path, required=True, help="ckpt_best_alesha_v3.safetensors")
    parser.add_argument("--ids", type=Path, required=True, help="JSON array of input token IDs")
    parser.add_argument("--last-positions", type=int, default=1, help="number of final positions to teacher-force")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32",
                        help="precision of the CPU decoder and adapter boundaries; logits are saved as FP32")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
