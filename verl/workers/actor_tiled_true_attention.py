"""Use decode-compatible forward arithmetic at Megatron's native attention boundary."""

from copy import copy

import torch
from torch.autograd.function import once_differentiable

from vllm_ascend.attention.bf16_paged_attention import (
    KV_PAGE_SIZE,
    make_actor_batches,
    pack_actor_kv,
    run_single_query_batches,
)

_masks = {}


def aligned_attention(query, key, value, packed, scale):
    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
        raise ValueError("Expected packed THD Q/K/V in the BF16 alignment path.")
    if any(t.dtype != torch.bfloat16 for t in (query, key, value)):
        raise ValueError("Aligned causal attention requires BF16 query, key and value states.")
    metadata = getattr(packed, "_aligned_paged_attention", None)
    if metadata is None:
        offsets = packed.cu_seqlens_q.tolist()
        if offsets != packed.cu_seqlens_kv.tolist() or offsets[-1] != len(query):
            raise ValueError("BF16 causal attention requires the same packed Q and KV spans.")
        padded_lengths, batches = make_actor_batches(offsets, query.device)
        metadata = (offsets, padded_lengths, batches)
        packed._aligned_paged_attention = metadata
    offsets, padded_lengths, batches = metadata
    key_cache, value_cache = pack_actor_kv(key, value, offsets, padded_lengths, KV_PAGE_SIZE)
    if query.device not in _masks:
        _masks[query.device] = torch.ones((2048, 2048), dtype=torch.bool, device=query.device).triu_(1)
    return run_single_query_batches(
        query,
        key_cache,
        value_cache,
        batches,
        _masks[query.device],
        scale,
        KV_PAGE_SIZE,
        key.shape[1],
        torch.empty_like(query, memory_format=torch.contiguous_format),
    )


class AlignedMegatronAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, native_forward, native_args, packed, scale):
        output = aligned_attention(query, key, value, packed, scale)
        native_lengths = getattr(packed, "_npu_native_backward_lengths", None)
        if native_lengths is None:
            offsets = packed._aligned_paged_attention[0]
            native_lengths = copy(packed)
            lengths_cpu = torch.tensor(offsets, dtype=packed.cu_seqlens_q.dtype, device="cpu")
            native_lengths.cu_seqlens_q = lengths_cpu
            native_lengths.cu_seqlens_kv = lengths_cpu
            packed._npu_native_backward_lengths = native_lengths
        ctx.save_for_backward(query, key, value)
        ctx.native_forward = native_forward
        ctx.native_args = (*native_args[:3], native_lengths, native_args[4])
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        # The native packed training attention supplies the derivative for the
        # same causal softmax. This deliberately uses the native training
        # kernel's recorded/recomputed softmax state for the backward.
        with torch.enable_grad():
            inputs = tuple(t.detach().requires_grad_(True) for t in ctx.saved_tensors)
            reference = ctx.native_forward(*inputs, *ctx.native_args)
            grads = torch.autograd.grad(reference, inputs, grad_output.contiguous())
        return (*grads, None, None, None, None)


def install(module):
    native_forward = module.forward
    scale = float(module.config.kv_channels) ** -0.5

    def forward(
        query,
        key,
        value,
        attention_mask,
        attn_mask_type,
        attention_bias=None,
        packed_seq_params=None,
        num_splits=None,
    ):
        if packed_seq_params is None or attention_bias is not None or module.config.attention_dropout != 0:
            raise ValueError("BF16 alignment requires packed causal attention with zero dropout and no bias.")
        if attn_mask_type.name not in {"causal", "padding_causal"}:
            raise ValueError(f"Unsupported actor attention mask type: {attn_mask_type}")
        native_args = (attention_mask, attn_mask_type, attention_bias, packed_seq_params, num_splits)
        if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)):
            return AlignedMegatronAttention.apply(
                query,
                key,
                value,
                native_forward,
                native_args,
                packed_seq_params,
                scale,
            )
        return aligned_attention(query, key, value, packed_seq_params, scale)

    module.forward = forward


def configure(model):
    """Install the aligned forward once on the Qwen3-30B-A3B attention layers."""
    if getattr(model, "_bf16_single_query_installed", False):
        return
    layers = tuple(module for module in model.modules() if type(module).__name__ == "TEDotProductAttention")
    if len(layers) != 48:
        raise ValueError(f"Expected 48 Qwen3 attention layers, got {len(layers)}.")
    for layer in layers:
        install(layer)
    model._bf16_single_query_installed = True
