"""Ascend selected-token logp evaluated on the actor's own sharded logits."""

import torch
import torch.distributed as dist


LOGP_ROWS = 32
GATHER_ROWS = 256


class ActorSelectedLogp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, model_vocab, group, rank, world):
        from vllm_ascend.worker.v2.sample.logprob import compute_token_logprobs

        width = logits.shape[-1]
        local = logits.reshape(-1, width)
        targets = labels.to(dtype=torch.long).reshape(-1)
        if local.size(0) != targets.numel() or not 0 < model_vocab <= width * world:
            raise ValueError("Incompatible sharded LM head and label shape")
        if targets.numel() and (targets.min().item() < 0 or targets.max().item() >= model_vocab):
            raise ValueError("Response or input label falls outside the model vocabulary")
        needs_grad = ctx.needs_input_grad[0]
        rank_start = rank * width
        keep_width = min(width, max(0, model_vocab - rank_start))
        local_probabilities = None
        if needs_grad:
            if keep_width == width:
                local_probabilities = torch.empty_like(local, dtype=torch.float32)
            else:
                local_probabilities = torch.zeros_like(local, dtype=torch.float32)
        result = torch.empty(targets.shape, dtype=torch.float32, device=local.device)

        gather_rows = GATHER_ROWS if world > 1 else LOGP_ROWS
        recv = full_buffer = None
        if world > 1 and len(targets):
            rows = min(gather_rows, len(targets))
            recv = torch.empty((world * rows, width), dtype=torch.float32, device=local.device)
            full_buffer = torch.empty((rows, world * width), dtype=torch.float32, device=local.device)

        for gather_start in range(0, len(targets), gather_rows):
            gather_end = min(gather_start + gather_rows, len(targets))
            shard = local[gather_start:gather_end].float().contiguous()
            full_chunk = shard
            if world > 1:
                rows = gather_end - gather_start
                gathered = recv[: world * rows]
                dist.all_gather_into_tensor(gathered, shard, group=group)
                full_chunk = full_buffer[:rows]
                torch.cat(gathered.view(world, rows, width).unbind(0), dim=1, out=full_chunk)

            # Keep the row shape and FP32 arithmetic used by the rollout logp.
            for start in range(gather_start, gather_end, LOGP_ROWS):
                end = min(start + LOGP_ROWS, gather_end)
                full = full_chunk[start - gather_start : end - gather_start, :model_vocab].contiguous()
                result[start:end] = compute_token_logprobs(full, targets[start:end, None]).flatten()
                if needs_grad and keep_width:
                    probabilities = torch.softmax(full, dim=1, dtype=torch.float32)
                    local_probabilities[start:end, :keep_width] = probabilities[:, rank_start : rank_start + keep_width]
        if needs_grad:
            ctx.save_for_backward(local_probabilities, targets)
            ctx.rank_start = rank_start
            ctx.input_shape = logits.shape
            ctx.input_dtype = logits.dtype
        return result.reshape(labels.shape)

    @staticmethod
    def backward(ctx, grad_output):
        probabilities, targets = ctx.saved_tensors
        grad = -probabilities
        width = grad.shape[1]
        offsets = targets - ctx.rank_start
        is_local = (offsets >= 0) & (offsets < width)
        safe_index = offsets.clamp(0, width - 1).unsqueeze(1)
        grad.scatter_add_(1, safe_index, is_local.float().unsqueeze(1))
        grad *= grad_output.reshape(-1, 1).float()
        return grad.reshape(ctx.input_shape).to(ctx.input_dtype), None, None, None, None, None


def selected_logp(logits, labels, model_vocab):
    from megatron.core import parallel_state as mpu

    group = mpu.get_tensor_model_parallel_group()
    return ActorSelectedLogp.apply(
        logits,
        labels,
        model_vocab,
        group,
        mpu.get_tensor_model_parallel_rank(),
        mpu.get_tensor_model_parallel_world_size(),
    )
