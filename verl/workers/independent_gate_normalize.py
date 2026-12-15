"""Match the rollout's batch-invariant FP32 expert softmax on the actor."""

import torch


class AscendBIExpertSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores):
        import batch_invariant_ops  # noqa: F401

        exp_scores = torch.exp(scores - torch.amax(scores, dim=-1, keepdim=True))
        denominator = torch.ops.batch_invariant_ops.npu_reduce_sum_batch_invariant(exp_scores, -1, True)
        probs = exp_scores / denominator
        ctx.save_for_backward(probs)
        return probs

    @staticmethod
    def backward(ctx, grad):
        (probs,) = ctx.saved_tensors
        return probs * (grad - (probs * grad).sum(dim=-1, keepdim=True))


def normalize_expert_scores(scores: torch.Tensor) -> torch.Tensor:
    """Normalize selected Qwen3 MoE scores over eight experts."""
    if scores.ndim != 2 or scores.shape[-1] != 8 or scores.dtype != torch.float32:
        raise ValueError("Ascend train-rollout alignment requires FP32 scores for eight selected experts.")
    return AscendBIExpertSoftmax.apply(scores)
