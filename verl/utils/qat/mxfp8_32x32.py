"""Ray worker setup for the Ascend MXFP8 32x32 train-rollout recipe."""

from functools import wraps
from types import SimpleNamespace

import torch


def _export_weight(name, weight):
    import torch_npu

    quantized, forward_scale, _ = torch_npu.npu_dynamic_block_mx_quant(
        weight.contiguous(), dst_type=torch.float8_e4m3fn
    )
    groups = (weight.shape[-1] + 31) // 32
    scale = forward_scale.flatten(-2, -1)[..., :groups].view(torch.uint8)
    if scale.shape != (*weight.shape[:-1], groups):
        raise RuntimeError(f"Unexpected ModelSlim MXFP8-32x32 scale shape for {name}: {scale.shape}")
    yield name, quantized
    yield name + "_scale", scale


def _install_recipe_selection():
    from megatron.core import fp8_utils
    from mindspeed.args_utils import get_full_args
    from mindspeed.core.transformer_engine.transformer_engine import get_fp8_recipe_wrapper
    from transformer_engine.common.recipe import MXFP832x32BlockScaling

    original = fp8_utils.get_fp8_recipe
    if getattr(original, "_verl_mxfp8_32x32", False):
        return
    select_native = get_fp8_recipe_wrapper(original)

    @wraps(original)
    def select(config):
        requested = getattr(config.fp8_recipe, "value", config.fp8_recipe)
        if requested != "mxfp8-32x32":
            return original(config)
        get_full_args().mxfp8_32x32 = True
        recipe = select_native(SimpleNamespace(fp8=config.fp8, fp8_recipe="mxfp8"))
        if not isinstance(recipe, MXFP832x32BlockScaling):
            raise RuntimeError(f"Expected TENPU MXFP8-32x32, got {type(recipe).__name__}")
        return recipe

    select._verl_mxfp8_32x32 = True
    fp8_utils.get_fp8_recipe = select


def _preserve_32x32_weight_usage():
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP832x32Quantizer

    original = MXFP832x32Quantizer.set_usage
    if getattr(original, "_verl_mxfp8_32x32", False):
        return

    @wraps(original)
    def set_usage(quantizer, rowwise=None, columnwise=None):
        # Retain the 32x32 layout when Actor scoring requests rowwise only.
        if rowwise is True:
            columnwise = True
        return original(quantizer, rowwise=rowwise, columnwise=columnwise)

    set_usage._verl_mxfp8_32x32 = True
    MXFP832x32Quantizer.set_usage = set_usage


def setup():
    """Install the native 32x32 recipe for a matching Actor and ModelSlim rollout."""
    from verl.utils.qat.ascend_modelslim import ModelSlimMxfp8WeightExporter

    _install_recipe_selection()
    _preserve_32x32_weight_usage()
    ModelSlimMxfp8WeightExporter._export_weight = staticmethod(_export_weight)
