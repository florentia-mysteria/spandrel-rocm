"""
Fast paths shared by the transformer trunks (DAT, HAT) on ROCm: the residual
group's closing convolution and the final norm, going between token rows and
images with HIP kernels. Every function returns None when it cannot be used, and
the caller runs its original code.
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from . import kernels
from .common import version_of

logger = logging.getLogger("spandrel.rocm")


def ln_params(norm: nn.LayerNorm) -> tuple[torch.Tensor, torch.Tensor]:
    key = tuple((t.data_ptr(), version_of(t)) for t in (norm.weight, norm.bias))
    cached = norm.__dict__.get("_spandrel_ln_params")
    if cached is None or cached[0] != key:
        cached = (
            key,
            (
                norm.weight.detach().float().contiguous(),
                norm.bias.detach().float().contiguous(),
            ),
        )
        norm.__dict__["_spandrel_ln_params"] = cached
    return cached[1]


_layout_failed = False


def _conv_input_dtype(conv: nn.Module) -> torch.dtype:
    """The dtype conv computes in: FP32 for fp32_last_group's FP32Conv2d."""
    w = conv.weight.dtype
    if type(conv).__name__ == "FP32Conv2d" and w == torch.float16:
        return torch.float32
    return w


def _layout_usable(module: nn.Module, x: torch.Tensor) -> bool:
    return (
        not _layout_failed
        and not module.training
        and x.is_cuda
        and not x.requires_grad
        and kernels.hip_kernels_available()
    )


# fp32_last_group's FP32 convolutions in FP16 with scaled values (see below);
# SPANDREL_FP32_CONV=1 keeps them in FP32
_scaled_fp32_conv = os.environ.get("SPANDREL_FP32_CONV", "").strip() != "1"
# and BF16 models' closing convolutions too; SPANDREL_BF16_CONV_FP16=0 keeps BF16
_bf16_conv_fp16 = os.environ.get("SPANDREL_BF16_CONV_FP16", "").strip() != "0"
# A power of two, so the scaling itself is exact. The trunk reaches ~1e5 and the
# last group's conv ~7e5 (trained HAT-L) where FP16 ends at 65504; / 32 keeps
# both below it.
_CONV_SCALE = 32.0


def _conv_params(conv: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None]:
    """conv's weight as fp16 and its bias as float32 (cached)."""
    key = tuple(
        None if t is None else (t.data_ptr(), version_of(t), t.dtype)
        for t in (conv.weight, conv.bias)
    )
    cached = conv.__dict__.get("_spandrel_fp16_conv")
    if cached is None or cached[0] != key:
        b = None if conv.bias is None else conv.bias.detach().float().contiguous()
        cached = (key, conv.weight.detach().half(), b)
        conv.__dict__["_spandrel_fp16_conv"] = cached
    return cached[1], cached[2]


def _scaled_fp16_conv(conv: nn.Module, x, res, H, W):  # noqa: N803
    """
    res + conv(x) computed in FP16 as s * conv2(x / s) + bias, conv2 being conv
    without its bias, for an FP32Conv2d (fp32_last_group) with FP16 weights, or
    a BF16 conv (MIOpen runs those 3-6x slower than FP16 on Radeon cards). The
    transposing kernel scales the tokens and casts them to FP16, the transposing
    add takes the sum with res in FP32 (and rounds it to BF16 for BF16 models).
    The values differ from FP32 only by FP16 rounding of the convolution's input
    and output. Returns rows of the trunk's dtype, or None.
    """
    wd = conv.weight.dtype
    if wd == torch.bfloat16:
        if x.dtype != wd or res.dtype != wd:
            return None
    elif wd != torch.float16 or x.dtype not in (torch.float16, torch.float32):
        return None
    s = _CONV_SCALE
    img = kernels.tokens_to_image(x.contiguous(), H, W, torch.float16, scale=1.0 / s)
    if img is None:
        return None
    weight, bias = _conv_params(conv)
    y = F.conv2d(
        img, weight, None, conv.stride, conv.padding, conv.dilation, conv.groups
    )
    return kernels.image_add_tokens(
        res.contiguous(),
        y.contiguous(),
        scale=s,
        out_dtype=torch.bfloat16 if wd == torch.bfloat16 else torch.float32,
        bias=bias,
    )


def residual_group_tail(module: nn.Module, x, res, x_size):
    """
    ResidualGroup's res + conv(x) with x as a (B, C, H, W) image, or None. The
    token rows are transposed (and cast to the conv's dtype) by a tiled HIP
    kernel instead of PyTorch's strided copy, and the result goes back to rows
    with the residual add in the same pass.
    """
    global _layout_failed
    conv = module.conv
    if not isinstance(conv, nn.Conv2d) or not _layout_usable(module, x):
        return None
    H, W = x_size  # noqa: N806
    try:
        if (_scaled_fp32_conv and _conv_input_dtype(conv) != conv.weight.dtype) or (
            _bf16_conv_fp16
            and conv.weight.dtype == torch.bfloat16
            and conv.padding_mode == "zeros"
        ):
            out = _scaled_fp16_conv(conv, x, res, H, W)
            if out is not None:
                return out
        img = kernels.tokens_to_image(x.contiguous(), H, W, _conv_input_dtype(conv))
        if img is None:
            return None
        if (
            type(conv) is nn.Conv2d
            and conv.weight.dtype == torch.float16
            and conv.padding_mode == "zeros"
        ):
            # the bias goes into the add below
            weight, bias = _conv_params(conv)
            y = F.conv2d(
                img, weight, None, conv.stride, conv.padding, conv.dilation, conv.groups
            )
            out = kernels.image_add_tokens(res.contiguous(), y.contiguous(), bias=bias)
            if out is not None:
                return out
        y = conv(img)
        out = kernels.image_add_tokens(res.contiguous(), y.contiguous())
        if out is None:
            out = res + y.flatten(2).transpose(1, 2)
        return out
    except torch.cuda.OutOfMemoryError:
        raise  # the caller may retry with a smaller tile
    except Exception as e:  # noqa: BLE001
        _layout_failed = True
        logger.warning("HIP layout kernels failed, falling back: %s", e)
        return None


def norm_as_image(module: nn.Module, x, H, W):  # noqa: N803
    """
    The model's final norm and rearrange(x, "b (h w) c -> b c h w") in one pass,
    or None. With fp32_last_group (FP16 weights over the FP32 trunk) the norm
    reads float32 and the image is fp16, like FP32LayerNorm's output.
    """
    global _layout_failed
    norm = module.norm
    if (
        not _layout_usable(module, x)
        or not isinstance(norm, nn.LayerNorm)
        or not norm.elementwise_affine
        or norm.bias is None
        or tuple(norm.normalized_shape) != (x.shape[-1],)
        or x.shape[-1] > 256
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    wd = norm.weight.dtype
    mixed = x.dtype == torch.float32 and wd == torch.float16
    if wd != x.dtype and not mixed:
        return None
    try:
        g, b = ln_params(norm)
        return kernels.layer_norm_with_image(
            x.contiguous(), g, b, norm.eps, H, W, image_fp16=mixed, tokens_out=False
        )[1]
    except torch.cuda.OutOfMemoryError:
        raise  # the caller may retry with a smaller tile
    except Exception as e:  # noqa: BLE001
        _layout_failed = True
        logger.warning("HIP layout kernels failed, falling back: %s", e)
        return None


def tokens_as_image(module: nn.Module, x, H, W):  # noqa: N803
    """rearrange(x, "b (h w) c -> b c h w") as a contiguous image, or None."""
    global _layout_failed
    if not _layout_usable(module, x):
        return None
    try:
        return kernels.tokens_to_image(x.contiguous(), H, W)
    except torch.cuda.OutOfMemoryError:
        raise  # the caller may retry with a smaller tile
    except Exception as e:  # noqa: BLE001
        _layout_failed = True
        logger.warning("HIP layout kernels failed, falling back: %s", e)
        return None
