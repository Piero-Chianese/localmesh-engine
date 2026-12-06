import torch
import torch.nn as nn
from ..modules import sparse as sp

MIX_PRECISION_MODULES = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
    nn.Linear,
    sp.SparseConv3d,
    sp.SparseInverseConv3d,
    sp.SparseLinear,
)


def convert_module_to_f16(l):
    """
    Convert primitive modules to float16.
    """
    unpatch_fp8_forward(l)
    if isinstance(l, MIX_PRECISION_MODULES):
        for p in l.parameters():
            p.data = p.data.half()


def convert_module_to_f32(l):
    """
    Convert primitive modules to float32, undoing convert_module_to_f16().
    """
    unpatch_fp8_forward(l)
    if isinstance(l, MIX_PRECISION_MODULES):
        for p in l.parameters():
            p.data = p.data.float()


def convert_module_to(l, dtype):
    """
    Convert primitive modules to the given dtype.
    """
    if dtype == torch.float8_e4m3fn:
        convert_module_to_fp8(l)
        return

    unpatch_fp8_forward(l)
    if isinstance(l, MIX_PRECISION_MODULES):
        for p in l.parameters():
            p.data = p.data.to(dtype)


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


def scale_module(module, scale):
    """
    Scale the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().mul_(scale)
    return module


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


_FP8_DTYPE_CACHE = {}


def fp8_compute_dtype(device=None) -> torch.dtype:
    """
    Compute dtype for dequantized FP8 VAE/FlexGEMM activations on pre-Ampere GPUs.
    Flow DiT transformers keep bfloat16 because residual streams exceed fp16 range (>65504),
    whereas FlexGEMM sparse conv VAEs stay bounded and require fp16 Tensor Cores on sm < 80.
    """
    if not torch.cuda.is_available():
        return torch.bfloat16
    if isinstance(device, torch.device) and device.type == "cuda" and device.index is not None:
        idx = device.index
    elif isinstance(device, int):
        idx = device
    else:
        idx = torch.cuda.current_device()
    dtype = _FP8_DTYPE_CACHE.get(idx)
    if dtype is None:
        major, _ = torch.cuda.get_device_capability(idx)
        dtype = torch.float16 if major < 8 else torch.bfloat16
        _FP8_DTYPE_CACHE[idx] = dtype
    return dtype


def manual_cast(tensor, dtype):
    """
    Cast if autocast is not enabled.
    """
    if dtype == torch.float8_e4m3fn:
        dtype = torch.bfloat16

    if not torch.is_autocast_enabled():
        return tensor.type(dtype)
    return tensor


def str_to_dtype(dtype_str: str):
    return {
        'f16': torch.float16,
        'fp16': torch.float16,
        'float16': torch.float16,
        'bf16': torch.bfloat16,
        'bfloat16': torch.bfloat16,
        'f32': torch.float32,
        'fp32': torch.float32,
        'float32': torch.float32,
        'float8_e4m3fn': torch.float8_e4m3fn,
        'fp8': torch.float8_e4m3fn,
    }[dtype_str]

def unpatch_fp8_forward(module):
    if hasattr(module, "_original_forward_fp8"):
        module.forward = module._original_forward_fp8
        delattr(module, "_original_forward_fp8")

def _infer_activation_dtype(args, kwargs, default_dtype: torch.dtype) -> torch.dtype:
    first = args[0] if args else next(iter(kwargs.values()), None)
    if first is not None:
        dt = getattr(getattr(first, "feats", first), "dtype", None)
        if dt in (torch.float16, torch.bfloat16, torch.float32):
            return dt
    return default_dtype


def patch_fp8_forward(module):
    if hasattr(module, "_original_forward_fp8"):
        return
    module._original_forward_fp8 = module.forward
    
    def fp8_forward(*args, **kwargs):
        with torch.no_grad():
            orig_weight_data = module.weight.data
            compute_dtype = _infer_activation_dtype(args, kwargs, torch.bfloat16)
            module.weight.data = orig_weight_data.to(compute_dtype)
            has_bias = getattr(module, "bias", None) is not None
            if has_bias:
                orig_bias_data = module.bias.data
                module.bias.data = orig_bias_data.to(compute_dtype)
                
        try:
            return module._original_forward_fp8(*args, **kwargs)
        finally:
            with torch.no_grad():
                module.weight.data = orig_weight_data
                if has_bias:
                    module.bias.data = orig_bias_data
                
    module.forward = fp8_forward

def convert_module_to_fp8(l):
    """
    Convert primitive modules to float8_e4m3fn and patch their forwards to execute dynamically.
    """
    if isinstance(l, MIX_PRECISION_MODULES):
        for p in l.parameters():
            p.data = p.data.to(torch.float8_e4m3fn)
        patch_fp8_forward(l)
