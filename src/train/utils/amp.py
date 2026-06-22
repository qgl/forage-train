from __future__ import annotations

from typing import Any


def create_grad_scaler(device_type: str = "cuda", enabled: bool = True, torch_module: Any = None) -> Any:
    """Create a GradScaler across PyTorch AMP API versions."""
    if torch_module is None:
        import torch as torch_module

    torch_amp = getattr(torch_module, "amp", None)
    grad_scaler = getattr(torch_amp, "GradScaler", None) if torch_amp is not None else None
    if grad_scaler is not None:
        try:
            return grad_scaler(device_type, enabled=enabled)
        except TypeError:
            try:
                return grad_scaler(device_type=device_type, enabled=enabled)
            except TypeError:
                return grad_scaler(enabled=enabled)

    if device_type == "cuda":
        cuda_amp = getattr(getattr(torch_module, "cuda", None), "amp", None)
        cuda_grad_scaler = getattr(cuda_amp, "GradScaler", None) if cuda_amp is not None else None
        if cuda_grad_scaler is not None:
            return cuda_grad_scaler(enabled=enabled)

    raise RuntimeError("Current PyTorch install does not provide a compatible GradScaler")
