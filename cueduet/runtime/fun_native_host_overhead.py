import builtins
from types import FunctionType, MethodType
import torch


def tensor_any(value):
    return bool(value.any()) if torch.is_tensor(value) else builtins.any(value)


def install_tensor_any(cls):
    if getattr(cls, "_native_tensor_any", False):
        return
    for name in ("prepare_inputs_for_generation", "_sample"):
        fn = getattr(cls, name)
        if fn.__module__ != "funaudiochat.modeling_funaudiochat":
            raise RuntimeError("Unexpected generation patch order")
        replacement = FunctionType(
            fn.__code__,
            dict(fn.__globals__, any=tensor_any),
            fn.__name__,
            fn.__defaults__,
            fn.__closure__,
        )
        replacement.__kwdefaults__ = fn.__kwdefaults__
        setattr(cls, name, replacement)
    cls._native_tensor_any = True


def install_last_speech_head(base):
    head = base.audio_invert_tower.lm_head
    original = head.forward

    def forward(self, x, *args, **kw):
        if getattr(base, "_active_batch_generation_tracker", None) is not None and (
            not torch.is_grad_enabled()
        ):
            x = x[:, -1:] if x.ndim == 3 else x
        return original(x, *args, **kw)

    head.forward = MethodType(forward, head)
