import torch
from torch.nn import functional as F
from cueduet.runtime.fun_native_weights import LiveLoRALinear


class PackedProjection:
    @torch.no_grad()
    def __init__(self, modules):
        self.modules = tuple(modules)
        if not all((isinstance(m, LiveLoRALinear) for m in modules)):
            raise TypeError("Packed decoding requires the audited live LoRA modules")
        self.sizes = [m.base.out_features for m in modules]
        self.ranks = [m.a.shape[0] for m in modules]
        self.weight = torch.cat([m.base.weight for m in modules], dim=0).contiguous()
        biases = [m.base.bias for m in modules]
        if any((b is not None for b in biases)):
            self.bias = torch.cat(
                [
                    b if b is not None else self.weight.new_zeros(n)
                    for (b, n) in zip(biases, self.sizes)
                ]
            )
        else:
            self.bias = None
        self.a = torch.cat([m.a for m in modules], dim=0).contiguous()

    @torch.no_grad()
    def refresh(self):
        self.a.copy_(torch.cat([m.a for m in self.modules], dim=0))

    def __call__(self, x):
        bases = F.linear(x, self.weight, self.bias).split(self.sizes, dim=-1)
        low = F.linear(x, self.a).split(self.ranks, dim=-1)
        return tuple(
            (base + F.linear(z, m.b) * m.scale for (base, z, m) in zip(bases, low, self.modules))
        )


def install(decoder):
    if hasattr(decoder, "_native_packed_projections"):
        return decoder._native_packed_projections
    projections = []
    for layer in decoder.crq_transformer.layers:
        a = layer.self_attn
        m = layer.mlp
        projections.append(
            (
                PackedProjection([a.q_proj, a.k_proj, a.v_proj]),
                PackedProjection([m.gate_proj, m.up_proj]),
            )
        )
    decoder._native_packed_projections = projections
    return projections
