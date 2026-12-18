import math
import torch


def full_jsd(log_p, log_q):
    assert log_p.shape == log_q.shape
    log_m = torch.logaddexp(log_p, log_q) - math.log(2.0)
    value = 0.5 * (
        (log_p.exp() * (log_p - log_m)).sum(-1) + (log_q.exp() * (log_q - log_m)).sum(-1)
    )
    assert torch.isfinite(value).all()
    assert value.min() >= -1e-06 and value.max() <= math.log(2.0) + 1e-06
    return value.clamp_min(0.0)
