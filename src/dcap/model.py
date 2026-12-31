"""Deliverable-capacity model: Equations (3), (5), (6), (7), (10) of the filed spec.

Unit conversions and the inputs the spec leaves open are the modelling choices
M1-M4 in PLAN.md section 4. Nothing else is added.
"""
from dataclasses import dataclass

from .constants import (BYTES_PER_KV_ELEM, BYTES_PER_WEIGHT,
                        FLOPS_PER_TOKEN_PER_PARAM, GPU, LLM)


@dataclass(frozen=True)
class Cell:
    fits: bool
    kv_bytes: float
    n_fit: float            # Eq. 7 first factor: concurrent requests whose KV fits (real-valued)
    c_arith: float          # tok/s, Eq. 3 FLOPS_peak branch
    c_membw: float          # tok/s, Eq. 3 AI*BW_mem branch
    c_compute: float        # tok/s, Eq. 3
    c_memory: float         # tok/s, Eq. 7
    c_transport: float      # tok/s
    c_hat: float            # tok/s, Eq. 10 with w = eta = kappa = 1
    binding: str


def weight_bytes(m: LLM) -> float:
    return m.n_params * BYTES_PER_WEIGHT


def kv_bytes(m: LLM, ctx: int, batch: float) -> float:
    """Eq. (5): KV_bytes = 2 * L * h_kv * d_head * p * Len_ctx * B."""
    return 2 * m.n_layers * m.h_kv * m.d_head * BYTES_PER_KV_ELEM * ctx * batch


def evaluate(g: GPU, m: LLM, ctx: int, batch: float, *, mfu: float = 1.0, mbu: float = 1.0,
             transport_bps: float = float("inf"), wire_bytes_per_token: float = 64.0) -> Cell:
    wb = weight_bytes(m)
    kv = kv_bytes(m, ctx, batch)
    kv_per_req = kv / batch
    n_fit = (g.hbm - wb) / kv_per_req                     # Eq. 7, first factor
    fits = wb + kv <= g.hbm                               # Eq. 6
    if not fits:
        return Cell(False, kv, n_fit, 0, 0, 0, 0, 0, 0.0, "no-fit (Eq.6 gate)")
    flops_per_token = FLOPS_PER_TOKEN_PER_PARAM * m.n_params          # M3
    step_bytes = wb + kv                                              # M2
    ai = flops_per_token * batch / step_bytes                         # M1, FLOP per byte
    c_arith = g.flops_peak * mfu / flops_per_token
    c_membw = ai * g.bw_mem * mfu / flops_per_token
    c_compute = min(c_arith, c_membw)                                 # Eq. 3
    c_memory = n_fit * (g.bw_mem * mbu / step_bytes)                  # Eq. 7
    c_transport = transport_bps / (8 * wire_bytes_per_token)          # M4
    c_hat = min(c_compute, c_memory, c_transport)                     # Eq. 10
    if c_hat == c_transport and c_transport < min(c_compute, c_memory):
        binding = "transport"
    elif c_memory < c_compute:
        binding = "memory term (Eq.7)"
    elif c_arith <= c_membw:
        binding = "arithmetic (Eq.3 FLOPS)"
    else:
        binding = "memory bandwidth (Eq.3 AI*BW)"
    return Cell(True, kv, n_fit, c_arith, c_membw, c_compute, c_memory, c_transport, c_hat, binding)


def ceiling(g: GPU, m: LLM, ctx: int, **kw) -> tuple[int, Cell | None]:
    """Largest integer concurrency that passes Eq. 6, and the cell there."""
    wb = weight_bytes(m)
    n = int((g.hbm - wb) // kv_bytes(m, ctx, 1))
    if g.hbm < wb or n < 1:
        return 0, None
    return n, evaluate(g, m, ctx, n, **kw)


def request_capacity(g: GPU, m: LLM, mean_prefill: float, mean_decode: float, *,
                     batch_cap: int = 128, u: float = 1.0) -> dict:
    """M6 (proposed): tier capacity in requests/s for one GPU.

    Built from the spec's step-time relation (para 0095): each step takes at least the larger of
    its compute time and its memory time. GPU time per request = prompt compute time
    + output tokens x decode step time / concurrency. One utilisation factor u = MFU = MBU.
    """
    wb = weight_bytes(m)
    kv_tok = kv_bytes(m, 1, 1)                                  # Eq. 5 per token, per request
    n_fit = (g.hbm - wb) / (kv_tok * (mean_prefill + mean_decode))   # Eq. 6 as a concurrency limit
    if n_fit < 1:
        return dict(cap=0.0, batch=0, binding="no-fit (Eq.6 gate)", n_fit=n_fit)
    b = min(batch_cap, int(n_fit))
    flops_tok = FLOPS_PER_TOKEN_PER_PARAM * m.n_params          # M3
    ctx = mean_prefill + mean_decode / 2                        # mean context held while decoding
    t_arith = flops_tok * b / (g.flops_peak * u)
    t_mem = (wb + b * kv_tok * ctx) / (g.bw_mem * u)            # M2
    t_step = max(t_arith, t_mem)                                # para 0095
    t_prefill = flops_tok * mean_prefill / (g.flops_peak * u)
    gpu_time = t_prefill + mean_decode * t_step / b
    return dict(cap=1.0 / gpu_time, batch=b, n_fit=n_fit,
                binding="arithmetic" if t_arith >= t_mem else "memory bandwidth",
                prefill_share=t_prefill / gpu_time)
