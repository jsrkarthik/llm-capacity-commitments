"""PLAN v2 model code. Nothing here changes model.py (E2/E3 stay reproducible).

tier_capacity  : M6 (approved 2026-12-19) for one tier, with the E1 memory budget (0.90 of
                 nameplate) and the server's sequence cap. Option attn=True adds the attention
                 term to the FLOP count (M9, PROPOSED - not yet approved).
mix_capacity   : M7 (PROPOSED - not yet approved): the single-tier relations applied to the
                 time-averaged batch of a mix. Real-valued concurrency. Reduces to M6 without the
                 integer floor when the mix has one tier.
Tier label     : total tokens held at the end of the request (prompt + output), as in E1.
"""
import math

from .constants import FLOPS_PER_TOKEN_PER_PARAM, GPU, LLM
from .model import kv_bytes, weight_bytes

UTIL = 0.90        # --gpu-memory-utilization, PROTOCOL_E1 section 2
MAX_SEQS = 512     # --max-num-seqs, PROTOCOL_E1 section 2


def kv_tokens(g: GPU, m: LLM, util: float = UTIL) -> float:
    return (util * g.hbm - weight_bytes(m)) / kv_bytes(m, 1, 1)


def attn_flops_per_token(m: LLM, ctx: float) -> float:
    """M9 (proposed): score and value mixing over ctx cached positions, all layers.
    2*d_model*ctx FLOPs for the scores and the same for the weighted sum, per layer."""
    return 4 * m.n_layers * m.d_model * ctx


def prefill_time(g: GPU, m: LLM, prompt: float, *, attn: bool, u: float = 1.0) -> float:
    flops = FLOPS_PER_TOKEN_PER_PARAM * m.n_params * prompt          # M3
    if attn:
        flops += 2 * m.n_layers * m.d_model * prompt * prompt        # sum of M9 over positions
    return flops / (g.flops_peak * u)


def step_time(g: GPU, m: LLM, n: float, kv_tok_held: float, *, attn: bool, u: float = 1.0):
    """One decode step for n sequences holding kv_tok_held cached tokens in total."""
    flops = FLOPS_PER_TOKEN_PER_PARAM * m.n_params * n
    if attn:
        flops += 4 * m.n_layers * m.d_model * kv_tok_held
    t_arith = flops / (g.flops_peak * u)
    t_mem = (weight_bytes(m) + kv_bytes(m, 1, 1) * kv_tok_held) / (g.bw_mem * u)   # M2
    return max(t_arith, t_mem), ("arithmetic" if t_arith >= t_mem else "memory bandwidth")


def tier_capacity(g: GPU, m: LLM, label: int, out: int, *, attn: bool = False, u: float = 1.0,
                  max_seqs: int = MAX_SEQS, util: float = UTIL) -> dict:
    """M6: requests/s of one GPU for one tier (total length `label`, `out` output tokens)."""
    prompt = label - out
    n_fit = kv_tokens(g, m, util) / label                 # Eq. 6 as a concurrency limit
    if n_fit < 1 or prompt < 1:
        return dict(cap=0.0, b=0, n_fit=n_fit, limit="no-fit (Eq.6 gate)")
    b = min(max_seqs, math.floor(n_fit))
    t_step, regime = step_time(g, m, b, b * (prompt + out / 2), attn=attn, u=u)
    t_pre = prefill_time(g, m, prompt, attn=attn, u=u)
    gpu_time = t_pre + out * t_step / b
    return dict(cap=1.0 / gpu_time, b=b, n_fit=n_fit, t_step=t_step, t_prefill=t_pre,
                prefill_share=t_pre / gpu_time, regime=regime,
                limit="memory gate" if b < max_seqs else "sequence cap")


def mix_capacity(g: GPU, m: LLM, classes, *, attn: bool = False, u: float = 1.0,
                 max_seqs: int = MAX_SEQS, util: float = UTIL) -> dict:
    """M7 (proposed). classes = [(share, label, out), ...], shares sum to 1.

    Concurrency of class i is nu * share_i * out_i. nu is raised until the first limit binds:
    the memory gate (peak tokens held, as M6) or the sequence cap. Then
    rate = nu / (T + nu * mean prefill time), T = step time of the averaged batch."""
    q = [(p * o, lab, o) for p, lab, o in classes]
    seqs = sum(w for w, _, _ in q)                          # sequences per unit nu
    peak = sum(w * lab for w, lab, _ in q)                  # tokens at the gate per unit nu
    held = sum(w * (lab - o / 2) for w, lab, o in q)        # mean tokens held per unit nu
    nu_mem, nu_seq = kv_tokens(g, m, util) / peak, max_seqs / seqs
    nu = min(nu_mem, nu_seq)
    t_step, regime = step_time(g, m, nu * seqs, nu * held, attn=attn, u=u)
    t_pre = sum(p * prefill_time(g, m, lab - o, attn=attn, u=u) for p, lab, o in classes)
    return dict(cap=nu / (t_step + nu * t_pre), n=nu * seqs, t_step=t_step, regime=regime,
                limit="memory gate" if nu_mem <= nu_seq else "sequence cap",
                prefill_share=nu * t_pre / (t_step + nu * t_pre))


def moments_capacity(g: GPU, m: LLM, mo: dict, *, attn: bool = False, u: float = 1.0,
                     max_seqs: int = MAX_SEQS, util: float = UTIL) -> dict:
    """M7 for an empirical mix given by its moments (every request is its own class).
    mo: E[o], E[o*(c+o)], E[o*(c+o/2)], E[c], E[c*c] with c = prompt tokens, o = output tokens."""
    nu_mem, nu_seq = kv_tokens(g, m, util) / mo["o_peak"], max_seqs / mo["o"]
    nu = min(nu_mem, nu_seq)
    t_step, regime = step_time(g, m, nu * mo["o"], nu * mo["o_held"], attn=attn, u=u)
    flops = FLOPS_PER_TOKEN_PER_PARAM * m.n_params * mo["c"]
    if attn:
        flops += 2 * m.n_layers * m.d_model * mo["c2"]
    t_pre = flops / (g.flops_peak * u)
    return dict(cap=nu / (t_step + nu * t_pre), t_step=t_step, regime=regime,
                limit="memory gate" if nu_mem <= nu_seq else "sequence cap")
