"""Toxic-weight scoring and ablation.

Bigyan's hypothesis (2026-12-10): some weights in a trained network push
toward the wrong answer, and the rest of the network (extra layers,
compensating weights) exists partly to undo their damage. Remove such a
weight, readjust its neighbours, and the answer should converge quicker.

Operational definition used here: for weight w_i with mean gradient g_i
over calibration batches, the first-order Taylor estimate of the loss
change caused by setting w_i to zero is

    delta_L_i  ~=  -g_i * w_i

If delta_L_i < 0, removal is predicted to REDUCE the loss: the weight is
toxic. This is the classical saliency of Optimal Brain Damage / Optimal
Brain Surgeon read in reverse: classical pruning looks for weights whose
removal is harmless; we look for weights whose removal is beneficial.

This module provides:
  * accumulate_scores: mean (g * w) per weight plus the fraction of
    batches in which the per-batch (g * w) was positive (sign consistency).
  * group_of: classify a parameter name into embed / block-N attn / mlp /
    norm / head groups for reporting.
  * summarize: toxic fraction and toxic mass per group.
  * build_mask / apply_mask / restore_mask: group ablation so a scoring
    rule can be validated by actually zeroing the weights it flags and
    measuring the true loss change on held-out data.
"""

from __future__ import annotations

import re

import torch


def accumulate_scores(model, batches):
    """Run forward+backward over batches and accumulate toxicity scores.

    batches: list of 2-D LongTensors (batch, seq) used as both input and
    labels. Returns (scores, pos_frac, n_batches) where scores[name] is
    the mean over batches of (grad * weight) for that parameter, and
    pos_frac[name] is the fraction of batches in which (grad * weight)
    was positive for each element. A weight is predicted toxic where
    scores[name] > 0 (removal change ~= -score < 0).
    """
    model.eval()
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    sum_gw = {n: torch.zeros_like(p) for n, p in params}
    pos_count = {n: torch.zeros(p.shape, dtype=torch.int8) for n, p in params}
    n_batches = 0
    for ids in batches:
        model.zero_grad(set_to_none=True)
        out = model(ids, labels=ids)
        out.loss.backward()
        with torch.no_grad():
            for n, p in params:
                if p.grad is None:
                    continue
                gw = p.grad * p.data
                sum_gw[n] += gw
                pos_count[n] += (gw > 0).to(torch.int8)
        n_batches += 1
    model.zero_grad(set_to_none=True)
    # Convert in place, popping as we go, and keep pos_frac in float16:
    # at 360M parameters every extra full-precision copy costs ~1.4 GB.
    scores = {}
    while sum_gw:
        n, s = sum_gw.popitem()
        scores[n] = s / max(n_batches, 1)
    pos_frac = {}
    while pos_count:
        n, c = pos_count.popitem()
        pos_frac[n] = (c.float() / max(n_batches, 1)).half()
    return scores, pos_frac, n_batches


_BLOCK_RE = re.compile(r"layers\.(\d+)\.")


def group_of(name: str) -> str:
    """Classify a parameter name into a reporting group."""
    if "embed_tokens" in name:
        return "embed"
    if "lm_head" in name:
        return "lm_head"
    m = _BLOCK_RE.search(name)
    if m:
        block = int(m.group(1))
        if "self_attn.q_proj" in name:
            kind = "attn_q"
        elif "self_attn.k_proj" in name:
            kind = "attn_k"
        elif "self_attn.v_proj" in name:
            kind = "attn_v"
        elif "self_attn.o_proj" in name:
            kind = "attn_o"
        elif "mlp.gate_proj" in name:
            kind = "mlp_gate"
        elif "mlp.up_proj" in name:
            kind = "mlp_up"
        elif "mlp.down_proj" in name:
            kind = "mlp_down"
        elif "norm" in name:
            kind = "norm"
        else:
            kind = "other"
        return f"block{block:02d}.{kind}"
    if "norm" in name:
        return "final_norm"
    return "other"


def summarize(scores, pos_frac=None):
    """Per-group toxic statistics.

    Returns {group: {params, toxic_params, toxic_fraction,
    toxic_mass_share, mean_pos_frac}} where toxic_mass_share is the
    group's share of the total positive score mass, and mean_pos_frac
    (when pos_frac is given) is the average sign consistency of the
    group's toxic weights.
    """
    groups: dict[str, dict] = {}
    total_pos_mass = 0.0
    for name, s in scores.items():
        total_pos_mass += float(s.clamp(min=0).sum())
    for name, s in scores.items():
        g = group_of(name)
        d = groups.setdefault(g, {
            "params": 0, "toxic_params": 0, "toxic_fraction": 0.0,
            "pos_mass": 0.0, "toxic_mass_share": 0.0,
            "_pos_frac_sum": 0.0,
        })
        toxic = s > 0
        d["params"] += s.numel()
        d["toxic_params"] += int(toxic.sum())
        d["pos_mass"] += float(s.clamp(min=0).sum())
        if pos_frac is not None and name in pos_frac:
            d["_pos_frac_sum"] += float(pos_frac[name][toxic].sum()) \
                if bool(toxic.any()) else 0.0
    for d in groups.values():
        d["toxic_fraction"] = d["toxic_params"] / max(d["params"], 1)
        d["toxic_mass_share"] = d["pos_mass"] / total_pos_mass \
            if total_pos_mass > 0 else 0.0
        d["mean_pos_frac"] = d["_pos_frac_sum"] / max(d["toxic_params"], 1)
        del d["_pos_frac_sum"]
    return groups


def global_threshold(scores, fraction: float, largest: bool = True,
                     bins: int = 8192) -> float:
    """Score value such that about `fraction` of all weights lie beyond it.

    Histogram-based: at 360M weights a flattened copy of every score costs
    ~1.4 GB, which matters in a small sandbox. The returned value is a bin
    edge, so the selected fraction is approximate; callers report the true
    masked count.
    """
    lo = min(float(s.min()) for s in scores.values())
    hi = max(float(s.max()) for s in scores.values())
    if hi <= lo:
        return lo
    hist = torch.zeros(bins, dtype=torch.float64)
    for s in scores.values():
        hist += torch.histc(s.float(), bins=bins, min=lo, max=hi).double()
    total = float(hist.sum())
    k = max(1, int(round(fraction * total)))
    width = (hi - lo) / bins
    if largest:
        cum = 0.0
        for i in range(bins - 1, -1, -1):
            cum += float(hist[i])
            if cum >= k:
                return lo + i * width
        return lo
    cum = 0.0
    for i in range(bins):
        cum += float(hist[i])
        if cum >= k:
            return lo + (i + 1) * width
    return hi


def build_mask(scores, mode: str, fraction: float, seed: int = 0,
               pos_frac=None, min_pos_frac: float = 0.75):
    """Boolean mask per parameter selecting about `fraction` of all weights.

    mode: "top" (largest scores, most toxic), "bottom" (smallest scores,
    most beneficial), "random" (seeded control), or "consistent" (largest
    scores among weights toxic in at least `min_pos_frac` of the scoring
    batches; requires pos_frac).
    """
    if mode == "random":
        gen = torch.Generator().manual_seed(seed)
        return {n: torch.rand(s.shape, generator=gen) >= (1.0 - fraction)
                for n, s in scores.items()}
    if mode == "consistent":
        if pos_frac is None:
            raise ValueError("consistent mode requires pos_frac")
        parts = []
        for n, s in scores.items():
            eligible = pos_frac[n].float() >= min_pos_frac
            parts.append(s[eligible])
        flat = torch.cat(parts)
        k = max(1, int(round(fraction * sum(s.numel()
                                            for s in scores.values()))))
        k = min(k, flat.numel())
        thr = float(flat.kthvalue(flat.numel() - k + 1).values)
        del flat, parts
        return {n: (pos_frac[n].float() >= min_pos_frac) & (s >= thr)
                for n, s in scores.items()}
    thr = global_threshold(scores, fraction, largest=(mode == "top"))
    if mode == "top":
        return {n: s >= thr for n, s in scores.items()}
    if mode == "bottom":
        return {n: s <= thr for n, s in scores.items()}
    raise ValueError(f"unknown mode: {mode}")


def apply_mask(model, mask):
    """Zero the masked weights in place. Returns a backup for restore_mask."""
    backup = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in mask and bool(mask[name].any()):
                backup[name] = p.data[mask[name]].clone()
                p.data[mask[name]] = 0.0
    return backup


def restore_mask(model, mask, backup):
    """Undo apply_mask exactly."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in backup:
                p.data[mask[name]] = backup[name]


def mask_to_indices(mask):
    """Sparse form of a mask: {name: (shape, flat int32 indices)}.

    A 0.1% mask over 360M weights is ~362k indices (~1.4 MB) instead of a
    362 MB boolean copy, so masks can be saved and reused across runs.
    """
    out = {}
    for name, m in mask.items():
        idx = m.reshape(-1).nonzero(as_tuple=True)[0].to(torch.int32)
        if idx.numel():
            out[name] = (tuple(m.shape), idx)
    return out


def indices_to_mask(indices, shapes):
    """Rebuild boolean masks from mask_to_indices output.

    shapes: {name: shape} for every parameter (masked or not), so the
    result covers all parameters like build_mask does.
    """
    mask = {}
    for name, shape in shapes.items():
        m = torch.zeros(shape, dtype=torch.bool)
        if name in indices:
            _, idx = indices[name]
            m.reshape(-1)[idx.long()] = True
        mask[name] = m
    return mask


def zero_masked_grads(model, mask):
    """Zero gradients at masked positions so removed weights stay removed
    during readjustment fine-tuning."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.grad is not None and name in mask and bool(mask[name].any()):
                p.grad[mask[name]] = 0.0
