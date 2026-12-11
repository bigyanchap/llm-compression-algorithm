"""Experiment 1 for the toxic-weights hypothesis: do toxic weights exist?

Definition (src/toxicity.py): a weight is toxic if the first-order estimate
of the loss change from zeroing it, -g * w (g = mean gradient over
calibration batches), is negative, i.e. g * w > 0. Removing it is then
predicted to REDUCE the loss.

Pipeline:
  1. Load SmolLM2-360M-Instruct (CPU, fp32). Score every weight on
     calibration chunks of WikiText-2 validation text.
  2. Report: overall toxic fraction, toxic fraction by group and by block
     (depth trend), and the sign-consistent toxic fraction (toxic in at
     least 3/4 of calibration batches).
  3. VALIDATION by group ablation on HELD-OUT text (never used for
     scoring): zero the top-toxic 1% and 0.1% of weights, a random 1% /
     0.1% (control), and the bottom 1% / 0.1% (most beneficial weights,
     second control), measuring true perplexity each time, restoring the
     model exactly after each ablation.
     Prediction: delta(top) < delta(random) < delta(bottom). If
     delta(top) < 0, removal alone improves the model: direct proof.

Usage:
  python experiments/toxic_weights.py \
      --wikitext data/wiki.valid.tokens \
      --model-dir models/SmolLM2-360M-Instruct
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from src.toxicity import (accumulate_scores, summarize, build_mask,
                          apply_mask, restore_mask)
from src.verify import perplexity


def load_wikitext_valid(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]
    return "\n".join(ln for ln in lines if ln.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wikitext", required=True)
    ap.add_argument("--model-dir", default="models/SmolLM2-360M-Instruct")
    ap.add_argument("--score-chunks", type=int, default=32)
    ap.add_argument("--score-len", type=int, default=128)
    ap.add_argument("--eval-offset", type=int, default=16384)
    ap.add_argument("--eval-chunks", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/results_toxic.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    t0 = time.time()
    results = {"model": args.model_dir, "seed": args.seed}

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[1/5] loading {args.model_dir} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.float32)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"      params: {n_params:,}", flush=True)

    print("[2/5] tokenizing WikiText-2 validation text ...", flush=True)
    text = load_wikitext_valid(args.wikitext)
    ids = tok(text, return_tensors="pt")["input_ids"][0]
    print(f"      tokens: {ids.numel():,}", flush=True)

    print(f"[3/5] scoring weights on {args.score_chunks} calibration "
          f"chunks of {args.score_len} tokens ...", flush=True)
    batches = []
    for c in range(args.score_chunks):
        chunk = ids[c * args.score_len:(c + 1) * args.score_len]
        batches.append(chunk.unsqueeze(0))
    # Gradient checkpointing keeps activation memory low enough for the
    # 6 GB sandbox while accumulating full-model gradients.
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
    scores, pos_frac, n_batches = accumulate_scores(model, batches)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
    total = sum(s.numel() for s in scores.values())
    toxic = sum(int((s > 0).sum()) for s in scores.values())
    consistent = sum(int(((s > 0) & (pos_frac[n] >= 0.75)).sum())
                     for n, s in scores.items())
    pos_mass = sum(float(s.clamp(min=0).sum()) for s in scores.values())
    abs_mass = sum(float(s.abs().sum()) for s in scores.values())
    results["scoring"] = {
        "batches": n_batches,
        "tokens": n_batches * args.score_len,
        "total_weights": total,
        "toxic_weights": toxic,
        "toxic_fraction": toxic / total,
        "sign_consistent_toxic_fraction": consistent / total,
        "toxic_mass_share": pos_mass / abs_mass if abs_mass else 0.0,
    }
    print(f"      toxic fraction: {toxic / total:.4%} "
          f"({toxic:,} of {total:,})", flush=True)
    print(f"      sign-consistent toxic fraction: "
          f"{consistent / total:.4%}", flush=True)
    print(f"      toxic mass share of |g*w|: "
          f"{pos_mass / abs_mass:.4%}", flush=True)

    groups = summarize(scores, pos_frac)
    results["groups"] = groups
    # Aggregate by kind across blocks, and by block across kinds.
    by_kind: dict[str, dict] = {}
    by_block: dict[str, dict] = {}
    for gname, d in groups.items():
        if gname.startswith("block"):
            block, kind = gname.split(".", 1)
            for table, key in ((by_kind, kind), (by_block, block)):
                t = table.setdefault(key, {"params": 0, "toxic_params": 0})
                t["params"] += d["params"]
                t["toxic_params"] += d["toxic_params"]
        else:
            t = by_kind.setdefault(gname, {"params": 0, "toxic_params": 0})
            t["params"] += d["params"]
            t["toxic_params"] += d["toxic_params"]
    for table in (by_kind, by_block):
        for d in table.values():
            d["toxic_fraction"] = d["toxic_params"] / max(d["params"], 1)
    results["by_kind"] = by_kind
    results["by_block"] = by_block

    print("[4/5] baseline perplexity on held-out text ...", flush=True)
    eval_ids = ids[args.eval_offset:]
    base_ppl, n_eval_tokens = perplexity(model, eval_ids, max_len=512,
                                         max_chunks=args.eval_chunks * 2)
    results["baseline_ppl"] = base_ppl
    results["eval_tokens"] = n_eval_tokens
    print(f"      baseline perplexity: {base_ppl:.4f} "
          f"({n_eval_tokens:,} tokens)", flush=True)

    print("[5/5] group ablation validation ...", flush=True)
    ablations = []
    for fraction in (0.01, 0.001):
        for mode in ("top", "consistent", "random", "bottom"):
            mask = build_mask(scores, mode, fraction, seed=args.seed,
                              pos_frac=pos_frac)
            n_masked = sum(int(m.sum()) for m in mask.values())
            backup = apply_mask(model, mask)
            ppl, _ = perplexity(model, eval_ids, max_len=512,
                                max_chunks=args.eval_chunks * 2)
            restore_mask(model, mask, backup)
            delta_pct = (ppl - base_ppl) / base_ppl * 100.0
            ablations.append({
                "fraction": fraction, "mode": mode,
                "weights_zeroed": n_masked, "ppl": ppl,
                "delta_ppl_pct": delta_pct,
            })
            print(f"      {mode:6s} {fraction:.1%}: zeroed {n_masked:,} "
                  f"-> ppl {ppl:.4f} ({delta_pct:+.3f}%)", flush=True)
            del mask, backup
    del pos_frac
    results["ablations"] = ablations
    results["elapsed_sec"] = time.time() - t0

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"done in {results['elapsed_sec']:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
