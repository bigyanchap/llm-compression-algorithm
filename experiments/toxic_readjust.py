"""Experiment 2 for the toxic-weights hypothesis: removal + readjustment.

Experiment 1 (experiments/toxic_weights.py) showed removal ALONE inverts
the prediction: zeroing the sign-consistent toxic 0.1% destroys SmolLM2
(perplexity ~1.5e10) while random 0.1% removal costs only +1.78%. But
Bigyan's hypothesis always included readjusting the connected parameters
after removal. This experiment tests that full claim.

Arms (identical readjustment budget for every arm):
  0. finetune_only: no removal, readjustment fine-tune. Controls for the
     generic benefit of fine-tuning on WikiText-2 text.
  1. consistent: sign-consistent toxic 0.1% removed, then readjustment.
  2. random: random 0.1% removed, then the same readjustment.

Readjustment = 48 steps of Adafactor (lr 1e-3, grad clip 1.0) on
256-token chunks from a WikiText-2 slice disjoint from both the scoring
slice and the held-out eval slice. Removed weights are held at zero
(gradients masked) throughout. Adafactor is used because Adam's two
moment buffers would exceed the 6 GB sandbox at 360M parameters.

Verdict rule, fixed before running: if arm 1 ends closer to baseline
perplexity than arm 2 after equal readjustment, removal of toxic weights
plus readjustment beats random removal plus readjustment, supporting the
hypothesis. If arm 1 ends worse, readjustment does not rescue toxic
removal and the hypothesis fails in this form.

Eval protocol identical to Experiment 1 (held-out slice from token
16384, 512-token chunks, 8192 tokens) so numbers are directly comparable.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from src.toxicity import (accumulate_scores, build_mask, apply_mask,
                          mask_to_indices, indices_to_mask, zero_masked_grads)
from src.verify import perplexity


def load_wikitext_valid(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]
    return "\n".join(ln for ln in lines if ln.strip())


def load_model(model_dir):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    model.eval()
    return model


def readjust(model, ft_chunks, mask, steps, lr):
    """Short fine-tune with removed weights held at zero."""
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
    opt = torch.optim.Adafactor(model.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    for step in range(steps):
        ids = ft_chunks[step % len(ft_chunks)]
        model.zero_grad(set_to_none=True)
        out = model(ids, labels=ids)
        out.loss.backward()
        if mask is not None:
            zero_masked_grads(model, mask)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(out.loss.detach()))
        if (step + 1) % 12 == 0 or step == 0:
            print(f"        step {step + 1}/{steps} loss {losses[-1]:.4f}",
                  flush=True)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
    model.zero_grad(set_to_none=True)
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wikitext", required=True)
    ap.add_argument("--model-dir", default="models/SmolLM2-360M-Instruct")
    ap.add_argument("--score-chunks", type=int, default=32)
    ap.add_argument("--score-len", type=int, default=128)
    ap.add_argument("--fraction", type=float, default=0.001)
    ap.add_argument("--ft-offset", type=int, default=4096)
    ap.add_argument("--ft-steps", type=int, default=48)
    ap.add_argument("--ft-len", type=int, default=256)
    ap.add_argument("--ft-lr", type=float, default=1e-3)
    ap.add_argument("--eval-offset", type=int, default=16384)
    ap.add_argument("--eval-chunks", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/results_toxic_readjust.json")
    ap.add_argument("--masks-out", default="experiments/toxic_masks.pt")
    ap.add_argument("--masks-in", default=None,
                    help="load masks saved by a previous run, skip scoring")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    t0 = time.time()
    results = {"model": args.model_dir, "seed": args.seed,
               "fraction": args.fraction,
               "readjustment": {"optimizer": "Adafactor", "lr": args.ft_lr,
                                "steps": args.ft_steps,
                                "chunk_len": args.ft_len,
                                "grad_clip": 1.0}}

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    ids = tok(load_wikitext_valid(args.wikitext),
              return_tensors="pt")["input_ids"][0]
    print(f"tokens: {ids.numel():,}", flush=True)
    eval_ids = ids[args.eval_offset:]
    ft_chunks = [ids[args.ft_offset + i * args.ft_len:
                     args.ft_offset + (i + 1) * args.ft_len].unsqueeze(0)
                 for i in range(args.ft_steps)]

    model = load_model(args.model_dir)
    if args.masks_in:
        print(f"[1/4] loading masks from {args.masks_in} ...", flush=True)
        saved = torch.load(args.masks_in, weights_only=True)
        shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
        mask_consistent = indices_to_mask(saved["consistent"], shapes)
        mask_random = indices_to_mask(saved["random"], shapes)
    else:
        print("[1/4] scoring weights (same protocol as Experiment 1) ...",
              flush=True)
        batches = [ids[c * args.score_len:(c + 1) * args.score_len]
                   .unsqueeze(0) for c in range(args.score_chunks)]
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            model.config.use_cache = False
        scores, pos_frac, _ = accumulate_scores(model, batches)
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
        mask_consistent = build_mask(scores, "consistent", args.fraction,
                                     seed=args.seed, pos_frac=pos_frac)
        mask_random = build_mask(scores, "random", args.fraction,
                                 seed=args.seed, pos_frac=pos_frac)
        torch.save({"consistent": mask_to_indices(mask_consistent),
                    "random": mask_to_indices(mask_random)}, args.masks_out)
        del scores, pos_frac
    n_consistent = sum(int(m.sum()) for m in mask_consistent.values())
    n_random = sum(int(m.sum()) for m in mask_random.values())
    print(f"      consistent mask: {n_consistent:,} weights; "
          f"random mask: {n_random:,} weights", flush=True)

    print("[2/4] baseline perplexity on held-out text ...", flush=True)
    base_ppl, n_eval = perplexity(model, eval_ids, max_len=512,
                                  max_chunks=args.eval_chunks)
    results["baseline_ppl"] = base_ppl
    results["eval_tokens"] = n_eval
    print(f"      baseline perplexity: {base_ppl:.4f}", flush=True)
    del model

    arms = [("finetune_only", None),
            ("consistent", mask_consistent),
            ("random", mask_random)]
    results["arms"] = {}
    for name, mask in arms:
        print(f"[3/4] arm {name} ...", flush=True)
        model = load_model(args.model_dir)
        arm = {}
        if mask is not None:
            apply_mask(model, mask)
            ppl_removed, _ = perplexity(model, eval_ids, max_len=512,
                                        max_chunks=args.eval_chunks)
            arm["ppl_after_removal"] = ppl_removed
            print(f"      ppl after removal, before readjustment: "
                  f"{ppl_removed:.4f}", flush=True)
        losses = readjust(model, ft_chunks, mask, args.ft_steps, args.ft_lr)
        arm["ft_loss_first"] = losses[0]
        arm["ft_loss_last"] = losses[-1]
        ppl_after, _ = perplexity(model, eval_ids, max_len=512,
                                  max_chunks=args.eval_chunks)
        arm["ppl_after_readjustment"] = ppl_after
        arm["delta_ppl_pct"] = (ppl_after - base_ppl) / base_ppl * 100.0
        results["arms"][name] = arm
        print(f"      ppl after readjustment: {ppl_after:.4f} "
              f"({arm['delta_ppl_pct']:+.3f}% vs baseline)", flush=True)
        # Save after every arm: a runtime restart must not lose finished
        # arms (this happened on the first run of this experiment).
        results["elapsed_sec"] = time.time() - t0
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        del model
        if mask is not None:
            del mask

    results["elapsed_sec"] = time.time() - t0
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[4/4] done in {results['elapsed_sec']:.0f}s -> {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
