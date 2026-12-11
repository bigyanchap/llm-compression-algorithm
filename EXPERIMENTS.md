# Experiment Log

Exact record of what was tried in this repository, what the measured
result was, and why. Every experiment ends with a verdict in one of three
forms: it really worked, it worked only a percentage, or it failed. The
reason is stated in each case. Numbers here are measured, not estimated,
unless a line says otherwise.

Two ideas are under test:

1. **Path collapse** (2026-10-23). Walk every node and weight path in a
   neural network. Find the best path. Collapse the whole path into one
   step only if the net outcome stays the same. Repeat until the model
   is one tenth of its size, or no further collapse is possible.
2. **Toxic weights** (2026-12-10). Some weights push toward the wrong
   answer, and extra hidden layers exist partly to make up for the error
   those weights make. Remove a toxic weight, readjust the parameters
   connected to it, and the answer should converge quicker. There should
   be many such weights.

One discipline runs through everything: **verify or roll back.** No
change is kept unless the measured model quality stays inside a budget
fixed before the run. This discipline is itself one of the things being
tested, and so far it has never failed.

## Test setup

- Model: SmolLM2-360M-Instruct, 32 transformer blocks, 361,821,120
  parameters, CPU, float32.
- Data: WikiText-2 validation text. Calibration and evaluation slices
  are always disjoint. Each experiment states its slices.
- Quality metric: perplexity on held-out text. Lower is better.

## Idea 1: Path collapse

### Experiment PC-0: Exact affine folding (synthetic)

**What we did.** Built a three-layer chain of pure linear layers with
biases. Folded the chain into a single linear layer by composing the
affine maps. Compared outputs on 256 random inputs. Also fed the folder
a chain containing a GELU activation, which must be refused.

**Result.** Maximum absolute output difference after folding: **0.0**.
Parameters: 484 down to 36. The GELU chain was correctly refused.

**Verdict: it really worked, 100 percent, lossless.**

**Why.** The composition of affine maps is itself an affine map, so
folding consecutive linear layers is exact mathematics, not an
approximation. The catch is in the word "consecutive": the trick only
applies where linear layers touch each other with nothing in between.

### Experiment PC-1: Original algorithm on SmolLM2

**What we did.** Ran the full pipeline on the real model: graph
walking, exact folding, approximate folding of each MLP block into one
linear layer by least squares with variance calibration, and the
commit-or-rollback orchestrator. Perplexity measured on 16,384 held-out
tokens. Baseline perplexity 10.76.

**Result, strict run.** Exact phase found **0 foldable linear chains**.
The approximate phase proposed collapsing all 32 MLP blocks. The
verifier rolled back all 32 and committed **0**. Parameter reduction:
**0.00 percent**. Perplexity: 10.76 to 10.76, unchanged.

**Result, forced diagnostic.** With the verification threshold loosened
so all 32 collapses committed anyway: parameters 361,821,120 down to
155,413,440, a **57.05 percent** reduction, and perplexity 10.76 to
about **29,118**. The model was destroyed.

**Verdict: it failed. 0 percent verified compression.**

**Why.** Two separate reasons, and both matter:

1. A transformer has no consecutive linear layers. Every linear layer
   is separated from the next by a norm, an activation, an attention
   operation, or a residual addition. The exact folder therefore finds
   nothing to fold. The original picture of one long path
   x1w1, x2w2, ... xnwn does not exist inside a modern LLM.
2. One linear layer cannot imitate a gated SwiGLU MLP block. Least
   squares plus variance calibration is far too weak a solver for that
   job. Fitting error grew roughly 300x from early layers to late
   layers, and four blocks showed catastrophic drift consistent with
   massive activation outliers.

Note what did work: the verifier. It refused all 32 bad collapses and
kept the model intact. The search and the discipline were sound. The
solver was the bottleneck.

### Experiment PC-2: Variation 1, residual block-delta collapse

**The rethink.** Stop requiring collapse into one linear step. Redefine
a "path" as a transformer block's contribution to the residual stream.
Distill each adjacent pair of blocks into one student block, trained to
reproduce the pair's combined transformation. Keep the verify-or-
rollback discipline: a pair commits only if perplexity stays within
5 percent of the pristine model.

**What we did.** Distilled all 16 adjacent pairs, 300 Adam steps each,
on cached pristine boundary hidden states. Compared against simply
dropping one block of each pair with no distillation.

**Result.** **1 of 16 pairs committed**: blocks 14 and 15, at +3.89
percent perplexity, inside the 5 percent gate. The other 15 pairs were
rolled back. Depth 32 down to 31 blocks. Parameters 361,821,120 down
to 351,988,800. Perplexity 10.6757 to 11.0911. Distillation beat plain
block-dropping on every pilot pair:

| Pair | Distilled | Drop only |
|------|-----------|-----------|
| (6, 7) | +5.07% | +6.63% |
| (14, 15) | +3.89% | +7.52% |
| (22, 23) | +17.97% | +23.37% |
| (28, 29) | +13.73% | +24.24% |

**Verdict: it worked, but only 2.72 percent.** Real verified
compression with the model intact, and far from the 90 percent
reduction (one tenth size) in the original idea.

**Why only a percentage.** Most adjacent block pairs carry
non-redundant computation: one block cannot absorb two blocks' work
within a 5 percent quality budget. The one pair that committed sits
mid-network, where the pair was already near-redundant. Late-layer
distillation was roughly 2,500x harder than early-layer distillation by
final error, largely because of activation outliers. The method is
sound and the gate is honest; the redundancy it can harvest in this
model is simply small.

## Idea 2: Toxic weights

**Operational definition.** For a weight w with mean gradient g over
calibration batches, the first-order estimate of the loss change from
setting w to zero is delta_L = -g x w. If g x w is positive, removal is
predicted to reduce the loss, and the weight is called toxic. A weight
is called sign-consistent toxic if g x w is positive in at least 3/4 of
the calibration batches. This is the classical saliency of Optimal
Brain Damage and Optimal Brain Surgeon read in reverse: classical
pruning looks for weights whose removal is harmless; we look for
weights whose removal is beneficial.

### Experiment TW-1: Existence count and removal ablation

**What we did.** Scored all 361,821,120 weights on 32 calibration
batches of 128 tokens (4,096 tokens from the start of the validation
text). Then, on held-out text (from token 16,384, 512-token chunks,
8,192 tokens, baseline perplexity 14.4456), actually zeroed groups of
weights and measured the true perplexity change: the top-toxic 1
percent and 0.1 percent, the sign-consistent 1 percent and 0.1
percent, a random 1 percent and 0.1 percent as control, and the bottom
1 percent and 0.1 percent (most "beneficial") as a second control. The
model was restored exactly after each ablation.

**Result, the count.** Raw toxic fraction: **50.1450 percent**
(181,435,109 of 361,821,120). Every block sits between 0.4999 and
0.5010. Every kind of weight sits at about 0.500 (embeddings 0.509,
norms 0.513). There is no depth trend at all. Sign-consistent toxic
fraction: **4.9599 percent**.

**Result, the ablation.**

| Group removed | Weights zeroed | Perplexity after | Change |
|---------------|----------------|------------------|--------|
| Random 0.1% | 362,344 | 14.7031 | +1.782% |
| Random 1% | 3,618,078 | 21.1668 | +46.528% |
| Top-toxic 0.1% | 398,165 | 35,511,153 | destroyed |
| Top-toxic 1% | 3,974,238 | 6,949,932 | destroyed |
| Sign-consistent 0.1% | 361,821 | about 1.55e10 | destroyed |
| Sign-consistent 1% | 3,618,211 | about 1.1e12 | destroyed |
| Bottom 0.1% | 413,969 | 661,941 | destroyed |
| Bottom 1% | 4,431,686 | 424,149 | destroyed |

**Verdict: it failed. The prediction inverted.** Removing the flagged
toxic weights was catastrophically worse than removing random weights.
The sign-consistent set, the strongest form of the flag, was the worst
of all.

**Why.** Three reasons, in order of importance:

1. **The 50 percent is a coin flip, not a phenomenon.** A trained
   model sits near an optimum for general text, where the mean gradient
   on each weight is near zero. The sign of g x w is then mostly noise,
   which is exactly what 50.1450 percent, evenly spread over every
   block and every kind, with no depth trend, looks like.
2. **The score ranks importance, not harm.** Both extremes of the
   ranking destroy the model when removed; random weights are nearly
   free. A large |g x w| means a large weight under a large gradient:
   a load-bearing weight. The dispensable weights sit in the middle of
   the ranking, near zero score. This is classical pruning knowledge,
   rediscovered by direct measurement.
3. **First order is not enough.** The estimate delta_L = -g x w is a
   tangent-line approximation, valid for a tiny nudge. Zeroing is a
   finite jump. For large weights the second-order curvature term,
   which is always positive near an optimum, dominates the first-order
   term. Removing thousands of weights at once breaks the
   approximation completely. The unit test still holds for one planted
   toxic weight in isolation, where the approximation is valid; the
   failure is in joint removal at scale.

**What survived.** The sign-consistent set is real signal, not noise:
4.9599 percent of weights sit under persistent, one-directional
gradient pressure across almost every batch. That matches the picture
of a network continually fighting certain weights. But those weights
are load-bearing: the gradient wants them adjusted, not amputated.
Also, strict toxicity can only exist where the model is not at an
optimum for the data. On data the model already fits, there is almost
nothing genuinely harmful to remove. Toxicity is a property of a
weight and a data distribution together, not of the weight alone.

### Experiment TW-2: Removal plus readjustment

**Why this experiment exists.** The original idea always included
readjusting the connected parameters after removal. TW-1 tested removal
alone. TW-2 tests the full claim.

**Design.** Three arms, identical readjustment budget for each:

- Arm 0, fine-tune only: no removal. Controls for the generic benefit
  of fine-tuning on WikiText-2 text.
- Arm 1, consistent: sign-consistent toxic 0.1 percent removed, then
  readjustment.
- Arm 2, random: random 0.1 percent removed, then the same
  readjustment.

Readjustment is 48 steps of Adafactor (learning rate 1e-3, gradient
clip 1.0) on 256-token chunks from a slice disjoint from both the
scoring slice and the eval slice. Removed weights are held at zero
throughout. Evaluation uses the same held-out slice and chunking as
TW-1, so numbers compare directly.

**Verdict rule, fixed before running.** If arm 1 ends closer to
baseline perplexity than arm 2 after equal readjustment, toxic removal
plus readjustment beats random removal plus readjustment, and the
hypothesis gains real support. If arm 1 ends worse, readjustment does
not rescue toxic removal, and the hypothesis fails in this form.

**Result.** Baseline perplexity 14.4456, same held-out slice as TW-1.
Removal damage reproduced TW-1 exactly before readjustment began.

| Arm | PPL after removal | PPL after readjustment | Vs baseline |
|-----|-------------------|------------------------|-------------|
| 0 fine-tune only | (no removal) | 10.9905 | -23.918% |
| 1 consistent toxic 0.1% | about 1.55e10 | 22.4499 | +55.410% |
| 2 random 0.1% | 14.7031 | 10.9225 | -24.389% |

Training loss in arm 1 fell from 23.1778 at step 1 to 2.3714 at step
48. Arms 0 and 2 ended at training loss 1.9103 and 1.9225.

**Verdict: it failed.** By the rule fixed in advance, arm 1 (22.4499)
ends far worse than arm 2 (10.9225) after equal readjustment.
Readjustment does not rescue toxic removal in this form.

**Why.** Readjustment itself is powerful: it repaired a destroyed
model from perplexity about 1.55e10 down to 22.4499 in 48 steps. But
it could not close the gap. The sign-consistent weights are
load-bearing, as TW-1 showed. Removing them deletes real computation,
and 48 steps of readjustment cannot regrow those circuits; it can only
rebalance what remains. Random weights are mostly redundant, so the
same readjustment absorbs their loss completely: arm 2 ends level with
arm 0, meaning random 0.1 percent removal is free once you fine-tune.

Two honest caveats. First, 48 steps is a small budget. A much longer
readjustment might eventually close the gap, but that is retraining,
and the control arm would get the same budget. Second, and deeper:
this experiment still rests on the TW-1 score, which flags important
weights. Removing important weights and repairing was never going to
beat removing random weights and repairing. The core claim, that
genuinely toxic weights exist and removing them speeds convergence,
remains untested, because no score here has found genuinely toxic
weights yet. The routes that could: a second-order-corrected removal
cost, scoring on data the model handles badly (off-optimum), or
tracking fought-against weights during training itself.

## Scoreboard

| Experiment | Goal | Achieved | Verdict |
|------------|------|----------|---------|
| PC-0 exact folding | Lossless collapse | 0.0 output difference, 484 to 36 params | Really worked |
| PC-1 original algorithm | Up to 90% smaller, lossless | 0.00% verified; forced 57.05% destroyed the model | Failed |
| PC-2 block-delta collapse | Verified compression | 2.72% smaller, perplexity +3.89% | Worked a percentage |
| TW-1 toxic removal | Removing toxic weights helps | Removal inverted: flagged weights are load-bearing | Failed |
| TW-2 removal + readjustment | Readjustment makes toxic removal win | Toxic arm 22.4499 vs random arm 10.9225 after equal readjustment | Failed |

The pattern across all five: the verification discipline has never
failed, and every failure was in a solver or a score, never in the
gate. Exact methods work exactly where their preconditions hold and
nowhere else. Approximate methods harvest only the redundancy that is
really there, which in this model is a few percent, not ninety.

## Reproducing

```bash
python -m unittest discover -s tests -v
python experiments/synthetic_exact.py
python experiments/llm_collapse.py --wikitext data/wiki.valid.tokens
python experiments/block_delta_collapse.py --wikitext data/wiki.valid.tokens
python experiments/toxic_weights.py --wikitext data/wiki.valid.tokens \
    --model-dir models/SmolLM2-360M-Instruct
python experiments/toxic_readjust.py --wikitext data/wiki.valid.tokens \
    --model-dir models/SmolLM2-360M-Instruct
```

Model weights and data are not in this repository. Results files:
`experiments/results_llm.json`, `experiments/results_llm_forced.json`,
`experiments/results_block_delta.json`, `experiments/results_toxic.json`,
`experiments/results_toxic_readjust.json`. The toxic masks regenerate
deterministically from the scoring protocol and seed; they reproduced
exactly across three runs.
