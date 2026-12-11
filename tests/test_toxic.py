"""Unit tests for toxic-weight scoring (src/toxicity.py).

Run:  python -m unittest discover -s tests -v   (from the repo root)

The planted-toxicity test builds a linear model where one weight is known
by construction to hurt: the target depends only on feature 0, while
feature 1 is independent noise. A positive weight on feature 1 can only
add error, so the scorer must flag it toxic, and zeroing it must reduce
the true loss.
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn

from src.toxicity import (accumulate_scores, build_mask, apply_mask,
                          restore_mask, group_of, summarize, global_threshold,
                          mask_to_indices, indices_to_mask, zero_masked_grads)

torch.manual_seed(0)


def planted_model_and_data():
    """y = x0 exactly; feature 1 is noise. Weight on feature 1 is toxic."""
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.9, 0.5]]))
    x = torch.randn(64, 2)
    y = x[:, 0:1].clone()
    batches = []
    for i in range(4):
        xb = x[i * 16:(i + 1) * 16]
        batches.append((xb, y[i * 16:(i + 1) * 16]))
    return model, batches


def mse_loss(model, batches):
    total = 0.0
    with torch.no_grad():
        for xb, yb in batches:
            total += float(((model(xb) - yb) ** 2).mean())
    return total / len(batches)


class _ToyLM(nn.Module):
    """Minimal causal-LM-shaped module for accumulate_scores (needs
    model(ids, labels=ids).loss)."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.head = nn.Linear(4, 8, bias=False)

    def forward(self, input_ids, labels=None):
        h = self.embed(input_ids)
        logits = self.head(h)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, 8), labels[:, 1:].reshape(-1))
        return type("Out", (), {"loss": loss, "logits": logits})()


class TestToxicityScoring(unittest.TestCase):
    def test_planted_toxic_weight_is_flagged(self):
        model, batches = planted_model_and_data()
        # accumulate_scores expects LM-style batches; emulate with a manual
        # gradient pass using the same formula the module documents.
        grads = torch.zeros(1, 2)
        for xb, yb in batches:
            model.zero_grad()
            loss = ((model(xb) - yb) ** 2).mean()
            loss.backward()
            grads += model.weight.grad.clone()
        mean_g = grads / len(batches)
        score = mean_g * model.weight.data
        # feature 0 weight (0.9, target 1.0): gradient pulls it UP toward
        # the target, so g * w < 0 -> not toxic.
        self.assertLess(float(score[0, 0]), 0.0)
        # feature 1 weight (0.5 on pure noise): g * w > 0 -> toxic.
        self.assertGreater(float(score[0, 1]), 0.0)

    def test_zeroing_planted_toxic_weight_reduces_loss(self):
        model, batches = planted_model_and_data()
        before = mse_loss(model, batches)
        with torch.no_grad():
            model.weight[0, 1] = 0.0
        after = mse_loss(model, batches)
        self.assertLess(after, before)

    def test_accumulate_scores_runs_on_toy_lm(self):
        model = _ToyLM()
        batches = [torch.randint(0, 8, (2, 16)) for _ in range(3)]
        scores, pos_frac, n = accumulate_scores(model, batches)
        self.assertEqual(n, 3)
        self.assertIn("embed.weight", scores)
        self.assertEqual(scores["head.weight"].shape, (8, 4))
        self.assertTrue(bool(((pos_frac["head.weight"] >= 0)
                              & (pos_frac["head.weight"] <= 1)).all()))

    def test_mask_apply_restore_roundtrip(self):
        model, _ = planted_model_and_data()
        scores = {"weight": torch.tensor([[0.1, 2.0]])}
        mask = build_mask(scores, "top", 0.5)
        self.assertEqual(int(mask["weight"].sum()), 1)
        original = model.weight.data.clone()
        backup = apply_mask(model, mask)
        self.assertEqual(float(model.weight.data[0, 1]), 0.0)
        self.assertAlmostEqual(float(model.weight.data[0, 0]), 0.9, places=6)
        restore_mask(model, mask, backup)
        self.assertTrue(torch.equal(model.weight.data, original))

    def test_random_mask_selects_roughly_the_fraction(self):
        scores = {"w": torch.zeros(100, 100)}
        mask = build_mask(scores, "random", 0.10, seed=1)
        frac = float(mask["w"].float().mean())
        self.assertGreater(frac, 0.07)
        self.assertLess(frac, 0.13)

    def test_global_threshold_histogram(self):
        scores = {"w": torch.arange(1000, dtype=torch.float32).reshape(10, 100)}
        thr = global_threshold(scores, 0.25, largest=True)
        # Top 25% of 0..999 starts at 750; bin edge must be close.
        self.assertGreater(thr, 740.0)
        self.assertLess(thr, 760.0)
        thr_low = global_threshold(scores, 0.25, largest=False)
        self.assertGreater(thr_low, 240.0)
        self.assertLess(thr_low, 260.0)

    def test_consistent_mask_only_picks_eligible(self):
        scores = {"w": torch.tensor([[3.0, 2.0], [1.0, 0.5]])}
        pos_frac = {"w": torch.tensor([[0.9, 0.5], [0.8, 0.9]])}
        mask = build_mask(scores, "consistent", 0.25, pos_frac=pos_frac,
                          min_pos_frac=0.75)
        # Only weights with pos_frac >= 0.75 are eligible; the largest
        # eligible score is 3.0 at [0, 0]. The ineligible 2.0 at [0, 1]
        # must never be selected.
        self.assertTrue(bool(mask["w"][0, 0]))
        self.assertFalse(bool(mask["w"][0, 1]))

    def test_mask_indices_roundtrip(self):
        mask = {
            "a.weight": torch.tensor([[True, False], [False, True]]),
            "b.weight": torch.zeros(3, dtype=torch.bool),
        }
        indices = mask_to_indices(mask)
        self.assertIn("a.weight", indices)
        self.assertNotIn("b.weight", indices)  # empty masks are dropped
        shapes = {n: tuple(m.shape) for n, m in mask.items()}
        rebuilt = indices_to_mask(indices, shapes)
        for name in mask:
            self.assertTrue(torch.equal(rebuilt[name], mask[name]))

    def test_zero_masked_grads_keeps_removed_weights_removed(self):
        model, batches = planted_model_and_data()
        mask = {"weight": torch.tensor([[False, True]])}
        with torch.no_grad():
            model.weight[0, 1] = 0.0  # the removal
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        for xb, yb in batches:
            model.zero_grad()
            loss = ((model(xb) - yb) ** 2).mean()
            loss.backward()
            zero_masked_grads(model, mask)
            self.assertEqual(float(model.weight.grad[0, 1]), 0.0)
            opt.step()
            # Removed weight stays exactly zero through readjustment.
            self.assertEqual(float(model.weight.data[0, 1]), 0.0)

    def test_group_of_and_summarize(self):
        self.assertEqual(group_of("model.embed_tokens.weight"), "embed")
        self.assertEqual(
            group_of("model.layers.3.self_attn.q_proj.weight"), "block03.attn_q")
        self.assertEqual(
            group_of("model.layers.31.mlp.down_proj.weight"), "block31.mlp_down")
        scores = {
            "model.embed_tokens.weight": torch.tensor([[1.0, -1.0]]),
            "model.layers.0.mlp.gate_proj.weight": torch.tensor([[-2.0, -3.0]]),
        }
        s = summarize(scores)
        self.assertEqual(s["embed"]["toxic_params"], 1)
        self.assertAlmostEqual(s["embed"]["toxic_fraction"], 0.5)
        self.assertEqual(s["block00.mlp_gate"]["toxic_params"], 0)


if __name__ == "__main__":
    unittest.main()
