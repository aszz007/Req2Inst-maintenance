"""Exercise MoA parity, routing, and the fixed paired test family."""

import copy
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM, get_constant_schedule
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts/evaluation/experiments'), str(ROOT)]

from exp10_moa import optimizer_step, schedule_rows  # noqa: E402
from exp10_r1c8 import holm, paired_test  # noqa: E402
from src.routing.moa import DOMAINS, MoA, PROJECTIONS  # noqa: E402


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(41)
        cls.fixture = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.fixture.name)
        cls.settings = Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
                                  num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                  max_position_embeddings=64, use_cache=True)
        cls.base = Qwen3ForCausalLM(cls.settings)
        for name in DOMAINS:
            expert = get_peft_model(copy.deepcopy(cls.base), LoraConfig(
                r=2, lora_alpha=4, lora_dropout=0., target_modules=list(PROJECTIONS), task_type='CAUSAL_LM'))
            with torch.no_grad():
                for parameter in expert.parameters():
                    if parameter.requires_grad:
                        parameter.normal_(std=.08)
            expert.save_pretrained(cls.folder/f'{name}_expert')

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def model(self):
        torch.manual_seed(42)
        return MoA(copy.deepcopy(self.base), self.folder, 2, 4, 0.)

    def test_peft_forced_and_cached_decode(self):
        ids = torch.tensor([[2, 5, 3, 7, 9]])
        mask = torch.ones_like(ids)
        model = self.model().eval()
        for index, name in enumerate(DOMAINS):
            original = PeftModel.from_pretrained(copy.deepcopy(self.base), self.folder/f'{name}_expert').eval()
            with torch.no_grad():
                hidden, _ = model.layers(ids, mask, torch.tensor([4]), forced=index)
                scores = model.base.lm_head(hidden)
                reference = original(ids, attention_mask=mask).logits
                error = (scores-reference).abs().max().item()
                print(f'{name} forced PEFT parity max abs error {error:.3g}')
                torch.testing.assert_close(scores, reference, atol=1e-6, rtol=1e-5)
                self.assertTrue(scores.argmax(dim=-1).equal(reference.argmax(dim=-1)))
                model.set_adapter(name)
                first = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
                second = model(input_ids=ids[:, -1:], attention_mask=mask, use_cache=True,
                               past_key_values=first.past_key_values)
                torch.testing.assert_close(second.logits[:, -1], reference[:, -1], atol=1e-6, rtol=1e-5)

    def test_no_answer_leak_and_mix_matches_individual(self):
        model = self.model().eval()
        ids = torch.tensor([[2, 5, 3, 7, 0], [3, 8, 9, 5, 2], [7, 8, 4, 3, 1]])
        mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]])
        positions = torch.tensor([1, 2, 2])
        domains = torch.tensor([0, 1, 2])
        with torch.no_grad():
            hidden, logits = model.layers(ids, mask, positions, domains)
            changed = ids.clone()
            for index, pos in enumerate(positions.tolist()):
                changed[index, pos+1:] = 4
            _, swapped = model.layers(changed, mask, positions, domains)
            torch.testing.assert_close(logits, swapped)
            for i in range(3):
                single, single_logits = model.layers(ids[i:i+1], mask[i:i+1], positions[i:i+1], domains[i:i+1])
                torch.testing.assert_close(hidden[i:i+1], single)
                torch.testing.assert_close(logits[:, i:i+1], single_logits)

    def test_gradients_isolate_experts_and_checkpoint_recomputes(self):
        model = self.model()
        ids = torch.tensor([[2, 5, 3, 7], [3, 8, 9, 5]])
        labels = torch.tensor([[-100, -100, 3, 7], [-100, -100, 9, 5]])
        inputs = dict(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids), domain=torch.tensor([1, 1]))
        expected = {}
        for checkpointed in (False, True):
            model.checkpoint_layers = checkpointed
            model.zero_grad(set_to_none=True)
            sum(model.losses(**inputs)).backward()
            for layer in model.routers:
                self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
            for proj in model.projections:
                self.assertIsNone(proj.a[0].grad)
                self.assertIsNone(proj.a[2].grad)
                self.assertGreater(proj.a[1].grad.abs().sum().item(), 0)
                self.assertIsNone(proj.base.weight.grad)
            for name, value in model.expert_parameters().items():
                if value.grad is None:
                    continue
                if not checkpointed:
                    expected[name] = value.grad.clone()
                else:
                    torch.testing.assert_close(value.grad, expected[name])

    @unittest.skipUnless(torch.cuda.is_available(), 'Local CUDA device required')
    def test_cuda_bf16_update(self):
        model = self.model().cuda()
        model.base.to(dtype=torch.bfloat16)
        # Keep trainable factors and router weights in FP32 as in the production loader.
        model.routers.float()
        for proj in model.projections:
            proj.a.float()
            proj.b.float()
        params = model.expert_parameters()
        before = {key: value.detach().clone() for key, value in params.items()}
        opt = torch.optim.AdamW(params.values(), lr=.001)
        scheduler = get_constant_schedule(opt)
        ids = torch.tensor([2, 5, 3, 7])
        batch = [(i, dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                          labels=torch.tensor([-100, -100, 3, 7]))) for i in range(3)]

        def collate(items):
            return {k: torch.stack([x[k] for x in items]) for k in items[0]}

        out = optimizer_step(model, opt, scheduler, collate, batch, 1, dict(eta=1, grad_clip=.1))
        self.assertTrue(math.isfinite(out['grad_norm']))
        self.assertTrue(all(not torch.equal(param, before[key]) for key, param in params.items()))
        print(f'BF16 CUDA peak allocated {torch.cuda.max_memory_allocated()} bytes')


class StatisticsTests(unittest.TestCase):
    def test_holm_missing_keeps_family(self):
        results = [{'raw_p': p, 'holm_p': None} for p in (.02, None, .01, .5)]
        holm(results)
        self.assertEqual([r['holm_p'] for r in results], [.06, None, .04, 1.])
        self.assertTrue(all(r['family_size'] == 4 for r in results))

    def test_source_clustered_t_and_small_groups(self):
        values = {str(i): [a] * (i+1) for i, a in enumerate([-.01, .01, .03, .1, -.05])}
        stats = paired_test(values)
        counts = np.arange(1, 6)
        totals = counts * np.array([-.01, .01, .03, .1, -.05])
        delta = totals.sum()/counts.sum()
        se = np.linalg.norm(totals-counts*delta)*np.sqrt(5/4)/counts.sum()
        self.assertAlmostEqual(stats['delta'], delta)
        self.assertAlmostEqual(stats['raw_p'], 2*t.sf(abs(delta/se), 4))
        self.assertIsNone(paired_test(dict(list(values.items())[:4]))['interval'])
        self.assertEqual(paired_test({str(i): [0] for i in range(5)})['raw_p'], 1.)

    def test_fixed_balanced_schedule(self):
        rows = [dict(row_id=f'{d}:{i}', domain=d) for d in DOMAINS for i in range(8)]
        order = schedule_rows(rows, 4, 2, 42)
        self.assertEqual(order, schedule_rows(rows[::-1], 4, 2, 42))
        self.assertEqual([len(set(epoch)) for epoch in order], [12, 12])
        for epoch in order:
            for d in DOMAINS:
                self.assertEqual(sum(rid.startswith(d) for rid in epoch), 4)


if __name__ == '__main__':
    unittest.main()

