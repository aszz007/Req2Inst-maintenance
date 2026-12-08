"""Checks for the frozen B3-Fusion-v2 generation and scoring contracts."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/evaluation/experiments'))

from exp10_fusion_probe import tokenize
from exp10_fusion_v2 import read_shard, route_input, save_shard, score
from exp10_weighted_output import load_decoder, quality_scorer
from src.routing.mbr_fusion import evidence_selection, repetition_cut
from src.routing.mbr_fusion_v2 import (
    BasePrefix, LocalDecoder, TITLES, clause_end, clause_key, jsd, mixed_scores, normalized_ranking,
    ordered_positions, rollback,
)


class TestLocalFusion(unittest.TestCase):
    def test_full_router_and_expert_input(self):
        assets = Path(__file__).resolve().parents[2] / 'Req2Inst-maintenance/outputs/RevisionPrep/WeightedOutput/TinyAssets'
        args = SimpleNamespace(base=assets / 'TinyQwen3', adapters=assets / 'Adapters',
                               device='cpu', precision='fp32', max_prompt_tokens=4096, max_new_tokens=10)
        decoder = load_decoder(args, ('text', 'general'))
        router = SimpleNamespace(predict_proba=lambda _: [[.6, .1, .1, .2]])
        text = 'for this task ' * 200 + 'end'
        expected = decoder.tokenizer.encode(text, add_special_tokens=True)
        self.assertGreater(len(expected), 512)
        seen = []
        def capture(module, args, kwargs):
            seen.append(kwargs['input_ids'][0].tolist())
        with decoder.model.get_base_model().model.register_forward_pre_hook(capture, with_kwargs=True):
            result = route_input(router, decoder, dict(input=text, domain='text'))
        self.assertEqual(seen, [expected])
        self.assertEqual(result['forward_tokens'], len(expected))
        self.assertFalse(result['truncated'])
        self.assertEqual(decoder._encode([text]).input_ids[0].tolist(),
                         decoder.tokenizer.encode(text, add_special_tokens=False))
        with self.assertRaisesRegex(ValueError, 'exceeds model context'):
            route_input(router, decoder, dict(input=text * 10, domain='text'))

    def test_ordered_clause_comparison(self):
        for a, b in [('A includes B.', 'B includes A.'), ('User must delete.', 'User must not delete.'),
                     ('Do A before B.', 'Do B before A.'), ('Use A/B.', 'Use B/A.'),
                     ('Value 1,000.', 'Value 1000.'), ('Use 3.5.', 'Use 35.'),
                     ('Use UserKey.', 'Use userkey.'),
                     ('Use "the key".', 'Use "key".'), ('Use "key  A".', 'Use "key A".'),
                     ('Remove, administrator.', 'Remove administrator.'), ('x <= 5.', 'x < 5.')]:
            self.assertNotEqual(clause_key(a), clause_key(b), (a, b))
        self.assertEqual(clause_key('Review the records,\n then stop.'), clause_key('Review records, then stop.'))
        self.assertNotEqual(clause_key('Bananas, clustered in the frame.'),
                            clause_key('Bananas clustered inside the green plastic crate.'))
        s = 'Use 3.5 seconds. Next.'
        self.assertEqual(clause_end(s, 0), len('Use 3.5 seconds.'))
        self.assertIsNone(clause_end('Use 3.', 0))
        self.assertEqual(clause_end('Use 3.', 0, finished=True), 6)

    def test_logits_mask_and_rank(self):
        d = torch.tensor([4., 3., 0., 0.])
        h = torch.tensor([0., 6., 30., 1.])
        self.assertTrue(torch.equal(mixed_scores(d, h, 0), d))
        self.assertTrue(torch.equal(mixed_scores(d, h, 1), h))
        result = mixed_scores(d, h, .4, mask=torch.tensor([3]))
        self.assertEqual(int(result.argmax()), 1)
        self.assertEqual(float(result[2]), -torch.inf)
        self.assertTrue(torch.isfinite(result[3]))
        self.assertGreater(float(jsd(d, h)), 0)
        self.assertEqual(float(jsd(d, d)), 0)
        positions = [dict(priority=.5, position=6), dict(priority=.5, position=2),
                     dict(priority=.7, position=4)]
        self.assertEqual([p['position'] for p in ordered_positions(positions)], [4, 2, 6])

    def test_ranking_fallbacks_and_ties(self):
        a = 'Definition: Start.\nEmphasis & Caution: Read.\nThings to Avoid: -'
        b = a.replace('Read', 'Write')
        slots = {'D0': {'text': a}, 'D1': {'text': a}, 'F1': {'text': b}}
        say = ('D0', 'D1', 'F1')
        rank = normalized_ranking(slots, say, quality_scorer(), scores={'D0': -.2, 'F1': -.2})
        self.assertEqual(rank['groups'], [['D0', 'D1'], ['F1']])
        self.assertEqual(rank['choice'], 'D0')
        self.assertEqual(rank['map'], 'D0')
        rank = normalized_ranking(slots, say, quality_scorer(), scores={'D0': -.4, 'F1': -.1}, allowed={'D1'})
        self.assertEqual(rank['choice'], 'D0')
        self.assertIsNone(normalized_ranking(slots, say, quality_scorer(), scores={})['choice'])
        self.assertEqual(evidence_selection(['D0', 'F1'], {'D0': {'vetoes': ['x']}, 'F1': {}}), ('F1', False))
        self.assertEqual(evidence_selection(['D0'], {'D0': {'vetoes': ['x']}}), ('D0', True))
        self.assertIsNotNone(repetition_cut(a.replace('-', 'Do not stop. Do not stop.'), finished=True))

    def test_shard_tamper(self):
        row = dict(id='a', domain='text', group_id='g')
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            path = Path(folder) / 'shard.json'
            save_shard(path, 'run', row)
            self.assertEqual(read_shard(path, 'run', row), row)
            with self.assertRaises(ValueError):
                read_shard(path, 'new-run', row)
            shard = json.loads(path.read_text())
            shard['sample']['domain'] = 'image'
            path.write_text(json.dumps(shard))
            with self.assertRaises(ValueError):
                read_shard(path, 'run', row)

    def test_scoring_precedes_no_reference_read(self):
        import exp10_fusion_v2 as experiment

        row = dict(id='a', domain='text', group_id='g', input='Do this.')
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            root = Path(folder)
            manifest = root / 'Manifest.json'
            manifest.write_text('{}', encoding='utf-8')
            cohorts = [(name, manifest, {}, 'test', [row], {}) for name in ('Development', 'Replay')]
            with patch.object(experiment, 'input_sets', return_value=cohorts), patch.object(
                    experiment, 'load_references') as load:
                with self.assertRaises(FileNotFoundError):
                    score(SimpleNamespace(maintenance=root, run='Run01'))
                load.assert_not_called()

    def test_search_bound_and_reuse(self):
        engine = LocalDecoder(SimpleNamespace(), 'prompt', 'text')
        original = dict(text='original')
        choices = {TITLES[0]: [{'position': 1}, {'position': 2}, {'position': 3}], TITLES[1]: []}
        with patch.object(engine, 'branch', side_effect=[(None, {}), ({'text': 'branch'}, {})]) as fn:
            slots, attempts = engine.local_pool_slots(original, choices, 'general')
        self.assertEqual(fn.call_count, 2)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(slots[0]['text'], 'branch')
        self.assertTrue(slots[1]['unavailable'])

    def test_12_and_80_with_live_continuation(self):
        class State:
            def __init__(self, expert, scores):
                self.cache = self
                self.length = 1
                self.expert = expert
                self.logits = torch.tensor(scores)
                self.forward_calls = self.forward_tokens = 0

            def get_seq_length(self):
                return self.length

            def crop(self, length):
                self.length = length

            def commit(self, ids):
                self.length += len(ids)
                self.forward_calls += 1
                self.forward_tokens += len(ids)

        decoder = SimpleNamespace(max_new_tokens=100, stop_ids={3}, stop_tensor=torch.tensor([3]),
                                  device=torch.device('cpu'))
        engine = LocalDecoder(decoder, 'prompt', 'text')
        engine.prefixes = {'text': State('text', [2., 1., 0., -10.]),
                           'general': State('general', [0., 5., 0., -10.])}
        fake_decode = lambda ids: 'Definition: ' + ''.join('x' if n == 0 else 'y' for n in ids)
        with patch.object(engine, 'decode', side_effect=fake_decode), patch.object(engine, 'eligible', return_value=True):
            original = dict(text=fake_decode([0] * 100), raw_token_ids=[0] * 100, stop_reason='max_new_tokens')
            candidate, decision = engine.branch(original, dict(position=0, char_offset=12, choice=1),
                                               'general', TITLES[0])
        self.assertEqual(candidate['raw_token_ids'][:13], [1] * 12 + [0])
        self.assertEqual(decision['mixed_tokens'], 12)
        self.assertEqual(decision['comparison'], 'undetermined')
        self.assertEqual(candidate['stop_reason'], 'max_new_tokens')
        self.assertEqual(engine.prefixes['text'].cache.get_seq_length(), 1)
        self.assertEqual(engine.work[0]['work']['text']['tokens'], 79)

    def test_tiny_model_adapter_cache(self):
        workspace = Path(__file__).resolve().parents[2]
        assets = workspace / 'Req2Inst-maintenance/outputs/RevisionPrep/WeightedOutput/TinyAssets'
        args = SimpleNamespace(base=assets / 'TinyQwen3', adapters=assets / 'Adapters',
                               device='cpu', precision='fp32', max_prompt_tokens=4096, max_new_tokens=10)
        decoder = load_decoder(args, ('text', 'general'))
        prompt = 'for this task'
        d = decoder._encode([prompt]).input_ids
        extra = torch.tensor([[5, 6, 7]])
        model = decoder.model
        engine = LocalDecoder(decoder, prompt, 'text')
        with torch.inference_mode():
            primary = engine.state('text')
            base = engine.state('base')
            self.assertIsInstance(base, BasePrefix)
            for expert in (primary, base):
                with rollback(expert):
                    sequential = []
                    for token in extra[0]:
                        expert.commit([int(token)])
                        sequential.append(expert.logits)
                    sequential = torch.stack(sequential)
                with rollback(expert):
                    batched = expert.forward(extra, all_positions=True)
                if expert.expert == 'base':
                    with model.disable_adapter():
                        expected = model(input_ids=torch.cat((d, extra), dim=1), use_cache=False).logits[0, -3:]
                else:
                    model.set_adapter('text')
                    expected = model(input_ids=torch.cat((d, extra), dim=1), use_cache=False).logits[0, -3:]
                torch.testing.assert_close(sequential, expected, atol=2e-5, rtol=1e-5)
                torch.testing.assert_close(batched, expected, atol=2e-5, rtol=1e-5)
            self.assertEqual(model.active_adapter, 'text')
            ids = decoder.tokenizer.encode('test', add_special_tokens=False)
            text = decoder.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if text:
                self.assertTrue(any(tokenize(decoder.tokenizer, text)['content']))
