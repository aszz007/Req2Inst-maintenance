
"""Check source groups, prediction seals, and model endpoints for B3-Shared-v1."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
TEST_TMP = os.environ.get('B3_TEST_TMP', ROOT)
sys.path.insert(0, str(ROOT / 'scripts/evaluation/experiments'))

from exp10_shared_v1 import (checkpoint, input_rows, make_smoke, paired, quality_vectors, read_seal,
                            references, score_predictions, seal)
from exp10_weighted_output import EXPERTS, digest, read_json, write_json
from shared_data import group_rows, normalized, validate_folds
from shared_models import decoder_for, direct, merged, route, train_example, training_prompt


class SharedV1Test(unittest.TestCase):
    def test_source_union_and_normalization(self):
        rows = [dict(row_id='a', domain='text', input='Some input', source_keys=[['source', 'P']]),
                dict(row_id='b', domain='text', input='Some input\r\n', source_keys=[['source', 'Q']]),
                dict(row_id='c', domain='image', input='{"b":2,"a":1}', source_keys=[['source', 'Q']]),
                dict(row_id='d', domain='image', input='{"a":1,"b":2}')]
        edges = group_rows(rows)
        self.assertEqual(len({r['group_id'] for r in rows}), 1)
        self.assertTrue({'input', 'source'} <= {e['reason'] for e in edges})
        self.assertEqual(normalized('e\u0301\r\n123'), 'é\n123')

    def test_folds_and_order(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            make_smoke(root)
            rows, _ = input_rows(root, 'RoutingDev')
            folds = read_json(root / 'Folds.json')['groups']
            self.assertEqual(len(set(folds.values())), 3)
            validate_folds(rows, folds)
            folds[rows[0]['group_id']] = 8
            with self.assertRaises(ValueError):
                validate_folds(rows, folds)
            write_json(root / 'RoutingDev/Inputs.json', list(reversed(rows)))
            with self.assertRaisesRegex(ValueError, 'ordering'):
                input_rows(root, 'RoutingDev')

    def test_column_integrity_and_ties(self):
        cols = {e: dict(text='Use a lamp.', stop_reason='eos', expert=e, prompt_sha256='p') for e in EXPERTS}
        records = [dict(row_id='1', columns=cols, prompt_sha256='p')]
        scores, failures = quality_vectors(records, {'1': 'Use a lamp.'})
        self.assertEqual(failures, [])
        self.assertEqual(scores.tolist(), [[1.] * 4])
        self.assertEqual(route([.25] * 4)['pair'], ['text', 'image'])
        cols['text'], cols['image'] = cols['image'], cols['text']
        self.assertIn('binding', quality_vectors(records, {'1': 'Use a lamp.'})[1][0]['reason'])
        cols['text'], cols['image'] = cols['image'], cols['text']
        cols['general']['text'] = ''
        self.assertEqual(len(quality_vectors(records, {'1': 'Use a lamp.'})[1]), 1)
        cols.pop('general')
        self.assertEqual(len(quality_vectors(records, {'1': 'Use a lamp.'})[1]), 1)

    def test_resume_seal_and_references(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as tmp:
            root = Path(tmp)
            dataset, folder = root / 'Dataset', root / 'Predictions'
            make_smoke(dataset)
            rows, _ = input_rows(dataset, 'FinalTest')
            records = [{k: r[k] for k in ('row_id', 'input_sha256', 'prompt_sha256')} for r in rows]
            with patch('exp10_shared_v1.references', side_effect=AssertionError('Read references too early')):
                with self.assertRaises(FileNotFoundError):
                    score_predictions(dataset, 'FinalTest', folder, folder / 'Scores.json', {}, 'smoke')
            saved = checkpoint(folder, 0, records[0], lambda: records[0])
            resumed = checkpoint(folder, 0, records[0], lambda: self.fail('Resume recomputed a row'))
            self.assertEqual(saved, resumed)
            with self.assertRaises(ValueError):
                checkpoint(folder, 0, records[1], lambda: {})
            seal(folder, {'mode': 'smoke'}, records)
            _, initial = read_seal(folder, rows)
            path = dataset / 'FinalTest/References.json'
            refs = read_json(path)
            refs[0]['reference'] = 'Counterfactual'
            write_json(path, refs)
            self.assertEqual(read_seal(folder, rows)[1], initial)
            self.assertEqual(list(references(dataset, 'FinalTest', rows).values())[0], 'Counterfactual')
            records.reverse()
            seal(folder, {'mode': 'smoke'}, records)
            with self.assertRaisesRegex(ValueError, 'out of order'):
                read_seal(folder, rows)
            records.reverse()
            seal(folder, {'mode': 'smoke'}, records)
            write_json(folder / 'Predictions.json', records[:-1])
            with self.assertRaisesRegex(ValueError, 'verification failed'):
                read_seal(folder, rows)

    def test_paired_group_summary(self):
        cfg = dict(bootstrap=dict(seed=42, draws=10000))
        groups = {'a': [.2, .1], 'b': [-.05], 'c': [0.], 'd': [.1], 'e': [.1]}
        score = paired(groups, cfg)
        self.assertEqual(score['removed_group'], 'a')
        self.assertEqual((score['wins'], score['ties'], score['losses']), (4, 1, 1))
        self.assertAlmostEqual(score['leave_max'], .0375)
        self.assertEqual(paired(groups, cfg), score)
        self.assertIsNone(paired({'a': [.1]}, cfg)['interval'])

    def test_model_endpoints_and_full_labels(self):
        assets = ROOT.parent / 'Req2Inst-maintenance/outputs/RevisionPrep/WeightedOutput/TinyAssets'
        assets = Path(os.environ.get('B3_TINY_ASSETS', str(assets)))
        torch.set_num_threads(2)
        args = SimpleNamespace(base=assets / 'TinyQwen3', adapters=assets / 'Adapters',
                               device='cpu', precision='fp32', max_new_tokens=12)
        decoder = decoder_for(args, ('text', 'general'))
        row = dict(row_id='r', domain='text', input='use the system ' * 220 + ' error')
        reference = 'Use the system.'
        values = train_example(decoder.tokenizer, row, reference, 'text', 4096)
        label = values['labels']
        prefix = decoder.tokenizer.encode(training_prompt(row, 'text'), add_special_tokens=False)
        self.assertGreater(len(prefix), 512)
        self.assertEqual(prefix, values['input_ids'][:len(prefix)].tolist())
        self.assertTrue((label[:len(prefix)] == -100).all())
        self.assertEqual(int(label[-1]), decoder.tokenizer.eos_token_id)
        with self.assertRaisesRegex(ValueError, 'context'):
            train_example(decoder.tokenizer, row, reference, 'text', 512)
        prompt = training_prompt(row, 'single')
        self.assertEqual(training_prompt(row, 'modality').replace('[TEXT]\n', '', 1), prompt)
        self.assertEqual(training_prompt(row, 'matched'), prompt)
        prompt = 'for this task'
        model = decoder.model
        with torch.inference_mode():
            a = direct(decoder, prompt, [('text', 1.)])
            b = direct(decoder, prompt, [('general', 1.)])
            decoder.prefill_chunk_tokens = 2
            split = direct(decoder, prompt, [('text', 1.)])
            self.assertEqual(a['raw_token_ids'], split['raw_token_ids'])
            self.assertEqual(split['work'][0]['work']['text']['tokens'],
                             a['work'][0]['work']['text']['tokens'])
            self.assertGreater(split['work'][0]['work']['text']['calls'],
                               a['work'][0]['work']['text']['calls'])
            decoder.prefill_chunk_tokens = None
            self.assertEqual(direct(decoder, prompt, [('text', 1.), ('general', 0.)])['raw_token_ids'],
                             a['raw_token_ids'])
            self.assertEqual(direct(decoder, prompt, [('text', 0.), ('general', 1.)])['raw_token_ids'],
                             b['raw_token_ids'])
            self.assertEqual(direct(decoder, prompt, [('text', .5), ('text', .5)])['raw_token_ids'],
                             a['raw_token_ids'])
            self.assertEqual(merged(decoder, prompt, [('text', 1.), ('general', 0.)])['raw_token_ids'],
                             a['raw_token_ids'])
            self.assertEqual(merged(decoder, prompt, [('text', 0.), ('general', 1.)])['raw_token_ids'],
                             b['raw_token_ids'])
            model.set_adapter('text')
            fused = merged(decoder, prompt, [('text', .6), ('general', .4)])
            self.assertTrue(fused['raw_token_ids'])
            self.assertEqual(model.active_adapter, 'text')
            self.assertNotIn('shared_linear', model.peft_config)


if __name__ == '__main__':
    unittest.main()
