"""Verify transport integrity and exact optimizer-step recovery."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
TEST_TMP = Path(os.environ.get('B3_TEST_TMP', ROOT))
sys.path.insert(0, str(ROOT / 'scripts/evaluation/experiments'))

from b3_autodl import checked_paths, verify, zip_package
from exp10_shared_v1 import RECIPE, input_rows, make_smoke, references
from exp10_weighted_output import read_json
from shared_checkpoint import TrainingCheckpoint
from shared_models import MODELS, train_experts


class AutoDLTest(unittest.TestCase):
    def test_archive_tamper_and_path_contract(self):
        self.assertRaises(ValueError, checked_paths, ['Folder/A', 'folder/a'])
        self.assertRaises(ValueError, checked_paths, ['../References.json'])
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as temp:
            root = Path(temp)
            (root / 'input.txt').write_bytes(b'a\r\nb\r\n')
            entry = zip_package(root, 'Stage', root, ['input.txt'], True)
            verify(entry, root, root / 'Extract')
            self.assertEqual((root / 'Extract/input.txt').read_bytes(), b'a\nb\n')
            self.assertRaises(ValueError, verify, entry, root, root / 'Extract')
            with (root / 'Stage.zip').open('ab') as stream:
                stream.write(b'bad')
            self.assertRaisesRegex(ValueError, 'integrity mismatch', verify, entry, root)

    def test_exact_resume_and_reject_tampering(self):
        base = Path(os.environ['B3_TINY_ASSETS']) / 'TinyQwen3'
        torch.set_num_threads(2)
        recipe = read_json(RECIPE)
        # One extra synthetic epoch exercises the cursor across an epoch boundary.
        recipe['smoke']['epochs'] = 2
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as temp:
            root = Path(temp)
            dataset = root / 'Data'
            make_smoke(dataset)
            rows, _ = input_rows(dataset, 'ExpertTrain')
            # Keep the test small while giving each specialist multiple optimizer steps.
            rows = [row for domain in ('text', 'image', 'uml')
                    for row in [r for r in rows if r['domain'] == domain][:5]]
            all_rows, _ = input_rows(dataset, 'ExpertTrain')
            refs = references(dataset, 'ExpertTrain', all_rows)
            args = SimpleNamespace(mode='smoke', base=base, device='cpu', adapters=root / 'Continuous')
            identity = {'fixture': 'exact-resume'}
            clean = train_experts(args, rows, refs, recipe, identity)
            args.adapters = root / 'Interrupted'
            original_save = TrainingCheckpoint.save

            def interrupt_after_save(checkpoint, model, optimizer, schedule, progress, device):
                original_save(checkpoint, model, optimizer, schedule, progress, device)
                if progress['step'] == 2:
                    raise InterruptedError('simulated process interruption')

            with patch.object(TrainingCheckpoint, 'save', interrupt_after_save):
                with self.assertRaises(InterruptedError):
                    train_experts(args, rows, refs, recipe, identity, checkpoint_every=2)
            pointer = args.adapters / 'Resume/text/Current.json'
            record = read_json(pointer)
            payload = pointer.parent / record['name']
            self.assertRaisesRegex(ValueError, 'binding mismatch', train_experts,
                                   args, rows, refs, recipe, identity, micro_batch=2)
            before = payload.read_bytes()
            payload.write_bytes(before + b'corruption')
            self.assertRaisesRegex(ValueError, 'digest mismatch', train_experts, args, rows, refs, recipe, identity)
            payload.write_bytes(before)
            resumed = train_experts(args, rows, refs, recipe, identity)
            self.assertFalse(pointer.exists())
            for arm in MODELS:
                for key in ('steps', 'epoch_orders', 'optimizer_trace', 'tokens', 'target_tokens', 'padded_tokens'):
                    self.assertEqual(clean[arm][key], resumed[arm][key], (arm, key))
                name = f'{arm}_expert/adapter_model.safetensors'
                a = load_file(root / 'Continuous' / name)
                b = load_file(root / 'Interrupted' / name)
                self.assertEqual(a.keys(), b.keys())
                for key in a:
                    self.assertTrue(torch.equal(a[key], b[key]), (arm, key))


if __name__ == '__main__':
    unittest.main()
