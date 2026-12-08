"""Checks for candidate identity, MBR probabilities, and evidence filters."""

import json
import unittest
from types import SimpleNamespace

import torch

from src.routing.mbr_fusion import (
    alternatives, definition_boundary, definition_positions, evidence, evidence_selection, repetition_cut,
    risk_ranking, sections, unique_slots,
)


def instruction(definition='Action', emphasis='Care', avoid='-'):
    return f'Definition:{definition}\nEmphasis & Caution: {emphasis}\nThings to Avoid: {avoid}'


class TestMbrFusion(unittest.TestCase):
    def setUp(self):
        self.a = instruction()
        self.b = instruction('Alternative')
        self.slots = {
            'D0': {'text': self.a, 'log_probs': {'D': -1., 'G': -1.}},
            'D1': {'text': self.b, 'log_probs': {'D': -3., 'G': -3.}},
            'D2': {'text': self.a.replace('\n', '\r\n'), 'log_probs': {'D': -1., 'G': -1.}},
        }

    def test_unique_weight_and_diagonal(self):
        groups = unique_slots(self.slots, ('D0', 'D1', 'D2'))
        self.assertEqual(groups, [['D0', 'D2'], ['D1']])
        rank = risk_ranking(self.slots, groups, lambda *_: .6, helper=.35, segmented=False)
        self.assertEqual(rank['ranking'], ['D0', 'D1'])
        p0, p1 = rank['weights']
        self.assertAlmostEqual(rank['utilities'][0] - rank['utilities'][1], (p0 - p1) * .4)
        single = risk_ranking(self.slots, [['D0', 'D2']], lambda *_: 0, helper=0, segmented=False)
        self.assertEqual((single['weights'], single['utilities']), ([1.], [1.]))
        self.slots['D1']['log_probs'] = self.slots['D0']['log_probs']
        tie = risk_ranking(self.slots, groups, lambda *_: .6, helper=.35, segmented=False)
        self.assertEqual(tie['ranking'], ['D0', 'D1'])

    def test_segment_empty_and_fallback(self):
        self.assertEqual(sections(self.a), ('Action', 'Care', '-'))
        rank = risk_ranking(self.slots, [['D0'], ['D1']], lambda *_: 0, helper=.35, segmented=True)
        self.assertAlmostEqual(rank['similarity'][0][1], .15)
        self.slots['D1']['text'] = instruction('Alternative', avoid='Skip')
        rank = risk_ranking(self.slots, [['D0'], ['D1']], lambda *_: 0, helper=.35, segmented=True)
        self.assertEqual(rank['similarity'][0][1], 0)
        self.slots['D1']['text'] = 'Definition: Missing headings'
        rank = risk_ranking(self.slots, [['D0'], ['D1']], lambda *_: .6, helper=.35, segmented=True)
        self.assertTrue(rank['fallback_full_text'])
        self.assertEqual(rank['similarity'][0][1], .6)
        self.assertIsNone(sections(instruction(avoid=' ')))

    def test_repetition_clips_at_clause_boundary(self):
        text = instruction(avoid='Skip extras; skip   EXTRAS. trailing')
        self.assertEqual(text[:repetition_cut(text)].rstrip(), instruction(avoid='Skip extras;'))
        text = instruction(avoid='Skip extras; skip extras')
        self.assertIsNone(repetition_cut(text))
        self.assertEqual(text[:repetition_cut(text, finished=True)], instruction(avoid='Skip extras;'))
        self.assertIsNone(repetition_cut(instruction(avoid='One; Two; One.')))

    def test_branch_eligibility_and_early_prefix(self):
        fixture = SimpleNamespace(stop_ids={4})

        class Tokenizer:
            all_special_ids = [4]

            def __len__(self):
                return 5

            def decode(self, ids, **_):
                return ['A', ' B', ';', 'C\n', '<EOS>'][ids[0]]

        tokenizer = Tokenizer()
        token, choice = alternatives(torch.tensor([1., 1., 0., 0., 0.]), tokenizer, fixture.stop_ids)
        self.assertEqual((token, choice['second']), (0, 1))
        for logits in ([10., 0., 0., 0., 0.], [1., 0., .9, 0., 0.], [1., 0., 0., .9, 0.],
                       [1., 0., 0., 0., .9]):
            self.assertIsNone(alternatives(torch.tensor(logits), tokenizer, fixture.stop_ids)[1])
        text = instruction(' A B C')
        self.assertEqual(definition_positions(text, [0, 11, 13, 15, 18, 21]), [1, 2, 3])
        self.assertEqual(definition_boundary(text, [11, 13, 15, 18, len(text)]), 4)
        self.assertIsNone(definition_boundary('Definition: No newline yet', [11, 26]))

    def test_structural_veto_and_abstention(self):
        row = {'domain': 'uml', 'input': json.dumps({'relationships': [
            {'type': 'include', 'from': 'Report', 'to': 'Delete'}]})}
        veto = evidence(row, instruction(emphasis='There are no mandatory steps.'), str.split)
        self.assertEqual(veto['vetoes'][0]['edges'][0]['from'], 'Report')
        allowed = evidence(row, instruction(emphasis='There are no mandatory steps for the viewer.'), str.split)
        self.assertEqual(allowed['vetoes'], [])
        self.assertEqual(evidence_selection(['A', 'B'], {'A': veto, 'B': allowed}), ('B', False))
        self.assertEqual(evidence_selection(['A', 'B'], {'A': veto, 'B': veto}), ('A', True))

    def test_image_fields_and_numbers_are_diagnostic(self):
        for spatial in ({'cookie': 'table'}, ['cookie on table'], 'cookie on table'):
            data = {'description': 'room', 'details': {'objects': ['chair'], 'spatial_info': spatial}}
            row = {'domain': 'image', 'input': json.dumps(data)}
            output = evidence(row, instruction('cookie'), lambda text: text.replace('"', ' ').split())
            self.assertNotIn('cookie', output['definition_stems_missing_from_input'])
            self.assertNotIn('vetoes', output)
        row = {'domain': 'text', 'input': 'Transfer 10 items.'}
        self.assertEqual(evidence(row, instruction('Transfer 12 items'), str.split), {'new_number_strings': ['12']})
