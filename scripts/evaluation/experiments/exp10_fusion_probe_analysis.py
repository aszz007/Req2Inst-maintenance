"""Summarize P0 token traces after sealing and score the existing candidates."""

import argparse
import math
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from statistics import mean

from rouge_score.rouge_scorer import RougeScorer

from exp10_fusion_probe import COHORTS, VIEWS, common_prefix, read_cohorts
from exp10_weighted_output import digest, file_digest, load_references, read_json, write_json
from src.routing.mbr_fusion import POOLS, risk_ranking, sections, unique_slots


LAYOUTS = {
    'A': POOLS['A'],
    'B': POOLS['B'],
    '3+1_P1': ('D0', 'D1', 'D2', 'P1'),
    '3+1_P2': ('D0', 'D1', 'D2', 'P2'),
    'D0_D1': ('D0', 'D1'),
}
MASKS = ('all', 'content', 'post_prefix')
KEY_CASES = ('ad41cce471', 'f4907c2250', '1cb2d12ca1', '0534286449')


def average(values):
    values = list(values)
    return mean(values) if values else None


def measurements(trace, names):
    prompt_prefix = common_prefix([trace['tokens'][key]['ids'] for key in names])
    values = {}
    for key in names:
        tokens = trace['tokens'][key]
        masks = {'all': [True] * len(tokens['ids']), 'content': tokens['content'],
                 'post_prefix': [i >= prompt_prefix for i in range(len(tokens['ids']))]}
        values[key] = {}
        for scope, mask in masks.items():
            if not any(mask):
                mask = masks['all']
            values[key][scope] = {
                condition: {view: mean(value for value, used in zip(arrays[view][key], mask, strict=True) if used)
                            for view in VIEWS}
                for condition, arrays in trace['traces'].items() if condition != 'counterfactual'}
    return values, prompt_prefix


def mbr_choice(matrix, logits, voters, allowed, gamma=6, tau=0.04):
    hi = max(logits[i] for i in voters)
    weight = {i: math.exp((logits[i] - hi) / tau) / sum(matrix[i][j] ** gamma for j in voters)
              for i in voters}
    utility = {i: sum(matrix[i][j] * weight[j] for j in voters) / sum(weight.values()) for i in allowed}
    best = max(utility.values())
    return next(i for i in allowed if best - utility[i] <= 1e-8)


def compare_pool(slots, slot_map, trace, layout, scorer):
    groups = unique_slots(slots, layout)
    reps = [group[0] for group in groups]
    values, prefix = measurements(trace, [slot_map[rep] for rep in reps])
    # The similarity routine only needs nonempty log probabilities to admit a candidate.
    inputs = {rep: dict(slots[rep], log_probs={'D': 0.0, 'G': 0.0}) for rep in reps}
    matrix = risk_ranking(inputs, groups, lambda a, b: scorer.score(a, b)['rougeL'].fmeasure,
                          helper=0, segmented=True)['similarity']
    indices = range(len(reps))
    domain = [i for i, group in enumerate(groups) if 'D0' in group or 'D1' in group]
    choices = {}
    for mask in MASKS:
        row = [values[slot_map[rep]][mask]['original'] for rep in reps]
        d = [q['D'] for q in row]
        dg = [0.75 * q['D'] + 0.25 * q['G'] for q in row]
        for label, logits in (('D', d), ('DG', dg)):
            choices[f'{mask}/{label}'] = reps[mbr_choice(matrix, logits, indices, indices)]
        if layout == POOLS['B']:
            choices[f'{mask}/D_voters_only'] = reps[mbr_choice(matrix, d, domain, domain)]
            choices[f'{mask}/B_voters_only'] = reps[mbr_choice(matrix, d, indices, domain)]
            choices[f'{mask}/D_no_density'] = reps[mbr_choice(matrix, d, indices, indices, gamma=0)]
    return dict(groups=groups, common_prefix_tokens=prefix, choices=choices)


def span_results(trace, a, b, texts):
    """Report edited token spans with their own conditioning histories."""
    keys = [trace['slots'][key] for key in (a, b)]
    tokens = [trace['tokens'][key] for key in keys]
    result = []
    for tag, alo, ahi, blo, bhi in SequenceMatcher(None, *(q['ids'] for q in tokens), autojunk=False).get_opcodes():
        if tag == 'equal':
            continue
        spans = []
        for name, key, token, lo, hi in zip((a, b), keys, tokens, (alo, blo), (ahi, bhi), strict=True):
            offsets = token['offsets'][lo:hi]
            snippet = texts[name][offsets[0][0]:offsets[-1][1]] if offsets else ''
            values = {condition: {view: average(data[view][key][lo:hi]) for view in VIEWS}
                      for condition, data in trace['traces'].items() if condition != 'counterfactual'}
            spans.append(dict(slot=name, token_start=lo, token_end=hi, text=snippet, means=values))
        result.append(dict(operation=tag, spans=spans))
    return result


def contrast_results(trace):
    if 'contrast' not in trace:
        return None
    contrast = trace['contrast']
    ids = [contrast['tokens'][word]['ids'] for word in ('mandatory', 'optional')]
    prefix = common_prefix(ids)
    scores = {}
    for condition, arrays in trace['traces'].items():
        scores[condition] = {view: {word: sum(arrays[view]['contrast_' + word][prefix:])
                                    for word in ('mandatory', 'optional')}
                             for view in VIEWS}
    return {'original_relation': contrast['original_relation'], 'scores': scores,
            'copied_prefix_tokens': prefix}


def scope_branch(trace):
    keys = [trace['slots'][slot] for slot in ('D0', 'D1')]
    ids = [trace['tokens'][key]['ids'] for key in keys]
    prefix = common_prefix(ids)
    if prefix >= min(map(len, ids)):
        return None
    original = trace['traces']['original']
    return {'shared_prefix_tokens': prefix, 'token_ids': [items[prefix] for items in ids],
            'D1_minus_D0_log_probability': {view: original[view][keys[1]][prefix] - original[view][keys[0]][prefix]
                                            for view in VIEWS}}


def scope_results(trace, texts):
    names = trace['coverage'].get('use_cases', [])
    results = {}
    for slot, text in texts.items():
        parsed = sections(text)
        if not parsed:
            continue
        definition = parsed[0]
        matches = [name for name in names if re.search(r'\b' + re.escape(name) + r'\b', definition, re.I)]
        char_start = text.index(definition)
        key = trace['slots'][slot]
        indices = [i for i, (lo, hi) in enumerate(trace['tokens'][key]['offsets'])
                   if lo < char_start + len(definition) and hi > char_start]
        results[slot] = dict(definition=definition, mentions=matches, definition_tokens=len(indices))
    return results


def candidate_result(trace, sample, reference, scorer):
    slots = sample['slots']
    texts = {key: slots[key]['text'] for key in trace['slots']}
    metrics = {key: {metric: value.fmeasure for metric, value in scorer.score(reference, text).items()}
               for key, text in texts.items()}
    layouts = {name: compare_pool(slots, trace['slots'], trace, layout, scorer)
               for name, layout in LAYOUTS.items()}
    values, _ = measurements(trace, list(trace['tokens']))
    contrasts = {key: {mask: {
        'adapter_minus_base': {view: score['original'][view] - score['original']['Base']
                               for view in ('D', 'G', 'Unified')},
        'original_minus_masked': {view: score['original'][view] - score['masked'][view] for view in VIEWS}}
        for mask, score in modes.items()} for key, modes in values.items()}
    drift = {}
    for slot, data in slots.items():
        if slot not in texts or not data.get('log_probs'):
            continue
        key = trace['slots'][slot]
        if data['score_token_ids'] != trace['tokens'][key]['ids']:
            raise ValueError(f'Unexpected score token IDs at {sample["id"]} {slot}')
        drift[slot] = {view: values[key]['all']['original'][view] - data['log_probs'][view] for view in ('D', 'G')}
    sources = defaultdict(set)
    for slot, key in trace['slots'].items():
        sources[key].add(slot[0])
    exclusive_d = [key for key, source in sources.items() if source == {'D'}]
    exclusive_p = [key for key, source in sources.items() if source == {'P'}]
    preference = {}
    if exclusive_d and exclusive_p:
        for mask in ('all', 'content'):
            preference[mask] = {model: mean(values[k][mask]['original'][model] for k in exclusive_p)
                                - mean(values[k][mask]['original'][model] for k in exclusive_d) for model in VIEWS}
        preference['rougeL'] = mean(metrics[k]['rougeL'] for k in exclusive_p) - mean(
            metrics[k]['rougeL'] for k in exclusive_d)
    scope = scope_results(trace, texts)
    probes = {}
    for a, b in combinations(texts, 2):
        if trace['slots'][a] == trace['slots'][b]:
            continue
        if sample['id'].startswith(KEY_CASES) or (sample['domain'] == 'uml' and {a, b} == {'D0', 'D1'}):
            probes[f'{a}/{b}'] = span_results(trace, a, b, texts)
    selections = {f'{layout}/{arm}': winner for layout, result in layouts.items()
                  for arm, winner in result['choices'].items()}
    selections['E1'] = sample['chosen']['E1']
    selections['E2'] = sample['chosen']['E2']
    selections['E5'] = sample['chosen']['E5']
    choice_scores = {arm: {**metrics[key], 'format_ok': sections(texts[key]) is not None,
                           'truncated': slots[key]['stop_reason'] == 'max_new_tokens',
                           'repeated_tail': slots[key]['stop_reason'] == 'repeated_tail'}
                     for arm, key in selections.items()}
    return dict(id=sample['id'], domain=sample['domain'], metrics=metrics, layouts=layouts,
                unique=len(trace['tokens']), original_drift=drift, source_preference=preference,
                views=values, probability_differences=contrasts, contrast=contrast_results(trace),
                scope=scope, scope_branch=scope_branch(trace) if trace['domain'] == 'uml' else None,
                local_edits=probes,
                choices=selections, choice_scores=choice_scores, seconds=trace['seconds'],
                cuda_peak_bytes=trace['cuda_peak_bytes'])


def summaries(rows):
    result = {}
    for arm in rows[0]['choice_scores']:
        entries = [row['choice_scores'][arm] for row in rows]
        result[arm] = {metric: mean(entry[metric] for entry in entries) for metric in ('rouge1', 'rouge2', 'rougeL')}
        result[arm]['format_failures'] = sum(not entry['format_ok'] for entry in entries)
        result[arm]['truncations'] = sum(entry['truncated'] for entry in entries)
        result[arm]['repeated_tail_stops'] = sum(entry['repeated_tail'] for entry in entries)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weighted', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run_path = args.out / 'Run.json'
    run = read_json(run_path)
    if not run['frozen'] or len(run['outputs']) != 21:
        raise ValueError('P0 scoring requires all 21 sealed trace shards')
    for path, checksum in run['outputs'].items():
        if file_digest(args.out / path) != checksum:
            raise ValueError(f'Trace hash mismatch: {path}')
    scorer = RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    report = {}
    refs_hash = {}
    for name, rows, candidates, _, source, _ in read_cohorts(args.weighted):
        if file_digest(source / 'Run.json') != run['binding']['sources'][name]:
            raise ValueError(f'V1 run binding changed in {name}')
        folder, _, ref_file = COHORTS[name]
        ref_path = args.weighted / folder / ref_file
        refs = load_references(ref_path, rows)
        refs_hash[name] = file_digest(ref_path)
        results = []
        for index, candidate in enumerate(candidates, 1):
            relative = f'{name}/{index:02d}.json'
            trace = read_json(args.out / relative)
            if trace['signature'] != digest(run['binding']) or any(
                    trace[key] != candidate[key] for key in ('id', 'domain', 'group_id')):
                raise ValueError(f'Trace identity mismatch: {relative}')
            results.append(candidate_result(trace, candidate, refs[candidate['id']], scorer))
        report[name] = dict(rows=results, pooled=summaries(results), by_domain={
            domain: summaries([row for row in results if row['domain'] == domain])
            for domain in sorted({row['domain'] for row in results})},
            domain_counts=Counter(row['domain'] for row in results))
    write_json(args.out / 'Analysis.json', dict(run_sha256=file_digest(run_path),
               scoring_sha256=file_digest(Path(__file__)), command=sys.argv,
               references_sha256=refs_hash, cohorts=report))
    for name, result in report.items():
        print(name, result['domain_counts'], {k: round(v['rougeL'], 5) for k, v in result['pooled'].items()})


if __name__ == '__main__':
    main()
