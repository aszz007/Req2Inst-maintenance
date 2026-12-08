#!/usr/bin/env python3
"""Calibrate and evaluate domain-anchored output fusion on separate splits."""

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from exp10_weighted_output import (
    DOMAINS, build_prompts, digest, environment, file_digest, input_key, load_decoder,
    load_manifest, load_references, make_binding, positive_int, quality_scorer,
    read_json, run_generation, write_json,
)


# A route always lists the domain expert first and its helper second.
POLICIES = {
    'hard': ('logit', 0.0),
    'logit_30': ('logit', 0.30),
    'anchored_30': ('anchored_probability', 0.30),
    'anchored_45': ('anchored_probability', 0.45),
    'native_45': ('anchored_probability', 0.45),
    'native_protected_45': ('protected_probability', 0.45),
    'shared_protected_45': ('protected_probability', 0.45),
    'logit_45': ('anchored_logit', 0.45),
    'logit_equal': ('anchored_logit', 0.50),
    'clause_single': ('clause', 0.0),
    'clause_fusion_45': ('clause', 0.45),
}
BASE_POLICIES = ('hard', 'logit_30', 'anchored_30', 'anchored_45')
NATIVE_POLICIES = ('hard', 'anchored_45', 'native_45', 'native_protected_45')
ABLATION_POLICIES = (
    'hard', 'anchored_45', 'native_45', 'native_protected_45', 'shared_protected_45',
    'hard_repeat', 'anchored_45_repeat', 'shared_protected_45_repeat', 'logit_45', 'logit_equal',
    'clause_single_repeat', 'clause_fusion_45_repeat', 'soft_merge_45',
)
ABLATION_PAIRS = (
    ('shared_protected_45', 'anchored_45'),
    ('native_protected_45', 'shared_protected_45'),
    ('hard_repeat', 'hard'),
    ('anchored_45_repeat', 'hard_repeat'),
    ('shared_protected_45_repeat', 'hard_repeat'),
    ('clause_single_repeat', 'hard_repeat'),
    ('clause_fusion_45_repeat', 'clause_single_repeat'),
    ('clause_fusion_45_repeat', 'hard_repeat'),
    ('soft_merge_45', 'logit_45'),
    ('logit_45', 'logit_equal'),
)


def general_prompts(rows):
    from models.prompt_templates.general_template import GeneralInstructionTemplate

    return {row['id']: {'general': GeneralInstructionTemplate.build_prompt(row['input'], force_type=row['domain'])}
            for row in rows}


def generation(args, decoder, rows, prompts, context, candidate):
    policy = candidate.removesuffix('_repeat')
    mode, helper = POLICIES[policy]
    routes = [[(row['domain'], 1.0 - helper), ('general', helper)] if helper else [(row['domain'], 1.0)]
              for row in rows]
    overrides = general_prompts(rows) if candidate.startswith('native_') else None
    return run_generation(args, decoder, rows, prompts, routes, candidate, context, mode, expert_prompts=overrides,
                          stop_repetition=candidate != policy, shard_batches=1 if args.stage == 'ablate' else 24)


def soft_merge(args, decoder, rows, prompts, context):
    from src.routing.soft_router import merge_linear_adapters

    outputs = {}
    merge_seconds = 0.0
    for domain in DOMAINS:
        subset = [row for row in rows if row['domain'] == domain]
        if not subset:
            continue
        name = f'ablation_merge_{domain}'
        weights = {domain: 0.55, 'general': 0.45}
        started = perf_counter()
        merge_linear_adapters(decoder.model, weights, name)
        if args.device == 'cuda':
            import torch

            torch.cuda.synchronize(decoder.device)
        merge_seconds += perf_counter() - started
        try:
            results = run_generation(args, decoder, subset, prompts, [[(name, 1.0)]] * len(subset),
                                     'soft_merge_45', context, shard_batches=1)
        finally:
            decoder.model.set_adapter(domain)
            decoder.model.delete_adapter(name)
        for result in results:
            result['constituents'] = weights
            outputs[result['id']] = result
    return [outputs[row['id']] for row in rows], merge_seconds


def ablate(args, rows, prompts, context, decoder):
    import torch

    outputs, resources = {}, {}
    for name in context['candidates']:
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats(decoder.device)
        if name == 'soft_merge_45':
            outputs[name], assembly = soft_merge(args, decoder, rows, prompts, context)
        else:
            outputs[name] = generation(args, decoder, rows, prompts, context, name)
            assembly = 0.0
        resources[name] = {
            'merge_seconds': assembly,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(decoder.device) if args.device == 'cuda' else None,
        }
    write_json(args.work / 'AblationPredictions.json', {
        'context': context, 'split': args.split, 'outputs': outputs, 'resources': resources,
    })


def score_ablation(args, manifest, splits):
    import numpy as np

    from src.routing.weighted_output import tail_clauses

    predictions_path = args.work / 'AblationPredictions.json'
    predictions = read_json(predictions_path)
    if predictions['context']['binding']['manifest_sha256'] != digest(manifest):
        raise ValueError('Ablation predictions do not belong to this manifest')
    rows = splits[predictions['split']]
    refs = load_references(args.references, rows)
    outputs = predictions['outputs']
    scores = score_outputs(outputs, refs, [row['id'] for row in rows])
    summary, contrasts = {}, {}
    repeated = {}
    for name, method_outputs in outputs.items():
        repeated[name] = [any(count > 1 for count in Counter(filter(None, tail_clauses(row['text']))).values())
                          for row in method_outputs]
    for domain in ('pooled', *DOMAINS):
        indices = [i for i, row in enumerate(rows) if domain in ('pooled', row['domain'])]
        if not indices:
            continue
        summary[domain] = {}
        group_sizes = Counter(rows[i]['group_id'] for i in indices)
        for name, values in scores.items():
            selected = [outputs[name][i] for i in indices]
            delta = [values[i]['rougeL'] - scores['hard'][i]['rougeL'] for i in indices]
            summary[domain][name] = {
                **summarize([values[i] for i in indices]),
                'delta_vs_hard': sum(delta) / len(delta),
                'wins_ties_losses': [sum(d > 0 for d in delta), sum(d == 0 for d in delta), sum(d < 0 for d in delta)],
                'stops': dict(Counter(row['stop_reason'] for row in selected)),
                'fusion_tokens': sum(row['fusion_tokens'] for row in selected),
                'fusion_disagreements': sum(row['fusion_disagreements'] for row in selected),
                'fusion_changes': sum(row['fusion_changes'] for row in selected),
                'generation_seconds': sum(row['batch_seconds'] / row['batch_size'] for row in selected),
                'forward_calls': sum(row.get('forward_calls', 0) for row in selected) if 'forward_calls' in selected[0] else None,
                'forward_tokens': sum(row.get('forward_tokens', 0) for row in selected) if 'forward_tokens' in selected[0] else None,
                'source_groups': len(group_sizes),
                'repeated_tail_outputs': sum(repeated[name][i] for i in indices),
                'definition_matches_hard': sum(
                    row['text'].strip().split('\n', 1)[0] == outputs['hard'][i]['text'].strip().split('\n', 1)[0]
                    for i, row in zip(indices, selected, strict=True)
                ),
            }
        contrasts[domain] = {}
        sizes = np.array(list(group_sizes.values()))
        draws = np.random.default_rng(42).integers(len(sizes), size=(2000, len(sizes))) if len(sizes) > 1 else None
        for candidate, baseline in ABLATION_PAIRS:
            if candidate not in scores or baseline not in scores:
                continue
            differences = [scores[candidate][i]['rougeL'] - scores[baseline][i]['rougeL'] for i in indices]
            group_totals = dict.fromkeys(group_sizes, 0.0)
            for i, delta in zip(indices, differences, strict=True):
                group_totals[rows[i]['group_id']] += delta
            interval = None
            if draws is not None:
                totals = np.array(list(group_totals.values()))
                interval = np.quantile(totals[draws].sum(1) / sizes[draws].sum(1), [0.025, 0.975]).tolist()
            contrasts[domain][f'{candidate}_minus_{baseline}'] = {
                'delta_rougeL': sum(differences) / len(differences), 'group_bootstrap_ci95': interval,
                'wins_ties_losses': [sum(d > 0 for d in differences), sum(d == 0 for d in differences),
                                    sum(d < 0 for d in differences)],
            }
    write_json(args.work / 'AblationScores.json', {
        'manifest_purpose': manifest['purpose'], 'split': predictions['split'],
        'predictions_sha256': file_digest(predictions_path), 'reference_sha256': digest(refs),
        'summary': summary, 'contrasts': contrasts, 'per_method': scores, 'resources': predictions.get('resources'),
    })
    print(json.dumps(summary, indent=2))


def score_outputs(outputs, refs, expected_ids):
    from src.utils.enhanced_metrics import EnhancedMetrics

    scorer = quality_scorer()
    metrics = EnhancedMetrics(use_bertscore=False)
    scores = {}
    for name, predictions in outputs.items():
        if [prediction['id'] for prediction in predictions] != expected_ids:
            raise ValueError(f'Prediction IDs do not match for {name}')
        formats = metrics.calculate_format_metrics([prediction['text'] for prediction in predictions])
        scores[name] = [
            {'id': prediction['id'], 'rougeL': scorer(refs[prediction['id']], prediction['text']),
             'format_pass': fmt['is_valid'], 'eos': prediction['stop_reason'] == 'eos'}
            for prediction, fmt in zip(predictions, formats['detailed_results'], strict=True)
        ]
    return scores


def summarize(scores):
    return {
        'count': len(scores),
        'mean_rougeL': sum(row['rougeL'] for row in scores) / len(scores),
        'format_pass': sum(row['format_pass'] for row in scores),
        'eos': sum(row['eos'] for row in scores),
    }


def choose_policy(summaries, mandatory_fusion=False):
    """Prefer the hard route on ties and preserve validation format and EOS counts."""
    hard = summaries['hard']
    candidates = [name for name in summaries if name != 'hard' or not mandatory_fusion]
    return max(candidates, key=lambda name: (
        preserves_output(summaries[name], hard),
        summaries[name]['mean_rougeL'], name == 'hard',
    ))


def preserves_output(candidate, hard):
    return all(candidate[metric] >= hard[metric] for metric in ('format_pass', 'eos'))


def validation_summaries(rows, scores):
    summaries = {'pooled': {name: summarize(values) for name, values in scores.items()}}
    for domain in DOMAINS:
        indices = [index for index, row in enumerate(rows) if row['domain'] == domain]
        if not indices:
            raise ValueError(f'No validation rows for {domain}')
        summaries[domain] = {name: summarize([values[index] for index in indices])
                             for name, values in scores.items()}
    return summaries


def fit(args, rows, prompts, context, decoder):
    outputs = {name: generation(args, decoder, rows, prompts, context, name) for name in context['candidates']}
    refs = load_references(args.references, rows)
    scores = score_outputs(outputs, refs, [row['id'] for row in rows])
    summaries = validation_summaries(rows, scores)
    selection = {
        'context': context, 'validation_reference_sha256': digest(refs),
        'always_fused': choose_policy(summaries['pooled'], mandatory_fusion=True),
        'by_domain': {domain: choose_policy(summaries[domain]) for domain in DOMAINS},
        'validation': summaries, 'validation_scores': scores,
    }
    write_json(args.work / 'Selection.json', selection)
    print(json.dumps({'always_fused': selection['always_fused'], 'by_domain': selection['by_domain']}, indent=2))


def predict(args, rows, prompts, context, decoder, selection):
    baseline = generation(args, decoder, rows, prompts, context, 'hard')
    direct = {'hard': baseline}
    always_fused = selection['always_fused']
    if always_fused is not None:
        direct[always_fused] = generation(args, decoder, rows, prompts, context, always_fused)
    available = {name: {row['id']: row for row in outputs} for name, outputs in direct.items()}
    for candidate in dict.fromkeys(selection['by_domain'].values()):
        if candidate in available:
            continue
        subset = [row for row in rows if selection['by_domain'][row['domain']] == candidate]
        available[candidate] = {row['id']: row for row in generation(args, decoder, subset, prompts, context, candidate)}
    selected = [available[selection['by_domain'][row['domain']]][row['id']] for row in rows]
    outputs = {'hard': baseline, 'validated': selected}
    if always_fused is not None:
        outputs['always_fused'] = direct[always_fused]
    write_json(args.work / 'Predictions.json', {
        'context': context, 'selection_sha256': digest(selection), 'outputs': outputs,
    })


def confirmed_selection(args, rows, context):
    """Require a positive, completion-preserving result on both earlier folds."""
    previous_manifest, _ = load_manifest(args.development_manifest, required_splits=('validation', 'test'))
    earlier_rows = previous_manifest['rows']
    for field in ('id', 'group_id'):
        if {row[field] for row in rows} & {row[field] for row in earlier_rows}:
            raise ValueError(f'Confirmation samples share a development {field}')
    if {input_key(row['input']) for row in rows} & {input_key(row['input']) for row in earlier_rows}:
        raise ValueError('Confirmation inputs overlap the earlier diagnostic')

    earlier = args.development_run
    selection = read_json(earlier / 'Selection.json')
    predictions = read_json(earlier / 'Predictions.json')
    scores = read_json(earlier / 'Scores.json')
    binding = selection['context']['binding']
    if (binding['manifest_sha256'] != digest(previous_manifest)
            or predictions['selection_sha256'] != digest(selection)
            or scores['predictions_sha256'] != file_digest(earlier / 'Predictions.json')):
        raise ValueError('Development manifest, selection, predictions, and scores do not match')
    same_settings = ('assets', 'precision', 'max_prompt_tokens', 'max_new_tokens')
    if (any(binding[field] != context['binding'][field] for field in same_settings)
            or binding['implementation']['weighted_output.py'] != context['binding']['implementation']['weighted_output.py']
            or selection['context']['runtime'] != context['runtime']
            or selection['context']['batch_size'] != context['batch_size']):
        raise ValueError('Confirmation requires the same model and generation settings as development')

    selected, evidence = {}, {}
    for domain, policy in selection['by_domain'].items():
        validation = selection['validation'][domain]
        followup = {name: scores['summary'][name]['per_domain'][domain] for name in ('hard', 'validated')}
        pairs = [(validation[policy], validation['hard']), (followup['validated'], followup['hard'])]
        deltas = [candidate['mean_rougeL'] - hard['mean_rougeL'] for candidate, hard in pairs]
        evidence[domain] = {'policy': policy, 'fold_deltas': deltas}
        selected[domain] = policy if all(delta > 0 for delta in deltas) and all(
            preserves_output(candidate, hard) for candidate, hard in pairs) else 'hard'
    return {
        'context': context, 'always_fused': None, 'by_domain': selected,
        'confirmation': {'development_manifest_sha256': digest(previous_manifest),
                         'development_scores_sha256': file_digest(earlier / 'Scores.json'), 'evidence': evidence},
    }


def score(args, manifest, rows):
    path = args.work / 'Predictions.json'
    predictions = read_json(path)
    context = predictions['context']
    selection = read_json(args.work / 'Selection.json')
    if context['binding']['manifest_sha256'] != digest(manifest) or predictions['selection_sha256'] != digest(selection):
        raise ValueError('Test predictions do not match the manifest and the locked selection')
    refs = load_references(args.references, rows)
    scores = score_outputs(predictions['outputs'], refs, [row['id'] for row in rows])
    baseline = scores['hard']
    summary = {}
    for name, values in scores.items():
        predictions_for_method = predictions['outputs'][name]
        differences = [value['rougeL'] - base['rougeL'] for value, base in zip(values, baseline, strict=True)]
        summary[name] = {
            **summarize(values), 'mean_delta_vs_hard': sum(differences) / len(differences),
            'wins': sum(delta > 0 for delta in differences), 'losses': sum(delta < 0 for delta in differences),
            'ties': sum(delta == 0 for delta in differences),
            'stops': dict(Counter(pred['stop_reason'] for pred in predictions_for_method)),
            'fused_requests': sum(len(pred['route']) == 2 for pred in predictions_for_method),
            'changed_from_hard': sum(pred['token_ids'] != base['token_ids'] for pred, base in zip(
                predictions_for_method, predictions['outputs']['hard'], strict=True)),
            'generation_seconds': sum(pred['batch_seconds'] / pred['batch_size'] for pred in predictions_for_method),
            'per_domain': {domain: summarize([value for row, value in zip(rows, values, strict=True)
                                               if row['domain'] == domain]) for domain in DOMAINS
                           if any(row['domain'] == domain for row in rows)},
        }
    write_json(args.work / 'Scores.json', {
        'purpose': manifest['purpose'], 'predictions_sha256': file_digest(path), 'test_reference_sha256': digest(refs),
        'always_fused': selection['always_fused'], 'by_domain': selection['by_domain'],
        'summary': summary, 'per_method': scores,
    })
    print(json.dumps(summary, indent=2))


def probe(args, rows, prompts, context, decoder):
    """Ablate the helper's prompt and token gate on an already scored cohort."""
    earlier = args.development_run
    selection = read_json(earlier / 'Selection.json')
    prediction_path = earlier / 'Predictions.json'
    predictions = read_json(prediction_path)
    earlier_scores = read_json(earlier / 'Scores.json')
    previous = predictions['context']
    same = ('manifest_sha256', 'prompt_sha256', 'assets', 'precision', 'max_prompt_tokens', 'max_new_tokens')
    if (selection['always_fused'] != 'anchored_45'
            or predictions['selection_sha256'] != digest(selection)
            or earlier_scores['predictions_sha256'] != file_digest(prediction_path)
            or any(previous['binding'][field] != context['binding'][field] for field in same)
            or any(previous[field] != context[field] for field in ('runtime', 'batch_size'))):
        raise ValueError('Native probe requires the same cohort, controls, model, and decoding settings')
    outputs = {'hard': predictions['outputs']['hard'], 'anchored_45': predictions['outputs']['always_fused']}
    outputs.update({name: generation(args, decoder, rows, prompts, context, name)
                    for name in ('native_45', 'native_protected_45')})
    refs = load_references(args.references, rows)
    if earlier_scores['test_reference_sha256'] != digest(refs):
        raise ValueError('Probe references differ from the previously scored cohort')
    scores = score_outputs(outputs, refs, [row['id'] for row in rows])
    summaries = validation_summaries(rows, scores)
    definitions = [
        next(iter(candidate['text'].strip().splitlines()), '') == next(iter(hard['text'].strip().splitlines()), '')
        for candidate, hard in zip(outputs['native_protected_45'], outputs['hard'], strict=True)
    ]
    statistics = {
        'definitions_matching_hard': sum(definitions),
        'helper_active_steps': sum(row['fusion_tokens'] for row in outputs['native_protected_45']),
        'helper_changed_steps': sum(row['fusion_changes'] for row in outputs['native_protected_45']),
        'protected_generated_tokens': sum(len(row['token_ids']) for row in outputs['native_protected_45']),
    }
    write_json(args.work / 'Probe.json', {
        'purpose': 'development ablation on an already scored cohort', 'context': context,
        'control_predictions_sha256': file_digest(prediction_path), 'reference_sha256': digest(refs),
        'summary': summaries, 'scores': scores, 'outputs': outputs, 'protected_statistics': statistics,
    })
    print(json.dumps({'summary': summaries, 'protected_statistics': statistics}, indent=2))


def resolve_model_paths(args):
    from config.settings import get_path_config

    config = get_path_config()
    args.base = args.base or config.get_text_model_path()
    args.adapters = args.adapters or config.LORA_MOE_CKPTS['general'].parent


def mbr_manifest(path):
    splits = tuple(sorted({row['split'] for row in read_json(path)['rows']}))
    if not splits or set(splits) - {'validation', 'test'}:
        raise ValueError('B3-MBR-v1 requires diagnostic validation or test splits')
    manifest, rows = load_manifest(path, splits)
    if manifest['purpose'] != 'diagnostic':
        raise ValueError('B3-MBR-v1 runs locally on diagnostic manifests')
    return manifest, rows


def mbr_outputs(sample, arms):
    outputs = {}
    for arm in arms:
        name = sample['chosen'].get(arm)
        output = sample['controls'].get(arm) or sample['slots'].get(name)
        if output is None:
            output = {'text': '', 'stop_reason': 'failed', 'error': sample.get('error', 'no_valid_candidate')}
        outputs[arm] = {key: output[key] for key in ('text', 'raw_token_ids', 'stop_reason', 'clip_char', 'error')
                        if key in output}
        if name is not None:
            outputs[arm]['slot'] = name
    return outputs


def mbr_predict(args, manifest, splits, prompts):
    import random
    import torch
    from rouge_score.tokenizers import DefaultTokenizer
    from src.routing.mbr_fusion import ARMS, run_sample

    seed = 1205
    random.seed(seed)
    torch.manual_seed(seed)
    rows = splits[args.split]
    ids = [row['id'] for row in rows]
    cache_dir = args.work / 'Shards'
    run_path = args.work / 'Run.json'
    binding = make_binding(args, manifest, prompts)
    for path in (Path(__file__), *(Path(__file__).resolve().parents[3] / 'src/routing' / module
                                   for module in ('mbr_fusion.py', 'clause_fusion.py', 'soft_router.py'))):
        binding['implementation'][path.name] = file_digest(path)
    if args.device == 'cuda':
        for expert in (*DOMAINS, 'general'):
            if read_json(args.adapters / (expert + '_expert') / 'adapter_config.json')['r'] != 64:
                raise ValueError(f'Local B3-MBR-v1 requires the archived rank 64 adapter for {expert}')
    context = dict(binding=binding, split=args.split, ids=ids, manifest_file_sha256=file_digest(args.manifest),
                   arms=list(ARMS), scheme='B3-MBR-v1', batch_size=args.batch_size, seed=seed,
                   runtime={**environment(args), 'python': sys.version, 'platform': platform.platform(),
                            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                            'tf32_matmul': torch.backends.cuda.matmul.allow_tf32})
    signature = digest(context)
    run = read_json(run_path) if run_path.is_file() else None
    if run is not None and run['context'] != context:
        raise ValueError('Run directory belongs to a different manifest, split, configuration, or runtime')
    if run and run.get('frozen'):
        verify_mbr_outputs(args.work, run, rows)
        print('Verified existing frozen run', flush=True)
        return
    if run is None:
        if (args.work / 'Candidates.jsonl').exists() or (args.work / 'Predictions.json').exists():
            raise ValueError('Existing results have no run binding')
        run = {'context': context, 'frozen': False, 'prediction_command': sys.argv}
        write_json(run_path, run)

    started = perf_counter()
    decoder = load_decoder(args, (*sorted({row['domain'] for row in rows}), 'general'))
    for row in rows:
        decoder._encode([prompts[row['id']]])
    if args.device == 'cuda':
        torch.cuda.synchronize(decoder.device)
    run.setdefault('load_seconds', perf_counter() - started)
    run['wrapped_prompts_sha256'] = digest({sample_id: decoder._encode([prompts[sample_id]]).input_ids[0].tolist()
                                            for sample_id in ids})
    reliability_score = quality_scorer()
    tokenize = DefaultTokenizer(use_stemmer=True).tokenize
    details = []
    for i, row in enumerate(rows):
        path = cache_dir / f'{i:06d}.json'
        if path.is_file():
            shard = read_json(path)
            result = shard['sample']
            if shard['signature'] != signature or result['id'] != row['id'] or result['group_id'] != row['group_id']:
                raise ValueError(f'Shard binding mismatch: {path}')
        else:
            if args.device == 'cuda':
                torch.cuda.reset_peak_memory_stats(decoder.device)
            print(f'mbr-predict {i + 1}/{len(rows)} {row["domain"]} started', flush=True)
            started = perf_counter()
            try:
                result = run_sample(decoder, row, prompts[row['id']], reliability_score, tokenize)
            except RuntimeError as exc:
                print(f'{row["id"]} failed: {exc}', flush=True)
                result = dict(id=row['id'], domain=row['domain'], group_id=row['group_id'],
                              error=str(exc), slots={}, controls={}, rankings={}, chosen={}, pools={})
            result['elapsed_seconds'] = perf_counter() - started
            result['cuda_peak_bytes'] = (torch.cuda.max_memory_allocated(decoder.device)
                                         if args.device == 'cuda' else None)
            result['cuda_peak_reserved_bytes'] = (torch.cuda.max_memory_reserved(decoder.device)
                                                  if args.device == 'cuda' else None)
            write_json(path, dict(signature=signature, sample=result))
            print(f'mbr-predict {i + 1}/{len(rows)} {row["domain"]} {result["elapsed_seconds"]:.1f}s', flush=True)
        details.append(result)
    (args.work / 'Candidates.jsonl').write_text(
        ''.join(json.dumps(sample, ensure_ascii=False, allow_nan=False) + '\n' for sample in details), encoding='utf-8')
    write_json(args.work / 'Predictions.json', {'signature': signature, 'rows': [
        dict(id=sample['id'], domain=sample['domain'], group_id=sample['group_id'], outputs=mbr_outputs(sample, ARMS))
        for sample in details]})
    run.update(frozen=True, output_sha256={name: file_digest(args.work / name)
                                          for name in ('Predictions.json', 'Candidates.jsonl')})
    write_json(run_path, run)
    print('Frozen predictions and candidates', flush=True)


def verify_mbr_outputs(work, run, rows):
    if not run.get('frozen') or set(run['output_sha256']) != {'Predictions.json', 'Candidates.jsonl'}:
        raise ValueError('Prediction stage must finish before scoring')
    for name, expected in run['output_sha256'].items():
        if file_digest(work / name) != expected:
            raise ValueError(f'Frozen output digest mismatch: {name}')
    predictions = read_json(work / 'Predictions.json')
    candidates = [json.loads(line) for line in (work / 'Candidates.jsonl').read_text(encoding='utf-8').splitlines()]
    if (predictions['signature'] != digest(run['context']) or
            run['context']['ids'] != [row['id'] for row in rows]):
        raise ValueError('Invalid prediction ledger signature')
    for records in (predictions['rows'], candidates):
        if [(r['id'], r['domain'], r['group_id']) for r in records] != [
                (r['id'], r['domain'], r['group_id']) for r in rows]:
            raise ValueError('Frozen ledger does not match requested rows in order')
    return predictions['rows'], candidates


MBR_PAIRS = (('E1', 'E0'), ('E2', 'E1'), ('E3', 'E2'), ('E4', 'E3'), ('E5', 'E4'),
             ('E5', 'E2'), ('E5', 'A-seg'), ('E5', 'E1'), ('A-seg-DG', 'A-seg'),
             ('E6', 'E5'), ('E7', 'logit_45'), ('E5', 'E0'), ('E5', 'E7'))


def mbr_mean(values):
    return mean(values) if values else None


def paired_mbr(rows, arm, baseline):
    values, zero = [], []
    for row in rows:
        a, b = (row['metrics'][name]['rougeL'] for name in (arm, baseline))
        zero.append((a or 0.) - (b or 0.))
        if a is not None and b is not None:
            values.append(a - b)
    return dict(n=len(values), total=len(rows), mean=mbr_mean(values), zero_failure_mean=mbr_mean(zero),
                wins=sum(x > 1e-8 for x in values), ties=sum(abs(x) <= 1e-8 for x in values),
                losses=sum(x < -1e-8 for x in values))


def mbr_score(args, manifest, rows):
    from rouge_score.rouge_scorer import RougeScorer
    from src.routing.mbr_fusion import ARMS, sections, repetition_cut

    run = read_json(args.work / 'Run.json')
    context = run['context']
    if (context['split'] != args.split or context['binding']['manifest_sha256'] != digest(manifest) or
            context['manifest_file_sha256'] != file_digest(args.manifest)):
        raise ValueError('Scoring manifest or split does not match frozen predictions')
    predictions, candidates = verify_mbr_outputs(args.work, run, rows)
    refs = load_references(args.references, rows)
    scorer = RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    quality = quality_scorer()
    per_row = []
    for prediction, sample in zip(predictions, candidates, strict=True):
        ref = refs[prediction['id']]
        metrics = {}
        outputs = prediction['outputs']
        if set(outputs) != set(ARMS):
            raise ValueError(f'Incomplete arm set: {sample["id"]}')
        for arm, output in outputs.items():
            valid = output['stop_reason'] != 'failed'
            text = output['text']
            metrics[arm] = {key: value.fmeasure if valid else None for key, value in scorer.score(ref, text).items()}
            metrics[arm].update(format_failure=sections(text) is None, stop_reason=output['stop_reason'],
                                repeat_tail_visible=repetition_cut(text, finished=True) is not None,
                                differs_from_E1=text != outputs['E1']['text'], differs_from_E2=text != outputs['E2']['text'])
        pools = {}
        for pool, groups in sample['pools'].items():
            values = {group[0]: quality(ref, sample['slots'][group[0]]['text']) for group in groups
                      if sample['slots'][group[0]].get('log_probs')}
            best = max(values.values(), default=None)
            selected = {arm: best - metrics[arm]['rougeL'] for arm in (
                ('E2', 'E3', 'A-seg', 'A-seg-DG') if pool == 'A' else ('E4', 'E5', 'E6'))
                        if best is not None and metrics[arm]['rougeL'] is not None}
            pools[pool] = dict(valid_unique=len(values), unique=len(groups), scores=values, oracle=best, gap=selected)
        per_row.append(dict(id=sample['id'], group_id=sample['group_id'], domain=sample['domain'],
                            metrics=metrics, pool_diagnostics=pools, failure=sample.get('error')))
    summaries = {}
    for scope in (*DOMAINS, 'General'):
        subset = [row for row in per_row if scope in ('General', row['domain'])]
        if not subset:
            continue
        arms = {}
        for arm in ARMS:
            values = [row['metrics'][arm] for row in subset]
            groups = defaultdict(list)
            for row in subset:
                value = row['metrics'][arm]['rougeL']
                if value is not None:
                    groups[row['group_id']].append(value)
            arms[arm] = dict(
                n=len(subset), valid=sum(v['rougeL'] is not None for v in values),
                **{key: mbr_mean([v[key] for v in values if v[key] is not None]) for key in ('rouge1', 'rouge2', 'rougeL')},
                format_failures=sum(v['format_failure'] for v in values),
                visible_repeats=sum(v['repeat_tail_visible'] for v in values),
                stop_reasons=dict(Counter(v['stop_reason'] for v in values)),
                differs_from_E1=mean(v['differs_from_E1'] for v in values),
                differs_from_E2=mean(v['differs_from_E2'] for v in values),
                group_mean_rougeL=mbr_mean([mean(v) for v in groups.values()]), groups_scored=len(groups))
            if scope == 'General':
                domain_means = [summaries[d]['arms'][arm]['rougeL'] for d in DOMAINS if d in summaries]
                arms[arm]['domain_macro_rougeL'] = mbr_mean([v for v in domain_means if v is not None])
        pairs = {}
        for arm, baseline in MBR_PAIRS:
            key = f'{arm} minus {baseline}'
            pairs[key] = paired_mbr(subset, arm, baseline)
            if scope == 'General':
                pairs[key]['domain_macro_mean'] = mbr_mean([summaries[d]['pairs'][key]['mean']
                                                           for d in DOMAINS if d in summaries
                                                           and summaries[d]['pairs'][key]['mean'] is not None])
        summaries[scope] = dict(arms=arms, pairs=pairs, rows=len(subset))
    report = dict(signature=digest(context), reference_file_sha256=file_digest(args.references),
                  score_command=sys.argv, summaries=summaries, rows=per_row)
    write_json(args.work / 'Scores.json', report)
    lines = ['# B3-MBR-v1 diagnostic run', '', 'General pools the same Text, Image, and FlowChart rows.', '',
             '| Scope | Arm | Valid / total | ROUGE-1 | ROUGE-2 | ROUGE-L | Source-group ROUGE-L |', 
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    show = lambda value: f'{value:.4f}' if value is not None else '—'
    for scope, summary in summaries.items():
        for arm, data in summary['arms'].items():
            scores = ' | '.join(show(data[key]) for key in ('rouge1', 'rouge2', 'rougeL', 'group_mean_rougeL'))
            lines.append(f'| {scope} | {arm} | {data["valid"]}/{data["n"]} | {scores} |')
    lines += ['', '| Scope | Pair | Paired / total | Mean delta | Zero-failure delta | Wins / ties / losses |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for scope, summary in summaries.items():
        for key, pair in summary['pairs'].items():
            lines.append(f'| {scope} | {key} | {pair["n"]}/{pair["total"]} | {show(pair["mean"])} | '
                         f'{show(pair["zero_failure_mean"])} | {pair["wins"]}/{pair["ties"]}/{pair["losses"]} |')
    lines += ['', 'See Scores.json for stop counts, row scores, pool upper bounds, and the equal-domain macro.',
              'Pool upper bounds use references offline. The learned router and the paper Oracle were not run here.',
              'Formal evaluation requires independent source groups.']
    (args.work / 'Report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('Scored frozen predictions', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'predict', 'confirm', 'probe', 'score', 'ablate', 'score-ablation',
                                          'mbr-predict', 'mbr-score'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--references', type=Path)
    parser.add_argument('--development-run', type=Path)
    parser.add_argument('--development-manifest', type=Path)
    parser.add_argument('--native', action='store_true', help='Compare shared and expert-specific prompts with a protected definition')
    parser.add_argument('--method', action='append', choices=ABLATION_POLICIES, help='Ablation arm, repeatable')
    parser.add_argument('--split', choices=('validation', 'test'), default='test', help='Ablation prediction split')
    parser.add_argument('--base', type=Path)
    parser.add_argument('--adapters', type=Path)
    parser.add_argument('--helper-adapter', type=Path, help='Override General with a mixed-data adapter for ablation')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--precision', choices=('nf4', 'bf16', 'fp32'), default='nf4')
    parser.add_argument('--batch-size', type=positive_int, default=1)
    parser.add_argument('--max-prompt-tokens', type=positive_int, default=4096)
    parser.add_argument('--max-new-tokens', type=positive_int, default=450)
    args = parser.parse_args()
    if (args.stage in ('fit', 'probe', 'score', 'score-ablation', 'mbr-score')) != (args.references is not None):
        parser.error('--references is required for fit, probe, score, score-ablation, and mbr-score only')
    if args.method and args.stage != 'ablate':
        parser.error('--method is only valid for ablate')
    if args.helper_adapter and args.stage != 'ablate':
        parser.error('--helper-adapter is only valid for ablate')
    if args.stage in ('mbr-predict', 'mbr-score'):
        if args.native or args.development_run or args.development_manifest:
            parser.error('MBR uses the shared domain prompt and the supplied diagnostic manifest')
        manifest, splits = mbr_manifest(args.manifest)
        if args.split not in splits:
            parser.error('Requested split is absent from the MBR manifest')
        if args.stage == 'mbr-score':
            mbr_score(args, manifest, splits[args.split])
        else:
            if args.batch_size != 1 or args.base is None or args.adapters is None:
                parser.error('mbr-predict requires batch size 1 and explicit --base and --adapters')
            mbr_predict(args, manifest, splits, build_prompts(splits))
        return
    if args.stage == 'ablate' and args.method and ('hard' not in args.method or len(set(args.method)) != len(args.method)):
        parser.error('An explicit ablation must include hard and list each arm once')
    confirms = args.stage == 'confirm'
    if confirms and not (args.development_run and args.development_manifest):
        parser.error('confirm requires --development-run and --development-manifest')
    if args.stage == 'probe' and not args.development_run:
        parser.error('probe requires --development-run')
    required_splits = ('test',) if confirms or (
        args.stage == 'score' and 'confirmation' in read_json(args.work / 'Selection.json')
    ) else ('validation', 'test')
    if args.stage in ('ablate', 'score-ablation'):
        available_splits = {row['split'] for row in read_json(args.manifest)['rows']}
        required_splits = ('validation', 'test') if 'validation' in available_splits else ('test',)
        if args.stage == 'ablate' and args.split not in required_splits:
            parser.error('Requested split is absent from the ablation manifest')
    manifest, splits = load_manifest(args.manifest, required_splits=required_splits)
    if args.stage == 'score-ablation':
        score_ablation(args, manifest, splits)
        return
    if args.stage == 'score':
        score(args, manifest, splits['test'])
        return
    resolve_model_paths(args)
    prompts = build_prompts(splits)
    binding = make_binding(args, manifest, prompts)
    binding['implementation'][Path(__file__).name] = file_digest(Path(__file__))
    use_native = args.native or args.stage == 'probe'
    candidates = list(NATIVE_POLICIES if use_native else BASE_POLICIES)
    if args.stage == 'ablate':
        candidates = args.method or list(ABLATION_POLICIES)
        use_native = any(name.startswith('native_') for name in candidates)
        if args.helper_adapter and use_native:
            parser.error('A substituted helper is evaluated with a shared domain prompt')
        if args.batch_size != 1 and any(name.startswith('clause_') for name in candidates):
            parser.error('Short-clause decoding requires --batch-size 1')
        for source in ('clause_fusion.py', 'soft_router.py'):
            binding['implementation'][source] = file_digest(Path(__file__).resolve().parents[3] / 'src/routing' / source)
    if use_native:
        binding['expert_prompt_sha256'] = digest(general_prompts(manifest['rows']))
    context = {'binding': binding, 'runtime': environment(args), 'batch_size': args.batch_size, 'candidates': candidates}
    selection = None
    if args.stage == 'predict':
        selection = read_json(args.work / 'Selection.json')
        if selection['context'] != context:
            raise ValueError('Test manifest, weights, decoding settings, or runtime differ from validation')
    if confirms:
        selection = confirmed_selection(args, splits['test'], context)
        write_json(args.work / 'Selection.json', selection)
        print(json.dumps(selection['by_domain'], indent=2), flush=True)
    if args.stage == 'ablate':
        domains = {row['domain'] for row in splits[args.split]}
        decoder = load_decoder(args, (*sorted(domains), 'general'))
    else:
        decoder = load_decoder(args)
    if args.stage == 'fit':
        fit(args, splits['validation'], prompts, context, decoder)
    elif args.stage == 'probe':
        probe(args, splits['test'], prompts, context, decoder)
    elif args.stage == 'ablate':
        ablate(args, splits[args.split], prompts, context, decoder)
    else:
        predict(args, splits['test'], prompts, context, decoder, selection)


if __name__ == '__main__':
    main()
