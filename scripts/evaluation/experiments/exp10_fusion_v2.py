"""Execute the frozen B3-Fusion-v2 diagnostic and its sealed scoring stage."""

import argparse
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from rouge_score.rouge_scorer import RougeScorer
from rouge_score.tokenizers import DefaultTokenizer

from exp10_anchored_fusion import mbr_manifest, verify_mbr_outputs
from exp10_fusion_probe import COHORTS as P0_COHORTS, UNIFIED_SHA, tokenize
from exp10_weighted_output import (
    EXPERTS, ROOT, build_prompts, digest, environment, file_digest, load_decoder, load_references,
    model_assets, quality_scorer, read_json, write_json,
)
from src.routing.learned_router import IDX_TO_EXPERT, HiddenStateExtractor, RouterMLP
from src.routing.mbr_fusion import evidence, evidence_selection, repetition_cut, risk_ranking, sections, unique_slots
from src.routing.mbr_fusion_v2 import FUSION_POOL, LOCAL_POOL, OLD_POOL, WEIGHT, LocalDecoder, normalized_ranking


COHORTS = {**{
    'History' + domain: (f'Rank64Pilot/{domain}', 'test', 'References.json')
    for domain in ('Text', 'Image', 'FlowChart')}, **P0_COHORTS}
ROUTER_SHA = '2f41720c7a2e34748a1984739914bf8d61e56200a77a03f3f4514998a1dbabf1'
A_ARMS = ('E0', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E7-local', 'E8', 'E9', 'E10',
          'E11', 'E12', 'E12-logit', 'E8-MAP', 'E8-no-density', 'E8-Base', 'E8-Unified')
B_ARMS = ('Top1', 'Equal', 'Routed', 'E7', 'E7-local', 'E8', 'E8-MAP', 'E10', 'E8-routed-review')
METRICS = ('rouge1', 'rouge2', 'rougeL')


def input_sets(weighted, *, include_history):
    names = COHORTS if include_history else P0_COHORTS
    for name in names:
        folder, split, _ = COHORTS[name]
        path = weighted / folder / 'Manifest.json'
        manifest, splits = mbr_manifest(path)
        prompts = build_prompts(splits)
        rows = splits[split]
        yield name, path, manifest, split, rows, prompts


def cached_v1(weighted, name, manifest_path, manifest, split, rows, prompts, assets, runtime):
    source = weighted / 'MBR/v1' / name / 'Run01'
    run = read_json(source / 'Run.json')
    context, binding = run['context'], run['context']['binding']
    limit = 320 if name.startswith('History') else 450
    checks = (binding['assets'] == assets, binding['prompt_sha256'] == digest(prompts),
              binding['manifest_sha256'] == digest(manifest),
              context['manifest_file_sha256'] == file_digest(manifest_path), context['split'] == split,
              binding['precision'] == 'nf4', binding['max_prompt_tokens'] == 4096,
              binding['max_new_tokens'] == limit, context['batch_size'] == 1, context['seed'] == 1205,
              all(context['runtime'][key] == runtime[key] for key in ('packages', 'device', 'cuda')),
              binding['implementation']['mbr_fusion.py'] == file_digest(ROOT / 'src/routing/mbr_fusion.py'),
              binding['implementation']['clause_fusion.py'] == file_digest(ROOT / 'src/routing/clause_fusion.py'),
              binding['implementation']['weighted_output.py'] == file_digest(ROOT / 'src/routing/weighted_output.py'),
              binding['implementation']['soft_router.py'] == file_digest(ROOT / 'src/routing/soft_router.py'),
              binding['implementation']['exp10_weighted_output.py'] == file_digest(Path(__file__).with_name(
                  'exp10_weighted_output.py')))
    if not all(checks):
        raise ValueError(f'V1 cache does not match the frozen comparison: {name}, checks={checks}')
    predictions, candidates = verify_mbr_outputs(source, run, rows)
    return source, run, predictions, candidates


def p0_content(weighted, name, index, row, old, ledger):
    if ledger is None:
        return {}
    relative = f'{name}/{index:02d}.json'
    path = weighted / 'MBR/P0/Run01' / relative
    if file_digest(path) != ledger['outputs'][relative]:
        raise ValueError(f'P0 trace mismatch: {relative}')
    trace = read_json(path)
    if (trace['signature'] != digest(ledger['binding']) or any(
            trace[key] != row[key] for key in ('id', 'domain', 'group_id'))):
        raise ValueError(f'P0 trace identity mismatch: {relative}')
    result = {}
    for name, key in trace['slots'].items():
        mask = trace['tokens'][key]['content']
        values = trace['traces']['original']['D'][key]
        if any(mask):
            result[(row['domain'], old['slots'][name]['text'])] = mean(x for x, keep in zip(values, mask, strict=True)
                                                                     if keep)
    return result


def read_shard(path, signature, row):
    envelope = read_json(path)
    sample = envelope['sample']
    if (envelope['binding'] != signature or envelope['sha256'] != digest(sample)
            or any(sample[key] != row[key] for key in ('id', 'domain', 'group_id'))):
        raise ValueError(f'Shard identity or digest mismatch: {path}')
    return sample


def save_shard(path, signature, sample):
    write_json(path, dict(binding=signature, sha256=digest(sample), sample=sample))


def load_router(path, decoder):
    if file_digest(path) != ROUTER_SHA:
        raise ValueError('Router checkpoint SHA-256 differs from the frozen plan')
    # The digest above identifies the local archived checkpoint with NumPy calibration offsets.
    data = torch.load(path, map_location='cpu', weights_only=False)
    if tuple(IDX_TO_EXPERT.values()) != EXPERTS or data['input_dim'] != decoder.model.config.hidden_size:
        raise ValueError('Checkpoint feature size or expert mapping disagrees with historical Exp10')
    router = RouterMLP(input_dim=data['input_dim'], hidden1=data['hidden1'], hidden2=data['hidden2'])
    if not router.load(path) or tuple(router.calibration_offsets.shape) != (len(EXPERTS),):
        raise ValueError('Unable to load the archived router and its four calibration offsets')
    if not all(map(math.isfinite, router.calibration_offsets)):
        raise ValueError('Invalid router calibration offsets')
    return router, dict(experts=list(EXPERTS), input_dim=data['input_dim'], hidden1=data['hidden1'],
                        hidden2=data['hidden2'], calibration=router.calibration_offsets.tolist())


def route_input(router, decoder, row):
    import numpy as np

    start = perf_counter()
    tokenizer = decoder.tokenizer
    raw_length = len(tokenizer.encode(row['input'], add_special_tokens=True))
    if raw_length > decoder.model.config.max_position_embeddings:
        raise ValueError(f'Full router input exceeds model context ({raw_length} tokens)')
    extractor = HiddenStateExtractor(decoder.model, tokenizer, max_length=None)
    with decoder.model.disable_adapter():
        features = extractor.extract([row['input']], batch_size=1)
    if not np.isfinite(features).all() or not np.any(features):
        raise ValueError('Historical router returned invalid or all-zero features')
    probabilities = list(map(float, router.predict_proba(features)[0]))
    if not all(map(math.isfinite, probabilities)) or abs(sum(probabilities) - 1) > 1e-5:
        raise ValueError('Historical router returned invalid probabilities')
    ordered = sorted(range(len(EXPERTS)), key=lambda i: (-probabilities[i], i))
    first, second = ordered[:2]
    return dict(top1=EXPERTS[first], top2=EXPERTS[second], probabilities=dict(zip(EXPERTS, probabilities, strict=True)),
                domain_match=EXPERTS[first] == row['domain'], gap=probabilities[first] - probabilities[second],
                beta=probabilities[second] / (probabilities[first] + probabilities[second]),
                seconds=perf_counter() - start, input_tokens=raw_length, forward_calls=1,
                forward_tokens=raw_length, truncated=False)


def place_adapters(decoder, required):
    """Keep only the adapters used by the current route on the GPU."""
    start = perf_counter()
    moved = Counter()
    for module in decoder.model.modules():
        if not hasattr(module, 'lora_A') or not hasattr(module, 'lora_B'):
            continue
        for factors in (module.lora_A, module.lora_B):
            for name, factor in factors.items():
                device = decoder.device if name in required else torch.device('cpu')
                if factor.weight.device != device:
                    factor.to(device=device)
                    moved[str(device)] += factor.weight.numel() * factor.weight.element_size()
    torch.cuda.synchronize(decoder.device)
    if moved:
        torch.cuda.empty_cache()
    return dict(phase='adapter_placement', elapsed=perf_counter() - start, bytes_moved=dict(moved))


def scores_for(engine, slots, names, expert, cache, failures):
    out = {}
    for name in names:
        value = slots[name]
        key = expert, value['text']
        if key not in cache:
            try:
                cache[key] = engine.content_score(value, expert, tokenize)[0]
            except ValueError as exc:
                cache[key] = None
                failures[f'{expert}/{name}'] = str(exc)
        if cache[key] is not None:
            out[name] = cache[key]
    return out


def add_full_generation(engine, experts, weight=0, *, mask=False):
    result, _, _ = engine.generate(experts, weight, mask=mask)
    engine.work.append(dict(phase='generation', label=f'full_{weight}', experts=experts,
                            elapsed=result['seconds'], forward_calls=result['forward_calls'],
                            forward_tokens=result['forward_tokens']))
    return result


def arm_output(slots, name):
    if name is None:
        return dict(text='', stop_reason='failed', slot=None)
    value = slots[name]
    return {key: value[key] for key in ('text', 'raw_token_ids', 'stop_reason', 'clip_char') if key in value} | {'slot': name}


def decision(arms, label, slots, ranking, key='choice'):
    arms[label] = arm_output(slots, ranking[key])


def run_local(engine, original, helpers):
    pools, attempts, scan = {}, {}, {}
    domain = engine.domain
    for auxiliary in helpers:
        need = {domain, auxiliary} - {'base'}
        engine.work.append(place_adapters(engine.decoder, need))
        print(f'  scan {domain}/{auxiliary}', flush=True)
        scans, unresolved = engine.scan(original, (auxiliary,))
        if unresolved:
            raise ValueError(f'{unresolved} scan positions still disagree after exact replay')
        for helper, positions in scans.items():
            if helper in pools:
                continue
            print(f'  explore {domain}/{helper} counts {[len(p) for p in positions.values()]}', flush=True)
            prefix = 'L' if helper == 'local' else 'F'
            slots, entries = engine.local_pool_slots(original, positions, None if helper == 'local' else helper)
            pools[helper] = dict(zip((prefix + '1', prefix + '2'), slots, strict=True))
            attempts[helper] = entries
            scan[helper] = {section: len(choices) for section, choices in positions.items()}
        engine.prefixes.pop(auxiliary, None)
    engine.work.append(place_adapters(engine.decoder, {domain, helpers[0]} - {'base'}))
    return pools, attempts, scan


def known(row, engine, previous, old, h_scores, history, rouge, stemmer):
    d, g = engine.domain, 'general'
    arms, rankings, traces, failures = {}, {}, {}, {}
    if history:
        hard = engine.decoder.generate([engine.prompt], [[(d, 1.)]], 1)[0]
        if hard.token_ids != previous['outputs']['E0']['raw_token_ids'] or hard.text != previous['outputs']['E0']['text']:
            raise ValueError(f'History hard-route reproduction failed: {row["id"]}')
    arms['E0'] = previous['outputs']['E0']
    legacy = {k: old['slots'][k] for k in (*OLD_POOL, 'P1', 'P2')}
    if history:
        regenerated = engine.legacy_domain_slots()
        if regenerated['D0']['raw_token_ids'] != legacy['D0']['raw_token_ids']:
            raise ValueError('History public-stop D0 does not reproduce the sealed v1 trajectory')
        legacy.update(regenerated)
    helpers = (g,) if history else (g, 'base', 'unified')
    pools, attempts, scan = run_local(engine, legacy['D0'], helpers)
    shared = legacy | pools['local']
    slots = shared | pools[g]
    print('  score main candidates', flush=True)
    scored = scores_for(engine, slots, slots, d, h_scores, failures)
    rankings['E8'] = normalized_ranking(slots, FUSION_POOL, rouge, scores=scored)
    decision(arms, 'E8', slots, rankings['E8'])
    exposures = {'legacy': legacy, 'new': slots}
    if history:
        return dict(arms=arms, rankings=rankings, attempts=attempts, scan=scan, slots=exposures,
                    work=engine.work, scoring_errors=failures, legacy_history_e0_equal=True), (pools, attempts, scan)

    for label, old_arm in {'E1': 'E1', 'E2': 'E2', 'E4': 'E5', 'E11': 'General-only',
                           'E12': 'E7', 'E12-logit': 'logit_45'}.items():
        arms[label] = previous['outputs'][old_arm]
    print('  generate full 60:40 control', flush=True)
    arms['E3'] = add_full_generation(engine, [d, g], WEIGHT, mask=True)
    rankings['E5'] = normalized_ranking(slots, ('D0', 'D1', 'P1', 'P2'), rouge, scores=scored)
    decision(arms, 'E5', slots, rankings['E5'])
    legacy_scores = {value['text']: value.get('log_probs') for value in legacy.values() if value.get('log_probs')}
    print('  score legacy selection and auxiliary controls', flush=True)
    rerank_slots = {name: dict(slots[name]) for name in FUSION_POOL}
    for group in unique_slots(rerank_slots, FUSION_POOL):
        name = group[0]
        candidate = rerank_slots[name]
        if candidate['text'] in legacy_scores:
            candidate['log_probs'] = legacy_scores[candidate['text']]
        else:
            engine.sync()
            started = perf_counter()
            engine.evaluate(candidate)
            if candidate.get('scoring'):
                engine.work.append(dict(phase='scoring', label='legacy_E6',
                                        elapsed=perf_counter() - started, **candidate['scoring']))
    ranked = risk_ranking(rerank_slots, unique_slots(rerank_slots, FUSION_POOL), rouge, helper=.35, segmented=True)
    rankings['E6'] = ranked
    arms['E6'] = arm_output(slots, next(iter(ranked['ranking']), None))
    for label, pool in (('E7', OLD_POOL), ('E7-local', LOCAL_POOL), ('E8-no-density', FUSION_POOL),
                        ('E10', FUSION_POOL)):
        rankings[label] = normalized_ranking(slots, pool, rouge, scores=scored,
                                             density=0 if label == 'E8-no-density' else 6,
                                             allowed={'D0', 'D1'} if label == 'E10' else None)
        decision(arms, label, slots, rankings[label])
    decision(arms, 'E8-MAP', slots, rankings['E8'], key='map')
    traces = {name: evidence(row, slots[name]['text'], stemmer) for name in rankings['E8']['ranking']}
    selected, all_filtered = evidence_selection(rankings['E8']['ranking'], traces)
    arms['E9'] = arm_output(slots, selected)
    for label, helper in (('E8-Base', 'base'), ('E8-Unified', 'unified')):
        alternate = shared | pools[helper]
        exposures[helper] = alternate
        values = scores_for(engine, alternate, FUSION_POOL, d, h_scores, failures)
        rankings[label] = normalized_ranking(alternate, FUSION_POOL, rouge, scores=values)
        decision(arms, label, alternate, rankings[label])
    reuse = {k: f'v1/{v}' for k, v in {'E0': 'E0', 'E1': 'E1', 'E2': 'E2', 'E4': 'E5',
                                      'E11': 'General-only', 'E12': 'E7', 'E12-logit': 'logit_45'}.items()}
    return dict(arms=arms, slots=exposures, rankings=rankings, attempts=attempts, scan=scan,
                evidence=traces, all_filtered=all_filtered, work=engine.work,
                content_scores={name: scored[name] for name in scored}, scoring_errors=failures,
                reused=reuse, legacy_work=dict(controls=old['controls'], shared_prefill=old['shared_prefill'])), (
                pools, attempts, scan)


def learned(engine, routing, old, known_pair, cache, rouge):
    d, h, beta = routing['top1'], routing['top2'], routing['beta']
    legacy = {k: old['slots'][k] for k in OLD_POOL} if d == old['domain'] else engine.legacy_domain_slots()
    reused = []
    if d == old['domain'] and h == 'general':
        all_pools, all_attempts, all_scan = known_pair
        pools = {key: all_pools[key] for key in ('local', h)}
        attempts = {key: all_attempts[key] for key in pools}
        scan = {key: all_scan[key] for key in pools}
        reused.extend(('domain_candidates', 'local_candidates', 'fusion_candidates'))
    else:
        pools, attempts, scan = run_local(engine, legacy['D0'], (h,))
    slots = legacy | pools['local'] | pools[h]
    arms, rankings, failures = {}, {}, {}
    scores = scores_for(engine, slots, slots, d, cache, failures)
    helper = scores_for(engine, slots, FUSION_POOL, h, cache, failures)
    extra = {key: (1 - beta) * scores[key] + beta * helper[key] for key in helper if key in scores}
    for label, pool, values in (
            ('E7', OLD_POOL, scores), ('E7-local', LOCAL_POOL, scores), ('E8', FUSION_POOL, scores),
            ('E10', FUSION_POOL, scores), ('E8-routed-review', FUSION_POOL, extra)):
        rankings[label] = normalized_ranking(slots, pool, rouge, scores=values,
                                             allowed={'D0', 'D1'} if label == 'E10' else None)
        decision(arms, label, slots, rankings[label])
    decision(arms, 'E8-MAP', slots, rankings['E8'], key='map')
    arms['Top1'] = arm_output(slots, 'D0')
    print('  generate learned-router full mixing controls', flush=True)
    arms['Equal'] = add_full_generation(engine, [d, h], .5)
    arms['Routed'] = add_full_generation(engine, [d, h], beta)
    return dict(arms=arms, slots={'new': slots}, rankings=rankings, attempts=attempts, scan=scan,
                work=engine.work, reused=reused, content_scores=scores, helper_content_scores=helper,
                scoring_errors=failures, routing=routing)


def set_identity(name, manifest_path, rows, old_run, old_path):
    return dict(cohort=name, manifest_sha256=file_digest(manifest_path),
                ids=[(row['id'], row['group_id']) for row in rows], v1_run_sha256=file_digest(old_path / 'Run.json'),
                v1_output_sha256=old_run['output_sha256'])


@torch.inference_mode()
def predict(args):
    m = args.maintenance.resolve()
    weighted = m / 'outputs/RevisionPrep/WeightedOutput'
    root = weighted / 'MBR/v2'
    args.base = m / 'base_models/qwen3-8B/Qwen/Qwen3-8B'
    args.adapters = m / 'checkpoints/archive_variants/Req2InstTemp/lora_moe'
    unified = m / 'checkpoints/lora_single/unified_expert'
    router_path = m / 'checkpoints/exp10_learned_router/router_mlp_best.pt'
    args.device, args.precision, args.max_new_tokens = 'cuda', 'nf4', 450
    args.max_prompt_tokens = read_json(args.base / 'config.json')['max_position_embeddings'] - args.max_new_tokens
    torch.manual_seed(1205)
    assets, runtime = model_assets(args), environment(args)
    unified_assets = {filename: file_digest(unified / filename)
                      for filename in ('adapter_config.json', 'adapter_model.safetensors')}
    if unified_assets['adapter_model.safetensors'] != UNIFIED_SHA:
        raise ValueError('Unified weights do not match P0')
    for path in (*(args.adapters / f'{e}_expert' for e in EXPERTS), unified):
        if read_json(path / 'adapter_config.json')['r'] != 64:
            raise ValueError(f'Expected rank 64: {path}')
    p0_path = weighted / 'MBR/P0/Run01/Run.json'
    p0 = read_json(p0_path)
    if not p0['frozen'] or p0['binding']['assets'] != assets or p0['binding']['unified'] != unified_assets:
        raise ValueError('P0 cache does not match the frozen assets')
    implementation_paths = [Path(__file__).resolve(), *(ROOT / 'src/routing' / name for name in
                            ('mbr_fusion_v2.py', 'mbr_fusion.py', 'clause_fusion.py', 'learned_router.py',
                             'weighted_output.py', 'soft_router.py')),
                            *(Path(__file__).with_name(name).resolve() for name in
                              ('exp10_anchored_fusion.py', 'exp10_weighted_output.py', 'exp10_fusion_probe.py')),
                            *sorted((ROOT / 'models/prompt_templates').glob('*.py'))]
    binding = dict(implementation={str(path.relative_to(ROOT)): file_digest(path) for path in implementation_paths},
                   spec=digest((ROOT.parent / 'JSS-Revision-Batches.md').read_text(encoding='utf8')
                               .split('#### B3-Fusion-v2\n', 1)[1].split('\n### B4 ', 1)[0]),
                   assets=assets, unified=unified_assets, runtime=runtime, p0_sha256=file_digest(p0_path),
                   router_sha256=file_digest(router_path) if router_path.exists() else None,
                   seed=1205, batch_size=1, max_prompt_tokens=args.max_prompt_tokens, precision='nf4',
                   router_input='full', router_max_length=None,
                   deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                   tf32=torch.backends.cuda.matmul.allow_tf32, python=sys.version, platform=platform.platform())
    if args.verified_history_run:
        prior = {}
        for name in ('HistoryText', 'HistoryImage', 'HistoryFlowChart'):
            source = root / name / args.verified_history_run
            ledger_path = source / 'Run.json'
            verified = read_json(ledger_path)
            if (not verified['frozen'] or len(verified['outputs']) != 1
                    or verified['binding']['assets'] != assets or verified['binding']['spec'] != binding['spec']):
                raise ValueError(f'Incompatible archived history run: {source}')
            file, expected = next(iter(verified['outputs'].items()))
            if file_digest(source / file) != expected or not read_json(source / file)['sample']['A'].get(
                    'legacy_history_e0_equal'):
                raise ValueError(f'Unverified history result: {source}')
            prior[name] = dict(run=args.verified_history_run, sha256=file_digest(ledger_path))
        binding['reused_history'] = prior
    started = perf_counter()
    decoder = load_decoder(args)
    decoder.model.load_adapter(unified, adapter_name='unified', local_files_only=True)
    decoder.model.eval()
    device = decoder.device
    torch.cuda.synchronize(device)
    load_time = perf_counter() - started
    try:
        router, model_metadata = load_router(router_path, decoder)
        router_error = None
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        router, model_metadata, router_error = None, None, str(exc)
        print('Historical router unavailable:', router_error, flush=True)
    scorer = quality_scorer()
    stemmer = DefaultTokenizer(use_stemmer=True).tokenize
    for name, manifest_path, manifest, split, rows, prompts in input_sets(weighted, include_history=True):
        history = name.startswith('History')
        if history and args.verified_history_run:
            print(f'{name} verified from {args.verified_history_run}', flush=True)
            continue
        decoder.max_new_tokens = 320 if history else 450
        if len(rows) != (1 if history else 9 if name == 'Development' else 12):
            raise ValueError(f'Unexpected row count: {name}')
        old_path, old_run, previous, cached = cached_v1(weighted, name, manifest_path, manifest, split,
                                                        rows, prompts, assets, runtime)
        if not history and p0['binding']['sources'][name] != file_digest(old_path / 'Run.json'):
            raise ValueError('P0 trace source does not match the v1 candidate inputs')
        encoded = {row['id']: decoder._encode([prompts[row['id']]]).input_ids[0].tolist() for row in rows}
        if digest(encoded) != old_run['wrapped_prompts_sha256']:
            raise ValueError(f'Encoded prompt identity differs: {name}')
        work = root / name / args.run
        run_path = work / 'Run.json'
        keys = [(row['id'], row['group_id']) for row in rows]
        cohort_binding = set_identity(name, manifest_path, rows, old_run, old_path)
        cohort_binding.update(prompt_sha256=digest(encoded), max_new_tokens=decoder.max_new_tokens)
        signature = digest([binding, cohort_binding])
        run = read_json(run_path) if run_path.exists() else dict(
            binding=binding, cohort_binding=cohort_binding, signature=signature, command=sys.argv,
            router=model_metadata, router_error=router_error, load_seconds=load_time, frozen=False)
        if run['signature'] != signature or digest([run['binding'], run['cohort_binding']]) != signature:
            raise ValueError(f'Existing run has a different binding: {run_path}')
        if run['frozen']:
            if len(run['outputs']) != len(keys) or any(file_digest(work / path) != sha
                                                       for path, sha in run['outputs'].items()):
                raise ValueError(f'Sealed cohort does not match output hashes: {name}')
            print(f'{name} sealed, verified', flush=True)
            continue
        write_json(run_path, run)
        outputs = {}
        for index, (row, old_prediction, old_slots) in enumerate(zip(rows, previous, cached, strict=True), 1):
            relative = f'Shards/{index:02d}.json'
            path = work / relative
            if path.exists():
                read_shard(path, signature, row)
            else:
                print(f'{name} {index}/{len(rows)} {row["id"][:10]} {row["domain"]} A started', flush=True)
                started = perf_counter()
                torch.cuda.reset_peak_memory_stats(device)
                engine = LocalDecoder(decoder, prompts[row['id']], row['domain'])
                cache = p0_content(weighted, name, index, row, old_slots, None if history else p0)
                partial = work / 'Partial' / f'{index:02d}.json'
                if partial.is_file():
                    material = read_shard(partial, signature, row)
                    known_result, generated = material['A'], material['generated']
                    cache.update({(expert, value): score for expert, value, score in material['score_cache']})
                else:
                    engine.work.append(place_adapters(decoder, {row['domain'], 'general'}))
                    known_result, generated = known(row, engine, old_prediction, old_slots, cache, history, scorer, stemmer)
                    known_result['gpu_peak_allocated'] = torch.cuda.max_memory_allocated(device)
                    known_result['elapsed_seconds'] = perf_counter() - started
                    if not history:
                        save_shard(partial, signature, {key: row[key] for key in ('id', 'domain', 'group_id')} |
                                   dict(A=known_result, generated=generated,
                                        score_cache=[(expert, value, score) for (expert, value), score in cache.items()]))
                engine.prefixes.clear()
                result = {key: row[key] for key in ('id', 'domain', 'group_id')}
                result.update(A=known_result, input_sha256=digest(row['input']))
                if not history:
                    print(f'{name} {index}/{len(rows)} B started', flush=True)
                    stage = perf_counter()
                    torch.cuda.reset_peak_memory_stats(device)
                    if router is None:
                        result['B'] = dict(error=router_error, arms={})
                    else:
                        try:
                            routing = route_input(router, decoder, row)
                            engine = LocalDecoder(decoder, prompts[row['id']], routing['top1'])
                            engine.work.append(place_adapters(decoder, {routing['top1'], routing['top2']}))
                            result['B'] = learned(engine, routing, old_slots, generated, cache, scorer)
                        except (ValueError, RuntimeError) as exc:
                            result['B'] = dict(error=str(exc), arms={})
                            print(f'{name} {index} B failed: {exc}', flush=True)
                    engine.prefixes.clear()
                    result['B']['gpu_peak_allocated'] = torch.cuda.max_memory_allocated(device)
                    result['B']['elapsed_seconds'] = perf_counter() - stage
                save_shard(path, signature, result)
                print(f'{name} {index}/{len(rows)} saved, {perf_counter()-started:.1f}s', flush=True)
            outputs[relative] = file_digest(path)
        write_json(run_path, dict(run, outputs=outputs, frozen=True))
        print(f'{name} frozen ({len(outputs)} rows)', flush=True)


def report_metrics(scorer, reference, output):
    value = output.get('text', '')
    reason = output.get('stop_reason', 'failed')
    return {k: q.fmeasure for k, q in scorer.score(reference, value).items()} | dict(
        format_failure=sections(value) is None, truncated=reason == 'max_new_tokens',
        repeated=reason == 'repeated_tail' or repetition_cut(value, finished=True) is not None,
        failed=reason == 'failed', source=output.get('slot'))


def compare(rows, arm, baseline):
    diffs = [row['metrics'][arm]['rougeL'] - row['metrics'][baseline]['rougeL'] for row in rows]
    per_group = {}
    for row, value in zip(rows, diffs, strict=True):
        per_group.setdefault(row['group_id'], []).append(value)
    return dict(delta=mean(diffs), wins=sum(x > 1e-8 for x in diffs),
                ties=sum(abs(x) <= 1e-8 for x in diffs), losses=sum(x < -1e-8 for x in diffs),
                leave_one_out={row['id']: (sum(diffs) - delta) / (len(rows) - 1)
                               for row, delta in zip(rows, diffs, strict=True)} if len(rows) > 1 else {},
                without_largest_positive=(sum(diffs) - max(diffs)) / (len(rows) - 1)
                if len(rows) > 1 and max(diffs) > 0 else None,
                source_group_mean={key: mean(values) for key, values in per_group.items()})


def summarize(rows, arms, baselines):
    results = {}
    for name, batch in [('General', rows), *((domain, [r for r in rows if r['domain'] == domain])
                                              for domain in ('text', 'image', 'uml'))]:
        results[name] = {'n': len(batch), 'source_groups': len({r['group_id'] for r in batch}), 'arms': {
            arm: {metric: mean(row['metrics'][arm][metric] for row in batch) for metric in METRICS} |
            {metric: sum(row['metrics'][arm][metric] for row in batch)
             for metric in ('format_failure', 'truncated', 'repeated', 'failed')} |
            dict(sources=Counter(row['metrics'][arm]['source'] or 'unspecified' for row in batch))
            for arm in arms}, 'paired': {base: compare(batch, 'E8', base) for base in baselines}}
    return results


def score(args):
    weighted = args.maintenance.resolve() / 'outputs/RevisionPrep/WeightedOutput'
    root = weighted / 'MBR/v2'
    scorer = RougeScorer(list(METRICS), use_stemmer=True)
    cohorts = list(input_sets(weighted, include_history=False))
    verified = {}
    for name, manifest_path, _, _, rows, _ in cohorts:
        work = root / name / args.run
        run = read_json(work / 'Run.json')
        expected = [f'Shards/{i:02d}.json' for i in range(1, len(rows) + 1)]
        if (not run['frozen'] or set(run['outputs']) != set(expected)
                or run['cohort_binding']['manifest_sha256'] != file_digest(manifest_path)
                or run['signature'] != digest([run['binding'], run['cohort_binding']])):
            raise ValueError(f'Incomplete or mismatched sealed predictions: {name}')
        if any(file_digest(work / filename) != run['outputs'][filename] for filename in expected):
            raise ValueError(f'Sealed predictions were altered: {name}')
        verified[name] = [read_shard(work / filename, run['signature'], row)
                          for filename, row in zip(expected, rows, strict=True)]
        if any(s['input_sha256'] != digest(row['input']) for s, row in zip(verified[name], rows, strict=True)):
            raise ValueError('Prediction input identity mismatch')
    reports = {}
    for name, _, _, _, rows, _ in cohorts:
        folder, _, filename = COHORTS[name]
        reference_path = weighted / folder / filename
        references = load_references(reference_path, rows)
        comparison = {'references_sha256': file_digest(reference_path)}
        for route_name, arms, baselines in (('A', A_ARMS, ('E1', 'E2', 'E7', 'E7-local')),
                                            ('B', B_ARMS, ('Top1', 'E7', 'E7-local'))):
            results = []
            for sample in verified[name]:
                result = sample[route_name]
                if not result.get('error') and set(result['arms']) != set(arms):
                    raise ValueError(f'Arm ledger incomplete: {name}, {route_name}, {sample["id"]}')
                reference = references[sample['id']]
                metrics = {arm: report_metrics(scorer, reference, result['arms'].get(arm, {})) for arm in arms}
                oracle = {pool: max(scorer.score(reference, value['text'])['rougeL'].fmeasure
                                    for value in slots.values()) for pool, slots in result.get('slots', {}).items()}
                results.append({k: sample[k] for k in ('id', 'domain', 'group_id')} | dict(
                    metrics=metrics, oracle=oracle, routing=result.get('routing'), error=result.get('error'),
                    scan=result.get('scan'), work=result.get('work'), reused=result.get('reused'),
                    elapsed_seconds=result.get('elapsed_seconds'), gpu_peak_allocated=result.get('gpu_peak_allocated')))
            summary = summarize(results, arms, baselines)
            comparison[route_name] = dict(summary=summary, rows=results)
            print(name, route_name, {arm: round(data['rougeL'], 5)
                                    for arm, data in summary['General']['arms'].items()}, flush=True)
        write_json(root / name / args.run / 'Scores.json', comparison)
        reports[name] = comparison
    destination = root if args.run == 'Run04' else root / 'Comparisons' / args.run
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / 'Comparison.json', dict(run=args.run, command=sys.argv, results=reports))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'score'))
    parser.add_argument('--maintenance', type=Path, required=True)
    parser.add_argument('--run', default='Run01')
    parser.add_argument('--verified-history-run')
    args = parser.parse_args()
    if not args.run.startswith('Run') or not args.run[3:].isdigit():
        parser.error('--run must have the form Run01')
    if args.verified_history_run and (not args.verified_history_run.startswith('Run')
                                      or not args.verified_history_run[3:].isdigit()):
        parser.error('--verified-history-run must have the form Run01')
    (predict if args.stage == 'predict' else score)(args)


if __name__ == '__main__':
    main()
