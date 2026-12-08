
"""Manifest-driven local and server stages for B3-Shared-v1."""

import argparse
import collections
import math
import os
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import numpy as np
import torch
from rouge_score.rouge_scorer import RougeScorer

from exp10_fusion_v2 import ROUTER_SHA
from exp10_weighted_output import EXPERTS, ROOT, digest, environment, file_digest, model_assets, quality_scorer
from exp10_weighted_output import read_json, write_json
from shared_checkpoint import training_environment
from shared_data import DOMAINS, candidate, partition, prompt_for, validate_folds
from shared_models import (
    BASELINES, MODELS, adapter_identity, base_identity, decoder_for, diagnostic_arms, direct,
    direct_arms, fit_router, four_columns, gpu_place, gpu_smoke, raw_features, train_experts, training_prompt,
)
from src.routing.learned_router import RouterMLP

RECIPE = ROOT / 'config/b3_shared_v1.json'
DIRECT = ('Top1', 'Top2-weighted', 'Top2-equal', 'SoftRouter', 'General-only', 'Domain')
DIAGNOSTICS = ('E7', 'E7-local', 'E8', 'E10', 'D0-D1')
ARMS = (*DIRECT, *DIAGNOSTICS, *BASELINES)


def source_fingerprint():
    paths = set(Path(__file__).parent.glob('shared_*.py'))
    paths.update(Path(__file__).with_name(name) for name in (
        'exp10_shared_v1.py', 'exp10_fusion_probe.py', 'exp10_fusion_v2.py',
        'exp10_anchored_fusion.py', 'exp10_weighted_output.py'))
    paths.update(ROOT / 'src/routing' / name for name in (
        'learned_router.py', 'weighted_output.py', 'soft_router.py', 'clause_fusion.py',
        'mbr_fusion.py', 'mbr_fusion_v2.py'))
    paths.update((ROOT / 'models/prompt_templates').glob('*.py'))
    paths.update([RECIPE, ROOT / 'src/training/data_loader.py'])
    return {p.relative_to(ROOT).as_posix(): file_digest(p) for p in sorted(paths)}


def bind(path, content):
    if path.exists() and read_json(path) != content:
        raise ValueError(f'Cannot resume with a different binding: {path}')
    if not path.exists():
        write_json(path, content)


def preflight(args, recipe):
    from transformers import AutoConfig, AutoTokenizer
    from shared_models import context, train_example

    config = AutoConfig.from_pretrained(args.base, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    maximum, cap = context(args.base), recipe['generation']['cap']
    if config.model_type != 'qwen3' or config.hidden_size != 4096:
        raise ValueError('Formal preflight requires the archived Qwen3-8B base architecture')
    rows, train_hash = input_rows(args.dataset, 'ExpertTrain')
    dev, dev_hash = input_rows(args.dataset, 'RoutingDev')
    targets = references(args.dataset, 'ExpertTrain', rows)
    fold_spec = read_json(args.dataset / 'Folds.json')
    if fold_spec['blocker']:
        raise ValueError(fold_spec['blocker'])
    validate_folds(dev, fold_spec['groups'])
    exposure = {}
    for arm in MODELS:
        lengths = [len(train_example(tokenizer, row, targets[row['row_id']], arm, maximum)['labels'])
                   for row in rows if arm not in DOMAINS or row['domain'] == arm]
        epochs = recipe['training']['epochs']
        exposure[arm] = dict(rows=len(lengths), exposures=len(lengths)*epochs,
                             tokens=sum(lengths)*epochs, maximum=max(lengths),
                             steps=math.ceil(len(lengths)/recipe['training']['effective_batch'])*epochs)
    domains = {}
    for d in DOMAINS:
        subset = [r for r in dev if r['domain'] == d]
        raw = [len(tokenizer.encode(row['input'], add_special_tokens=True, truncation=False))
               for row in subset]
        lengths = [max(len(tokenizer.encode(training_prompt(row, arm), add_special_tokens=False,
                                             truncation=False)) for arm in ('general', *BASELINES))
                   for row in subset]
        if max(max(lengths)+cap, max(raw)) > maximum:
            raise ValueError(f'RoutingDev exceeds context for {d}')
        domains[d] = dict(rows=len(subset), max_raw=max(raw), max_prompt=max(lengths))
    head_size = config.head_dim
    q = config.num_attention_heads * head_size
    kv = config.num_key_value_heads * head_size
    per_rank = config.num_hidden_layers * (4 * config.hidden_size + 2 * q + 2 * kv)
    rank = recipe['training']['rank']
    result = dict(base=base_identity(args.base), implementation=source_fingerprint(),
                  training=exposure, routing_dev=domains, folds=fold_spec['k'],
                  inputs=dict(expert_train=train_hash, routing_dev=dev_hash),
                  context=maximum, generation_cap=cap,
                  estimated_expert_parameters=per_rank*rank, estimated_matched_parameters=4*per_rank*rank,
                  estimated_dev_four_column_sequences=4*len(dev),
                  estimated_dev_top2_token_cap=2*len(dev)*cap,
                  scope='ExpertTrain and RoutingDev only. Server throughput remains unmeasured.')
    write_json(args.work / 'Preflight.json', result)


def input_rows(dataset, partition_name):
    path = dataset / partition_name / 'Inputs.json'
    rows = read_json(path)
    keys = {'row_id', 'group_id', 'domain', 'input', 'input_sha256', 'canonical_input_sha256', 'prompt_sha256'}
    if not rows or len({r['row_id'] for r in rows}) != len(rows):
        raise ValueError('Empty inputs or duplicate row ID')
    ids = [r['row_id'] for r in rows]
    if ids != sorted(ids):
        raise ValueError('Input ordering differs from the manifest contract')
    manifest_path = dataset / 'Manifest.json'
    if manifest_path.exists():
        manifest = [r for r in read_json(manifest_path)['rows'] if r['partition'] == partition_name]
        if [{k: v for k, v in r.items() if k not in ('partition', 'reference_sha256')}
                for r in manifest] != [{k: v for k, v in r.items() if k != 'input'} for r in rows]:
            raise ValueError('Inputs do not match the partition manifest')
    for row in rows:
        if (set(row) != keys or row['domain'] not in DOMAINS or not row['input'].strip()
                or row['input_sha256'] != digest(row['input'])
                or row['prompt_sha256'] != digest(prompt_for(row))):
            raise ValueError(f'Invalid answer-free input: {row["row_id"]}')
    return rows, file_digest(path)


def references(dataset, part, rows):
    refs = read_json(dataset / part / 'References.json')
    if [r['row_id'] for r in refs] != [r['row_id'] for r in rows]:
        raise ValueError('Reference rows missing, duplicated or out of order')
    index = {}
    for row, ref in zip(rows, refs, strict=True):
        if (set(ref) != {'row_id', 'reference', 'input_sha256'}
                or ref['input_sha256'] != row['input_sha256'] or not ref['reference'].strip()):
            raise ValueError(f'Invalid reference: {row["row_id"]}')
        index[row['row_id']] = ref['reference']
    if (dataset / 'Manifest.json').exists():
        for item in read_json(dataset / 'Manifest.json')['rows']:
            if item['partition'] == part and digest(index[item['row_id']]) != item['reference_sha256']:
                raise ValueError(f'Reference digest differs from the manifest: {item["row_id"]}')
    return index


def seal(folder, identity, records):
    write_json(folder / 'Predictions.json', records)
    write_json(folder / 'Seal.json', dict(identity=identity, sha256=digest(records), rows=len(records)))


def read_seal(folder, rows, identity=None):
    envelope = read_json(folder / 'Seal.json')
    records = read_json(folder / 'Predictions.json')
    if ((identity is not None and envelope['identity'] != identity)
            or envelope['sha256'] != digest(records) or envelope['rows'] != len(rows)):
        raise ValueError('Prediction seal verification failed')
    if [(p['row_id'], p['input_sha256'], p['prompt_sha256']) for p in records] != [
            (r['row_id'], r['input_sha256'], r['prompt_sha256']) for r in rows]:
        raise ValueError('Prediction rows out of order or bound to different inputs or prompts')
    return envelope, records


def checkpoint(folder, key, request, generate):
    path = folder / 'Shards' / f'{key:06d}.json'
    if path.exists():
        entry = read_json(path)
        if entry['request'] != request or entry['sha256'] != digest(entry['prediction']):
            raise ValueError(f'Prediction shard mismatch: {path}')
        return entry['prediction']
    try:
        prediction = generate()
    except (RuntimeError, ValueError) as exc:
        write_json(folder / 'Failures' / path.name,
                   dict(request=request, type=type(exc).__name__, reason=str(exc)))
        raise
    write_json(path, dict(request=request, prediction=prediction, sha256=digest(prediction)))
    return prediction


def validate_columns(columns, prompt_hash):
    if set(columns) != set(EXPERTS):
        raise ValueError('Missing or extra expert prediction column')
    if any(columns[e].get('expert') != e or columns[e].get('prompt_sha256') != prompt_hash for e in EXPERTS):
        raise ValueError('Expert column or prompt binding mismatch')
    if any(not columns[e]['text'].strip() or columns[e]['stop_reason'] not in (
            'eos', 'max_new_tokens', 'repeated_tail') for e in EXPERTS):
        raise ValueError('Empty or failed expert prediction')


def quality_vectors(records, refs):
    rouge = quality_scorer()
    failures = []
    quality = []
    for record in records:
        try:
            validate_columns(record['columns'], record['prompt_sha256'])
            quality.append([rouge(refs[record['row_id']], record['columns'][e]['text']) for e in EXPERTS])
        except (KeyError, ValueError) as exc:
            failures.append(dict(row_id=record['row_id'], reason=str(exc)))
    return np.asarray(quality, dtype=np.float32), failures


def inputs_binding(args, rows_hash):
    return dict(mode=args.mode, config=file_digest(RECIPE), implementation=source_fingerprint(),
                inputs=rows_hash, base=base_identity(args.base), runtime=environment(args), cap=args.max_new_tokens)


def predict_columns(args, dataset, folder):
    rows, inputs = input_rows(dataset, 'RoutingDev')
    identity = inputs_binding(args, inputs) | dict(adapters=adapter_identity(args.adapters, EXPERTS))
    bind(folder / 'Binding.json', identity)
    if (folder / 'Seal.json').exists():
        read_seal(folder, rows, identity)
        return
    decoder = decoder_for(args)
    records = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            key = {name: row[name] for name in ('row_id', 'input_sha256', 'prompt_sha256')}
            record = checkpoint(folder, i, key, lambda: key | dict(
                columns=four_columns(decoder, prompt_for(row))))
            records.append(record)
    failures = []
    for record in records:
        try:
            validate_columns(record['columns'], record['prompt_sha256'])
        except ValueError as exc:
            failures.append(dict(row_id=record['row_id'], reason=str(exc)))
    write_json(folder / 'Failures.json', failures)
    # Leave failed shards intact for inspection. A new attempt can reuse verified valid shards
    # by copying them with their binding, omitting only the enumerated failures.
    if failures:
        raise ValueError(f'{len(failures)} incomplete rows; see {folder / "Failures.json"}')
    seal(folder, identity, records)


def train_routing(args, dataset, column_folder, output, recipe):
    rows, inputs = input_rows(dataset, 'RoutingDev')
    identity = inputs_binding(args, inputs) | dict(adapters=adapter_identity(args.adapters, EXPERTS))
    envelope, records = read_seal(column_folder, rows, identity)
    refs = references(dataset, 'RoutingDev', rows)
    quality, failures = quality_vectors(records, refs)
    if failures:
        write_json(output / 'Failures.json', failures)
        raise ValueError('Router training blocked by incomplete expert columns')
    fold_spec = read_json(dataset / 'Folds.json')
    if fold_spec['blocker']:
        raise ValueError(fold_spec['blocker'])
    folds = fold_spec['groups']
    validate_folds(rows, folds)
    binding = dict(columns=envelope, refs=digest(refs), folds=fold_spec)
    bind(output / 'Binding.json', binding)
    labels = [dict(row_id=r['row_id'], quality=q.tolist(),
                   spread=float(q.max()-q.min()), ties=[e for e, z in zip(EXPERTS, q) if z == q.max()])
              for r, q in zip(rows, quality, strict=True)]
    bind(output / 'Labels.json', dict(order=list(EXPERTS), rows=labels))
    feature_path = output / 'Features.json'
    if feature_path.exists():
        saved = read_json(feature_path)
        if saved['sha256'] != digest(saved['features']) or saved['binding'] != digest(binding):
            raise ValueError('Router features failed verification')
        features = np.asarray(saved['features'], dtype=np.float32)
    else:
        decoder = decoder_for(args)
        gpu_place(decoder, ())
        features, work = raw_features(decoder, rows)
        del decoder
        serialized = features.tolist()
        write_json(feature_path, dict(features=serialized, sha256=digest(serialized),
                                      work=work, binding=digest(binding)))
    if args.mode == 'server' and features.shape[1] != 4096:
        raise ValueError('Formal router requires Qwen3-8B 4096-dimensional features')
    oof, folds_report = {}, {}
    indices = np.arange(len(rows))
    for fold in sorted(set(folds.values())):
        mask = np.array([folds[r['group_id']] == fold for r in rows])
        train, held = indices[~mask], indices[mask]
        if {rows[i]['group_id'] for i in train} & {rows[i]['group_id'] for i in held}:
            raise ValueError('Source leakage within router fold')
        model = fit_router(features, quality, train, recipe, args.device)
        path = output / f'Fold{fold}.pt'
        model.save(path)
        for i, proba in zip(held, model.predict_proba(features[held]), strict=True):
            key = rows[i]['row_id']
            if key in oof:
                raise ValueError('Duplicate fold prediction')
            oof[key] = proba.tolist()
        folds_report[str(fold)] = dict(train=[rows[i]['row_id'] for i in train],
                                      held=[rows[i]['row_id'] for i in held], checkpoint=file_digest(path))
    if len(oof) != len(rows):
        raise ValueError('Missing fold predictions')
    final = output / 'Final.pt'
    fit_router(features, quality, indices, recipe, args.device).save(final)
    write_json(output / 'Routing.json',
               dict(sha256=file_digest(final), oof=oof, fold_membership=folds_report,
                    final_train=[r['row_id'] for r in rows], dimensions=features.shape[1],
                    prediction_seal_sha256=file_digest(column_folder / 'Seal.json')))


def final_router(folder, device):
    metadata = read_json(folder / 'Routing.json')
    path = folder / 'Final.pt'
    if metadata['sha256'] != file_digest(path):
        raise ValueError('Router checkpoint digest mismatch')
    router = RouterMLP(input_dim=metadata['dimensions'], device=device)
    if not router.load(path) or np.any(router.calibration_offsets):
        raise ValueError('Router failed to load or contains nonzero offsets')
    return router, metadata


def evaluate_predictions(args, dataset, part, folder, routing, column_folder):
    rows, inputs = input_rows(dataset, part)
    router, metadata = final_router(routing, args.device)
    identity = inputs_binding(args, inputs) | dict(adapters=adapter_identity(args.adapters),
               router_metadata=file_digest(routing / 'Routing.json'), partition=part,
               training_ledgers={a: file_digest(args.adapters / f'{a}.json') for a in MODELS})
    if part == 'RoutingDev':
        envelope, cached = read_seal(column_folder, rows)
        if metadata['prediction_seal_sha256'] != file_digest(column_folder / 'Seal.json'):
            raise ValueError('OOF predictions were trained with different columns')
        columns = {r['row_id']: r['columns'] for r in cached}
        identity['development_columns'] = envelope['sha256']
    else:
        columns = {}
        if set(metadata['final_train']) & {r['row_id'] for r in rows}:
            raise ValueError('Final input appears in router training')
    bind(folder / 'Binding.json', identity)
    if (folder / 'Seal.json').exists():
        read_seal(folder, rows, identity)
        return
    predictions = []
    rouge = quality_scorer()
    decoder = decoder_for(args, MODELS)
    with torch.inference_mode():
        for i, row in enumerate(rows):
            key = {k: row[k] for k in ('row_id', 'input_sha256', 'prompt_sha256')}

            def infer():
                if decoder.device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                prompt = prompt_for(row)
                if part == 'RoutingDev':
                    probabilities, routing_cost = metadata['oof'][row['row_id']], 'cached OOF'
                else:
                    gpu_place(decoder, ())
                    features, routing_cost = raw_features(decoder, [row])
                    probabilities = router.predict_proba(features)[0]
                result = predict_row(decoder, row, prompt, probabilities, rouge, columns.get(row['row_id']))
                return key | result | dict(routing_cost=routing_cost, peak_bytes=torch.cuda.max_memory_allocated()
                                           if decoder.device.type == 'cuda' else None)

            predictions.append(checkpoint(folder, i, key, infer))
    seal(folder, identity, predictions)


def predict_row(decoder, row, prompt, probabilities, rouge, columns=None):
    columns = columns or four_columns(decoder, prompt)
    arms, decision = direct_arms(decoder, row, prompt, probabilities, columns)
    diagnostic, evidence = diagnostic_arms(decoder, row, prompt, rouge)
    domain = columns[row['domain']]
    d0 = evidence['slots']['D0']
    if d0['raw_token_ids'] != domain['raw_token_ids'] or d0['text'] != domain['text']:
        raise ValueError('The domain hard-route and v2 D0 trajectories differ')
    arms.update(diagnostic)
    for name in BASELINES:
        gpu_place(decoder, (name,))
        arms[name] = direct(decoder, training_prompt(row, name), [(name, 1.)])
    return dict(arms=arms, columns=columns, decision=decision, diagnostics=evidence)


def paired(groups, recipe):
    size = np.array([len(ds) for ds in groups.values()])
    totals = np.array([sum(ds) for ds in groups.values()])
    deltas = [float(x) for ds in groups.values() for x in ds]
    ci = leave_one = removed = None
    if len(size) >= 5:
        rng = np.random.default_rng(recipe['bootstrap']['seed'])
        boots = []
        for _ in range(recipe['bootstrap']['draws']):
            sample = rng.integers(len(size), size=len(size))
            boots.append(totals[sample].sum() / size[sample].sum())
        ci = np.quantile(boots, [.025, .975]).tolist()
    if len(size) > 1 and max(totals) > 0:
        i = int(totals.argmax())
        leave_one = float((sum(totals)-totals[i])/(sum(size)-size[i]))
        removed = list(groups)[i]
    return dict(rows=len(deltas), delta=float(np.mean(deltas)), interval=ci, leave_max=leave_one,
                removed_group=removed, group_equal_delta=float(np.mean(totals/size)),
                wins=sum(x > 0 for x in deltas), ties=sum(x == 0 for x in deltas),
                losses=sum(x < 0 for x in deltas), group_delta={g: sum(x)/len(x) for g, x in groups.items()})


def score_predictions(dataset, part, folder, output, recipe, mode, facts_path=None, bert_model=None):
    from src.routing.mbr_fusion import evidence
    from rouge_score.tokenizers import DefaultTokenizer
    from src.utils.enhanced_metrics import EnhancedMetrics

    rows, _ = input_rows(dataset, part)
    ledger, predictions = read_seal(folder, rows)
    if ledger['identity']['mode'] != mode:
        raise ValueError('Scoring mode differs from the predictions')
    for prediction in predictions:
        if set(prediction['arms']) != set(ARMS) or set(prediction['columns']) != set(EXPERTS):
            raise ValueError('Prediction seal does not contain the fixed arms')
    ref = references(dataset, part, rows)
    rouge = RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    stemmer = DefaultTokenizer(use_stemmer=True)
    format_metrics = EnhancedMetrics(use_bertscore=False)
    facts = None
    if facts_path is not None:
        verdict = read_json(facts_path)
        if verdict['prediction_sha256'] != ledger['sha256']:
            raise ValueError('Fact review belongs to different predictions')
        facts = verdict['rows']
    metrics = []
    for row, pred in zip(rows, predictions, strict=True):
        rid = row['row_id']
        scores = {}
        for arm, value in pred['arms'].items():
            text = value['text']
            check = format_metrics._check_single_format(text)
            scores[arm] = ({k: v.fmeasure for k, v in rouge.score(ref[rid], text).items()} |
                           dict(format=bool(all(check.get(k) for k in ('has_definition', 'has_emphasis', 'has_avoid'))
                                            and check['format_score'] >= 1.),
                                repeat=value['stop_reason'] == 'repeated_tail',
                                truncated=value['stop_reason'] == 'max_new_tokens',
                                failure=value['stop_reason'] == 'failed' or not text.strip(),
                                evidence=evidence(row, text, stemmer.tokenize),
                                fact_review=None if facts is None else facts.get(rid, {}).get(arm)))
        oracle_by_expert = {e: rouge.score(ref[rid], pred['columns'][e]['text'])['rougeL'].fmeasure
                            for e in EXPERTS}
        metrics.append(dict(row_id=rid, domain=row['domain'], group_id=row['group_id'],
                            input_sha256=row['canonical_input_sha256'], scores=scores,
                            oracle=max(oracle_by_expert.values()), oracle_by_expert=oracle_by_expert))
    if bert_model is not None:
        from bert_score import BERTScorer
        import transformers
        # Use the layers of the project's RoBERTa-large BERTScore model.
        if transformers.AutoConfig.from_pretrained(bert_model, local_files_only=True).num_hidden_layers < 17:
            raise ValueError('Expected the project RoBERTa-large offline model')
        scorer = BERTScorer(model_type=str(bert_model), num_layers=17, device='cpu')
        for arm in ARMS:
            texts = [p['arms'][arm]['text'] for p in predictions]
            _, _, f1 = scorer.score(texts, [ref[r['row_id']] for r in rows])
            for row, value in zip(metrics, f1.tolist(), strict=True):
                row['scores'][arm]['bertscore_f1'] = value

    def aggregate(items):
        comparisons, summaries = {}, {}
        for arm in ARMS:
            values = [r['scores'][arm] for r in items]
            if not values:
                continue
            measures = {k: float(np.mean([v[k] for v in values])) for k in ('rouge1', 'rouge2', 'rougeL')}
            distinct = collections.defaultdict(list)
            for row, value in zip(items, values, strict=True):
                distinct[row['input_sha256']].append(value['rougeL'])
            summary = dict(measures, format_rate=sum(v['format'] for v in values)/len(values),
                           unique_input_equal_rougeL=float(np.mean([np.mean(v) for v in distinct.values()])),
                           quality_counts={k: sum(v[k] for v in values) for k in ('repeat', 'truncated', 'failure')},
                           binary_f1=None, semantic_pass_rate=None)
            if bert_model is not None:
                semantic = [v['rougeL'] >= .50 and v['bertscore_f1'] >= .85 for v in values]
                tp = sum(s and v['format'] for s, v in zip(semantic, values, strict=True))
                summary.update(binary_f1=2*tp/(len(values)+tp), semantic_pass_rate=sum(semantic)/len(values),
                               TP=tp, FP=sum(v['format'] for v in values)-tp,
                               FN=len(values)-sum(v['format'] for v in values))
            summaries[arm] = summary
            groups = collections.defaultdict(list)
            baseline = 'Domain' if arm in (*DIAGNOSTICS, *BASELINES) else 'Top1'
            for row in items:
                groups[row['group_id']].append(row['scores'][arm]['rougeL'] - row['scores'][baseline]['rougeL'])
            comparisons[arm] = paired(groups, recipe) | dict(baseline=baseline)
        return dict(arms=summaries, comparisons=comparisons,
                    oracle=float(np.mean([r['oracle'] for r in items])) if items else None)

    result = {d: aggregate([r for r in metrics if r['domain'] == d]) for d in DOMAINS}
    overall = result['General'] = aggregate(metrics)
    result['Visual'] = aggregate([r for r in metrics if r['domain'] in ('image', 'uml')])
    macro = {a: {k: float(np.mean([result[d]['arms'][a][k] for d in DOMAINS]))
                 for k in ('rouge1', 'rouge2', 'rougeL')} for a in ARMS}
    primary = overall['comparisons']['Top2-weighted']
    top = overall['arms']['Top1']
    weighted = overall['arms']['Top2-weighted']
    checked = [r['scores'][a]['fact_review'] for r in metrics for a in ('Top1', 'Top2-weighted')]
    fact_status = (sum(checked[1::2]) <= sum(checked[::2])
                   if all(isinstance(v, bool) for v in checked) else None)
    stable = (primary['interval'] is not None and primary['interval'][0] > 0
              and primary['leave_max'] is not None and primary['leave_max'] > 0
              and weighted['format_rate'] >= top['format_rate']
              and all(weighted['quality_counts'][k] <= top['quality_counts'][k] for k in top['quality_counts'])
              and fact_status is True)
    write_json(output, dict(mode=mode, partition=part, predictions=ledger['sha256'], references=digest(ref),
                            cohorts=result, rows=metrics, domain_macro=macro, facts_no_increase=fact_status,
                            robust_gain_supported=bool(mode == 'server' and part == 'FinalTest' and stable),
                            semantic_available=bert_model is not None))


def make_smoke(directory):
    rows = []
    for d in DOMAINS:
        for i in range(30):
            raw = f'Inspect fixture {i}.'
            if d == 'image':
                raw = f'{{"description":"Fixture image {i}","details":{{"objects":[]}}}}'
            if d == 'uml':
                raw = f'{{"description":"Fixture UML {i}","actors":[],"use_cases":[],"relationships":[]}}'
            rows.append(dict(row_id=f'{d}:{i:02d}', domain=d, input=raw, source_keys=[['source', f'{d}:{i}']],
                             reference='Definition: Use the system.\nEmphasis & Caution: Use care.\nThings to Avoid: none.'))
    separated, _, issue = partition(rows, directory)
    if issue:
        raise ValueError(issue)
    assert all(separated.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('audit', 'fixture', 'preflight', 'gpu-smoke', 'train', 'columns', 'route',
                                           'predict-dev', 'predict-test', 'score-dev', 'score-test'))
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--maintenance', type=Path)
    parser.add_argument('--text-zip', type=Path)
    parser.add_argument('--split-draft', type=Path)
    parser.add_argument('--source-script', type=Path, action='append', default=[])
    parser.add_argument('--base', type=Path)
    parser.add_argument('--mode', choices=('smoke', 'server'), default='smoke')
    parser.add_argument('--approval', type=Path, help='Author-approved server manifest binding')
    parser.add_argument('--micro-batch', type=int, default=1)
    parser.add_argument('--short-domain-micro-batch', type=int,
                        help='Optional Text/Image microbatch with the same effective batch size')
    parser.add_argument('--answer-logits-only', action='store_true',
                        help='Project only shifted answer positions during LoRA training')
    parser.add_argument('--checkpoint-every', type=int, default=25,
                        help='Optimizer steps between atomic adapter training checkpoints')
    parser.add_argument('--offload-kv', action='store_true', help='Offload paired CUDA smoke KV caches by layer')
    parser.add_argument('--facts', type=Path)
    parser.add_argument('--bert-model', type=Path)
    args = parser.parse_args()
    if args.answer_logits_only and args.stage != 'train':
        parser.error('--answer-logits-only is available for train only')
    if args.short_domain_micro_batch is not None and args.stage != 'train':
        parser.error('--short-domain-micro-batch is available for train only')
    if args.offload_kv and args.stage != 'gpu-smoke':
        parser.error('--offload-kv is available for GPU smoke only')
    recipe = read_json(RECIPE)
    args.work = args.work.resolve()
    args.dataset = (args.dataset or args.work / 'Dataset').resolve()
    if args.stage == 'audit':
        if not (args.maintenance and args.text_zip and args.split_draft and len(args.source_script) == 2):
            parser.error('audit requires maintenance, text ZIP, split draft and both source scripts')
        if (args.work / 'Data').exists():
            parser.error('audit requires a new work folder with no prior Data output')
        candidate(args.maintenance.resolve(), args.work / 'Data', args.text_zip, args.split_draft, args.source_script)
        return
    if args.stage == 'fixture':
        if args.dataset.exists():
            parser.error('fixture requires a fresh dataset path')
        make_smoke(args.dataset)
        bind(args.dataset / 'Smoke.json', {'synthetic': True, 'recipe': file_digest(RECIPE)})
        return
    if args.stage.startswith('score-') or args.stage == 'gpu-smoke':
        pass
    elif args.base is None:
        parser.error('this stage requires --base')
    if args.base:
        args.base = args.base.resolve()
    args.adapters = args.work / 'Adapters'
    if args.stage == 'preflight':
        preflight(args, recipe)
        return
    if args.stage == 'gpu-smoke':
        if not (args.maintenance and args.base):
            parser.error('gpu-smoke requires maintenance and base')
        maintenance = args.maintenance.resolve()
        args.device, args.precision, args.max_new_tokens = 'cuda', 'nf4', recipe['generation']['cap']
        args.adapters = maintenance / 'checkpoints/archive_variants/Req2InstTemp/lora_moe'
        historical_router = maintenance / 'checkpoints/exp10_learned_router/router_mlp_best.pt'
        rows, input_sha = input_rows(args.dataset, 'ExpertTrain')
        assets = model_assets(args)
        expected = read_json(maintenance / 'outputs/RevisionPrep/WeightedOutput/MBR/v2/Replay/Run04/Run.json')
        if (assets != expected['binding']['assets'] or file_digest(historical_router) != ROUTER_SHA
                or any(read_json(args.adapters / f'{e}_expert/adapter_config.json')['r'] != 64 for e in EXPERTS)):
            raise ValueError('Archived RTX 4060 smoke assets differ from the verified inventory')
        identity = dict(assets=assets, input=input_sha, environment=environment(args), router=ROUTER_SHA,
                        cap=args.max_new_tokens, mode='gpu-smoke')
        records = gpu_smoke(args, rows, args.work / 'GPU', historical_router, identity)
        index = {r['row_id']: r for r in rows}
        seal(args.work / 'GPU', identity, records)
        read_seal(args.work / 'GPU', [index[p['row_id']] for p in records], identity)
        ids = {r['row_id'] for r in records}
        selected = {r['row_id']: r['reference'] for r in read_json(
            args.dataset / 'ExpertTrain/References.json') if r['row_id'] in ids}
        # Smoke exercises label creation on training inputs and keeps quality scores out of the report.
        quality, failures = quality_vectors(records, selected)
        write_json(args.work / 'GPU/LabelInterface.json', dict(order=list(EXPERTS), rows=len(quality),
                                                               failures=failures))
        if failures:
            raise ValueError('Archived smoke produced incomplete expert columns')
        return
    if args.mode == 'server':
        if args.approval is None:
            parser.error('server stages require an author-approved data manifest')
        approval = read_json(args.approval)
        manifest = args.dataset / 'Manifest.json'
        if approval.get('status') != 'approved' or approval['manifest_sha256'] != file_digest(manifest):
            raise ValueError('Approved data manifest digest mismatch')
        args.device, args.precision, args.max_new_tokens = 'cuda', 'bf16', recipe['generation']['cap']
        if args.stage not in ('score-dev', 'score-test') and not torch.cuda.is_bf16_supported():
            raise RuntimeError('Server training and prediction require CUDA BF16 support')
    else:
        smoke = read_json(args.dataset / 'Smoke.json')
        if smoke != {'synthetic': True, 'recipe': file_digest(RECIPE)}:
            raise ValueError('Smoke requires the independent synthetic fixture')
        args.device, args.precision, args.max_new_tokens = 'cpu', 'fp32', recipe['smoke']['cap']
        if args.base and read_json(args.base / 'config.json')['hidden_size'] >= 512:
            raise ValueError('Smoke uses TinyQwen3')
        torch.set_num_threads(2)
    part = 'FinalTest' if args.stage.endswith('-test') else 'RoutingDev'
    column_folder = args.work / 'Columns'
    folder = args.work / part
    if args.stage.startswith('score-'):
        score_predictions(args.dataset, part, folder, folder / 'Scores.json', recipe,
                          args.mode, args.facts, args.bert_model)
    elif args.stage == 'train':
        rows, inputs = input_rows(args.dataset, 'ExpertTrain')
        refs = references(args.dataset, 'ExpertTrain', rows)
        identity = inputs_binding(args, inputs) | dict(
            refs=digest(refs), training_runtime=training_environment(args.device),
            manifest=file_digest(args.dataset / 'Manifest.json') if args.mode == 'server' else None,
        )
        if args.answer_logits_only:
            identity['answer_logits_only'] = True
        if args.short_domain_micro_batch is not None:
            identity['short_domain_micro_batch'] = args.short_domain_micro_batch
        print(f'Training microbatch: default={args.micro_batch}, '
              f'Text/Image={args.short_domain_micro_batch or args.micro_batch}, '
              f'answer-only projection={args.answer_logits_only}', flush=True)
        train_experts(args, rows, refs, recipe, identity, args.micro_batch, args.checkpoint_every)
    elif args.stage == 'columns':
        predict_columns(args, args.dataset, column_folder)
    elif args.stage == 'route':
        train_routing(args, args.dataset, column_folder, args.work / 'Router', recipe)
    else:
        evaluate_predictions(args, args.dataset, part, folder, args.work / 'Router', column_folder)


if __name__ == '__main__':
    main()
