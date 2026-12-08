"""Export sealed Shared-v1 scores and fixed source-group paired comparisons."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import t

from exp10_shared_v1 import (
    ARMS, DOMAINS, digest, file_digest, input_rows, paired, read_json, read_seal,
    references, score_predictions, write_json,
)

BASELINE = 'Top2-weighted'
METRICS = ('rouge1', 'rouge2', 'rougeL')
COHORTS = (*DOMAINS, 'General')
RECIPE = {'bootstrap': {'draws': 10000, 'seed': 42}}


def paired_test(values):
    groups = sorted(values)
    count = len(groups)
    result = paired({key: values[key] for key in groups}, RECIPE)
    p = None
    if count >= 5:
        delta = result['delta']
        residuals = [math.fsum(x - delta for x in values[g]) for g in groups]
        se = math.sqrt(count / (count - 1) * math.fsum(x * x for x in residuals)) / result['rows']
        if se > np.finfo(float).eps:
            p = float(2 * t.sf(abs(delta / se), count - 1))
        elif abs(delta) <= np.finfo(float).eps:
            p = 1.
    return result | {'groups': count, 'raw_p': p, 'holm_p': None}


def holm(comparisons):
    family_size = len(comparisons)
    tested = sorted((item for item in comparisons if item['raw_p'] is not None), key=lambda x: x['raw_p'])
    adjusted = 0.
    for index, item in enumerate(tested):
        adjusted = min(1., max(adjusted, (family_size - index) * item['raw_p']))
        item['holm_p'] = adjusted
    for item in comparisons:
        item['family_size'] = family_size


def compare(rows, arms):
    results, differences = [], []
    for domain in COHORTS:
        subset = [row for row in rows if domain == 'General' or row['domain'] == domain]
        if not subset:
            raise ValueError(f'Missing planned input domain: {domain}')
        index = []
        for right in arms:
            left_values, right_values, groups = [], [], {}
            for row in subset:
                scores = row['scores']
                a, b = (scores[name]['rougeL'] for name in (BASELINE, right))
                if not all(math.isfinite(x) and 0. <= x <= 1. for x in (a, b)):
                    raise ValueError(f'Invalid paired score: {row["row_id"]}')
                left_values.append(a)
                right_values.append(b)
                groups.setdefault(row['group_id'], []).append(a - b)
                differences.append(dict(cohort=domain, row_id=row['row_id'], group_id=row['group_id'],
                                        left=BASELINE, right=right, left_score=a, right_score=b, delta=a-b))
            def sd(x):
                return float(np.std(x, ddof=1)) if len(x) > 1 else None

            stats = paired_test(groups)
            index.append(dict(cohort=domain, left=BASELINE, right=right,
                              left_mean=float(np.mean(left_values)), right_mean=float(np.mean(right_values)),
                              left_sd=sd(left_values), right_sd=sd(right_values),
                              delta_sd=sd(np.asarray(left_values)-right_values), **stats))
        results.extend(index)
    holm(results)
    return results, differences


def csv_write(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fold_index(dataset, rows, routing):
    folds = read_json(dataset / 'Folds.json')['groups']
    report = read_json(routing / 'Routing.json')
    by_id = {row['row_id']: row for row in rows}
    result = {}
    for name, record in report['fold_membership'].items():
        held, train = record['held'], record['train']
        if (len(set(held)) != len(held) or len(set(train)) != len(train)
                or set(train) != set(by_id) - set(held) or set(result) & set(held)):
            raise ValueError(f'Invalid fold coverage: {name}')
        held_groups = {by_id[rid]['group_id'] for rid in held}
        if (held_groups & {by_id[rid]['group_id'] for rid in train}
                or any(str(folds[group]) != name for group in held_groups)):
            raise ValueError(f'Fold {name} contains a source-group leak or wrong holdout')
        result.update({rid: name for rid in held})
    if set(result) != set(by_id) or set(report['oof']) != set(by_id):
        raise ValueError('Incomplete out-of-fold prediction coverage')
    return result, report['oof']


def export(args):
    args.out.mkdir(parents=True, exist_ok=False)
    rows, inputs_sha = input_rows(args.dataset, args.part)
    ledger, predicted = read_seal(args.predictions, rows)
    if ledger['identity'].get('partition') != args.part:
        raise ValueError('Scored partition differs from prediction seal')
    scores_path = args.out / 'Scores.json'
    score_predictions(args.dataset, args.part, args.predictions, scores_path, RECIPE, ledger['identity']['mode'])
    scores = read_json(scores_path)['rows']
    refs = references(args.dataset, args.part, rows)
    fold, oof = {}, {}
    if args.part == 'RoutingDev':
        if args.routing is None or ledger['identity'].get('router_metadata') != file_digest(args.routing/'Routing.json'):
            raise ValueError('RoutingDev requires the exact sealed OOF router metadata')
        fold, oof = fold_index(args.dataset, rows, args.routing)

    other_preds, other_scores, other_seal = None, None, None
    if args.moa:
        other_seal, other_preds = read_seal(args.moa, rows)
        if (other_seal['identity'].get('partition') != args.part
                or other_seal['identity'].get('mode') != ledger['identity']['mode']):
            raise ValueError('MoA partition or evidence mode differs from the comparison')
        from rouge_score.rouge_scorer import RougeScorer
        scorer = RougeScorer(list(METRICS), use_stemmer=True)
        other_scores = [
            {key: metric.fmeasure for key, metric in scorer.score(refs[p['row_id']], p['output']['text']).items()}
            for p in other_preds
        ]

    manifest, long_rows = [], []
    for index, (row, pred, score) in enumerate(zip(rows, predicted, scores, strict=True)):
        rid = row['row_id']
        if set(pred['arms']) != set(ARMS) or set(score['scores']) != set(ARMS):
            raise ValueError(f'Incomplete fixed arms for {rid}')
        record = dict(split=args.part, row_id=rid, domain=row['domain'], group_id=row['group_id'],
                      fold=fold.get(rid), input_sha256=row['input_sha256'],
                      prompt_sha256=row['prompt_sha256'], reference_sha256=digest(refs[rid]))
        manifest.append(record)
        arms = pred['arms'].copy()
        if other_preds is not None:
            arms['MoA'] = other_preds[index]['output']
            score['scores']['MoA'] = other_scores[index]
        for arm, output in arms.items():
            source_record = other_preds[index] if arm == 'MoA' else pred
            routing = (dict(selected=source_record['selected'], probabilities=source_record['probabilities'],
                            layer_choices=source_record['decisions'])
                       if arm == 'MoA' else oof.get(rid, pred.get('decision')))
            long_rows.append(record | dict(method=arm, prediction=output, scores=score['scores'][arm],
                                         routing=routing, route_seconds=source_record.get('route_seconds'),
                                         routing_cost=source_record.get('routing_cost'),
                                         peak_bytes=source_record.get('peak_bytes'),
                                         prediction_path=str((args.moa if arm == 'MoA' else args.predictions)
                                                             / 'Predictions.json'),
                                         seal_sha256=(other_seal if arm == 'MoA' else ledger)['sha256']))
    write_json(args.out/'Manifest.json', dict(inputs_sha256=inputs_sha, rows=manifest,
               scorer='rouge-score stemmed fmeasure', baseline_seal=ledger, moa_seal=other_seal,
               resamples=RECIPE['bootstrap'], test='two-sided source-clustered t, G-1 df'))
    if other_preds is not None:
        confusion = {domain: dict(Counter(pred['selected'] for row, pred in zip(rows, other_preds, strict=True)
                                          if row['domain'] == domain)) for domain in DOMAINS}
        write_json(args.out/'MoARouting.json', confusion)
    for name, baselines in [('R1C8', ('single', 'Domain')), ('R2C9', ('Top1',)),
                            *([('MoA', ('MoA',))] if args.moa else [])]:
        summary, diffs = compare(scores, baselines)
        if name == 'R2C9':
            summary = [item for item in summary if item['cohort'] == 'General']
            holm(summary)
        write_json(args.out/f'{name}.json', summary)
        csv_write(args.out/f'{name}-Pairs.csv', diffs)
        csv_write(args.out/f'{name}-Summary.csv', [{k: v for k, v in item.items() if k != 'group_delta'}
                                                  for item in summary])
    with (args.out/'Measurements.jsonl').open('x', encoding='utf-8') as stream:
        for item in long_rows:
            stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'predictions', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--routing', type=Path)
    parser.add_argument('--moa', type=Path)
    parser.add_argument('--part', choices=['RoutingDev', 'FinalTest'], required=True)
    export(parser.parse_args())


if __name__ == '__main__':
    main()

