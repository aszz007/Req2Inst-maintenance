"""Measure BF16 resources using ExpertTrain only and disposable adapters."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from exp10_shared_v1 import ARMS, RECIPE, input_rows, predict_row, references, source_fingerprint
from exp10_weighted_output import file_digest, quality_scorer, read_json, write_json
from shared_checkpoint import training_environment
from shared_models import (BASELINES, MODELS, base_identity, context, decoder_for, direct, gpu_place, load_training_base,
                           optimizer_step, parameters_per_rank, raw_features, train_example, training_adapter,
                           training_prompt)
from shared_data import prompt_for
from src.training.data_loader import InstructionDataCollator


def measure_step(base, cfg, rank, collate, example):
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    model = training_adapter(base, cfg, rank, False)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    schedule = get_cosine_schedule_with_warmup(optimizer, 0, 1)
    trace, _, tokens = optimizer_step(model, optimizer, schedule, params, collate, [example], 1,
                                      'cuda', cfg['max_grad_norm'])
    torch.cuda.synchronize()
    metrics = dict(trace, rank=rank, tokens=tokens, trainable=sum(p.numel() for p in params),
                   seconds=perf_counter() - started, peak_allocated=torch.cuda.max_memory_allocated(),
                   peak_reserved=torch.cuda.max_memory_reserved())
    metrics['tokens_per_second'] = tokens / metrics['seconds']
    return model, metrics


def probe(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Resource probe requires native CUDA BF16')
    recipe = read_json(RECIPE)
    cfg = recipe['training']
    args.work.mkdir(parents=True, exist_ok=False)
    args.device, args.precision, args.max_new_tokens = 'cuda', 'bf16', recipe['generation']['cap']
    rows, input_sha = input_rows(args.dataset, 'ExpertTrain')
    targets = references(args.dataset, 'ExpertTrain', rows)
    report = dict(status='running', scope='ExpertTrain resource measurements only',
                  inputs=input_sha, reference_sha256=file_digest(args.dataset / 'ExpertTrain/References.json'),
                  base=base_identity(args.base), implementation=source_fingerprint(),
                  environment=training_environment('cuda'), training={})
    path = args.work / 'Probe.json'
    write_json(path, report)
    try:
        run_probe(args, recipe, cfg, rows, targets, report, path)
    except Exception as exc:
        write_json(path, report | dict(status='failed', error=f'{type(exc).__name__}: {exc}'))
        raise
    write_json(path, report | dict(status='passed'))


def run_probe(args, recipe, cfg, rows, targets, report, report_path):
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    collate = InstructionDataCollator(tokenizer)
    limit = context(args.base)
    longest = {}
    for arm in MODELS:
        examples = ((row['row_id'], train_example(tokenizer, row, targets[row['row_id']], arm, limit))
                    for row in rows if arm not in MODELS[:3] or row['domain'] == arm)
        longest[arm] = max(examples, key=lambda pair: len(pair[1]['labels']))
    rank64_arm = max(MODELS[:-1], key=lambda arm: len(longest[arm][1]['labels']))
    with TemporaryDirectory(prefix='DisposableAdapters-', dir=args.work.resolve()) as temp:
        args.adapters = Path(temp)
        for arm in MODELS:
            torch.manual_seed(recipe['seed'])
            base = load_training_base(args.base, 'cuda', False)
            if base.config.model_type != 'qwen3' or base.config.hidden_size != 4096:
                raise ValueError('Probe requires the B3 Qwen3-8B base')
            per_rank = parameters_per_rank(base, cfg)
            rank = cfg['rank'] * (4 if arm == 'matched' else 1)
            row_id, example = longest[arm]
            print(f'Preparing probe adapter {arm} rank {rank}', flush=True)
            if arm in (rank64_arm, 'matched'):
                model, metrics = measure_step(base, cfg, rank, collate, example)
                if metrics['trainable'] != per_rank * rank:
                    raise ValueError(f'Probe parameter count mismatch for {arm}')
                report['training'][arm] = metrics | dict(row_id=row_id)
                write_json(report_path, report)
            else:
                model = training_adapter(base, cfg, rank, False)
            model.save_pretrained(args.adapters / f'{arm}_expert')
            del model, base
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        decoder = decoder_for(args, MODELS)
        longest_prompt = max(rows, key=lambda row: len(tokenizer.encode(
            prompt_for(row), add_special_tokens=False, truncation=False)))
        row = max(rows, key=lambda row: max(len(tokenizer.encode(
            training_prompt(row, arm), add_special_tokens=False, truncation=False))
            for arm in ('general', *BASELINES)))
        pair = [(longest_prompt['domain'], .6), ('general', .4)]
        with torch.inference_mode():
            started = perf_counter()
            gpu_place(decoder, tuple(name for name, _ in pair))
            dual = direct(decoder, prompt_for(longest_prompt), pair)
            torch.cuda.synchronize()
            report['dual'] = dict(row_id=longest_prompt['row_id'], seconds=perf_counter()-started,
                                  peak_allocated=torch.cuda.max_memory_allocated(),
                                  peak_reserved=torch.cuda.max_memory_reserved(),
                                  work=dual['work'], stop_reason=dual['stop_reason'])
            write_json(report_path, report)
            torch.cuda.reset_peak_memory_stats()
            gpu_place(decoder, ())
            _, feature_cost = raw_features(decoder, [row])
            probabilities = [0.02] * 4
            probabilities[MODELS.index(row['domain'])] = .60
            probabilities[MODELS.index('general')] = .36
            started = perf_counter()
            result = predict_row(decoder, row, prompt_for(row), probabilities, quality_scorer())
            torch.cuda.synchronize()
        if set(result['arms']) != set(ARMS):
            raise ValueError('Incomplete 14-arm resource probe')
        report['prediction'] = dict(row_id=row['row_id'], seconds=perf_counter()-started, features=feature_cost,
                                    peak_allocated=torch.cuda.max_memory_allocated(),
                                    peak_reserved=torch.cuda.max_memory_reserved(),
                                    arms={name: item.get('stop_reason') for name, item in result['arms'].items()},
                                    column_work={name: item['work'] for name, item in result['columns'].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'dataset', 'base'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    probe(parser.parse_args())
