
"""Train and run the manifest-bound B3-Shared-v1 models."""

import math
from time import perf_counter

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from exp10_fusion_probe import tokenize
from exp10_fusion_v2 import place_adapters, scores_for
from exp10_weighted_output import EXPERTS, digest, file_digest, load_decoder, read_json, write_json
from models.prompt_templates.general_template import GeneralInstructionTemplate
from shared_checkpoint import TrainingCheckpoint
from shared_data import prompt_for
from src.routing.clause_fusion import ExpertPrefix
from src.routing.learned_router import HiddenStateExtractor, RouterMLP
from src.routing.mbr_fusion_v2 import FUSION_POOL, LOCAL_POOL, OLD_POOL, LocalDecoder, normalized_ranking
from src.routing.soft_router import merge_linear_adapters
from src.training.data_loader import InstructionDataCollator

BASELINES = ('single', 'modality', 'matched')
MODELS = (*EXPERTS, *BASELINES)


def training_prompt(row, arm):
    if arm in EXPERTS:
        return prompt_for(row)
    tag = f"[{row['domain'].upper()}]\n" if arm == 'modality' else ''
    system = GeneralInstructionTemplate.SYSTEM_PROMPT
    rules = GeneralInstructionTemplate.FORMAT_INSTRUCTIONS
    return (f'<|im_start|>system\n{tag}{system}<|im_end|>\n'
            f'<|im_start|>user\n{row["input"]}\n\n{rules}<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n\n</think>\n\n')


def context(base):
    return read_json(base / 'config.json')['max_position_embeddings']


def base_identity(base):
    allowed = {'.safetensors', '.json', '.jinja', '.txt'}
    return {p.name: file_digest(p) for p in sorted(base.iterdir()) if p.is_file() and p.suffix in allowed}


def adapter_identity(root, names=MODELS):
    return {name: {filename: file_digest(root / f'{name}_expert' / filename)
                   for filename in ('adapter_config.json', 'adapter_model.safetensors')} for name in names}


def train_example(tokenizer, row, reference, arm, maximum):
    prefix = tokenizer.encode(training_prompt(row, arm), add_special_tokens=False, truncation=False)
    answer = tokenizer.encode(reference, add_special_tokens=False, truncation=False)
    if not (prefix and answer) or tokenizer.eos_token_id is None:
        raise ValueError(f'Empty prompt or target, or missing EOS: {row["row_id"]}')
    if set(answer) & (set(tokenizer.all_special_ids) - {tokenizer.unk_token_id}):
        raise ValueError(f'Unexpected special token in target: {row["row_id"]}')
    target = [*answer, tokenizer.eos_token_id]
    ids = prefix + target
    if len(ids) > maximum:
        raise ValueError(f'Full prompt and target exceed context: {row["row_id"]}, {len(ids)} > {maximum}')
    return dict(input_ids=torch.tensor(ids), attention_mask=torch.ones(len(ids), dtype=torch.long),
                labels=torch.tensor([-100] * len(prefix) + target))


def load_training_base(path, device, smoke):
    dtype = torch.float32 if smoke else torch.bfloat16
    return AutoModelForCausalLM.from_pretrained(
        path, dtype=dtype, local_files_only=True, device_map={'': device})


def parameters_per_rank(base, cfg):
    count = sum(m.in_features + m.out_features for n, m in base.named_modules()
                if n.rsplit('.', 1)[-1] in cfg['target_modules'] and isinstance(m, torch.nn.Linear))
    if not count:
        raise ValueError('Missing configured LoRA target modules')
    return count


def training_adapter(base, cfg, rank, smoke):
    model = get_peft_model(base, LoraConfig(
        r=rank, lora_alpha=2 * rank if smoke else cfg['alpha'] * rank // cfg['rank'],
        lora_dropout=cfg['dropout'], target_modules=cfg['target_modules'], bias='none', task_type='CAUSAL_LM'))
    model.config.use_cache = False
    if not smoke:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    return model


def optimizer_step(model, optimizer, schedule, trainable, collate, items, micro_batch, device, max_grad_norm):
    denominator = sum(int((item['labels'] != -100).sum()) for item in items)
    optimizer.zero_grad(set_to_none=True)
    total_loss, padded_tokens = 0., 0
    for start in range(0, len(items), micro_batch):
        inputs = {key: value.to(device) for key, value in collate(items[start:start + micro_batch]).items()}
        padded_tokens += inputs['input_ids'].numel()
        count = int((inputs['labels'] != -100).sum())
        loss = model(**inputs).loss * (count / denominator)
        if not bool(torch.isfinite(loss)):
            raise ValueError('Non-finite loss')
        loss.backward()
        total_loss += float(loss.detach())
    gradient = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    schedule.step()
    return dict(loss=total_loss, gradient=float(gradient)), denominator, padded_tokens


def train_experts(args, rows, references, recipe, identity, micro_batch=1, checkpoint_every=25):
    """Use the repository collator with fixed-epoch answer-only LoRA training."""
    smoke = args.mode == 'smoke'
    cfg = recipe['training']
    rank, epochs, batch = (tuple(recipe['smoke'][k] for k in ('rank', 'epochs', 'effective_batch'))
                           if smoke else (cfg['rank'], cfg['epochs'], cfg['effective_batch']))
    if micro_batch < 1 or batch % micro_batch:
        raise ValueError('Microbatch must divide the effective batch')
    short_micro_batch = getattr(args, 'short_domain_micro_batch', None)
    if short_micro_batch is not None and (short_micro_batch < 1 or batch % short_micro_batch):
        raise ValueError('Text/Image microbatch must divide the effective batch')
    if checkpoint_every < 1:
        raise ValueError('Checkpoint interval must be positive')
    step_function = optimizer_step
    if getattr(args, 'answer_logits_only', False):
        from shared_perf import optimized_step
        step_function = optimized_step
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    collate = InstructionDataCollator(tokenizer)
    maximum = context(args.base)
    # Preflight every training sequence before changing any checkpoint.
    prepared = {}
    for arm in MODELS:
        subset = [row for row in rows if arm not in EXPERTS[:3] or row['domain'] == arm]
        prepared[arm] = [(r['row_id'], train_example(tokenizer, r, references[r['row_id']], arm, maximum))
                         for r in subset]
        if not subset:
            raise ValueError(f'No training rows for {arm}')
    counts, reports = {}, {}
    for arm, examples in prepared.items():
        arm_micro_batch = short_micro_batch if short_micro_batch is not None and arm in ('text', 'image') else micro_batch
        target = args.adapters / f'{arm}_expert'
        report_path = args.adapters / f'{arm}.json'
        signature = digest([identity, arm, arm_micro_batch])
        checkpoint = TrainingCheckpoint(args.adapters / 'Resume' / arm, signature)
        if report_path.exists():
            report = read_json(report_path)
            expected = adapter_identity(args.adapters, (arm,))[arm]
            if report['binding'] != signature or report['weights'] != expected:
                raise ValueError(f'Training resume mismatch: {arm}')
            counts[arm] = report['trainable']
            reports[arm] = report
            checkpoint.clear()
            continue
        torch.manual_seed(recipe['seed'])
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        base = load_training_base(args.base, args.device, smoke)
        base_count = sum(p.numel() for p in base.parameters())
        per_rank = parameters_per_rank(base, cfg)
        if arm == 'matched':
            current_rank, remainder = divmod(sum(counts[e] for e in EXPERTS), per_rank)
            if remainder or not current_rank:
                raise ValueError('The single adapter cannot exactly match expert parameters')
        else:
            current_rank = rank
        model = training_adapter(base, cfg, current_rank, smoke)
        trainable = [p for p in model.parameters() if p.requires_grad]
        counts[arm] = sum(p.numel() for p in trainable)
        if counts[arm] != current_rank * per_rank:
            raise ValueError(f'LoRA parameter mismatch: {arm}')
        optimizer = torch.optim.AdamW(trainable, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        steps_per_epoch = math.ceil(len(examples) / batch)
        steps = steps_per_epoch * epochs
        schedule = get_cosine_schedule_with_warmup(optimizer, math.ceil(steps * cfg['warmup_ratio']), steps)
        progress = checkpoint.restore(model, optimizer, schedule, args.device) or dict(
            step=0, tokens=0, target_tokens=0, padded_tokens=0, losses=[], seconds=0., peak_bytes=0)
        first_step = progress['step']
        if not 0 <= first_step <= steps or first_step != len(progress['losses']) or first_step != schedule.last_epoch:
            raise ValueError(f'Invalid optimizer step cursor: {arm}')
        previous_seconds = progress['seconds']
        print(f'Training {arm}: step {first_step}/{steps}, rank {current_rank}', flush=True)
        epoch_orders = []
        for epoch in range(epochs):
            order = torch.randperm(len(examples), generator=torch.Generator().manual_seed(
                recipe['seed'] + epoch)).tolist()
            epoch_orders.append([examples[i][0] for i in order])
            for offset in range(0, len(order), batch):
                step = epoch * steps_per_epoch + offset // batch + 1
                if step <= first_step:
                    continue
                items = [examples[i][1] for i in order[offset:offset + batch]]
                trace, target_tokens, padded_tokens = step_function(
                    model, optimizer, schedule, trainable, collate, items, arm_micro_batch,
                    args.device, cfg['max_grad_norm'])
                progress['step'] = step
                progress['tokens'] += sum(len(item['labels']) for item in items)
                progress['target_tokens'] += target_tokens
                progress['padded_tokens'] += padded_tokens
                progress['losses'].append(trace)
                if args.device == 'cuda':
                    progress['peak_bytes'] = max(progress['peak_bytes'], torch.cuda.max_memory_allocated())
                if step % checkpoint_every == 0 or step == steps:
                    progress['seconds'] = previous_seconds + perf_counter() - started
                    checkpoint.save(model, optimizer, schedule, progress, args.device)
                    print(f'{arm} checkpoint {step}/{steps} loss={trace["loss"]:.6f}', flush=True)
        model.save_pretrained(target)
        report = dict(binding=signature, weights=adapter_identity(args.adapters, (arm,))[arm], rank=current_rank,
                      trainable=counts[arm], sample_exposures=len(examples) * epochs, steps=steps,
                      tokens=progress['tokens'], target_tokens=progress['target_tokens'],
                      padded_tokens=progress['padded_tokens'], epoch_orders=epoch_orders,
                      optimizer_trace=progress['losses'], seconds=previous_seconds + perf_counter()-started,
                      dense_linear_flops_estimate=(4 * base_count + 6 * counts[arm]) * progress['padded_tokens'],
                      peak_bytes=progress['peak_bytes'] if args.device == 'cuda' else None,
                      prompts={rid: digest(data['input_ids'][data['labels'] == -100].tolist())
                               for rid, data in examples}, mode=args.mode)
        write_json(report_path, report)
        checkpoint.clear()
        reports[arm] = report
        del schedule, optimizer, trainable, model, base
        if args.device == 'cuda':
            torch.cuda.empty_cache()
        print(f'Trained {arm}: {steps} optimizer steps, rank {current_rank}', flush=True)
    return reports


def decoder_for(args, names=EXPERTS):
    args.max_prompt_tokens = context(args.base) - args.max_new_tokens
    return load_decoder(args, names)


def raw_features(decoder, rows):
    tokenizer, model = decoder.tokenizer, decoder.model
    raw = [r['input'] for r in rows]
    lengths = [len(tokenizer.encode(value, add_special_tokens=True, truncation=False)) for value in raw]
    if max(lengths) > model.config.max_position_embeddings:
        raise ValueError('Full raw routing input exceeds model context')
    start = perf_counter()
    with model.disable_adapter():
        features = HiddenStateExtractor(model, tokenizer, max_length=None).extract(raw, batch_size=1)
    if not np.isfinite(features).all() or not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-5):
        raise ValueError('Invalid raw routing embeddings')
    return features, dict(tokens=lengths, calls=len(rows), seconds=perf_counter()-start)


def fit_router(features, quality, indexes, recipe, device):
    cfg = recipe['router']
    torch.manual_seed(recipe['seed'])
    router = RouterMLP(input_dim=features.shape[1], device=device)
    device = router.device
    x = torch.as_tensor(features[indexes], dtype=torch.float32, device=device)
    q = torch.as_tensor(quality[indexes], dtype=torch.float32, device=device)
    targets = (q / cfg['temperature']).softmax(-1)
    optimizer = torch.optim.AdamW(router.model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    generator = torch.Generator().manual_seed(recipe['seed'])
    router.model.train()
    for _ in range(cfg['epochs']):
        for batch in torch.randperm(len(indexes), generator=generator).split(cfg['batch']):
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(router.model(x[batch]), targets[batch]).backward()
            optimizer.step()
    router.model.eval()
    return router


def route(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    if len(p) != 4 or not np.isfinite(p).all() or min(p) < 0 or abs(sum(p)-1) > 1e-5:
        raise ValueError('Invalid routing probabilities')
    order = sorted(range(4), key=lambda i: (-p[i], i))
    a, b = order[:2]
    return dict(probabilities=dict(zip(EXPERTS, map(float, p), strict=True)),
                pair=[EXPERTS[a], EXPERTS[b]], weights=[float(p[i]/(p[a]+p[b])) for i in (a, b)],
                general_rank=order.index(3)+1)


@torch.inference_mode(False)
def gpu_place(decoder, experts):
    if decoder.device.type == 'cuda':
        return place_adapters(decoder, set(experts))
    return None


@torch.inference_mode()
def direct(decoder, prompt, weighted):
    # The same decoder and stop rules apply to all experts and comparison arms.
    active = [(name, w) for name, w in weighted if w > 0]
    experts = list(dict.fromkeys(name for name, _ in active))
    if not 1 <= len(experts) <= 2:
        raise ValueError('Direct decoding requires one or two experts')
    engine = LocalDecoder(decoder, prompt, experts[0])
    weight = active[1][1] if len(experts) == 2 else 0.
    decoder.offload_kv = bool(getattr(decoder, 'offload_dual_kv', False) and
                              (len(experts) == 2 or getattr(decoder, 'offload_long_single', False)))
    try:
        result, _, _ = engine.generate(experts, weight, measure_fusion=True)
        result['kv_offloaded'] = decoder.offload_kv
        result['prefill_chunk_tokens'] = getattr(decoder, 'prefill_chunk_tokens', None)
    finally:
        decoder.offload_kv = False
    return dict(result, visible_text=result['text'].strip(),
                raw_text=engine.decode(result['raw_token_ids']), work=engine.work)


def four_columns(decoder, prompt):
    columns = {}
    for name in EXPERTS:
        gpu_place(decoder, (name,))
        columns[name] = direct(decoder, prompt, [(name, 1.)]) | dict(
            expert=name, prompt_sha256=digest(prompt))
    return columns


def merged(decoder, prompt, weighted):
    model = decoder.model
    original = model.active_adapter
    name = 'shared_linear'
    active = [e for e, weight in weighted if weight > 0]
    assert active and name not in model.peft_config
    gpu_place(decoder, active)
    start = perf_counter()
    if len(weighted) == 1 or len({e for e, _ in weighted}) == 1:
        return direct(decoder, prompt, [(active[0], 1.)]) | {'merge_seconds': 0.}
    try:
        with torch.inference_mode(False), torch.no_grad():
            merge_linear_adapters(model, dict(weighted), name)
        if decoder.device.type == 'cuda':
            gpu_place(decoder, (name,))
            torch.cuda.synchronize(decoder.device)
        seconds = perf_counter()-start
        return direct(decoder, prompt, [(name, 1.)]) | {'merge_seconds': seconds}
    finally:
        with torch.inference_mode(False):
            if name in model.peft_config:
                model.delete_adapter(name)
            model.set_adapter(original)
        if model.active_adapter != original or name in model.peft_config:
            raise RuntimeError('Merged adapter was not cleared or prior adapter was not restored')


def direct_arms(decoder, row, prompt, probabilities, columns=None):
    decision = route(probabilities)
    a, b = decision['pair']
    weighted = list(zip((a, b), decision['weights'], strict=True))
    columns = columns or four_columns(decoder, prompt)
    gpu_place(decoder, (a, b))
    arms = {'Top1': columns[a], 'Domain': columns[row['domain']], 'General-only': columns['general']}
    reused = {key: 'FourColumns' for key in arms}
    arms['Top2-weighted'] = direct(decoder, prompt, weighted)
    if getattr(decoder, 'offload_dual_kv', False):
        print(f'GPU {row["row_id"]} weighted: {arms["Top2-weighted"]["stop_reason"]}', flush=True)
    arms['Top2-equal'] = direct(decoder, prompt, [(a, .5), (b, .5)])
    if getattr(decoder, 'offload_dual_kv', False):
        print(f'GPU {row["row_id"]} equal: {arms["Top2-equal"]["stop_reason"]}', flush=True)
    arms['SoftRouter'] = merged(decoder, prompt, weighted)
    return arms, decision | dict(domain_match=a == row['domain'],
                                 top2_domain=row['domain'] in (a, b), reused=reused)


def diagnostic_arms(decoder, row, prompt, rouge):
    domain = row['domain']
    gpu_place(decoder, (domain, 'general'))
    engine = LocalDecoder(decoder, prompt, domain)
    slots = engine.legacy_domain_slots()
    scans, unresolved = engine.scan(slots['D0'], ('general',))
    if unresolved:
        raise ValueError(f'Unresolved v2 scan positions: {unresolved}')
    attempts = {}
    for helper, names in [('local', ('L1', 'L2')), ('general', ('F1', 'F2'))]:
        new, attempts[helper] = engine.local_pool_slots(
            slots['D0'], scans[helper], None if helper == 'local' else helper)
        slots.update(zip(names, new, strict=True))
    failures = {}
    scores = scores_for(engine, slots, slots, domain, {}, failures)
    start = perf_counter()
    rankings = {arm: normalized_ranking(slots, pool, rouge, scores=scores, allowed=allowed)
                for arm, pool, allowed in (
                    ('E7', OLD_POOL, None), ('E7-local', LOCAL_POOL, None), ('E8', FUSION_POOL, None),
                    ('E10', FUSION_POOL, {'D0', 'D1'}), ('D0-D1', ('D0', 'D1'), None))}
    arms = {}
    for arm, rank in rankings.items():
        chosen = rank['choice']
        if chosen is None:
            arms[arm] = dict(text='', visible_text='', raw_text='', stop_reason='failed')
        else:
            result = slots[chosen]
            arms[arm] = dict(result, visible_text=result['text'].strip(), slot=chosen,
                             raw_text=engine.decode(result['raw_token_ids']))
    return arms, dict(slots=slots, rankings=rankings, attempts=attempts, work=engine.work,
                      scoring_failures=failures, rerank_seconds=perf_counter()-start)


@torch.inference_mode()
def verify_long_input(decoder, row):
    model = decoder.model.get_base_model().model
    tokenizer = decoder.tokenizer
    seen = []

    def collect(_model, _args, kw):
        seen.extend(kw['input_ids'].tolist())

    prompt = prompt_for(row)
    expected_raw = tokenizer.encode(row['input'], add_special_tokens=True, truncation=False)
    expected_prompt = tokenizer.encode(prompt, add_special_tokens=False, truncation=False)
    measured = {}
    with model.register_forward_pre_hook(collect, with_kwargs=True):
        gpu_place(decoder, ('uml',))
        torch.cuda.empty_cache() if decoder.device.type == 'cuda' else None
        _, measured['routing'] = raw_features(decoder, [row])
        if seen != [expected_raw]:
            raise ValueError('Actual router input differs from full tokenization')
        for expert in ('uml', 'general'):
            gpu_place(decoder, (expert,))
            seen.clear()
            t = perf_counter()
            state = ExpertPrefix(decoder, expert, prompt)
            if seen != [expected_prompt] or state.cache.get_seq_length() != len(expected_prompt):
                raise ValueError(f'Actual {expert} input differs from full tokenization')
            measured[expert] = dict(tokens=len(expected_prompt), digest=digest(seen[0]), seconds=perf_counter()-t)
            del state
    return measured


def gpu_smoke(args, rows, directory, historical_router, identity):
    from exp10_fusion_v2 import load_router

    decoder = decoder_for(args)
    decoder.offload_dual_kv = args.offload_kv
    decoder.model.eval()
    selected = [min((r for r in rows if r['domain'] == d), key=lambda r: r['row_id'])
                for d in EXPERTS[:3]]
    longest = min((r for r in rows if r['domain'] == 'uml'), key=lambda r: (
        -len(decoder.tokenizer.encode(prompt_for(r), add_special_tokens=False)), r['row_id']))
    selected = list({r['row_id']: r for r in [*selected, longest]}.values())
    path = directory / 'LongInput.json'
    if path.exists():
        long = read_json(path)
        if long['binding'] != digest(identity) or long['row_id'] != longest['row_id']:
            raise ValueError('Long-input smoke resume identity mismatch')
    else:
        write_json(path, dict(row_id=longest['row_id'], binding=digest(identity),
                              measured=verify_long_input(decoder, longest)))
    router, _ = load_router(historical_router, decoder)
    records = []
    for i, row in enumerate(selected):
        path = directory / f'{i+1:02d}.json'
        if path.exists():
            envelope = read_json(path)
            if envelope['sha256'] != digest(envelope['record']) or envelope['binding'] != digest(identity):
                raise ValueError(f'Smoke resume mismatch: {path}')
            if envelope['record']['row_id'] != row['row_id']:
                raise ValueError('Smoke row mismatch')
            item = envelope['record']
            # The original local smoke shards predate the explicit column tags.
            # Retain their immutable contents and carry the shard's hash in the new seal.
            if all('expert' not in cell for cell in item['columns'].values()):
                item = item | dict(source_shard_sha256=file_digest(path), columns={
                    name: cell | dict(expert=name, prompt_sha256=item['prompt_sha256'])
                    for name, cell in item['columns'].items()})
            records.append(item)
            continue
        torch.cuda.reset_peak_memory_stats()
        prompt = prompt_for(row)
        decoder.offload_long_single = args.offload_kv and row['row_id'] == longest['row_id']
        decoder.prefill_chunk_tokens = 256 if decoder.offload_long_single else None
        gpu_place(decoder, ())
        features, route_cost = raw_features(decoder, [row])
        print(f'GPU {row["row_id"]} routed {route_cost["tokens"][0]} tokens', flush=True)
        columns = {}
        for expert in EXPERTS:
            cell_path = directory / 'Columns' / f'{i+1:02d}-{expert}.json'
            key = digest([identity, row['row_id'], row['input_sha256'], row['prompt_sha256'], expert])
            if cell_path.exists():
                saved = read_json(cell_path)
                if saved['binding'] != key or saved['sha256'] != digest(saved['cell']):
                    raise ValueError(f'GPU column hash mismatch: {cell_path}')
                columns[expert] = saved['cell']
            else:
                gpu_place(decoder, (expert,))
                cell = direct(decoder, prompt, [(expert, 1.)]) | dict(
                    expert=expert, prompt_sha256=digest(prompt))
                columns[expert] = cell
                write_json(cell_path, dict(binding=key, cell=cell, sha256=digest(cell)))
            print(f'GPU {row["row_id"]} {expert}: {columns[expert]["stop_reason"]}', flush=True)
        arms, decision = direct_arms(decoder, row, prompt, router.predict_proba(features)[0], columns)
        record = dict(row_id=row['row_id'], input_sha256=row['input_sha256'],
                      prompt_sha256=row['prompt_sha256'], columns=columns, arms=arms, routing=decision,
                      peak_bytes=torch.cuda.max_memory_allocated(), route_cost=route_cost)
        write_json(path, dict(binding=digest(identity), record=record, sha256=digest(record)))
        records.append(record)
        print(f'GPU smoke {i+1}/{len(selected)}: {row["row_id"]}', flush=True)
    return records
