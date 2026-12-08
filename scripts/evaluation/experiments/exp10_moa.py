"""Train, probe and seal the independent Req2Inst MoA baseline."""

import argparse
import os
import random
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from peft import PeftModel
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from exp10_shared_v1 import (  # noqa: E402
    RECIPE, bind, checkpoint, digest, file_digest, input_rows,
    read_json, read_seal, references, seal, source_fingerprint, write_json,
)
from shared_checkpoint import training_environment  # noqa: E402
from shared_models import (  # noqa: E402
    adapter_identity, base_identity, context, direct, load_training_base, train_example, training_prompt,
)
from src.routing.moa import DOMAINS, MoA  # noqa: E402
from src.routing.weighted_output import WeightedDecoder  # noqa: E402
from src.training.data_loader import InstructionDataCollator  # noqa: E402

CONFIG = ROOT / 'config/b3_moa.json'


def schedule_rows(rows, count, epochs, seed):
    rng = random.Random(seed)
    pools = {domain: sorted(row['row_id'] for row in rows if row['domain'] == domain) for domain in DOMAINS}
    epochs_order = []
    for _ in range(epochs):
        order = []
        for domain in DOMAINS:
            pool = pools[domain].copy()
            if count > len(pool):
                raise ValueError(f'Insufficient ExpertTrain coverage for {domain}')
            rng.shuffle(pool)
            order.extend(pool[:count])
        rng.shuffle(order)
        epochs_order.append(order)
    return epochs_order


def dataset_examples(args, tokenizer):
    rows, _ = input_rows(args.dataset, 'ExpertTrain')
    refs = references(args.dataset, 'ExpertTrain', rows)
    settings = args.settings
    order = schedule_rows(rows, settings['per_domain'], settings['epochs'], settings['seed'])
    by_id = {row['row_id']: row for row in rows}
    items = {rid: (DOMAINS.index(by_id[rid]['domain']),
                   train_example(tokenizer, by_id[rid], refs[rid], by_id[rid]['domain'], context(args.base)))
             for rid in sorted({rid for epoch in order for rid in epoch})}
    return order, items


def rng_state(device):
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if device == 'cuda' else None)


def save_state(path, value):
    path.mkdir(parents=True, exist_ok=True)
    pointer = path/'Current.json'
    old = read_json(pointer)['name'] if pointer.is_file() else None
    with NamedTemporaryFile(dir=path, prefix='State-', suffix='.pt', delete=False) as stream:
        file = Path(stream.name)
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    write_json(pointer, dict(name=file.name, sha256=file_digest(file)))
    if old and Path(old).name == old and old.startswith('State-') and old.endswith('.pt'):
        (path / old).unlink(missing_ok=True)


def read_state(path, identity):
    pointer = read_json(path/'Current.json')
    name = Path(pointer['name'])
    if name.name != pointer['name'] or not name.match('State-*.pt'):
        raise ValueError('Invalid MoA checkpoint filename')
    artifact = path / name
    if file_digest(artifact) != pointer['sha256']:
        raise ValueError('MoA checkpoint digest mismatch')
    state = torch.load(artifact, map_location='cpu', weights_only=True)
    if state['identity'] != identity:
        raise ValueError('MoA checkpoint identity mismatch')
    return state


def make_model(args):
    torch.manual_seed(args.settings['seed'])
    settings = args.settings
    model = MoA(load_training_base(args.base, args.device, args.mode == 'smoke'), args.adapters,
                settings['rank'], settings['alpha'], settings['dropout'])
    return model


def identity_for(args):
    training_artifacts = ('ExpertTrain/Inputs.json', 'ExpertTrain/References.json', 'Manifest.json')
    return dict(mode=args.mode, implementation=source_fingerprint() | {
                    str(path.relative_to(ROOT)): file_digest(path)
                    for path in (Path(__file__).resolve(), CONFIG, ROOT/'src/routing/moa.py')},
                settings=args.settings, base=base_identity(args.base),
                adapters=adapter_identity(args.adapters, DOMAINS),
                training={name: file_digest(args.dataset/name) for name in training_artifacts
                          if (args.dataset/name).is_file()},
                seed=args.settings['seed'])


def optimizer_step(model, optimizer, scheduler, collate, batch, micro_batch, settings):
    target_count = sum(int(item['labels'].ne(-100).sum()) for _, item in batch)
    optimizer.zero_grad(set_to_none=True)
    lm_meter = route_meter = 0.
    for start in range(0, len(batch), micro_batch):
        micro = batch[start:start + micro_batch]
        domains, items = zip(*micro)
        inputs = {key: tensor.to(model.device) for key, tensor in collate(items).items()}
        labels = torch.tensor(domains, device=model.device)
        lm, route = model.losses(**inputs, domain=labels)
        lp = lm / target_count
        rp = route / (len(model.routers) * len(batch))
        (lp + settings['eta'] * rp).backward()
        lm_meter += float(lp.detach())
        route_meter += float(rp.detach())
    grad = torch.nn.utils.clip_grad_norm_(model.expert_parameters().values(), settings['grad_clip'],
                                          error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return dict(lm_loss=lm_meter, route_loss=route_meter, grad_norm=float(grad))


@torch.inference_mode()
def peft_probe(args, examples):
    device_map = {'': args.device}
    original = PeftModel.from_pretrained(load_training_base(args.base, args.device, args.mode == 'smoke'),
                                        args.adapters/'text_expert', adapter_name='text',
                                        device_map=device_map).eval()
    for name in DOMAINS[1:]:
        original.load_adapter(args.adapters/f'{name}_expert', adapter_name=name, device_map=device_map)
    expected = {}
    for index, (_, item) in examples.items():
        prompt = item['input_ids'][item['labels'].eq(-100)].to(args.device)[None]
        original.set_adapter(DOMAINS[index])
        result = original(input_ids=prompt, use_cache=False, logits_to_keep=1).logits.float().cpu()
        expected[index] = (prompt.cpu(), result)
    return expected


@torch.inference_mode()
def check_probe_parity(model, expected, mode):
    model.eval()
    checks = {}
    atol, rtol = (1e-6, 1e-5) if mode == 'smoke' else (.0625, .01)
    for index, (ids, reference) in expected.items():
        ids = ids.to(model.device)
        hidden, _ = model.layers(ids, torch.ones_like(ids),
                                 torch.tensor([ids.size(1) - 1], device=model.device), forced=index)
        actual = model.base.lm_head(hidden[:, -1:]).float().cpu()
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
        if not actual.argmax(-1).equal(reference.argmax(-1)):
            raise ValueError(f'Forced expert changed the PEFT greedy token: {DOMAINS[index]}')
        checks[DOMAINS[index]] = dict(max_abs=float((actual-reference).abs().max()), atol=atol, rtol=rtol)
    return checks


def train(args, identity, probe=False):
    settings = args.settings
    if probe and (args.work/'Probe').exists():
        raise ValueError('MoA probe requires a new output directory')
    out = args.work / ('Probe' if probe else 'Training')
    binding = identity | dict(runtime=training_environment(args.device), micro_batch=args.micro_batch, probe=probe)
    bind(out/'Binding.json', binding)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    tokenizer.padding_side = 'right'
    collate = InstructionDataCollator(tokenizer)
    order, examples = dataset_examples(args, tokenizer)
    bind(out/'Orders.json', order)
    batch_size = settings['effective_batch']
    ids = [rid for epoch in order for rid in epoch]
    if len(ids) % batch_size:
        raise ValueError('MoA order must contain complete optimizer steps')
    total_steps = len(ids) // batch_size
    longest = {}
    if probe:
        all_rows, _ = input_rows(args.dataset, 'ExpertTrain')
        refs = references(args.dataset, 'ExpertTrain', all_rows)
        model_context = context(args.base)
        for row in all_rows:
            domain = DOMAINS.index(row['domain'])
            example = train_example(tokenizer, row, refs[row['row_id']], row['domain'], model_context)
            if domain not in longest or example['input_ids'].numel() > longest[domain][1]['input_ids'].numel():
                longest[domain] = (row, example)
        expected = peft_probe(args, longest)
        if args.device == 'cuda':
            torch.cuda.empty_cache()
    model = make_model(args).train()
    optimizer = torch.optim.AdamW(model.expert_parameters().values(), lr=settings['lr'],
                                  weight_decay=settings['weight_decay'])
    scheduler = get_cosine_schedule_with_warmup(optimizer, settings['warmup_steps'], total_steps)
    state_folder = out/'Resume'
    history = []
    elapsed = 0.
    if (state_folder/'Current.json').is_file():
        restored = read_state(state_folder, binding)
        model.load_expert_parameters(restored['parameters'])
        optimizer.load_state_dict(restored['optimizer'])
        scheduler.load_state_dict(restored['scheduler'])
        torch.set_rng_state(restored['rng']['cpu'])
        if args.device == 'cuda':
            torch.cuda.set_rng_state(restored['rng']['cuda'])
        history = restored['steps']
        elapsed = restored['seconds']
    if probe:
        parity = check_probe_parity(model, expected, args.mode)
        model.train()
        probe_batch = [(index % len(DOMAINS), longest[index % len(DOMAINS)][1]) for index in range(batch_size)]
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        result = optimizer_step(model, optimizer, scheduler, collate, probe_batch, args.micro_batch, settings)
        if args.device == 'cuda':
            torch.cuda.synchronize()
        step_seconds = perf_counter() - started
        state = dict(identity=binding, parameters=model.expert_parameters(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), rng=rng_state(args.device), steps=[result])
        save_state(state_folder, state)
        checked = read_state(state_folder, binding)
        model.load_expert_parameters(checked['parameters'])
        tokenizer.padding_side = 'left'
        pred, seconds = prediction(model.eval(), tokenizer, longest[2][0], settings['cap'])
        write_json(out/'Report.json', dict(peft_parity=parity, step=result, step_seconds=step_seconds,
                    sample_seconds=seconds,
                    planned_step_seconds=300 * step_seconds, planned_497_row_seconds=497 * seconds,
                    longest={DOMAINS[i]: dict(row_id=row['row_id'], tokens=ex['input_ids'].numel())
                             for i, (row, ex) in longest.items()},
                    peak_allocated=torch.cuda.max_memory_allocated() if args.device == 'cuda' else None,
                    peak_reserved=torch.cuda.max_memory_reserved() if args.device == 'cuda' else None,
                    memory_free_total=list(torch.cuda.mem_get_info()) if args.device == 'cuda' else None,
                    prediction=pred))
        return
    started = perf_counter()
    limit = total_steps if args.stop_after is None else min(total_steps, args.stop_after)
    for step in range(len(history), limit):
        batch = [examples[rid] for rid in ids[step * batch_size:(step + 1) * batch_size]]
        history.append(optimizer_step(model, optimizer, scheduler, collate, batch, args.micro_batch, settings))
        if (step + 1) % args.checkpoint_every == 0 or step + 1 == limit:
            save_state(state_folder, dict(identity=binding, parameters=model.expert_parameters(),
                       optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), steps=history,
                       rng=rng_state(args.device), seconds=elapsed + perf_counter() - started))
            print(f'MoA step {step + 1}/{total_steps}', flush=True)
    if len(history) == total_steps:
        write_json(out/'Final.json', dict(identity=identity, checkpoint=read_json(state_folder/'Current.json'),
                   steps=len(history), order_sha256=digest(order), trace=history,
                   seconds=elapsed + perf_counter() - started))


@torch.inference_mode()
def prediction(model, tokenizer, row, cap):
    prompt = training_prompt(row, row['domain'])
    decoder = WeightedDecoder(model, tokenizer, model.config.max_position_embeddings - cap, cap)
    encoded = decoder._encode([prompt])
    started = perf_counter()
    _, logits = model.layers(encoded.input_ids, encoded.attention_mask,
                             encoded.attention_mask.sum(-1) - 1)
    probabilities = logits[:, 0].float().softmax(-1)
    chosen = DOMAINS[int(probabilities[-1].argmax().item())]
    route_sec = perf_counter() - started
    result = direct(decoder, prompt, [(chosen, 1.)])
    seconds = perf_counter() - started
    return dict(output=result, selected=chosen, decisions=probabilities.argmax(-1).tolist(),
                probabilities=probabilities[-1].tolist(), route_seconds=route_sec,
                route_forward_calls=1, route_tokens=encoded.input_ids.numel(), seconds=seconds), seconds


def predict(args, identity):
    final = read_json(args.work/'Training/Final.json')
    out = args.work / args.part
    rows, inputs = input_rows(args.dataset, args.part)
    binding = identity | dict(partition=args.part, inputs=inputs, final_checkpoint=final['checkpoint'],
                              inference_runtime=training_environment(args.device))
    if final['identity'] != identity:
        raise ValueError('Final MoA model belongs to a different experiment')
    bind(out/'Binding.json', binding)
    if (out/'Seal.json').is_file():
        read_seal(out, rows, binding)
        return
    state_folder = args.work/'Training/Resume'
    if read_json(state_folder/'Current.json') != final['checkpoint']:
        raise ValueError('Current state differs from the sealed final checkpoint')
    model = make_model(args).eval()
    state = read_state(state_folder, read_json(args.work/'Training/Binding.json'))
    model.load_expert_parameters(state['parameters'])
    del state
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    tokenizer.padding_side = 'left'
    records = []
    for index, row in enumerate(rows):
        request = {key: row[key] for key in ('row_id', 'input_sha256', 'prompt_sha256')}

        def generate():
            if args.device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            result, _ = prediction(model, tokenizer, row, args.settings['cap'])
            if args.device == 'cuda':
                result['peak_bytes'] = torch.cuda.max_memory_allocated()
            return request | result

        records.append(checkpoint(out, index, request, generate))
    seal(out, binding, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'probe', 'predict'))
    for name in ('dataset', 'base', 'adapters', 'work'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--mode', choices=('smoke', 'server'), default='server')
    parser.add_argument('--approval', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--part', choices=('RoutingDev', 'FinalTest'), default='RoutingDev')
    parser.add_argument('--micro-batch', type=int, default=1)
    parser.add_argument('--checkpoint-every', type=int, default=25)
    parser.add_argument('--stop-after', type=int, help='Stop after a saved step for recovery testing')
    args = parser.parse_args()
    recipe = read_json(CONFIG)
    args.settings = recipe['train'] | (recipe['smoke'] if args.mode == 'smoke' else {})
    if args.micro_batch < 1 or args.micro_batch > args.settings['effective_batch'] or args.checkpoint_every < 1:
        parser.error('Invalid microbatch or checkpoint interval')
    if args.stop_after is not None and args.stop_after < 1:
        parser.error('Recovery stop must be a positive step')
    if args.mode == 'smoke':
        if (read_json(args.dataset/'Smoke.json') != {'synthetic': True, 'recipe': file_digest(RECIPE)}
                or read_json(args.base/'config.json')['hidden_size'] >= 512):
            parser.error('Smoke requires the synthetic tiny Qwen3 fixture')
        torch.set_num_threads(2)
    else:
        if args.device != 'cuda' or not torch.cuda.is_bf16_supported():
            parser.error('Official runs require CUDA BF16 support')
        if not args.approval:
            parser.error('Supply the existing approved candidate data manifest')
        approval = read_json(args.approval)
        if approval.get('status') != 'approved' or approval['manifest_sha256'] != file_digest(args.dataset/'Manifest.json'):
            parser.error('Candidate data manifest is not covered by this authorization')
        if args.part == 'FinalTest' and not approval.get('allow_final_test', False):
            parser.error('FinalTest requires explicit authorization')
        for domain in DOMAINS:
            ledger = read_json(args.adapters/f'{domain}.json')
            if ledger['weights'] != adapter_identity(args.adapters, [domain])[domain]:
                raise ValueError(f'Original BF16 training ledger mismatch: {domain}')
    identity = identity_for(args)
    if args.stage == 'predict':
        predict(args, identity)
    else:
        train(args, identity, probe=args.stage == 'probe')


if __name__ == '__main__':
    main()

