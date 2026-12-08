"""Trace token likelihoods for sealed B3-MBR-v1 candidates without references."""

import argparse
import json
import math
import re
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch

from exp10_anchored_fusion import general_prompts, mbr_manifest, verify_mbr_outputs
from exp10_weighted_output import (
    DOMAINS, ROOT, build_prompts, digest, environment, file_digest, load_decoder, model_assets, read_json, write_json,
)
from src.routing.mbr_fusion import POOLS


COHORTS = {
    'Development': ('AnchoredDiagnostic', 'validation', 'ValidationReferences.json'),
    'Replay': ('AnchoredConfirmation', 'test', 'TestReferences.json'),
}
VIEWS = ('D', 'G', 'G_native', 'Unified', 'Base')
SLOTS = tuple(dict.fromkeys((*POOLS['A'], *POOLS['B'])))
FIXED = re.compile(r'^[ \t]*(?:Definition:[ \t]*(?:In this task,[ \t]*)?|Emphasis & Caution:|Things to Avoid:)', re.M)
UNIFIED_SHA = 'f02d5a5c73de73956969a6a4da780b37a0fbe51baf70884993449115447a8a42'


def read_cohorts(weighted):
    for name, (folder, split, _) in COHORTS.items():
        manifest_path = weighted / folder / 'Manifest.json'
        manifest, splits = mbr_manifest(manifest_path)
        source = weighted / 'MBR/v1' / name / 'Run01'
        run = read_json(source / 'Run.json')
        binding = run['context']['binding']
        prompts = build_prompts(splits)
        if (run['context']['split'] != split or binding['manifest_sha256'] != digest(manifest)
                or binding['prompt_sha256'] != digest(prompts)
                or run['context']['manifest_file_sha256'] != file_digest(manifest_path)):
            raise ValueError(f'Frozen manifest or prompts differ in {name}')
        rows = splits[split]
        _, candidates = verify_mbr_outputs(source, run, rows)
        yield name, rows, candidates, prompts, source, run


def coverage(row):
    if row['domain'] != 'uml':
        return {}
    data = json.loads(row['input'])
    return {'use_cases': [case['name'] for case in data['use_cases']],
            'system': data.get('system_boundary', {}).get('name', '')}


def prompts_for(row):
    return (build_prompts({row['split']: [row]})[row['id']],
            general_prompts([row])[row['id']]['general'])


def masked_row(row):
    return dict(row, input='[Input omitted]' if row['domain'] == 'text' else '{}')


def relation_probe(row):
    """Use two observed relations with consistent edits to both JSON representations."""
    if row['id'].startswith('1cb2d12ca1'):
        main, other, original, alternative = 'Selective Sync', 'Scan Virus', 'include', 'extend'
    elif row['id'].startswith('ad41cce471'):
        main, other, original, alternative = 'Send Push', 'Analyze Performance', 'extend', 'include'
    else:
        return None
    data = json.loads(row['input'])
    original_from, original_to = (main, other) if original == 'include' else (other, main)
    edge, = [edge for edge in data['relationships'] if
             (edge['from'], edge['to'], edge['type']) == (original_from, original_to, original)]
    for case in data['use_cases']:
        if case['name'] in (main, other) and re.search(r'\b(?:includes?|extends?|mandatory|optional)\b',
                                                       case['description'], re.I):
            raise ValueError('Relationship also appears in a use case description')
    replacement = (f'{main} includes {other} as a mandatory step.' if alternative == 'include'
                   else f'{other} optionally extends {main}.')
    edge.update({'from': original_to, 'to': original_from, 'type': alternative, 'description': replacement})
    sentences = re.split(r'(?<=[.!?])\s+', data['overall_description'])
    indices = [i for i, sentence in enumerate(sentences)
               if main in sentence and other in sentence and original in sentence.casefold()]
    if len(indices) != 1:
        raise ValueError('Expected one redundant relationship description')
    sentences[indices[0]] = replacement
    data['overall_description'] = ' '.join(sentences)
    prefix = f'Definition: In this task, implement {main}.\nEmphasis & Caution: Treat {other} as'
    completions = {word: f'{prefix} {article}{word}' for article, word in
                   (('a ', 'mandatory'), ('an ', 'optional'))}
    return dict(row, input=json.dumps(data, ensure_ascii=False, separators=(',', ':'))), completions, original


def tokenize(tokenizer, text):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded.input_ids
    if not ids or tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) != text:
        raise ValueError(f'Visible candidate does not round trip: {text[:60]!r}')
    spans = [match.span() for match in FIXED.finditer(text)]
    content = [not (end > start and any(lo <= start and end <= hi for lo, hi in spans))
               for start, end in encoded.offset_mapping]
    return dict(ids=ids, offsets=encoded.offset_mapping, content=content)


def common_prefix(sequences):
    for index, tokens in enumerate(zip(*sequences)):
        if len(set(tokens)) > 1:
            return index
    return min(map(len, sequences))


def trace_continuations(decoder, prompt, expert, sequences, chunk_size):
    """Reuse one prompt KV cache and score each observed continuation causally."""
    model = decoder.model
    encoded = decoder._encode([prompt])
    if expert is not None:
        model.set_adapter(expert)
    context = model.disable_adapter() if expert is None else nullcontext()
    with context:
        out = model(**encoded, use_cache=True, logits_to_keep=1, return_dict=True)
        cache = out.past_key_values
        prefix_length = cache.get_seq_length()
        first = out.logits[0, -1].float().log_softmax(-1)
        del out
        traces = {}
        for key, ids in sequences.items():
            parts = [first[ids[0]].reshape(1)]
            try:
                for start in range(1, len(ids), chunk_size):
                    end = min(start + chunk_size, len(ids))
                    previous = torch.tensor([ids[start - 1:end - 1]], device=decoder.device)
                    position = torch.arange(prefix_length + start - 1, prefix_length + end - 1,
                                            device=decoder.device)
                    out = model(input_ids=previous, attention_mask=encoded.attention_mask.new_ones(
                        (1, prefix_length + end - 1)), position_ids=position[None], cache_position=position,
                        past_key_values=cache, use_cache=True, logits_to_keep=0, return_dict=True)
                    targets = torch.tensor(ids[start:end], device=decoder.device)
                    # Normalize in float32 without also keeping a vocabulary-sized log-softmax buffer.
                    logits = out.logits[0].float()
                    parts.append(logits.gather(1, targets[:, None]).flatten() - logits.logsumexp(-1))
                    del out, logits
                traces[key] = torch.cat(parts).tolist()
                if not all(map(math.isfinite, traces[key])):
                    raise ValueError(f'Non-finite token likelihood for {key}')
            finally:
                cache.crop(prefix_length)
    return traces


@torch.inference_mode()
def trace_row(decoder, row, candidates, prompt, chunk_size):
    slots = candidates['slots']
    tokenizations = {}
    slot_map = {}
    exact = {}
    for name in SLOTS:
        text = slots[name]['text']
        representative = exact.setdefault(text, name)
        slot_map[name] = representative
        if name == representative:
            tokens = tokenize(decoder.tokenizer, text)
            if set(tokens['ids']) & decoder.stop_ids:
                raise ValueError('Visible continuation contains a stop token')
            tokenizations[name] = tokens
    shared, native = prompts_for(row)
    if shared != prompt:
        raise ValueError('Rebuilt domain prompt differs')
    masked, masked_native = prompts_for(masked_row(row))
    model_sources = (row['domain'], 'general', 'general', 'unified', None)
    seqs = {key: value['ids'] for key, value in tokenizations.items()}
    relation = relation_probe(row)
    prompts = [(shared, native), (masked, masked_native)]
    relation_tokens = None
    if relation:
        changed, completions, original = relation
        prompts.append(prompts_for(changed))
        relation_tokens = {key: tokenize(decoder.tokenizer, value) for key, value in completions.items()}
        seqs.update({f'contrast_{key}': value['ids'] for key, value in relation_tokens.items()})
    traces = {}
    for condition, (domain_prompt, general_prompt) in zip(('original', 'masked', 'counterfactual'), prompts):
        condition_seqs = (seqs if condition != 'counterfactual' else
                          {key: ids for key, ids in seqs.items() if key.startswith('contrast_')})
        traces[condition] = {view: trace_continuations(
            decoder, general_prompt if view == 'G_native' else domain_prompt, expert, condition_seqs, chunk_size)
            for view, expert in zip(VIEWS, model_sources, strict=True)}
    result = dict(id=row['id'], domain=row['domain'], group_id=row['group_id'], slots=slot_map,
                  tokens=tokenizations, traces=traces, coverage=coverage(row),
                  prompt_sha256=[list(map(digest, pair)) for pair in prompts])
    if relation:
        result['contrast'] = dict(original_relation=original, changed_input=changed['input'],
                                  completions=completions, tokens=relation_tokens)
    return result


def smoke(args):
    args.helper_adapter = None
    decoder = load_decoder(args, ('text',))
    decoder.model.load_adapter(args.unified, adapter_name='unified', local_files_only=True)
    prompt = 'For this task:'
    ids = decoder.tokenizer.encode('Definition: In this task, retain all relevant details.', add_special_tokens=False)
    encoded = decoder._encode([prompt])
    with torch.inference_mode():
        for adapter in ('text', 'unified', None):
            actual = trace_continuations(decoder, prompt, adapter, {'a': ids, 'b': ids[:3]}, 2)
            if adapter is not None:
                decoder.model.set_adapter(adapter)
            context = decoder.model.disable_adapter() if adapter is None else nullcontext()
            with context:
                joined = torch.cat((encoded.input_ids, torch.tensor([ids[:-1]])), dim=1)
                logits = decoder.model(input_ids=joined, use_cache=False).logits[0, -len(ids):].float()
                expected = logits.log_softmax(-1).gather(1, torch.tensor(ids)[:, None]).flatten().tolist()
            torch.testing.assert_close(torch.tensor(actual['a']), torch.tensor(expected), atol=2e-5, rtol=1e-6)
            torch.testing.assert_close(torch.tensor(actual['b']), torch.tensor(expected[:3]), atol=2e-5, rtol=1e-6)
    print('Small CPU model: first token alignment, chunked continuation and cache rollback match full scoring.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'adapters', 'unified'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--weighted', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--chunk-size', type=int, default=32)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.max_prompt_tokens, args.max_new_tokens = 4096, 450
    if args.smoke:
        args.device, args.precision = 'cpu', 'fp32'
        smoke(args)
        return
    if not args.weighted or not args.out or args.chunk_size < 1:
        parser.error('--weighted, --out and a positive chunk size are required')
    args.device, args.precision = 'cuda', 'nf4'
    torch.manual_seed(1205)
    assets = model_assets(args)
    cohorts = list(read_cohorts(args.weighted))
    for name, rows, candidates, prompts, _, run in cohorts:
        if run['context']['binding']['assets'] != assets:
            raise ValueError(f'GPU assets differ from frozen v1 {name}')
    if [len(item[1]) for item in cohorts] != [9, 12]:
        raise ValueError('Expected the 9 development and 12 replay samples')
    for path in (args.unified, *(args.adapters / f'{name}_expert' for name in (*DOMAINS, 'general'))):
        if read_json(path / 'adapter_config.json')['r'] != 64:
            raise ValueError(f'Expected a rank-64 adapter: {path}')
    unified = {name: file_digest(args.unified / name) for name in ('adapter_config.json', 'adapter_model.safetensors')}
    if unified['adapter_model.safetensors'] != UNIFIED_SHA:
        raise ValueError('Unified adapter differs from the weight inventory')
    binding = dict(assets=assets, unified=unified, sources={name: file_digest(path / 'Run.json')
                    for name, _, _, _, path, _ in cohorts}, chunk_size=args.chunk_size,
                   model_paths={key: str(getattr(args, key).resolve()) for key in ('base', 'adapters', 'unified')},
                   implementation={str(path.relative_to(ROOT)): file_digest(path) for path in
                                   (Path(__file__).resolve(), Path(__file__).with_name('exp10_weighted_output.py').resolve(),
                                    Path(__file__).with_name('exp10_anchored_fusion.py').resolve(),
                                    ROOT / 'src/routing/weighted_output.py', ROOT / 'src/routing/mbr_fusion.py',
                                    *sorted((ROOT / 'models/prompt_templates').glob('*.py')))},
                   runtime=environment(args), seed=1205, precision=args.precision, views=list(VIEWS))
    path = args.out / 'Run.json'
    run = read_json(path) if path.exists() else dict(binding=binding, command=sys.argv, frozen=False)
    if run['binding'] != binding:
        raise ValueError('Existing P0 ledger has a different binding')
    if run['frozen']:
        if any(file_digest(args.out / file) != checksum for file, checksum in run['outputs'].items()):
            raise ValueError('Invalid frozen P0 output digests')
        print('Verified existing frozen P0 traces.')
        return
    write_json(path, run)
    started = perf_counter()
    decoder = load_decoder(args)
    decoder.model.load_adapter(args.unified, adapter_name='unified', local_files_only=True)
    decoder.model.eval()
    torch.cuda.synchronize()
    run.setdefault('load_seconds', perf_counter() - started)
    signature = digest(binding)
    outputs = {}
    for name, rows, candidates, prompts, _, source_run in cohorts:
        if digest({row['id']: decoder._encode([prompts[row['id']]]).input_ids[0].tolist()
                   for row in rows}) != source_run['wrapped_prompts_sha256']:
            raise ValueError(f'Encoded prompt identity mismatch in {name}')
        for index, (row, candidate) in enumerate(zip(rows, candidates, strict=True), 1):
            relative = Path(name) / f'{index:02d}.json'
            shard_path = args.out / relative
            if shard_path.exists():
                shard = read_json(shard_path)
                if shard['signature'] != signature or shard['id'] != row['id']:
                    raise ValueError(f'Invalid existing shard: {shard_path}')
            else:
                print(f'{name} {index}/{len(rows)} {row["domain"]} {row["id"][:10]} started', flush=True)
                torch.cuda.reset_peak_memory_stats(decoder.device)
                started = perf_counter()
                shard = trace_row(decoder, row, candidate, prompts[row['id']], args.chunk_size)
                torch.cuda.synchronize()
                shard.update(signature=signature, seconds=perf_counter() - started,
                             cuda_peak_bytes=torch.cuda.max_memory_allocated(decoder.device))
                write_json(shard_path, shard)
                print(f'{name} {index}/{len(rows)} {shard["seconds"]:.1f}s', flush=True)
            outputs[relative.as_posix()] = file_digest(shard_path)
    write_json(path, dict(run, frozen=True, outputs=outputs))


if __name__ == '__main__':
    main()
