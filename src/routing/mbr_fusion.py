"""Candidate generation and minimum Bayes risk selection for B3-MBR-v1."""

import math
import re
from collections import Counter
from time import perf_counter

import torch

from src.routing.clause_fusion import ExpertPrefix
from src.routing.soft_router import merge_linear_adapters
from src.routing.weighted_output import combine_scores


TITLES = ('Definition', 'Emphasis & Caution', 'Things to Avoid')
HEADER = re.compile(r'^[ \t]*(Definition|Emphasis & Caution|Things to Avoid):', re.M)
CLAUSE_END = re.compile(r'[.!?;\n]+')
SECTION_WEIGHTS = (0.45, 0.40, 0.15)
POOLS = {'A': ('D0', 'D1', 'D2', 'D3'), 'B': ('D0', 'D1', 'P1', 'P2')}
ARMS = ('E0', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'A-seg', 'A-seg-DG',
        'General-only', 'logit_equal', 'logit_45')


def sections(text):
    headers = list(HEADER.finditer(text))
    if tuple(h[1] for h in headers) != TITLES or text[:headers[0].start()].strip():
        return None
    values = tuple(text[h.end():headers[i + 1].start() if i < 2 else len(text)].strip()
                   for i, h in enumerate(headers))
    return values if all(values) else None


def repetition_cut(text, *, finished=False):
    """Return the character offset of the first adjacent repeated Avoid clause."""
    matches = [m for m in HEADER.finditer(text) if m[1] == TITLES[-1]]
    if not matches:
        return None
    begin = matches[0].end()
    ends = [m.end() for m in CLAUSE_END.finditer(text, begin)]
    if finished:
        ends.append(len(text))
    previous = None
    for end in ends:
        clause = ' '.join(text[begin:end].rstrip(' \t\r\n.!?;').casefold().split())
        if clause:
            if previous == clause:
                return begin
            previous = clause
        begin = end
    return None


def text_key(text):
    return '\n'.join(' '.join(line.split()) for line in text.replace('\r\n', '\n').split('\n')).strip('\n')


def unique_slots(slots, names):
    unique = {}
    for name in names:
        key = text_key(slots[name]['text'])
        unique.setdefault(key, []).append(name)
    return list(unique.values())


def risk_ranking(slots, groups, rouge, *, helper, segmented):
    """Score each unique output under a single distribution, including its own mass."""
    names = [group[0] for group in groups if slots[group[0]].get('log_probs')]
    texts = [slots[name]['text'] for name in names]
    parsed = [sections(text) for text in texts] if segmented else []
    fallback = segmented and any(value is None for value in parsed)

    def similarity(i, j):
        if i == j:
            return 1.0
        if not segmented or fallback:
            return rouge(texts[i], texts[j])
        return sum(weight * (float(a == b) if '-' in (a, b) else rouge(a, b))
                   for a, b, weight in zip(parsed[i], parsed[j], SECTION_WEIGHTS, strict=True))

    matrix = [[similarity(i, j) for j in range(len(names))] for i in range(len(names))]
    logits = [(1 - helper) * slots[name]['log_probs']['D'] + helper * slots[name]['log_probs']['G']
              for name in names]
    weights = [math.exp(logit - max(logits)) for logit in logits]
    weights = [weight / sum(weights) for weight in weights]
    values = [sum(prob * sim for prob, sim in zip(weights, row, strict=True)) for row in matrix]
    remaining = list(range(len(names)))
    ranked = []
    while remaining:
        best = max(values[i] for i in remaining)
        winner = next(i for i in remaining if best - values[i] <= 1e-8)
        ranked.append(names[winner])
        remaining.remove(winner)
    return dict(unique=names, weights=weights, similarity=matrix, utilities=values, ranking=ranked,
                fallback_full_text=fallback, reason='maximum_expected_rouge' if ranked else 'no_valid_candidate')


NO_RELATION = {
    'include': ('no include relationships', 'no mandatory steps',
                'no mandatory steps or required prerequisites (include relationships)'),
    'extend': ('no extend relationships', 'no conditional flows'),
}


def evidence(row, text, tokenize):
    body = sections(text)
    if row['domain'] == 'text':
        numbers = lambda value: set(re.findall(r'[0-9]+(?:[.,][0-9]+)*', value))
        return {'new_number_strings': sorted(numbers(text) - numbers(row['input']))}
    import json

    try:
        data = json.loads(row['input'])
    except ValueError:
        return {'abstain': 'input_json'}
    if not isinstance(data, dict):
        return {'abstain': 'input_structure'}
    if row['domain'] == 'image':
        details = data.get('details', {})
        if not body or not isinstance(details, dict):
            return {'abstain': 'image_or_sections'}
        raw = json.dumps([data.get('description'), details.get('objects'), details.get('spatial_info')],
                         ensure_ascii=False)
        return {'definition_stems_missing_from_input': sorted(set(tokenize(body[0])) - set(tokenize(raw)))}
    relations = data.get('relationships')
    if not body or not isinstance(relations, list) or any(
            not isinstance(edge, dict) or not isinstance(edge.get('type'), str) for edge in relations):
        return {'abstain': 'relations_or_sections'}
    vetoes = []
    for sentence in re.split(r'[.!?]+(?=\s|$)|\n', body[1]):
        claim = ' '.join(sentence.strip(' \t\r.!?').casefold().split()).removeprefix('there are ')
        for kind, patterns in NO_RELATION.items():
            if claim not in patterns:
                continue
            matching = [edge for edge in relations if edge['type'].strip('<> «»').casefold() == kind
                        and all(isinstance(edge.get(key), str) and edge[key].strip() for key in ('from', 'to'))]
            if matching:
                vetoes.append(dict(claim=sentence.strip(), edges=matching))
    return {'vetoes': vetoes}


def evidence_selection(ranked, traces):
    return (next((name for name in ranked if not traces[name].get('vetoes')), ranked[0]),
            all(traces[name].get('vetoes') for name in ranked)) if ranked else (None, False)


def definition_positions(text, starts):
    headers = list(HEADER.finditer(text))
    if not headers or headers[0][1] != TITLES[0]:
        return []
    end = headers[1].start() if len(headers) > 1 else len(text)
    return [i for i, char in enumerate(starts) if headers[0].end() <= char < end]


def definition_boundary(text, ends):
    match = HEADER.search(text)
    if match and match[1] == TITLES[0]:
        newline = text.find('\n', match.end())
        if newline >= 0 and text[match.end():newline].strip():
            return next((i + 1 for i, end in enumerate(ends) if end > newline), None)
    return None


def alternatives(anchor, tokenizer, stop_ids):
    """Find the best different token with stable ordering on ties."""
    first = int(anchor.argmax().item())
    second_scores = anchor.clone()
    second_scores[first] = -torch.inf
    second = int(second_scores.argmax().item())
    for token in (first, second):
        if token >= len(tokenizer) or token in stop_ids or token in tokenizer.all_special_ids:
            return first, None
        text = tokenizer.decode([token], clean_up_tokenization_spaces=False)
        if '\n' in text or '\r' in text or not any(char.isalnum() for char in text):
            return first, None
    probs = anchor.softmax(0)[[first, second]].tolist()
    if probs[0] - probs[1] >= 0.35:
        return first, None
    return first, dict(first=first, second=second, probabilities=probs)


class CandidateDecoder:
    """Reuse each expert's prompt cache across reference-free continuations."""

    def __init__(self, decoder, prompt, domain):
        self.decoder = decoder
        self.prompt = prompt
        self.domain = domain
        self.prefixes = {}

    def state(self, name):
        if name not in self.prefixes:
            self.prefixes[name] = ExpertPrefix(self.decoder, name, self.prompt)
        return self.prefixes[name]

    def sync(self):
        if self.decoder.device.type == 'cuda':
            torch.cuda.synchronize(self.decoder.device)

    def decode(self, ids):
        return self.decoder.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def generate(self, experts, weight=0.0, *, prefix=(), forced=None, mask=False, scan=False,
                 measure_fusion=False):
        self.sync()
        started = perf_counter()
        states = [self.state(name) for name in experts]
        marks = [(state.cache.get_seq_length(), state.logits, state.forward_calls, state.forward_tokens)
                 for state in states]
        ids, end_chars, choices = list(prefix), [], {}
        text = self.decode(ids)
        stop_reason, clip = 'max_new_tokens', None
        invalid = torch.zeros((), dtype=torch.bool, device=self.decoder.device)
        fusion_tokens = fusion_changes = fusion_disagreements = 0
        try:
            for state in states:
                if ids:
                    state.commit(ids)
            while len(ids) < self.decoder.max_new_tokens:
                anchor = states[0].logits
                for state in states:
                    invalid |= ~torch.isfinite(state.logits).all()
                if forced is not None and len(ids) == len(prefix):
                    token = forced
                elif scan:
                    token, choice = alternatives(anchor, self.decoder.tokenizer, self.decoder.stop_ids)
                    if choice is not None:
                        choices[len(ids)] = choice
                else:
                    scores = anchor
                    if len(states) == 2:
                        scores = combine_scores([state.logits for state in states], [1 - weight, weight], 'logit')
                        if mask:
                            allowed = anchor >= anchor.max() + math.log(0.1)
                            allowed[self.decoder.stop_tensor] = True
                            scores.masked_fill_(~allowed, -torch.inf)
                    token = int(scores.argmax().item())
                    if measure_fusion and len(states) == 2:
                        first, second = int(anchor.argmax()), int(states[1].logits.argmax())
                        fusion_tokens += 1
                        fusion_changes += token != first
                        fusion_disagreements += first != second
                ids.append(token)
                eos = token in self.decoder.stop_ids
                if not eos:
                    text = self.decode(ids)
                    end_chars.append(len(text))
                clip = repetition_cut(text, finished=eos or len(ids) == self.decoder.max_new_tokens)
                if clip is not None:
                    text, stop_reason = text[:clip].rstrip(), 'repeated_tail'
                    break
                if eos:
                    stop_reason = 'eos'
                    break
                if len(ids) < self.decoder.max_new_tokens:
                    for state in states:
                        state.commit([token])
            if invalid.item():
                raise ValueError('Non-finite generation logits')
        finally:
            for state, (length, logits, _, _) in zip(states, marks, strict=True):
                state.cache.crop(length)
                state.logits = logits
        self.sync()
        result = self.measure(states, marks, started)
        if measure_fusion:
            result.update(fusion_tokens=fusion_tokens, fusion_changes=fusion_changes,
                          fusion_disagreements=fusion_disagreements)
        return dict(text=text, raw_token_ids=ids, stop_reason=stop_reason, clip_char=clip, **result), end_chars, choices

    @staticmethod
    def measure(states, marks, started):
        return {'seconds': perf_counter() - started,
                'forward_calls': sum(state.forward_calls - mark[2] for state, mark in zip(states, marks)),
                'forward_tokens': sum(state.forward_tokens - mark[3] for state, mark in zip(states, marks)),
                'standalone_prefill_tokens': sum(mark[0] for mark in marks)}

    def evaluate(self, candidate):
        self.sync()
        started = perf_counter()
        tokenizer = self.decoder.tokenizer
        ids = tokenizer.encode(candidate['text'], add_special_tokens=False)
        candidate['score_token_ids'] = ids
        if not ids or set(ids) & self.decoder.stop_ids or self.decode(ids) != candidate['text']:
            candidate['score_error'] = 'empty_or_non_roundtripping_text'
            return
        states = [self.state(name) for name in (self.domain, 'general')]
        marks = [(s.cache.get_seq_length(), s.logits, s.forward_calls, s.forward_tokens) for s in states]
        weights = {}
        for label, state, (length, _, _, _) in zip(('D', 'G'), states, marks, strict=True):
            def score(chunk_size):
                scores = [state.logits.log_softmax(-1)[ids[0]]]
                try:
                    for offset in range(1, len(ids), chunk_size):
                        end = offset + chunk_size
                        previous = ids[offset - 1:min(end, len(ids)) - 1]
                        logits = state.forward(torch.tensor([previous], device=state.device), all_positions=True)
                        targets = torch.tensor(ids[offset:end], device=state.device)[:, None]
                        scores.append(logits.log_softmax(-1).gather(1, targets).flatten())
                    return float(torch.cat([part.reshape(-1) for part in scores]).mean().item())
                finally:
                    state.cache.crop(length)

            try:
                weights[label] = score(128)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                weights[label] = score(16)
        self.sync()
        candidate['scoring'] = self.measure(states, marks, started)
        if all(map(math.isfinite, weights.values())):
            candidate['log_probs'] = weights
        else:
            candidate['score_error'] = 'non_finite_log_probability'


@torch.inference_mode()
def run_sample(decoder, row, prompt, rouge, tokenize):
    engine = CandidateDecoder(decoder, prompt, row['domain'])
    engine.sync()
    started = perf_counter()
    hard = decoder.generate([prompt], [[(row['domain'], 1.0)]], 1)[0]
    engine.sync()
    controls = {'E0': dict(text=hard.text, raw_token_ids=hard.token_ids, stop_reason=hard.stop_reason,
                           seconds=perf_counter() - started, forward_calls=hard.forward_calls,
                           forward_tokens=hard.forward_tokens, legacy_excludes_eos=True)}
    d, g = row['domain'], 'general'
    slots = {}
    slots['D0'], ends, choices = engine.generate([d], scan=True)
    raw = slots['D0']['raw_token_ids']
    positions = [i for i in definition_positions(slots['D0']['text'], [0, *ends[:-1]]) if i in choices][:3]
    for index in range(3):
        slot = f'D{index + 1}'
        if index >= len(positions):
            slots[slot] = dict(slots['D0'], unavailable=True, reused='D0')
            continue
        pos = positions[index]
        slots[slot], _, _ = engine.generate([d], prefix=raw[:pos], forced=choices[pos]['second'])
        slots[slot]['branch'] = dict(position=pos, **choices[pos])
    boundary = definition_boundary(slots['D0']['text'], ends)
    if boundary is None:
        slots['P1'] = dict(slots['D0'], unavailable=True, reused='D0')
    else:
        slots['P1'], _, _ = engine.generate([d, g], 0.35, prefix=raw[:boundary], mask=True)
        slots['P1']['protected_tokens'] = boundary
    slots['P2'], _, _ = engine.generate([d, g], 0.25, mask=True)
    scored = {}
    memberships = {key: unique_slots(slots, names) for key, names in POOLS.items()}
    for names in memberships.values():
        for name, *_ in names:
            key = slots[name]['text']
            if key not in scored:
                try:
                    engine.evaluate(slots[name])
                except (ValueError, RuntimeError) as exc:
                    slots[name]['score_error'] = str(exc)
                scored[key] = {field: slots[name][field] for field in
                               ('score_token_ids', 'score_error', 'scoring', 'log_probs') if field in slots[name]}
            else:
                slots[name].update(scored[key])
                slots[name]['scoring_reused'] = True
    rankings = {}
    reordering_started = perf_counter()
    chosen = {'E1': 'D0'}
    for arm, pool, helper, segmented in (('E2', 'A', 0., False), ('E3', 'A', .35, False),
                                         ('E4', 'B', .35, False), ('E5', 'B', .35, True),
                                         ('A-seg', 'A', 0., True), ('A-seg-DG', 'A', .35, True)):
        rank = risk_ranking(slots, memberships[pool], rouge, helper=helper, segmented=segmented)
        rankings[arm] = rank
        chosen[arm] = next(iter(rank['ranking']), None)
    traces = {name: evidence(row, slots[name]['text'], tokenize)
              for name in dict.fromkeys(group[0] for groups in memberships.values() for group in groups)}
    chosen['E6'], all_filtered = evidence_selection(rankings['E5']['ranking'], traces)
    reordering_seconds = perf_counter() - reordering_started

    for arm, experts, weight in (('General-only', [g], 0.0), ('logit_equal', [d, g], .50), ('logit_45', [d, g], .45)):
        controls[arm], _, _ = engine.generate(experts, weight)
    name = f'mbr_merge_{d}'
    # Free both live prompt caches before creating the merged adapter.
    prefill = {key: engine.prefixes[key].cache.get_seq_length() for key in (d, g)}
    engine.prefixes.clear()
    engine.sync()
    started = perf_counter()
    merge_linear_adapters(decoder.model, {d: .55, g: .45}, name)
    engine.sync()
    merge_seconds = perf_counter() - started
    try:
        controls['E7'], _, _ = engine.generate([name])
    finally:
        engine.prefixes.clear()
        decoder.model.set_adapter(d)
        decoder.model.delete_adapter(name)
    if decoder.model.active_adapter != d or name in decoder.model.peft_config:
        raise RuntimeError('SoftRouter did not restore the original adapter')
    controls['E7']['merge_seconds'] = merge_seconds
    return dict(id=row['id'], domain=d, group_id=row['group_id'], slots=slots, pools=memberships,
                rankings=rankings, chosen=chosen, controls=controls, evidence=traces, all_filtered=all_filtered,
                shared_prefill={key: dict(forward_calls=1, forward_tokens=value) for key, value in prefill.items()},
                reordering_seconds=reordering_seconds)
