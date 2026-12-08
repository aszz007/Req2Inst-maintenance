"""Local expert fusion for the B3-Fusion-v2 experiment."""

import math
import re
from contextlib import contextmanager
from time import perf_counter

import torch

from src.routing.clause_fusion import ExpertPrefix
from src.routing.mbr_fusion import (
    HEADER, TITLES, CandidateDecoder, definition_positions, repetition_cut, risk_ranking, unique_slots,
)

WEIGHT = 0.40
MIX_LIMIT = 12
COMPARE_LIMIT = 80
SCAN_CHUNK = 16
OLD_POOL = ('D0', 'D1', 'D2', 'D3')
LOCAL_POOL = ('D0', 'D1', 'L1', 'L2')
FUSION_POOL = ('D0', 'D1', 'F1', 'F2')
BOUNDARY = re.compile(r'[?!;\n]|\.(?!(?<=\d\.)\d)')
OPENER = re.compile(r'[ \t]*In this task,[ \t]*')
PROTECTED = re.compile(r'''["'…\x60]|\d|[<>=/\\_@#-]|\b[A-Z]{2,}\b''')


def clause_end(text, start, *, finished=False):
    for match in BOUNDARY.finditer(text, start):
        if (match[0] == '.' and match.end() == len(text) and match.start()
                and text[match.start() - 1].isdigit() and not finished):
            return None
        return match.end()
    return None


def clause_key(text):
    text = text.replace('\r\n', '\n').replace('\r', '\n').strip()
    if PROTECTED.search(text):
        return text
    text = ' '.join(text.split())
    # Punctuation can distinguish an argument from a list or an address.
    # Keep it unless the two complete expressions differ only in harmless articles.
    text = re.sub(r'(?<=\s)(?:a|an|the)(?= [a-z]+(?:\s|[.!?;,]|$))', '', text)
    return ' '.join(text.split())


def section_windows(text):
    headers = list(HEADER.finditer(text))
    result = {}
    for index, header in enumerate(headers):
        if header[1] not in TITLES[:2]:
            continue
        start = header.end()
        opener = OPENER.match(text, start) if header[1] == TITLES[0] else None
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        result.setdefault(header[1], (opener.end() if opener else start, end))
    return result


def mixed_scores(anchor, helper, weight, *, mask=None):
    if weight == 0:
        return anchor
    if weight == 1 and mask is None:
        return helper
    result = (1 - weight) * anchor + weight * helper
    if mask is not None:
        allowed = anchor >= anchor.max(dim=-1, keepdim=True).values + math.log(0.1)
        allowed[..., mask] = True
        result.masked_fill_(~allowed, -torch.inf)
    return result


def jsd(anchor, helper):
    left, right = anchor.log_softmax(-1), helper.log_softmax(-1)
    mixture = torch.logaddexp(left, right) - math.log(2)
    return ((left.exp() * (left - mixture)).sum(-1) + (right.exp() * (right - mixture)).sum(-1)) / 2


def entropy(logits):
    log_probs = logits.log_softmax(-1)
    return -(log_probs.exp() * log_probs).sum(-1)


def ordered_positions(positions):
    return sorted(positions, key=lambda choice: (-choice['priority'], choice['position']))


def normalized_ranking(slots, pool, rouge, *, scores, density=6, allowed=None):
    """Use the v1 section similarity and the P0 tempered posterior."""
    groups = [group for group in unique_slots(slots, pool) if group[0] in scores]
    names = [group[0] for group in groups]
    if not names:
        return dict(unique=[], ranking=[], choice=None, map=None)
    inputs = {name: dict(slots[name], log_probs={'D': 0., 'G': 0.}) for name in names}
    matrix = risk_ranking(inputs, groups, rouge, helper=0, segmented=True)['similarity']
    logits = [scores[name] for name in names]
    weight = [math.exp((logit - max(logits)) / .04) / sum(value ** density for value in row)
              for logit, row in zip(logits, matrix, strict=True)]
    total = sum(weight)
    weight = [value / total for value in weight]
    utilities = [sum(value * sim for value, sim in zip(weight, row, strict=True)) for row in matrix]
    indices = [i for i, group in enumerate(groups) if allowed is None or set(group) & allowed]
    ranking = []
    while indices:
        best = max(utilities[i] for i in indices)
        winner = next(i for i in indices if best - utilities[i] <= 1e-8)
        ranking.append(names[winner])
        indices.remove(winner)
    return dict(unique=names, groups=groups, similarity=matrix, weights=weight, utilities=utilities,
                ranking=ranking, choice=next(iter(ranking), None), map=max(names, key=scores.__getitem__))


@contextmanager
def rollback(*states):
    bookmarks = [(state.cache.get_seq_length(), state.logits) for state in states]
    try:
        yield
    finally:
        for state, (length, logits) in zip(states, bookmarks, strict=True):
            state.cache.crop(length)
            state.logits = logits


class BasePrefix(ExpertPrefix):
    """Maintain the uncoupled cache of the adapter-disabled model."""

    def forward(self, input_ids, all_positions=False):
        start = self.cache.get_seq_length() if self.cache is not None else 0
        end = start + input_ids.shape[-1]
        positions = torch.arange(start, end, device=self.device)
        with self.model.disable_adapter():
            output = self.model(input_ids=input_ids, attention_mask=torch.ones(
                (1, end), dtype=self.attention_dtype, device=self.device), position_ids=positions[None],
                cache_position=positions, past_key_values=self.cache, use_cache=True,
                logits_to_keep=0 if all_positions else 1, return_dict=True)
        self.cache = output.past_key_values
        self.forward_calls += 1
        self.forward_tokens += input_ids.shape[-1]
        return output.logits[0].float()


class LocalDecoder(CandidateDecoder):
    """Scan a shared D0 trajectory and continue accepted branches in their live KV state."""

    def __init__(self, decoder, prompt, domain):
        super().__init__(decoder, prompt, domain)
        self.work = []

    def state(self, name):
        if name not in self.prefixes:
            self.sync()
            started = perf_counter()
            cls = BasePrefix if name == 'base' else ExpertPrefix
            state = self.prefixes[name] = cls(self.decoder, name, self.prompt)
            self.record('prefill', started, [state], [(0, 0)])
        return self.prefixes[name]

    def record(self, phase, started, states, marks, **metadata):
        self.sync()
        row = dict(phase=phase, elapsed=perf_counter() - started, **metadata)
        row['work'] = {s.expert: dict(calls=s.forward_calls - calls, tokens=s.forward_tokens - tokens)
                       for s, (calls, tokens) in zip(states, marks, strict=True)}
        self.work.append(row)
        return row

    @staticmethod
    def counters(states):
        return [(s.forward_calls, s.forward_tokens) for s in states]

    def eligible(self, token):
        tokenizer = self.decoder.tokenizer
        if token in self.decoder.stop_ids or token >= len(tokenizer) or token in tokenizer.all_special_ids:
            return False
        value = self.decode([token])
        return bool(value.strip()) and '\n' not in value and '\r' not in value

    def scan(self, original, helpers):
        ids = original['raw_token_ids']
        text = original['text']
        visible_ids = ids[:-1] if ids[-1] in self.decoder.stop_ids else ids
        ends = [len(self.decode(visible_ids[:i + 1])) for i in range(len(visible_ids))]
        windows = section_windows(text)
        places = {}
        for i, (lo, hi) in enumerate(zip([0, *ends[:-1]], ends, strict=True)):
            for name, (start, end) in windows.items():
                if hi > start and lo < end and self.eligible(ids[i]):
                    places[i] = (name, max(lo, start))
        names = (self.domain, *helpers)
        states = [self.state(name) for name in names]
        marks = self.counters(states)
        self.sync()
        started = perf_counter()
        all_positions = {name: {section: [] for section in TITLES[:2]} for name in ('local', *helpers)}
        last = max(places, default=-1)
        if last < 0:
            return all_positions, 0
        mismatch = 0

        def collect(index, anchor, auxiliary):
            section, char_offset = places[index]
            original_token = ids[index]
            d = int(anchor.argmax())
            if d != original_token:
                return False
            masked = anchor.clone()
            masked[original_token] = -torch.inf
            masked[self.decoder.stop_tensor] = -torch.inf
            local = int(masked.argmax())
            if self.eligible(local) and float(anchor[local] - anchor[d]) >= math.log(.1):
                all_positions['local'][section].append(dict(position=index, char_offset=char_offset,
                    original=d, choice=local, priority=float(entropy(anchor)),
                    gap=float(anchor[local] - anchor[d])))
            for name, helper in zip(helpers, auxiliary, strict=True):
                chosen = int(mixed_scores(anchor, helper, WEIGHT, mask=self.decoder.stop_tensor).argmax())
                if chosen != d and self.eligible(chosen):
                    all_positions[name][section].append(dict(position=index, char_offset=char_offset,
                        original=d, choice=chosen, priority=float(jsd(anchor, helper)),
                        gap=float(anchor[chosen] - anchor[d]), helper_gap=float(helper[chosen] - helper[d])))
            return True

        with rollback(*states):
            if 0 in places and not collect(0, states[0].logits, [s.logits for s in states[1:]]):
                raise ValueError('Original trajectory disagrees with the prompt logits')
            retry = []
            for first in range(1, last + 1, SCAN_CHUNK):
                end = min(first + SCAN_CHUNK, last + 1)
                previous = torch.tensor([ids[first - 1:end - 1]], device=self.decoder.device)
                columns = [state.forward(previous, all_positions=True) for state in states]
                for index in range(first, end):
                    if index in places and not collect(index, columns[0][index - first],
                                                       [column[index - first] for column in columns[1:]]):
                        retry.append(index)
                del columns
        if retry:
            with rollback(*states):
                wanted = set(retry)
                for index in range(1, retry[-1] + 1):
                    for state in states:
                        state.commit([ids[index - 1]])
                    if index in wanted and not collect(index, states[0].logits, [s.logits for s in states[1:]]):
                        mismatch += 1
        self.record('scan', started, states, marks, replay_mismatches=len(retry), unresolved=mismatch)
        for by_section in all_positions.values():
            for section, entries in by_section.items():
                by_section[section] = ordered_positions(entries)
        return all_positions, mismatch

    def branch(self, original, choice, helper, section):
        """Reject equivalent branches at the comparison boundary and retain the live accepted path."""
        d = self.state(self.domain)
        h = self.state(helper) if helper is not None else None
        states = [d, h] if h is not None else [d]
        original_ids = original['raw_token_ids']
        index = choice['position']
        ids = original_ids[:index]
        text = self.decode(ids)
        start_char = min(choice['char_offset'], len(text))
        section_start = section_windows(original['text'])[section][0]
        left = section_start
        for match in BOUNDARY.finditer(original['text'], section_start, start_char):
            left = match.end()
        target_text = original['text']
        nominal_end = clause_end(target_text, start_char, finished=True)
        if nominal_end is None and original['stop_reason'] == 'eos':
            nominal_end = len(target_text)
        original_boundary = None
        if nominal_end is not None:
            eighty = self.decode(original_ids[:index + COMPARE_LIMIT])
            if len(eighty) >= nominal_end:
                original_boundary = nominal_end
        stop_reason, clip = 'max_new_tokens', None
        mix = h is not None
        compare = True
        comparison = None
        mixed_tokens = 0
        self.sync()
        started = perf_counter()
        marks = self.counters(states)
        with rollback(*states):
            for state in states:
                if ids:
                    state.commit(ids)
            while len(ids) < self.decoder.max_new_tokens:
                step = len(ids) - index
                fused_step = mix and step < MIX_LIMIT
                if not torch.isfinite(d.logits).all() or fused_step and not torch.isfinite(h.logits).all():
                    raise ValueError('Non-finite branch logits')
                if fused_step:
                    token = int(mixed_scores(d.logits, h.logits, WEIGHT, mask=self.decoder.stop_tensor).argmax())
                    if step == 0 and token == original_ids[index]:
                        return None, self.record('rejected_exploration', started, states, marks,
                                                 **choice, comparison='replayed_first_token_unchanged')
                    if step == 0 and not self.eligible(token):
                        return None, self.record('rejected_exploration', started, states, marks,
                                                 **choice, comparison='replayed_first_token_ineligible')
                else:
                    token = choice['choice'] if step == 0 else int(d.logits.argmax())
                    if step == 0 and (int(d.logits.argmax()) != original_ids[index] or
                                      float(d.logits[token] - d.logits.max()) < math.log(.1)):
                        return None, self.record('rejected_exploration', started, states, marks,
                                                 **choice, comparison='replayed_first_token_unavailable')
                eos = token in self.decoder.stop_ids
                new_text = text if eos else self.decode([*ids, token])
                end = clause_end(new_text, min(start_char, len(new_text)), finished=eos)
                if fused_step and end is not None and end <= len(text):
                    # A lookahead disambiguated a decimal point at the end of the previous step.
                    fused_step = mix = False
                    token = int(d.logits.argmax())
                    eos = token in self.decoder.stop_ids
                    new_text = text if eos else self.decode([*ids, token])
                    end = clause_end(new_text, min(start_char, len(new_text)), finished=eos)
                ids.append(token)
                text = new_text
                mixed_tokens += int(fused_step)
                if end is not None or eos or step + 1 >= MIX_LIMIT:
                    mix = False
                cap = len(ids) == self.decoder.max_new_tokens
                clip = repetition_cut(text, finished=eos or cap)
                if compare and (end is not None or eos or cap or step + 1 >= COMPARE_LIMIT):
                    compare = False
                    boundary = len(text) if eos and end is None else end
                    if original_boundary is None or boundary is None:
                        comparison = 'undetermined'
                    elif clause_key(text[left:boundary]) == clause_key(target_text[left:original_boundary]):
                        return None, self.record('rejected_exploration', started, states, marks,
                                                 **choice, comparison='equivalent', mixed_tokens=mixed_tokens)
                    else:
                        comparison = 'different'
                    decision_metrics = self.record('accepted_exploration', started, states, marks, **choice,
                                                   comparison=comparison, mixed_tokens=mixed_tokens)
                    started, marks = perf_counter(), self.counters(states)
                if clip is not None:
                    text, stop_reason = text[:clip].rstrip(), 'repeated_tail'
                    break
                if eos:
                    stop_reason = 'eos'
                    break
                if not cap:
                    d.commit([token])
                    if mix:
                        h.commit([token])
        progress = self.record('generation', started, states, marks)
        trace = dict(choice, comparison=comparison, mixed_tokens=mixed_tokens,
                     actual_first=ids[index], prefix_tokens=index)
        result = dict(text=text, raw_token_ids=ids, stop_reason=stop_reason, clip_char=clip, branch=trace,
                      work=[decision_metrics, progress])
        return result, trace

    def local_pool_slots(self, original, choices, helper):
        slots = []
        attempts = []
        for section in TITLES[:2]:
            for position in choices[section]:
                result, attempt = self.branch(original, position, helper, section)
                attempts.append(dict(section=section, **attempt))
                if result is not None:
                    slots.append(result)
                    break
            else:
                slots.append(dict(original, unavailable=True, reused='D0'))
        return slots, attempts

    def legacy_domain_slots(self):
        original, ends, choices = self.generate([self.domain], scan=True)
        ids = original['raw_token_ids']
        positions = [i for i in definition_positions(original['text'], [0, *ends[:-1]]) if i in choices][:3]
        slots = {'D0': original}
        for i in range(3):
            if i < len(positions):
                pos = positions[i]
                result, _, _ = self.generate([self.domain], prefix=ids[:pos], forced=choices[pos]['second'])
                result['branch'] = dict(position=pos, **choices[pos])
            else:
                result = dict(original, unavailable=True, reused='D0')
            slots[f'D{i+1}'] = result
        return slots

    def content_score(self, candidate, name, tokenize):
        tokens = tokenize(self.decoder.tokenizer, candidate['text'])
        ids, mask = tokens['ids'], tokens['content']
        if not any(mask) or set(ids) & self.decoder.stop_ids:
            raise ValueError('Empty content or visible special token')
        state = self.state(name)
        self.sync()
        started = perf_counter()
        states = [state]
        marks = self.counters(states)
        with rollback(state):
            scores = [state.logits.log_softmax(-1)[ids[0]].reshape(1)]
            for offset in range(1, len(ids), 32):
                end = min(offset + 32, len(ids))
                prev = torch.tensor([ids[offset - 1:end - 1]], device=state.device)
                logits = state.forward(prev, all_positions=True)
                target = torch.tensor(ids[offset:end], device=state.device)
                scores.append(logits.gather(1, target[:, None]).flatten() - logits.logsumexp(-1))
            values = torch.cat(scores)
            result = float(values[torch.tensor(mask, device=state.device)].mean()), float(values.mean())
        self.record('scoring', started, states, marks, expert=name)
        if not all(map(math.isfinite, result)):
            raise ValueError('Non-finite candidate likelihood')
        return result
