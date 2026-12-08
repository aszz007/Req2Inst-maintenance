"""Decode a shared continuation from one or two Qwen3 LoRA experts."""

import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from math import isfinite, log
from time import perf_counter

import numpy as np
import torch


@dataclass(frozen=True)
class Generation:
    text: str
    token_ids: list[int]
    stop_reason: str
    batch_seconds: float
    batch_size: int
    fusion_tokens: int = 0
    fusion_changes: int = 0
    fusion_disagreements: int = 0
    forward_calls: int = 0
    forward_tokens: int = 0


def tail_clauses(text):
    """Return normalized, completed clauses from the final instruction section."""
    _, label, tail = text.partition('Things to Avoid:')
    if not label:
        return []
    clauses = re.split(r'[.!?](?=\s|$)|[;\n]', tail.casefold())[:-1]
    terms = [re.findall(r'\w+', clause) for clause in clauses]
    return [' '.join(clause) if len(clause) >= 5 else '' for clause in terms]


def has_repeated_tail_clause(text):
    """Recognize a repeat when the latest completed clause matches an earlier one."""
    clauses = tail_clauses(text)
    return bool(clauses and clauses[-1] and clauses[-1] in clauses[:-1])


def anchored_scores(logits, weights, after_definition=None):
    """Blend plausible tokens and report steps where the helper can contribute."""
    anchor_logits, support_logits = (scores.float() for scores in logits)
    anchor = anchor_logits.softmax(-1)
    support = support_logits.softmax(-1)
    leading = anchor.topk(2, dim=-1).values
    margin = leading[:, :1] - leading[:, 1:]
    support_weight = weights[1] * (1.0 - margin)
    if after_definition is not None:
        helper_leading = support.topk(2, dim=-1).values
        helper_margin = helper_leading[:, :1] - helper_leading[:, 1:]
        eligible = after_definition[:, None] & (helper_margin > margin)
        support_weight = weights[1] * (1.0 - margin / 0.35).clamp_min(0) * eligible
    mixture = (1.0 - support_weight) * anchor + support_weight * support
    plausible = anchor_logits >= anchor_logits.amax(dim=-1, keepdim=True) + log(0.1)
    return mixture.masked_fill(~plausible, -torch.inf), support_weight[:, 0] > 0


def combine_scores(logits, weights, mode):
    """Fuse in float32. Probability mixtures normalize each expert first."""
    if mode in ('logit', 'anchored_logit'):
        return sum(weight * scores.float() for scores, weight in zip(logits, weights))
    if mode == 'probability':
        return sum(weight * scores.float().softmax(-1) for scores, weight in zip(logits, weights))
    if mode == 'anchored_probability':
        return anchored_scores(logits, weights)[0]
    raise ValueError(f'Unknown fusion mode: {mode}')


def normalize_route(route, *, preserve_order=False):
    if not 1 <= len(route) <= 2 or len({expert for expert, _ in route}) != len(route):
        raise ValueError('A route must contain one or two distinct experts')
    if any(not isfinite(weight) or weight < 0 for _, weight in route):
        raise ValueError('Expert weights must be finite and nonnegative')
    total = sum(weight for _, weight in route)
    if total <= 0 or not isfinite(total):
        raise ValueError('Expert weights must have a finite positive sum')
    active = [(expert, weight / total) for expert, weight in route if weight > 0]
    return active if preserve_order else sorted(active)


class WeightedDecoder:
    """Use identical greedy decoding and stopping rules for all routes."""

    def __init__(self, model, tokenizer, max_prompt_tokens, max_new_tokens):
        if tokenizer.padding_side != 'left' or tokenizer.pad_token_id is None:
            raise ValueError('Decoder requires a tokenizer configured for left padding')
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = model.get_input_embeddings().weight.device
        self.max_prompt_tokens = max_prompt_tokens
        self.max_new_tokens = max_new_tokens
        eos = model.generation_config.eos_token_id
        stop_ids = [eos] if isinstance(eos, int) else list(eos or [])
        if not stop_ids:
            raise ValueError('Model generation config contains no EOS tokens')
        self.stop_ids = set(stop_ids)
        self.stop_tensor = torch.tensor(stop_ids, device=self.device)

    def _encode(self, prompts):
        encoded = self.tokenizer(prompts, padding=True, add_special_tokens=False,
                                 return_token_type_ids=False, return_tensors='pt')
        if encoded.input_ids.shape[1] > self.max_prompt_tokens:
            raise ValueError(f'Input exceeds {self.max_prompt_tokens} prompt tokens')
        return encoded.to(self.device)

    @torch.inference_mode()
    def features(self, prompts, batch_size):
        """Mean-pool the base model's final states with adapters disabled."""
        features = []
        backbone = self.model.get_base_model().model
        with self.model.disable_adapter():
            for start in range(0, len(prompts), batch_size):
                encoded = self._encode(prompts[start:start + batch_size])
                output = backbone(**encoded, position_ids=self._positions(encoded.attention_mask),
                                  use_cache=False, return_dict=True)
                mask = encoded.attention_mask.unsqueeze(-1)
                pooled = (output.last_hidden_state.float() * mask).sum(1) / mask.sum(1)
                if not torch.isfinite(pooled).all().item() or (pooled.norm(dim=-1) == 0).any().item():
                    raise RuntimeError('Invalid routing features')
                features.append(torch.nn.functional.normalize(pooled).cpu().numpy())
        return np.concatenate(features)

    @staticmethod
    def _positions(mask):
        return (mask.cumsum(-1) - 1).clamp_min(0)

    @cached_property
    def _line_token_flags(self):
        size = self.model.config.vocab_size
        decoded = self.tokenizer.batch_decode([[i] for i in range(min(size, len(self.tokenizer)))],
                                              skip_special_tokens=True, clean_up_tokenization_spaces=False)
        flags = [(bool(text.strip()), '\n' in text, bool(text.split('\n', 1)[0].strip()),
                  any(mark in text for mark in '.!?;\n')) for text in decoded]
        flags += [(False, False, False, False)] * (size - len(flags))
        return torch.tensor(flags, dtype=torch.bool, device=self.device)

    @torch.inference_mode()
    def _minibatch(self, prompt_columns, experts, weights, mode, stop_repetition=False):
        started = perf_counter()
        shared_encodings = {}
        for column in prompt_columns:
            if column not in shared_encodings:
                shared_encodings[column] = self._encode(list(column))
        encoded = [shared_encodings[column] for column in prompt_columns]
        prefill_tokens = sum(column.input_ids.shape[-1] for column in encoded)
        step_inputs = [column.input_ids for column in encoded]
        attention = [column.attention_mask for column in encoded]
        weights = torch.tensor(weights, device=self.device, dtype=torch.float32).T.unsqueeze(-1)
        positions = [self._positions(mask) for mask in attention]
        cache_position = [torch.arange(ids.shape[1], device=self.device) for ids in step_inputs]
        caches = [None] * len(experts)
        batch_size = len(prompt_columns[0])
        done = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        invalid = torch.zeros((), dtype=torch.bool, device=self.device)
        measured = len(experts) == 2 and mode in ('protected_probability', 'anchored_probability', 'anchored_logit')
        protected = mode == 'protected_probability' and measured
        if protected or stop_repetition:
            token_flags = self._line_token_flags
        if protected:
            seen_content = done.clone()
            after_definition = done.clone()
        if measured:
            fusion_tokens = torch.zeros_like(done, dtype=torch.long)
            fusion_changes = torch.zeros_like(fusion_tokens)
            fusion_disagreements = torch.zeros_like(fusion_tokens)
        generated = []
        repeat_at = {}

        for _ in range(self.max_new_tokens):
            logits = []
            for index, expert in enumerate(experts):
                self.model.set_adapter(expert)
                output = self.model(input_ids=step_inputs[index], attention_mask=attention[index],
                                    position_ids=positions[index], cache_position=cache_position[index],
                                    past_key_values=caches[index], use_cache=True,
                                    logits_to_keep=1, return_dict=True)
                caches[index] = output.past_key_values
                if caches[index] is None:
                    raise RuntimeError(f'Expert {expert} did not return a KV cache')
                expert_logits = output.logits[:, -1, :]
                invalid |= (~torch.isfinite(expert_logits).all(-1) & ~done).any()
                logits.append(expert_logits)

            if protected:
                scores, weights_used = anchored_scores(logits, weights, after_definition)
            else:
                scores = logits[0] if len(experts) == 1 else combine_scores(logits, weights, mode)
                weights_used = ~done
            active = ~done
            tokens = scores.argmax(dim=-1, keepdim=True)
            if protected:
                tokens = torch.where(weights_used[:, None], tokens, logits[0].argmax(-1, keepdim=True))
            tokens = tokens.masked_fill(done[:, None], self.tokenizer.pad_token_id)
            if measured:
                anchor_choice, helper_choice = (values.argmax(-1) for values in logits)
                fusion_tokens += (active & weights_used).long()
                fusion_disagreements += (active & weights_used & (anchor_choice != helper_choice)).long()
                fusion_changes += (active & weights_used & (tokens[:, 0] != anchor_choice)).long()
            if protected:
                content, newline, content_before_newline, _ = token_flags[tokens[:, 0]].T
                after_definition |= active & newline & (seen_content | content_before_newline)
                seen_content |= active & content
            generated.append(tokens[:, 0])
            done |= torch.isin(tokens[:, 0], self.stop_tensor)
            if stop_repetition:
                boundaries = (~done & token_flags[tokens[:, 0], 3]).nonzero().flatten().tolist()
                if boundaries:
                    prefixes = torch.stack(generated, dim=1)[boundaries].tolist()
                    for index, prefix in zip(boundaries, prefixes, strict=True):
                        if has_repeated_tail_clause(self.tokenizer.decode(prefix, skip_special_tokens=True)):
                            repeat_at[index] = len(prefix)
                            done[index] = True
            if done.all().item():
                break
            step_inputs = [tokens] * len(experts)
            attention = [torch.cat((mask, (~done[:, None]).to(mask.dtype)), dim=1) for mask in attention]
            positions = [self._positions(mask)[:, -1:] for mask in attention]
            cache_position = [pos[-1:] + 1 for pos in cache_position]

        if invalid.item():
            raise RuntimeError(f'Non-finite logits from experts {experts}')
        outputs = torch.stack(generated, dim=1).cpu().tolist()
        usage = zip(fusion_tokens.tolist(), fusion_changes.tolist(), fusion_disagreements.tolist()) if measured else (
            [(0, 0, 0)] * batch_size)
        elapsed = perf_counter() - started
        results = []
        for index, (output, (used, changed, disagreed)) in enumerate(zip(outputs, usage, strict=True)):
            end = next((i for i, token in enumerate(output) if token in self.stop_ids), len(output))
            stop_reason = 'eos' if end < len(output) else 'max_new_tokens'
            if index in repeat_at:
                end, stop_reason = repeat_at[index], 'repeated_tail'
            ids = output[:end]
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            calls = len(experts) * (end + int(stop_reason == 'eos'))
            results.append(Generation(text, ids, stop_reason, elapsed, batch_size, used, changed, disagreed,
                                      calls, prefill_tokens + calls - len(experts)))
        return results

    def generate(self, prompts, routes, batch_size, mode='logit', expert_prompts=None, stop_repetition=False):
        if len(prompts) != len(routes) or batch_size < 1:
            raise ValueError('Supply one route per prompt and a positive batch size')
        overrides = expert_prompts if expert_prompts is not None else [{}] * len(prompts)
        if len(overrides) != len(prompts):
            raise ValueError('Expert prompt overrides must align with prompts')
        if mode == 'clause':
            from src.routing.clause_fusion import decode_clause

            if batch_size != 1:
                raise ValueError('Short-clause decoding requires batch size 1')
            results = []
            for prompt, route, override in zip(prompts, routes, overrides, strict=True):
                experts, weights = zip(*normalize_route(route, preserve_order=True))
                results.append(decode_clause(self, [override.get(expert, prompt) for expert in experts],
                                             experts, weights, stop_repetition))
            return results
        groups = defaultdict(list)
        for index, route in enumerate(routes):
            normalized = normalize_route(
                route, preserve_order=mode in ('anchored_logit', 'anchored_probability', 'protected_probability')
            )
            experts, weights = zip(*normalized)
            groups[experts].append((index, weights))
        results = [None] * len(prompts)
        for experts, items in groups.items():
            for start in range(0, len(items), batch_size):
                indices, weights = zip(*items[start:start + batch_size])
                columns = [tuple(overrides[i].get(expert, prompts[i]) for i in indices) for expert in experts]
                try:
                    outputs = self._minibatch(columns, experts, weights, mode, stop_repetition)
                except RuntimeError as error:
                    raise RuntimeError(f'Decoding failed for experts {experts}, rows {indices}: {error}') from error
                for index, output in zip(indices, outputs):
                    results[index] = output
        return results
