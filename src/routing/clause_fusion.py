"""Compare short continuations at uncertain instruction boundaries."""

from time import perf_counter

import torch

from src.routing.weighted_output import Generation, has_repeated_tail_clause


SPAN_TOKENS = 8
ANCHOR_MARGIN = 0.35
SINGLE_EXPERT_CANDIDATES = 4


class ExpertPrefix:
    """Hold one adapter's committed KV prefix and roll back exploratory tokens."""

    def __init__(self, decoder, expert, prompt):
        self.model = decoder.model
        self.expert = expert
        encoded = decoder._encode([prompt])
        self.attention_dtype = encoded.attention_mask.dtype
        self.device = encoded.input_ids.device
        self.cache = None
        if getattr(decoder, 'offload_kv', False):
            from transformers import DynamicCache
            self.cache = DynamicCache(config=self.model.config, offloading=True)
        self.forward_calls = self.forward_tokens = 0
        chunk = getattr(decoder, 'prefill_chunk_tokens', None) or encoded.input_ids.shape[1]
        for tokens in encoded.input_ids.split(chunk, dim=1):
            scores = self.forward(tokens)
        self.logits = scores[-1]

    def forward(self, input_ids, all_positions=False):
        previous = self.cache.get_seq_length() if self.cache is not None else 0
        end = previous + input_ids.shape[-1]
        positions = torch.arange(previous, end, device=self.device)
        mask = torch.ones((1, end), dtype=self.attention_dtype, device=self.device)
        self.model.set_adapter(self.expert)
        output = self.model(input_ids=input_ids, attention_mask=mask, position_ids=positions[None],
                            cache_position=positions, past_key_values=self.cache, use_cache=True,
                            logits_to_keep=0 if all_positions else 1, return_dict=True)
        self.cache = output.past_key_values
        if self.cache is None:
            raise RuntimeError(f'Expert {self.expert} did not return a KV cache')
        self.forward_calls += 1
        self.forward_tokens += input_ids.shape[-1]
        return output.logits[0].float()

    def commit(self, tokens):
        self.logits = self.forward(torch.tensor([tokens], device=self.device))[-1]

    def propose(self, first, budget, boundary_flags, stop_ids):
        prefix_length = self.cache.get_seq_length()
        tokens = [first]
        log_probs = [self.logits.log_softmax(-1)[first]]
        try:
            while len(tokens) < budget and tokens[-1] not in stop_ids and not boundary_flags[tokens[-1]]:
                logits = self.forward(torch.tensor([[tokens[-1]]], device=self.device))[-1]
                tokens.append(int(logits.argmax().item()))
                log_probs.append(logits.log_softmax(-1)[tokens[-1]])
        finally:
            self.cache.crop(prefix_length)
        return tokens, torch.stack(log_probs).mean()

    def evaluate(self, tokens):
        prefix_length = self.cache.get_seq_length()
        try:
            logits = self.logits[None]
            if len(tokens) > 1:
                following = self.forward(torch.tensor([tokens[:-1]], device=self.device), all_positions=True)
                logits = torch.cat((logits, following), dim=0)
        finally:
            self.cache.crop(prefix_length)
        choices = torch.tensor(tokens, device=self.device)[:, None]
        return logits.log_softmax(-1).gather(1, choices).mean()


def ranked_span(states, choices, weights, budget, boundaries, stop_ids):
    """Use one candidate per expert, or four anchor candidates at comparable branch work."""
    proposals = (
        (states[0], int(token)) for token in states[0].logits.topk(SINGLE_EXPERT_CANDIDATES).indices.tolist()
        if token not in stop_ids
    ) if len(states) == 1 else zip(states, choices, strict=True)
    candidates, scores = [], []
    for proposer, token in proposals:
        tokens, own_score = proposer.propose(token, budget, boundaries, stop_ids)
        cross_scores = [own_score if state is proposer else state.evaluate(tokens) for state in states]
        candidates.append(tokens)
        scores.append(sum(weight * score for weight, score in zip(weights, cross_scores, strict=True)))
    scores = torch.stack(scores)
    if not torch.isfinite(scores).all().item():
        raise RuntimeError('Non-finite candidate score in short-clause decoding')
    winner = int(scores.argmax().item())
    return candidates[winner], winner != 0


@torch.inference_mode()
def decode_clause(decoder, prompts, experts, weights, stop_repetition):
    """Commit the anchor token unless an eligible short-span decision takes its place."""
    started = perf_counter()
    states = [ExpertPrefix(decoder, expert, prompt) for expert, prompt in zip(experts, prompts, strict=True)]
    content_flags, newline_flags, content_before_newline, boundaries = decoder._line_token_flags.cpu().T.tolist()
    generated = []
    stop_reason = 'max_new_tokens'
    after_definition = seen_content = False
    considered = disagreements = changes = 0
    while len(generated) < decoder.max_new_tokens:
        first = int(states[0].logits.argmax().item())
        if first in decoder.stop_ids:
            stop_reason = 'eos'
            break
        span = [first]
        if after_definition:
            leading = states[0].logits.softmax(-1).topk(2).values
            if float(leading[0] - leading[1]) < ANCHOR_MARGIN:
                considered += 1
                choices = [int(state.logits.argmax().item()) for state in states]
                differs = len(states) == 2 and choices[1] != first
                disagreements += int(differs)
                if len(states) == 1 or (differs and choices[1] not in decoder.stop_ids):
                    budget = min(SPAN_TOKENS, decoder.max_new_tokens - len(generated))
                    span, changed = ranked_span(states, choices, weights, budget, boundaries, decoder.stop_ids)
                    changes += int(changed)
        eos = span[-1] in decoder.stop_ids
        generated.extend(span[:-1] if eos else span)
        if eos:
            stop_reason = 'eos'
            break
        for token in span:
            after_definition |= newline_flags[token] and (seen_content or content_before_newline[token])
            seen_content |= content_flags[token]
        if stop_repetition and boundaries[span[-1]]:
            text = decoder.tokenizer.decode(generated, skip_special_tokens=True)
            if has_repeated_tail_clause(text):
                stop_reason = 'repeated_tail'
                break
        if len(generated) < decoder.max_new_tokens:
            for state in states:
                state.commit(span)
    text = decoder.tokenizer.decode(generated, skip_special_tokens=True)
    return Generation(text, generated, stop_reason, perf_counter() - started, 1, considered, changes, disagreements,
                      sum(state.forward_calls for state in states), sum(state.forward_tokens for state in states))
