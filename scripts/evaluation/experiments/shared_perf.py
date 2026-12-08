"""BF16 training kernel using the same shifted answer-only objective."""

import torch
import torch.nn.functional as F


def projected_loss(model, inputs, device):
    labels = inputs['labels'][:, 1:]
    row, position = (labels != -100).nonzero(as_tuple=True)
    targets = labels[row, position].to(device=device)
    row = row.to(device=device)
    position = position.to(device=device)
    base = model.get_base_model()
    hidden = base.get_decoder()(
        input_ids=inputs['input_ids'].to(device=device),
        attention_mask=inputs['attention_mask'].to(device=device),
        use_cache=False,
        return_dict=True,
    ).last_hidden_state
    logits = base.get_output_embeddings()(hidden[row, position])
    return F.cross_entropy(logits.float(), targets), targets.numel()


def optimized_step(model, optimizer, schedule, trainable, collate, items, micro_batch, device, max_grad_norm):
    denominator = sum(int((example['labels'] != -100).sum()) for example in items)
    optimizer.zero_grad(set_to_none=True)
    losses = []
    padded_tokens = 0
    for start in range(0, len(items), micro_batch):
        inputs = collate(items[start:start + micro_batch])
        padded_tokens += inputs['input_ids'].numel()
        loss, count = projected_loss(model, inputs, device)
        weighted = loss * (count / denominator)
        weighted.backward()
        losses.append(weighted.detach())
    # Check before mutating optimizer state. Collect scalar losses in one transfer.
    host_losses = torch.stack(losses).cpu()
    if not bool(host_losses.isfinite().all()):
        raise ValueError('Non-finite loss')
    gradient = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    schedule.step()
    return dict(loss=sum(host_losses.tolist()), gradient=float(gradient)), denominator, padded_tokens
