"""Subtrajectory balance for a single finite token trajectory."""

import math

import torch


def prefix_flow_slices(prefix_flows, total_lengths, response_lengths, loss_masks):
    """Align the predictor at each response prefix with its next token."""
    if prefix_flows.ndim != 2 or prefix_flows.shape[0] != 1:
        raise ValueError("Expected packed prefix flows with shape [1, sequence].")
    if not (len(total_lengths) == len(response_lengths) == len(loss_masks)):
        raise ValueError("Trajectory metadata lengths differ.")
    end = 0
    result = []
    for total, response, mask in zip(total_lengths, response_lengths, loss_masks):
        if response <= 0 or total <= response or len(mask) != response or not torch.all(mask == 1).item():
            raise ValueError("GFN requires a nonempty prompt and fully observed nonempty response.")
        end += total
        if end > prefix_flows.shape[1]:
            raise ValueError("Packed prefix flows are shorter than the trajectories.")
        result.append(prefix_flows[0, end - response - 1:end - 1])
    return result


def subtb_loss(forward_log_probs, log_flows, reference_log_probs, safety_score, *,
               beta=1.0, reward_temperature=1.0, subtrajectory_lambda=1.0):
    """Return weighted SubTB loss and detached terminal log reward.

    The N forward actions include the actual stop action, or the final action at
    the forced length horizon. ``log_flows`` contains N nonterminal prefix
    flows. The terminal boundary is log R = (log P_ref + beta * score) / T.
    """
    for name, value in (("beta", beta), ("reward_temperature", reward_temperature),
                        ("subtrajectory_lambda", subtrajectory_lambda)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")
    if beta < 0 or reward_temperature <= 0 or not 0 < subtrajectory_lambda <= 1:
        raise ValueError("Require beta >= 0, reward_temperature > 0 and 0 < subtrajectory_lambda <= 1.")
    if safety_score not in (0, 1):
        raise ValueError("The terminal safety score must be 0 or 1.")
    tensors = (forward_log_probs, log_flows, reference_log_probs)
    if any(not isinstance(value, torch.Tensor) or value.ndim != 1 for value in tensors):
        raise ValueError("Forward log probabilities, prefix flows and reference log probabilities must be vectors.")
    length = forward_log_probs.numel()
    if length == 0 or any(value.numel() != length for value in tensors):
        raise ValueError("Expected equally sized nonempty trajectory vectors.")
    if any(value.device != forward_log_probs.device for value in tensors):
        raise ValueError("Trajectory vectors must be on the same device.")
    if any(not torch.isfinite(value).all().item() for value in tensors):
        raise ValueError("Trajectory vectors must be finite.")
    if torch.any(forward_log_probs > 1e-6).item() or torch.any(reference_log_probs > 1e-6).item():
        raise ValueError("Action log probabilities must not be positive.")

    forward_log_probs = forward_log_probs.float()
    log_flows = log_flows.float()
    log_reward = (reference_log_probs.detach().float().sum() + beta * float(safety_score)) / reward_temperature
    cumulative = torch.cat((forward_log_probs.new_zeros(1), forward_log_probs.cumsum(0)))
    endpoints = torch.cat((log_flows, log_reward.reshape(1))) - cumulative
    indices = torch.triu_indices(length + 1, length + 1, offset=1, device=forward_log_probs.device)
    start, end = indices[0], indices[1]
    weights = forward_log_probs.new_tensor(subtrajectory_lambda).pow(end - start - 1)
    loss = ((endpoints[start] - endpoints[end]).square() * weights).sum() / weights.sum()
    return loss, log_reward.detach()
