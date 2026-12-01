"""Standard FedAvg (FA) aggregation."""

import torch


def aggregate_fedavg(grad_list):
    """Uniformly average a list of client update dictionaries on CPU."""
    if not grad_list:
        return None
    aggregated_grad = {
        name: torch.zeros_like(grad_list[0][name], device='cpu')
        for name in grad_list[0]
    }

    for grad in grad_list:
        for name, g in grad.items():
            aggregated_grad[name] += g.cpu().clone()

    num_clients = len(grad_list)
    for name in aggregated_grad:
        aggregated_grad[name] /= num_clients

    return aggregated_grad
