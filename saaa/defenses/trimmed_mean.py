"""Coordinate-wise Trimmed-Mean (TM) robust aggregation defense."""

import torch

from saaa.defenses.fedavg import aggregate_fedavg
from saaa.updates import flatten_updates, unflatten_update


def aggregate_coordinate_wise_trimmed_mean(grad_list, num_malicious, param_info, chunk_size=262144):
    """Coordinate-wise Trimmed-Mean aggregation (chunked to limit peak RAM)."""
    flat_updates, info = flatten_updates(grad_list)
    N, D = flat_updates.shape

    num_to_trim = num_malicious
    if N < 2 * num_to_trim + 1:
        print("[Trimmed-Mean Defense] Warning: N < 2f + 1. Falling back to FedAvg.")
        return aggregate_fedavg(grad_list)

    if num_to_trim == 0:
        aggregated_flat = torch.mean(flat_updates, dim=0)
    else:
        aggregated_flat = torch.empty(D, dtype=flat_updates.dtype, device=flat_updates.device)
        for start in range(0, D, chunk_size):
            end = min(start + chunk_size, D)
            sorted_chunk, _ = torch.sort(flat_updates[:, start:end], dim=0)
            aggregated_flat[start:end] = torch.mean(
                sorted_chunk[num_to_trim:-num_to_trim], dim=0
            )

    return unflatten_update(aggregated_flat, info, device='cpu')
