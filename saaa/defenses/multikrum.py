"""MultiKrum (MK) robust aggregation defense."""

import numpy as np
import torch

from saaa.defenses.fedavg import aggregate_fedavg
from saaa.updates import flatten_updates, get_distance_matrix


def aggregate_krum_base(flat_updates, num_malicious, select_best_m=1):
    """Compute Krum scores and return indices of the lowest-score clients."""
    N = len(flat_updates)
    m = N - num_malicious - 2
    if m < 1:
        print("[MultiKrum] Warning: Krum condition N > 2f + 2 not met. Selecting all.")
        return list(range(N))

    distance_matrix = get_distance_matrix(flat_updates)
    krum_scores = []
    for i in range(N):
        sorted_distances, _ = torch.sort(distance_matrix[i])
        score = torch.sum(sorted_distances[1:m + 1])
        krum_scores.append(score.item())

    best_indices = np.argsort(krum_scores)[:select_best_m]
    return list(best_indices)


def aggregate_multikrum(grad_list, num_malicious, param_info):
    """MultiKrum aggregation: select N - f lowest-score clients and average."""
    flat_updates, _ = flatten_updates(grad_list)
    N = len(grad_list)
    num_select = N - num_malicious
    if num_select <= 0:
        return aggregate_fedavg(grad_list), num_malicious

    selected_indices = aggregate_krum_base(flat_updates, num_malicious, select_best_m=num_select)

    print(f"[MultiKrum Defense] Selected {selected_indices} clients.")
    successful_attackers_count = sum(1 for i in selected_indices if i < num_malicious)
    selected_grads = [grad_list[i] for i in selected_indices]
    return aggregate_fedavg(selected_grads), successful_attackers_count
