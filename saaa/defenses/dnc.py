"""Divide-and-Conquer (DnC) robust aggregation defense."""

import torch

from saaa.defenses.fedavg import aggregate_fedavg
from saaa.updates import flatten_updates


def aggregate_dnc(grad_list, num_malicious, param_info, num_iters=1, sub_dim=10000):
    """Divide-and-Conquer (DnC) spectral outlier-filtering aggregation.

    Args:
        grad_list: List of client update dicts.
        num_malicious: Estimated number of malicious clients f.
        param_info: Parameter metadata (kept for signature uniformity).
        num_iters: Number of iterative filtering rounds (default: 1).
        sub_dim: Subsampled coordinate dimension for scalable SVD.
    """
    flat_updates, _ = flatten_updates(grad_list)
    N = len(grad_list)
    D = flat_updates.shape[1]

    if not isinstance(flat_updates, torch.Tensor):
        flat_updates = torch.from_numpy(flat_updates).float()

    keep_indices = list(range(N))
    num_to_remove = num_malicious

    for _ in range(num_iters):
        if len(keep_indices) <= N - num_to_remove:
            break

        current_updates = flat_updates[keep_indices]
        mu = torch.mean(current_updates, dim=0)
        centered_updates = current_updates - mu

        if D > sub_dim:
            indices = torch.randperm(D)[:sub_dim]
            sampled_updates = centered_updates[:, indices]
        else:
            sampled_updates = centered_updates

        _, _, V = torch.svd(sampled_updates)
        top_v = V[:, 0:1]

        scores = torch.norm(torch.mm(sampled_updates, top_v), dim=1)
        _, top_idx = torch.topk(scores, k=min(num_to_remove, len(keep_indices) - 1))

        remove_global_indices = [keep_indices[i] for i in top_idx.tolist()]
        keep_indices = [i for i in keep_indices if i not in remove_global_indices]

    print(f"[DnC Defense] Removed {N - len(keep_indices)} clients. Selected: {keep_indices}")

    selected_grads = [grad_list[i] for i in keep_indices]
    successful_attackers_count = sum(1 for i in keep_indices if i < num_malicious)

    return aggregate_fedavg(selected_grads), successful_attackers_count
