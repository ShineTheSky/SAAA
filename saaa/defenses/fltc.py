"""FLTC coordinate-level robust aggregation defense.

Implements FLTC (Kasyap & Tripathy, IEEE TDSC 2024, Algorithm 2).
"""

import torch


def aggregate_fltc(client_updates, base_server_update, device):
    """Coordinate-level majority-voting and min-max weighted aggregation (FLTC)."""
    if not client_updates:
        return None

    # 1. Flatten all client updates and server reference update
    all_client_grads = torch.stack([
        torch.cat([u[k].flatten().to(device) for k in u.keys()])
        for u in client_updates
    ])
    base_grad = torch.cat([
        base_server_update[k].flatten().to(device)
        for k in base_server_update.keys()
    ])

    # 2. Compute whole-model Euclidean distances to the server reference
    diff = all_client_grads - base_grad.unsqueeze(0)
    euclidean_dist = torch.norm(diff, p=2, dim=1, keepdim=True) + 1e-9

    # 3. Coordinate-wise directional cosine trust scores & majority trimming
    trust_vector = (base_grad.unsqueeze(0) - all_client_grads) / euclidean_dist

    pos_mask = trust_vector > 0
    neg_mask = trust_vector <= 0
    is_pos_majority = pos_mask.sum(dim=0) > neg_mask.sum(dim=0)

    trusted_mask = torch.where(is_pos_majority.unsqueeze(0), pos_mask, neg_mask)
    trust_vector = torch.where(trusted_mask, trust_vector, torch.zeros_like(trust_vector))

    # Coordinate-wise min-max normalization over trusted coordinates
    max_v, _ = torch.max(trust_vector, dim=0)
    min_v, _ = torch.min(trust_vector, dim=0)
    norm_denom = max_v - min_v + 1e-9
    normalized_scores = (trust_vector - min_v) / norm_denom
    normalized_scores = torch.where(trusted_mask, normalized_scores, torch.zeros_like(normalized_scores))

    # 4. Coordinate-wise weighted aggregation
    sum_weights = torch.sum(normalized_scores, dim=0) + 1e-9
    final_grad_vec = torch.sum(all_client_grads * normalized_scores, dim=0) / sum_weights

    # 5. Unflatten back to parameter dict
    aggregated_grad = {}
    current_idx = 0
    for k in client_updates[0].keys():
        num_elements = client_updates[0][k].numel()
        param_shape = client_updates[0][k].shape
        aggregated_grad[k] = final_grad_vec[current_idx:current_idx + num_elements].view(param_shape).cpu()
        current_idx += num_elements

    return aggregated_grad
