"""The FLAME aggregation baseline."""

from collections import Counter

import hdbscan
import numpy as np
import torch

from saaa.defenses.fedavg import aggregate_fedavg


def aggregate_flame(grad_list, num_malicious=0, device=None, noise_lambda=0.4, add_noise=True,
                    base_server_update=None):
    """
    FLAME defense for update dictionaries (aligned with Algorithm 1 of the paper).

    grad_list[i] = Δ_i = W_i - G_{t-1}   (client update)
    base_server_update = G_{t-1}           (previous-round reference)

    Paper: COSINEDISTANCE(W_1, ..., W_n) — cosine distance on model parameters W_i,
    NOT on the update Δ_i. We reconstruct W_i = G_{t-1} + Δ_i internally.
    Clipping bound S_t = MEDIAN(‖W_i - G_{t-1}‖) = MEDIAN(‖Δ_i‖) — same as before.

    :param noise_lambda: DP noise multiplier λ = 1/ε · √(2·ln(1.25/δ)).
                         Compute once outside; default ≈0.4 for ε=10, δ=1/n², n=50.
    :param add_noise: whether to apply Gaussian noise (disable for ablation).
    :param base_server_update: G_{t-1} (dict of tensors, same structure as grad_list entries).
    """
    num_clients = len(grad_list)
    if num_clients == 0:
        return None, 0
    if num_clients < 2:
        aggregated = aggregate_fedavg(grad_list)
        return aggregated, 0
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if base_server_update is None:
        print("[FLAME] WARNING: base_server_update not provided, "
              "falling back to cosine distance on updates Δ_i.")
    else:
        # Move G_{t-1} to device once so W_i = G_{t-1} + Δ_i does not mix devices.
        base_server_update = {name: t.to(device) for name, t in base_server_update.items()}

    with torch.no_grad():
        # Always compute ‖Δ_i‖ for clipping bound
        flat_updates = torch.stack([
            torch.cat([param.detach().flatten() for param in update.values()]).to(device)
            for update in grad_list
        ])
        update_norms = torch.linalg.norm(flat_updates, dim=1)

        # Paper: COSINEDISTANCE(W_1, ..., W_n) — reconstruct W_i = G_{t-1} + Δ_i
        if base_server_update is not None:
            param_names = list(grad_list[0].keys())
            flat_models = torch.stack([
                torch.cat([
                    (base_server_update[name] + update[name].to(device)).detach().flatten()
                    for name in param_names
                ]).to(device)
                for update in grad_list
            ])
        else:
            # Fallback: use Δ_i directly (legacy behaviour)
            flat_models = flat_updates

        model_norms = torch.linalg.norm(flat_models, dim=1)
        normalized = flat_models / model_norms.clamp_min(1e-12).unsqueeze(1)
        distance_tensor = 1.0 - torch.mm(normalized, normalized.t())
        distance_tensor.clamp_(0.0, 2.0)
        distance_tensor.fill_diagonal_(0.0)
        distance_matrix = distance_tensor.cpu().numpy().astype(np.float64)

    # Diagnostic: distance matrix stats
    dist_vals = distance_matrix[distance_matrix > 0]
    if dist_vals.size > 0:
        print(f"[FLAME] Distance stats — min:{dist_vals.min():.4f} "
              f"max:{dist_vals.max():.4f} mean:{dist_vals.mean():.4f} "
              f"median:{np.median(dist_vals):.4f}")

    # FLAME paper: min_cluster_size = n/2 + 1 is FIXED — guarantees majority benign.
    # No fallback to smaller sizes; if no cluster found, the updates are too scattered
    # to trust any subgroup, so we fall back to FedAvg over all clients.
    min_cluster_size = num_clients // 2 + 1
    print(f"[FLAME] min_cluster_size={min_cluster_size}, num_clients={num_clients}")

    clusterer = hdbscan.HDBSCAN(
        metric='precomputed',
        min_cluster_size=min_cluster_size,
        min_samples=1,
    )
    labels = clusterer.fit_predict(distance_matrix)
    label_counts = Counter(label for label in labels if label != -1)

    if label_counts:
        accepted_label, accepted_count = label_counts.most_common(1)[0]
        selected_indices = np.where(labels == accepted_label)[0].tolist()
        print(f"[FLAME] cluster found — label {accepted_label} "
              f"with {accepted_count}/{num_clients} clients")
    else:
        accepted_label, accepted_count = None, num_clients
        selected_indices = list(range(num_clients))
        print("[FLAME] HDBSCAN found no majority cluster. Falling back to FedAvg over all clients.")

    clip_bound = torch.median(update_norms)
    scale_factors_cpu = torch.clamp(
        clip_bound / update_norms.clamp_min(1e-10),
        max=1.0,
    ).cpu()

    clipped_updates = []
    for idx in selected_indices:
        scale_factor = scale_factors_cpu[idx]
        clipped_updates.append({
            name: param * scale_factor
            for name, param in grad_list[idx].items()
        })

    aggregated_grad = aggregate_fedavg(clipped_updates)

    sigma = (noise_lambda * clip_bound).detach().cpu()
    if add_noise and sigma.item() > 0:
        for name, param in aggregated_grad.items():
            aggregated_grad[name] = param + torch.randn_like(param) * sigma

    print(f"[FLAME] Labels: {labels.tolist()}")
    print(f"[FLAME] Selected cluster {accepted_label} with {accepted_count}/{num_clients} clients: {selected_indices}")
    print(f"[FLAME] Clip bound: {clip_bound.item():.6f}, noise sigma: {sigma.item():.6f}")

    successful_attackers_count = sum(1 for i in selected_indices if i < num_malicious)
    return aggregated_grad, successful_attackers_count
