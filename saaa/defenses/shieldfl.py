"""ShieldFL soft-weighted robust aggregation defense (plaintext adaptation).

Adapts ShieldFL (Ma et al., IEEE TIFS 2022) to a plaintext FL evaluation setting.
"""

import numpy as np
import torch

from saaa.defenses.fedavg import aggregate_fedavg


def aggregate_shieldfl(client_updates, num_malicious, prev_global_update, device, deg=1.2):
    """Confidence-weighted aggregation based on cosine deviation from a dynamic poisoning baseline."""
    num_clients = len(client_updates)
    if num_clients == 0:
        return None, 0

    if prev_global_update is None:
        return aggregate_fedavg(client_updates), 0

    # 1. Reference anchor from the previous global model state and norm clipping
    g_prev_flat = torch.cat([prev_global_update[k].flatten().to(device) for k in prev_global_update])
    max_norm = torch.norm(g_prev_flat) * 2.0

    client_grads_flat = []
    cos_sims_with_prev = []
    for i in range(num_clients):
        gi_dict = client_updates[i]
        gi_flat = torch.cat([gi_dict[k].flatten().to(device) for k in gi_dict])

        gnorm = torch.norm(gi_flat)
        if gnorm > max_norm:
            gi_flat = gi_flat * (max_norm / (gnorm + 1e-10))

        client_grads_flat.append(gi_flat)
        sim = torch.nn.functional.cosine_similarity(g_prev_flat.unsqueeze(0), gi_flat.unsqueeze(0))
        cos_sims_with_prev.append(sim.item())

    # 2. Construct the dynamic poisoning baseline g_star from the K lowest-similarity updates
    k_poison = max(1, num_malicious)
    low_sim_indices = sorted(range(num_clients), key=lambda i: cos_sims_with_prev[i])[:k_poison]
    g_star_flat = torch.mean(torch.stack([client_grads_flat[i] for i in low_sim_indices]), dim=0)

    # 3. Assign soft confidence weights eta_i = deg - cos(g_i, g_star)
    confidences = []
    for i in range(num_clients):
        sim_with_star = torch.nn.functional.cosine_similarity(
            g_star_flat.unsqueeze(0), client_grads_flat[i].unsqueeze(0)
        )
        confidences.append(deg - sim_with_star.item())

    # 4. Weighted aggregation and effective malicious weight tracking
    eta_sum = sum(confidences) + 1e-10
    weights = np.array(confidences, dtype=np.float64) / eta_sum
    malicious_weight = float(np.sum(weights[:num_malicious])) if num_malicious > 0 else 0.0
    total_weight = float(np.sum(weights)) + 1e-12
    malicious_weight_ratio = malicious_weight / total_weight
    successful_attackers_count = malicious_weight_ratio * num_clients
    print(
        f"[ShieldFL Defense] Malicious effective weight ratio: {malicious_weight_ratio:.6f}, "
        f"effective SARC: {successful_attackers_count:.6f}"
    )

    final_updates = [
        {k: (v.to(device) * float(weights[i]) * num_clients).cpu() for k, v in client_updates[i].items()}
        for i in range(num_clients)
    ]
    return aggregate_fedavg(final_updates), successful_attackers_count
