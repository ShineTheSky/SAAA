"""Little Is Enough (LIE) Byzantine poisoning attack."""

import numpy as np
import torch

try:
    from scipy.stats import norm
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Warning: scipy not installed. Using a fallback z_max value for LIE attack.")


def calculate_zmax(n, m):
    """Compute the perturbation factor z_max following LIE Algorithm 3."""
    s = np.floor(n / 2 + 1) - m

    if s <= 0 or n - m == 0:
        return 10.0

    p_target = (n - m - s) / (n - m)

    try:
        z_max = norm.ppf(p_target)
        return max(0.3, abs(z_max))
    except Exception:
        return 1.5


def apply_lie_attack(client_updates, malicious_client_indices, attack_params, device):
    """Apply the LIE attack: replace malicious updates with mu - z_max * sigma."""
    N = len(client_updates)
    benign_indices = [i for i in range(N) if i not in malicious_client_indices]
    if not benign_indices:
        print("Warning: No benign clients available. Cannot perform LIE attack.")
        return client_updates

    benign_updates = [client_updates[i] for i in benign_indices]
    B_avg = {}
    B_std = {}

    update_tensors = {}
    for update in benign_updates:
        for name, tensor in update.items():
            update_tensors.setdefault(name, []).append(tensor.cpu())

    for name, tensors in update_tensors.items():
        stacked_tensors = torch.stack(tensors, dim=0)
        B_avg[name] = torch.mean(stacked_tensors, dim=0).to(device)
        B_std[name] = torch.std(stacked_tensors, dim=0).to(device) + 1e-6

    if not B_avg or not B_std:
        print("Warning: B_avg/B_std unavailable for LIE attack; aborting.")
        return client_updates

    z_max = (attack_params or {}).get('z_max', calculate_zmax(N, len(malicious_client_indices)))
    print(f"Attack: LIE - z_max={z_max}")

    malicious_update_cpu = {}
    for name, mu_tensor in B_avg.items():
        sigma_tensor = B_std[name]
        malicious_update_cpu[name] = (mu_tensor - z_max * sigma_tensor).cpu()

    for i in malicious_client_indices:
        client_updates[i] = {name: grad.clone() for name, grad in malicious_update_cpu.items()}

    return client_updates
