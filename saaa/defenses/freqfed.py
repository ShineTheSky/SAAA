"""The FreqFed aggregation baseline."""

from collections import Counter
import math

from scipy.fft import dctn
import hdbscan
import numpy as np
import torch

from saaa.defenses.fedavg import aggregate_fedavg


def _freqfed_low_frequency_features(update, max_features=None, low_freq_ratio=0.25):
    """
    Extract low-frequency DCT coefficients per layer.

    Paper: keeps all coefficients satisfying i + j <= floor(|V|/2).
    Here we approximate with low_freq_ratio (N-d analogue via frequency-index sum).
    max_features=None preserves all low-frequency coefficients (paper behaviour).
    Set max_features to a concrete value only for engineering optimisation.
    """
    layer_features = []
    for param in update.values():
        values = param.detach().cpu().float().numpy()
        if values.size == 0:
            continue

        coeffs = dctn(values, type=2, norm='ortho')
        if coeffs.ndim == 0:
            layer_features.append(coeffs.reshape(1))
            continue

        freq_order = np.indices(coeffs.shape).sum(axis=0).reshape(-1)
        coeffs_flat = coeffs.reshape(-1)
        keep = max(1, int(math.ceil(coeffs_flat.size * low_freq_ratio)))
        keep = min(keep, coeffs_flat.size)
        low_freq_indices = np.argsort(freq_order, kind='stable')[:keep]
        layer_features.append(coeffs_flat[low_freq_indices])

    if not layer_features:
        return np.zeros(1, dtype=np.float32)

    # No truncation by default (paper behaviour); only cap when explicitly requested.
    if max_features is not None:
        total_features = sum(feature.size for feature in layer_features)
        if total_features > max_features:
            capped_features = []
            remaining_budget = max_features
            remaining_total = total_features
            for feature in layer_features:
                if remaining_budget <= 0:
                    break
                quota = max(1, int(round(remaining_budget * feature.size / remaining_total)))
                quota = min(quota, feature.size, remaining_budget)
                capped_features.append(feature[:quota])
                remaining_budget -= quota
                remaining_total -= feature.size
            layer_features = capped_features

    features = np.concatenate(layer_features).astype(np.float32, copy=False)
    return features


def aggregate_freqfed(grad_list, num_malicious=0, max_features=None, device=None,
                      base_server_update=None):
    """
    FreqFed defense (aligned with Algorithm 1 of the paper).

    Paper: V_i^t ← DCT(W_i^t) — DCT on model weights, NOT on the update Δ_i.
    We reconstruct W_i = G_{t-1} + Δ_i internally before applying DCT.

    :param base_server_update: G_{t-1} (dict of tensors, same structure as grad_list entries).
    """
    num_clients = len(grad_list)
    if num_clients == 0:
        return None, 0
    if num_clients < 2:
        return aggregate_fedavg(grad_list), 0
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Reconstruct W_i = G_{t-1} + Δ_i for DCT (paper: DCT of model weights, not updates)
    if base_server_update is not None:
        base_server_update = {name: t.to(device) for name, t in base_server_update.items()}
        weight_list = [{name: base_server_update[name] + update[name].to(device)
                        for name in update.keys()}
                       for update in grad_list]
    else:
        print("[FreqFed Defense] WARNING: base_server_update not provided, "
              "falling back to DCT on updates Δ_i.")
        weight_list = grad_list

    print("[FreqFed Defense] Extracting low-frequency DCT features...")
    features = [_freqfed_low_frequency_features(w, max_features=max_features) for w in weight_list]
    feature_dim = max(len(feature) for feature in features)
    feature_matrix = np.zeros((num_clients, feature_dim), dtype=np.float32)
    for idx, feature in enumerate(features):
        feature_matrix[idx, :len(feature)] = feature

    with torch.no_grad():
        feature_tensor = torch.from_numpy(feature_matrix).to(device, non_blocking=True)
        norms = torch.linalg.norm(feature_tensor, dim=1, keepdim=True).clamp_min_(1e-12)
        normalized = feature_tensor / norms
        distance_tensor = 1.0 - torch.mm(normalized, normalized.t())
        distance_tensor.clamp_(0.0, 2.0)
        distance_tensor.fill_diagonal_(0.0)
        distance_matrix = distance_tensor.cpu().numpy().astype(np.float64)

    # Fallback chain: try progressively smaller min_cluster_size to handle non-IID.
    for mcs in [num_clients // 2 + 1, max(2, num_clients // 3), max(2, num_clients // 5), 2]:
        clusterer = hdbscan.HDBSCAN(
            metric='precomputed',
            min_cluster_size=mcs,
            min_samples=1,
        )
        labels = clusterer.fit_predict(distance_matrix)
        label_counts = Counter(label for label in labels if label != -1)
        if label_counts:
            accepted_label, accepted_count = label_counts.most_common(1)[0]
            selected_indices = np.where(labels == accepted_label)[0].tolist()
            print(f"[FreqFed Defense] mcs={mcs} succeeded — label {accepted_label} "
                  f"with {accepted_count}/{num_clients} clients")
            break
    else:
        print("[FreqFed Defense] HDBSCAN returned only noise at all mcs. Falling back to FedAvg.")
        return aggregate_fedavg(grad_list), num_malicious

    print(f"[FreqFed Defense] Labels: {labels.tolist()}")
    print(f"[FreqFed Defense] Selected cluster {accepted_label} with {accepted_count}/{num_clients} clients: {selected_indices}")

    successful_attackers_count = sum(1 for i in selected_indices if i < num_malicious)
    selected_grads = [grad_list[i] for i in selected_indices]
    return aggregate_fedavg(selected_grads), successful_attackers_count
