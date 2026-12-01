"""MESAS (Metric-Cascades) robust aggregation defense.

Implements MESAS (Krauss & Dmitrienko, ACM CCS 2023 / arXiv:2306.03600).
"""

from collections import OrderedDict
import warnings

import numpy as np
from scipy import stats
from sklearn.cluster import AgglomerativeClustering
import torch

from saaa.defenses.fedavg import aggregate_fedavg


_METRIC_NAMES = ("COS", "EUCL", "COUNT", "VAR", "MIN", "MAX")


def resolve_mesas_alpha(non_iid_alpha, alpha_override=None, alpha_iid=0.0001, alpha_non_iid=0.03):
    """Select MESAS significance level alpha according to data distribution."""
    if alpha_override is not None:
        return float(alpha_override)
    return float(alpha_iid) if float(non_iid_alpha) == 1.0 else float(alpha_non_iid)


def _group_param_names_by_layer(param_names, layer_mode="module"):
    """Group parameter tensor names into logical layers.

    Args:
        param_names: Ordered list of parameter names from `named_parameters()`.
        layer_mode:
            - "module": group `.weight` and `.bias` of the same module into one layer.
            - "param": treat every parameter tensor as its own layer.
    """
    if layer_mode == "param":
        return OrderedDict((name, [name]) for name in param_names)

    groups = OrderedDict()
    for name in param_names:
        if name.endswith(".weight") or name.endswith(".bias"):
            layer_name = name.rsplit(".", 1)[0]
        else:
            layer_name = name
        groups.setdefault(layer_name, []).append(name)
    return groups


def _compute_six_metrics_1d(flat_delta, flat_global, global_norm, eps=1e-12):
    """Compute the 6 MESAS scalar metrics for one client on a 1D parameter scope.

      - COS   = 1 - cosine_similarity(L_i^{r+1}, G^r)
      - EUCL  = ||L_i^{r+1} - G^r||_2
      - COUNT = sum(relu(sign(L_i^{r+1} - G^r)))
      - VAR   = var(L_i^{r+1})
      - MIN   = min(nonzero(|L_i^{r+1} - G^r|))
      - MAX   = max(|L_i^{r+1} - G^r|)
    """
    local_vec = flat_delta + flat_global

    if global_norm <= eps:
        cos_val = 0.0
    else:
        local_norm = torch.linalg.norm(local_vec).item()
        if local_norm <= eps:
            cos_val = 1.0
        else:
            cos_sim = torch.dot(local_vec, flat_global).item() / (local_norm * global_norm)
            cos_sim = max(-1.0, min(1.0, cos_sim))
            cos_val = max(0.0, min(2.0, 1.0 - cos_sim))

    eucl_val = torch.linalg.norm(flat_delta).item()
    count_val = float((flat_delta > 0).sum().item())
    var_val = float(torch.var(local_vec, unbiased=False).item())

    abs_delta = flat_delta.abs()
    max_val = float(abs_delta.max().item()) if abs_delta.numel() > 0 else 0.0
    nz_abs = abs_delta[abs_delta > 0]
    min_val = float(nz_abs.min().item()) if nz_abs.numel() > 0 else 0.0

    return cos_val, eucl_val, count_val, var_val, min_val, max_val


def _extract_mesas_metrics(grad_list, global_weights, device, layerwise=True, layer_mode="module"):
    """Extract all MESAS metric series (whole model + per layer) once per round."""
    num_clients = len(grad_list)
    param_names = list(grad_list[0].keys())
    layer_groups = _group_param_names_by_layer(param_names, layer_mode=layer_mode) if layerwise else OrderedDict()

    with torch.no_grad():
        global_param_flat = {
            name: global_weights[name].detach().to(device, non_blocking=True).float().reshape(-1)
            for name in param_names
        }
        whole_global = torch.cat([global_param_flat[name] for name in param_names], dim=0)
        whole_global_norm = torch.linalg.norm(whole_global).item()

        layer_global_vecs = OrderedDict()
        layer_global_norms = {}
        for layer_name, names in layer_groups.items():
            if len(names) == 1:
                g_vec = global_param_flat[names[0]]
            else:
                g_vec = torch.cat([global_param_flat[n] for n in names], dim=0)
            layer_global_vecs[layer_name] = g_vec
            layer_global_norms[layer_name] = torch.linalg.norm(g_vec).item()

        all_metrics = OrderedDict()
        for m_name in _METRIC_NAMES:
            all_metrics[f"whole.{m_name}"] = np.empty(num_clients, dtype=np.float64)
        for layer_name in layer_groups:
            for m_name in _METRIC_NAMES:
                all_metrics[f"{layer_name}.{m_name}"] = np.empty(num_clients, dtype=np.float64)

        for i, update in enumerate(grad_list):
            delta_param_flat = {
                name: update[name].detach().to(device, non_blocking=True).float().reshape(-1)
                for name in param_names
            }

            whole_delta = torch.cat([delta_param_flat[name] for name in param_names], dim=0)
            whole_vals = _compute_six_metrics_1d(whole_delta, whole_global, whole_global_norm)
            for m_name, val in zip(_METRIC_NAMES, whole_vals):
                all_metrics[f"whole.{m_name}"][i] = val

            for layer_name, names in layer_groups.items():
                if len(names) == 1:
                    l_delta = delta_param_flat[names[0]]
                else:
                    l_delta = torch.cat([delta_param_flat[n] for n in names], dim=0)
                l_vals = _compute_six_metrics_1d(
                    l_delta,
                    layer_global_vecs[layer_name],
                    layer_global_norms[layer_name],
                )
                for m_name, val in zip(_METRIC_NAMES, l_vals):
                    all_metrics[f"{layer_name}.{m_name}"][i] = val

    return all_metrics


def _is_metric_significant(values, alpha=0.0001):
    """Run MESAS's four statistical tests (ST-T, ST-V, ST-D, ST-3sigma)."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.size < 3:
        return False, "", ""
    if not np.all(np.isfinite(vals)):
        return False, "", ""
    if np.ptp(vals) <= 1e-12:
        return False, "", ""

    med = float(np.median(vals))
    l1 = np.abs(vals[vals > med] - med)
    l2 = np.abs(vals[vals < med] - med)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        if l1.size >= 2 and l2.size >= 2:
            if np.ptp(l1) > 1e-12 or np.ptp(l2) > 1e-12:
                _, p_t = stats.ttest_ind(l1, l2, equal_var=True)
                if np.isfinite(p_t) and p_t < alpha:
                    return True, f"ST-T(p={p_t:.2e})", "cluster"

                _, p_v = stats.levene(l1, l2)
                if np.isfinite(p_v) and p_v < alpha:
                    return True, f"ST-V(p={p_v:.2e})", "cluster"

        if l1.size >= 1 and l2.size >= 1:
            _, p_d = stats.ks_2samp(l1, l2)
            if np.isfinite(p_d) and p_d < alpha:
                return True, f"ST-D(p={p_d:.2e})", "cluster"

    mu = float(np.mean(vals))
    sigma = float(np.std(vals))
    if sigma > 1e-12 and np.any(np.abs(vals - mu) > 3.0 * sigma):
        return True, "ST-3sigma", "outlier"

    return False, "", ""


def _extract_3sigma_outliers(values, active_indices):
    """Return clients strictly outside [mu - 3*sigma, mu + 3*sigma] and their direction."""
    vals = np.asarray(values, dtype=np.float64)
    mu = float(np.mean(vals))
    sigma = float(np.std(vals))
    if sigma <= 1e-12:
        return [], ""

    outlier_mask = np.abs(vals - mu) > 3.0 * sigma
    pruned = [active_indices[i] for i in np.where(outlier_mask)[0]]
    if not pruned or len(pruned) >= len(active_indices) / 2.0:
        return [], ""

    out_mean = float(np.mean(vals[outlier_mask]))
    in_mean = float(np.mean(vals[~outlier_mask]))
    direction = "low" if out_mean < in_mean else "high"
    return pruned, direction


def _make_agglomerative_clusterer(linkage="average"):
    """Build 2-cluster Euclidean AgglomerativeClustering across sklearn versions."""
    if linkage == "ward":
        return AgglomerativeClustering(n_clusters=2, linkage="ward")
    try:
        return AgglomerativeClustering(n_clusters=2, metric="euclidean", linkage=linkage)
    except TypeError:
        return AgglomerativeClustering(n_clusters=2, affinity="euclidean", linkage=linkage)


def _cluster_minority_indices(values, active_indices, linkage="average"):
    """Apply 2-cluster Euclidean Agglomerative Clustering and return (pruned_indices, direction)."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.size < 2 or np.ptp(vals) <= 1e-12:
        return [], ""

    clusterer = _make_agglomerative_clusterer(linkage=linkage)
    labels = clusterer.fit_predict(vals.reshape(-1, 1))

    mask0 = labels == 0
    mask1 = labels == 1
    idx0 = [active_indices[i] for i in np.where(mask0)[0]]
    idx1 = [active_indices[i] for i in np.where(mask1)[0]]
    mean0 = float(np.mean(vals[mask0]))
    mean1 = float(np.mean(vals[mask1]))

    if len(idx0) < len(idx1):
        return idx0, ("low" if mean0 < mean1 else "high")
    if len(idx1) < len(idx0):
        return idx1, ("low" if mean1 < mean0 else "high")

    med = float(np.median(vals))
    dist0 = float(np.mean(np.abs(vals[mask0] - med)))
    dist1 = float(np.mean(np.abs(vals[mask1] - med)))
    if dist0 > dist1:
        return idx0, ("low" if mean0 < mean1 else "high")
    return idx1, ("low" if mean1 < mean0 else "high")


def aggregate_mesas(
    grad_list,
    global_weights,
    num_malicious=0,
    device=None,
    significance_level=0.0001,
    layerwise=True,
    layer_mode="module",
    linkage="average",
    min_remaining_clients=None,
):
    """MESAS (Metric-Cascades) robust aggregation defense.

    Args:
        grad_list: List of N client update dicts Δ_i = L_i^{r+1} - G^r.
        global_weights: Dict of current round global model weights G^r.
        num_malicious: Number of malicious clients (indices 0..num_malicious-1) for ASR tracking.
        device: PyTorch device used for metric extraction.
        significance_level: Statistical test threshold alpha.
        layerwise: Whether to run metrics per layer in addition to whole model.
        layer_mode: "module" (group weight+bias per layer) or "param".
        linkage: AgglomerativeClustering linkage ("average", "complete", or "ward").
        min_remaining_clients: Safety floor honoring the majority-benign assumption.
            Defaults to num_clients // 2 + 1.

    Returns:
        (aggregated_grad, successful_attackers_count)
    """
    num_clients = len(grad_list)
    if num_clients == 0:
        return None, 0
    if num_clients < 3:
        selected_indices = list(range(num_clients))
        sarc = sum(1 for i in selected_indices if i < num_malicious)
        return aggregate_fedavg(grad_list), sarc

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if min_remaining_clients is None:
        min_remaining_clients = num_clients // 2 + 1

    all_metrics = _extract_mesas_metrics(
        grad_list,
        global_weights,
        device=device,
        layerwise=layerwise,
        layer_mode=layer_mode,
    )

    active_indices = list(range(num_clients))
    iteration = 0

    while len(active_indices) > min_remaining_clients:
        iteration += 1
        flag_counts = {}

        for metric_array in all_metrics.values():
            active_vals = metric_array[active_indices]
            is_sig, _, prune_mode = _is_metric_significant(active_vals, alpha=significance_level)
            if is_sig:
                if prune_mode == "outlier":
                    pruned, _ = _extract_3sigma_outliers(active_vals, active_indices)
                else:
                    pruned, _ = _cluster_minority_indices(
                        active_vals, active_indices, linkage=linkage
                    )
                for client_idx in pruned:
                    flag_counts[client_idx] = flag_counts.get(client_idx, 0) + 1

        if not flag_counts:
            break

        to_prune = set(flag_counts.keys())
        remaining = [idx for idx in active_indices if idx not in to_prune]

        if len(remaining) < min_remaining_clients:
            max_removable = len(active_indices) - min_remaining_clients
            if max_removable <= 0:
                break
            sorted_flagged = sorted(
                flag_counts.items(),
                key=lambda kv: (-kv[1], kv[0]),
            )
            to_prune = {idx for idx, _ in sorted_flagged[:max_removable]}
            remaining = [idx for idx in active_indices if idx not in to_prune]

        if len(remaining) == len(active_indices):
            break
        active_indices = remaining

    selected_indices = active_indices
    successful_attackers_count = sum(1 for i in selected_indices if i < num_malicious)
    kept_benign = len(selected_indices) - successful_attackers_count

    print(
        f"[MESAS] alpha={significance_level} | iters={iteration} | "
        f"kept {len(selected_indices)}/{num_clients} clients "
        f"(benign={kept_benign}/{num_clients - num_malicious}, "
        f"malicious={successful_attackers_count}/{num_malicious})"
    )

    selected_grads = [grad_list[i] for i in selected_indices]
    return aggregate_fedavg(selected_grads), successful_attackers_count
