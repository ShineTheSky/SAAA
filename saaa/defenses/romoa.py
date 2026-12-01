"""Romoa aggregation defense."""

from sklearn.cluster import MeanShift, estimate_bandwidth
import numpy as np
import torch
import torch.nn.functional as F


def aggregate_romoa(
    client_models,
    last_synced_model,
    num_malicious,
    device,
    history_sanitizing_factors=None,
    beta=0.5,
    tau=1,
    current_iter=1,
):
    """
    Romoa 聚合防御。
    :param client_models: List of state_dicts
    :param last_synced_model: state_dict
    """
    N = len(client_models)
    gamma = 1.0 / N

    # --- 1. 参数筛选与前瞻方向计算 (Equation 1-4) ---
    lookahead_avg = {}
    for key in last_synced_model.keys():
        theta_sync = last_synced_model[key].to(device)
        client_selected_updates = []

        for i in range(N):
            v_i = client_models[i][key].to(device) - theta_sync
            v_abs = torch.abs(v_i)
            k = max(1, int(v_abs.numel() * gamma))
            threshold = torch.kthvalue(v_abs.view(-1), max(1, v_abs.numel() - k + 1)).values
            mask = v_abs >= threshold

            v_hat_i = torch.zeros_like(v_i)
            v_hat_i[mask] = v_i[mask]
            client_selected_updates.append(v_hat_i)

        lookahead_avg[key] = torch.mean(torch.stack(client_selected_updates), dim=0)

    if history_sanitizing_factors is None:
        history_sanitizing_factors = torch.full((N,), 1.0 / N, device=device)

    # --- 2. 准备全局梯度数据并计算混合相似度特征 (Equation 5-7) ---
    all_v_i_list = [[] for _ in range(N)]
    all_v_g_list = []

    for key in last_synced_model.keys():
        theta_sync = last_synced_model[key].to(device)
        v_g_layer = lookahead_avg[key].to(device)
        all_v_g_list.append(v_g_layer.view(-1))

        for i in range(N):
            v_i_layer = client_models[i][key].to(device) - theta_sync
            all_v_i_list[i].append(v_i_layer.view(-1))

    full_v_g = torch.cat(all_v_g_list)
    full_v_i = [torch.cat(l) for l in all_v_i_list]

    s_cos_globals = torch.zeros(N, device=device)
    for i in range(N):
        v_i_abs = torch.abs(full_v_i[i])
        k = max(1, int(v_i_abs.numel() * gamma))
        _, topk_indices = torch.topk(v_i_abs, k)

        v_i_sel = full_v_i[i][topk_indices]
        v_g_sel = full_v_g[topk_indices]
        s_cos_globals[i] = torch.sum(v_i_sel * v_g_sel) / (
            torch.norm(v_i_sel) * torch.norm(v_g_sel) + 1e-9
        )

    num_layers = len(last_synced_model)
    client_features = torch.zeros((N, 1 + 2 * num_layers), device=device)

    for i in range(N):
        feat = [s_cos_globals[i].item()]

        for key in last_synced_model.keys():
            v_i_layer = client_models[i][key].to(device) - last_synced_model[key].to(device)
            v_g_layer = lookahead_avg[key].to(device)

            l_cos = F.cosine_similarity(v_i_layer.view(1, -1), v_g_layer.view(1, -1)).item()

            v_i_std = v_i_layer - torch.mean(v_i_layer)
            v_g_std = v_g_layer - torch.mean(v_g_layer)
            l_pear = F.cosine_similarity(v_i_std.view(1, -1), v_g_std.view(1, -1)).item()

            feat.extend([l_cos, l_pear])

        client_features[i] = torch.tensor(feat)

    # --- 3. MeanShift 聚类与清洗因子计算 (Equation 8-10) ---
    client_features_np = client_features.cpu().numpy()
    try:
        bw = estimate_bandwidth(client_features_np, quantile=0.3, n_samples=N)
        if bw <= 1e-6:
            bw = 0.1
        ms = MeanShift(bandwidth=bw, bin_seeding=True)
        ms.fit(client_features_np)
        labels = ms.labels_
        cluster_centers = ms.cluster_centers_
    except Exception as e:
        print(f"MeanShift failed: {e}, falling back to single cluster.")
        labels = np.zeros(N, dtype=int)
        cluster_centers = np.mean(client_features_np, axis=0, keepdims=True)

    main_cluster_idx = np.bincount(labels).argmax()
    c_w = cluster_centers[main_cluster_idx]
    c_w_tensor = torch.from_numpy(c_w).to(device)

    f_t = torch.mean(client_features - c_w_tensor.unsqueeze(0), dim=1)
    f_t_std = (f_t - torch.mean(f_t)) / (torch.std(f_t) + 1e-9) if N > 1 else f_t
    print(f_t_std)

    # --- 4. 动量更新 (Equation 11) ---
    softmax_f = F.softmax(f_t_std, dim=0)
    updated_factors = beta * softmax_f + (1 - beta) * history_sanitizing_factors
    print(updated_factors)

    # --- 5. 加权聚合 ---
    aggregated_state = {}
    if current_iter % tau == 0:
        for key in last_synced_model.keys():
            weighted_params = [client_models[i][key].to(device) * updated_factors[i] for i in range(N)]
            aggregated_state[key] = torch.sum(torch.stack(weighted_params), dim=0)
    else:
        aggregated_state = last_synced_model

    total_weight = torch.sum(updated_factors).clamp_min(1e-12)
    malicious_weight = (
        torch.sum(updated_factors[:num_malicious])
        if num_malicious > 0
        else torch.tensor(0.0, device=device)
    )
    malicious_weight_ratio = malicious_weight / total_weight
    successful_attackers_count = (malicious_weight_ratio * N).item()
    print(
        f"[ROMOA Defense] Malicious effective weight ratio: {malicious_weight_ratio.item():.6f}, "
        f"effective SARC: {successful_attackers_count:.6f}"
    )

    return aggregated_state, updated_factors, successful_attackers_count
