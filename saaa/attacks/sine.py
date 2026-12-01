"""Sine attack implementation."""

import torch


def solve_sine_equation(g_self_flat, g_avg_flat, alpha, cos_sim, k_idx, device):
    """
    通过解一元二次方程调整第 k 维，使余弦相似度正好为 alpha
    方程形式: (A + g_cl[k]*x)^2 = alpha^2 * (B + x^2) * norm_cl^2
    """
    norm_avg_sq = torch.norm(g_avg_flat) ** 2
    g_self_k = g_self_flat[k_idx]
    g_avg_k = g_avg_flat[k_idx]

    A = torch.dot(g_self_flat, g_avg_flat) - (g_self_k * g_avg_k)
    B = torch.dot(g_self_flat, g_self_flat) - (g_self_k ** 2)
    C = norm_avg_sq

    a = (g_avg_k * alpha) ** 2 - ((cos_sim ** 2) * C)
    b = 2 * A * g_avg_k * (alpha ** 2)
    c = ((A ** 2) * (alpha ** 2)) - ((cos_sim ** 2) * C * B)

    delta = b ** 2 - 4 * a * c
    if delta < 0:
        return g_self_k, False

    root1 = (-b + torch.sqrt(delta)) / (2 * a)
    root2 = (-b - torch.sqrt(delta)) / (2 * a)

    dist1 = torch.abs(root1 - g_self_k)
    dist2 = torch.abs(root2 - g_self_k)

    return root1 if dist1 > dist2 else root2, True


def apply_sine_attack_fc_optimized(
    client_updates, mal_indices, attack_params, device, top_k=10000, base_server_update=None
):
    """
    优化版 Sine 攻击：
    1. 构造参考梯度 G_cl，并基于均值解方程生成全局恶意梯度模板 best_g_mal_template。
    2. 为每个恶意客户端应用该模板，并添加微小随机扰动。
    """
    alpha = float(attack_params.get('alpha', 2))
    gamma_n = float(attack_params.get('gamma_n', 100))
    noise_std = float(attack_params.get('noise_sin_std', 1e-6))

    mal_updates = [client_updates[i] for i in mal_indices]
    if not mal_updates:
        return client_updates

    keys = list(mal_updates[0].keys())
    layer_shapes = {k: mal_updates[0][k].shape for k in keys}

    flattened_mal_grads = [
        torch.cat([m[k].to(device).flatten() for k in keys]) for m in mal_updates
    ]
    flattened_all_grads = [
        torch.cat([m[k].to(device).flatten() for k in keys]) for m in client_updates
    ]

    g_mean_benign = torch.stack(flattened_all_grads).mean(dim=0)
    if base_server_update is not None:
        g_cl_global = torch.cat([base_server_update[k].to(device).flatten() for k in keys])
    else:
        g_cl_global = torch.stack(flattened_mal_grads).mean(dim=0).clone()

    norm_cl = torch.norm(g_cl_global)
    native_alpha = torch.nn.functional.cosine_similarity(
        g_mean_benign.unsqueeze(0), g_cl_global.unsqueeze(0)
    ).item()

    best_g_mal_template = g_mean_benign.clone()
    upper_bound = gamma_n * norm_cl
    lower_bound = (1.0 / gamma_n) * norm_cl

    diff = torch.abs(g_mean_benign - g_cl_global)
    k_eff = min(top_k, diff.numel())
    _, top_indices = torch.topk(diff, k_eff)
    top_indices_cpu = top_indices.cpu().tolist()

    min_cos = torch.tensor(1.0, device=device)
    found_solution = False

    for i in top_indices_cpu:
        new_xi, solved = solve_sine_equation(best_g_mal_template, g_cl_global, alpha, native_alpha, i, device)

        if solved:
            temp_mal = best_g_mal_template.clone()
            temp_mal[i] = new_xi

            constructed_sim = torch.nn.functional.cosine_similarity(
                temp_mal.unsqueeze(0), g_mean_benign.unsqueeze(0)
            )

            if constructed_sim < min_cos:
                if lower_bound < torch.norm(temp_mal) < upper_bound:
                    min_cos = constructed_sim
                    best_g_mal_template = temp_mal
                    found_solution = True

    if not found_solution:
        print("Warning: 无法找到满足范数约束的解，使用原始均值。")

    original_sim = torch.nn.functional.cosine_similarity(
        g_mean_benign.unsqueeze(0), g_cl_global.unsqueeze(0)
    ).item()
    constructed_sim_cl = torch.nn.functional.cosine_similarity(
        best_g_mal_template.unsqueeze(0), g_cl_global.unsqueeze(0)
    ).item()
    print("--------------------------------------------------")
    print(f"  > 原始良性梯度 vs 参考向量余弦值: {original_sim:.6f}")
    print(f"  > 构造恶意梯度 vs 参考向量余弦值: {constructed_sim_cl:.6f}")

    for mal_idx in mal_indices:
        noise = torch.randn_like(best_g_mal_template) * noise_std
        poisoned_grad = best_g_mal_template + noise

        poisoned_dict = {}
        curr_ptr = 0
        for k in keys:
            num_el = layer_shapes[k].numel()
            poisoned_dict[k] = poisoned_grad[curr_ptr: curr_ptr + num_el].view(layer_shapes[k]).cpu()
            curr_ptr += num_el
        client_updates[mal_idx] = poisoned_dict

    return client_updates
