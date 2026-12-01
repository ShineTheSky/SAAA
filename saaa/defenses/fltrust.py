"""FLTrust aggregation defense."""

import torch

from saaa.defenses.fedavg import aggregate_fedavg


def aggregate_fltrust(client_updates, num_malicious, base_server_update, device):
    """
    FLTrust 聚合防御：基于服务器根数据集更新计算 ReLU 余弦信任分并归一化客户端范数后加权聚合。

    :param client_updates: 客户端更新列表 (List of dict)
    :param num_malicious: 恶意客户端数量（索引 0..num_malicious-1）
    :param base_server_update: 服务器在干净数据上训练出的基准更新 (Dict)
    :param device: 运算设备
    """
    num_clients = len(client_updates)
    if num_clients == 0:
        return None, 0.0

    g0_flat = torch.cat([base_server_update[k].flatten().to(device) for k in base_server_update])
    g0_norm = torch.norm(g0_flat) + 1e-10

    processed_updates = []
    trust_scores = []
    combined_scales = []

    for i in range(num_clients):
        gi_dict = client_updates[i]
        gi_flat = torch.cat([gi_dict[k].flatten().to(device) for k in gi_dict])
        gi_norm = torch.norm(gi_flat) + 1e-10

        cos_sim = torch.nn.functional.cosine_similarity(g0_flat.unsqueeze(0), gi_flat.unsqueeze(0))
        ts_i = torch.clamp(cos_sim, min=0.0).item()
        trust_scores.append(ts_i)

        if gi_norm > g0_norm:
            norm_scale = g0_norm / gi_norm
        else:
            norm_scale = 1.0

        combined_scale = ts_i * norm_scale
        combined_scales.append(combined_scale)

        scaled_update = {k: (v.to(device) * combined_scale).cpu() for k, v in gi_dict.items()}
        processed_updates.append(scaled_update)

    print("trust_scores:", [f"{score:.4f}" for score in trust_scores])

    ts_sum = sum(trust_scores) + 1e-10
    final_adjustment = num_clients / ts_sum
    selected_grads = [
        {k: v * final_adjustment for k, v in upd.items()}
        for upd in processed_updates
    ]

    mal_weight_sum = sum(combined_scales[i] for i in range(num_malicious) if i < num_clients)
    total_weight_sum = sum(combined_scales) + 1e-10
    malicious_weight_frac = float(mal_weight_sum / total_weight_sum)

    return aggregate_fedavg(selected_grads), malicious_weight_frac
