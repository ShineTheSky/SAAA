"""SAAA and SAAA_FC attack implementations."""

import math

import torch


def apply_layerwise_SAAA_importance_adaptive(
    client_updates, mal_indices, base_server_update, device, top_k_ratio=1.0, attack_params=None
):
    """Layer-wise importance-adaptive SAAA attack using a reference update g_0."""
    sigmoid_scale = float(attack_params.get('saaa_sigmoid_scale', 10)) if attack_params else 10.0
    sigmoid_shift = float(attack_params.get('saaa_sigmoid_shift', 0)) if attack_params else 0.0
    jitter_delta_str = attack_params.get('saaa_jitter_delta', 'pi/20') if attack_params else 'pi/20'
    jitter_scale = eval(jitter_delta_str, {"pi": torch.pi, "math": math, "torch": torch})

    keys = list(base_server_update.keys())
    g0_eval = torch.cat([v.flatten() for v in base_server_update.values()]).to(device)
    flatten_dict = lambda d: torch.cat([v.flatten() for v in d.values()])

    for idx in mal_indices:
        original_client_dict = client_updates[idx]
        layer_norms = {k: torch.norm(original_client_dict[k].float()) for k in keys}
        total_norm = torch.sum(torch.stack(list(layer_norms.values()))) + 1e-9

        new_mal_update = {}
        theta_log = {}

        for key in keys:
            g_I = original_client_dict[key].flatten().to(device).float()
            g_0 = base_server_update[key].flatten().to(device).float()
            shape = base_server_update[key].shape

            importance = layer_norms[key] / total_norm

            dot_S = torch.dot(g_I, g_0)
            norm_v_S_sq = torch.dot(g_0, g_0) + 1e-9
            p_parallel = (dot_S / norm_v_S_sq) * g_0
            p_perp = g_I - p_parallel

            x = (importance - sigmoid_shift) * sigmoid_scale
            alpha = torch.sigmoid(x) * 2 - 1
            theta = torch.pi - (alpha * (torch.pi / 2.0))

            noise = (torch.rand(1, device=device) * 2.0 - 1.0) * jitter_scale
            theta = torch.clamp(theta + noise, min=0.0, max=torch.pi)
            theta_log[key] = (importance.item(), theta.item())

            m_S_final = p_parallel + torch.cos(theta) * p_perp
            new_mal_update[key] = m_S_final.view(shape)

        orig_flat = flatten_dict(original_client_dict)
        mal_flat = flatten_dict(new_mal_update)
        scale_factor = torch.norm(orig_flat) / (torch.norm(mal_flat) + 1e-9)

        for key, (imp, theta_rad) in theta_log.items():
            print(f"[{key}] importance:{imp:.4f}, theta:{theta_rad / 3.14 * 180:.4f}")

        sim_before = torch.cosine_similarity(orig_flat, g0_eval, dim=0).item()
        sim_after = torch.cosine_similarity(mal_flat, g0_eval, dim=0).item()
        status = "✅ PASS" if abs(sim_before - sim_after) < 1e-5 else "❌ FAIL"
        print(f"norm ratio{scale_factor}")
        print(f"{idx} | Before: {sim_before:.4f} | After: {sim_after:.4f} | {status}")

        for key in keys:
            client_updates[idx][key] = new_mal_update[key] * scale_factor

    return client_updates


def apply_layerwise_SAAA_fc_importance_adaptive(
    client_updates, mal_indices, base_server_update, device, top_k_ratio=1.0, round_t=0, attack_params=None
):
    """Layer-wise importance-adaptive SAAA_FC attack aligned to the client mean g_b."""
    sigmoid_scale = float(attack_params.get('saaa_sigmoid_scale', 40)) if attack_params else 40.0
    sigmoid_shift = float(attack_params.get('saaa_sigmoid_shift', 0)) if attack_params else 0.0
    jitter_delta_str = attack_params.get('saaa_jitter_delta', 'pi/36') if attack_params else 'pi/36'
    jitter_scale = eval(jitter_delta_str, {"pi": torch.pi, "math": math, "torch": torch})

    keys = list(base_server_update.keys())
    g0_eval = torch.cat([v.flatten() for v in base_server_update.values()]).to(device)
    flatten_dict = lambda d: torch.cat([v.flatten() for v in d.values()])
    all_client_indices = list(range(len(client_updates)))

    # Pre-compute g_b (all-client mean) per layer once
    g_b_dict = {}
    for key in keys:
        all_grads_key = torch.stack([client_updates[i][key].flatten().to(device) for i in all_client_indices])
        g_b_dict[key] = torch.mean(all_grads_key, dim=0)

    for idx in mal_indices:
        original_client_dict = client_updates[idx]
        layer_norms = {k: torch.norm(original_client_dict[k].float()) for k in keys}
        total_norm = torch.sum(torch.stack(list(layer_norms.values()))) + 1e-9

        new_mal_update = {}

        for key in keys:
            g_I = original_client_dict[key].flatten().to(device).float()
            g_b = g_b_dict[key]
            shape = base_server_update[key].shape

            importance = layer_norms[key] / total_norm

            norm_gb_sq = torch.dot(g_b, g_b) + 1e-9
            dot_S = torch.dot(g_I, g_b)
            p_parallel = (dot_S / norm_gb_sq) * g_b
            p_perp = g_I - p_parallel

            x = (importance - sigmoid_shift) * sigmoid_scale
            alpha = torch.max(torch.sigmoid(x) * 2 - 1, torch.tensor(0.0, device=x.device))
            theta = torch.pi - (alpha * (torch.pi / 2.0))

            noise = (torch.rand(1).to(device) * 2.0 - 1.0) * jitter_scale
            theta = torch.clamp(theta + noise, min=0.0, max=torch.pi)
            print(f"importance:{importance:.4f},theta:{theta.item() / 3.14 * 180:.4f}")

            m_S_final = p_parallel + torch.cos(theta) * p_perp
            new_mal_update[key] = m_S_final.view(shape)

        orig_flat = flatten_dict(original_client_dict)
        mal_flat = flatten_dict(new_mal_update)
        scale_factor = torch.norm(orig_flat) / (torch.norm(mal_flat) + 1e-9)

        sim_before = torch.cosine_similarity(orig_flat, g0_eval, dim=0).item()
        sim_after = torch.cosine_similarity(mal_flat, g0_eval, dim=0).item()
        status = "✅ PASS" if abs(sim_before - sim_after) < 1e-5 else "❌ FAIL"
        print(f"norm ratio{scale_factor}")
        print(f"{idx} | Before: {sim_before:.4f} | After: {sim_after:.4f} | {status}")

        for key in keys:
            client_updates[idx][key] = new_mal_update[key] * scale_factor

    return client_updates
