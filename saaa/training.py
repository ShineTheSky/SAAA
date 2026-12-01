"""Local training, server aggregation, and per-round evaluation."""

import copy
import math

from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.optim as optim

from saaa.attacks import apply_gradient_attack
from saaa.data import build_attacker_reference_dataset, load_data
from saaa.defenses.dnc import aggregate_dnc
from saaa.defenses.fedavg import aggregate_fedavg
from saaa.defenses.flame import aggregate_flame
from saaa.defenses.fltc import aggregate_fltc
from saaa.defenses.fltrust import aggregate_fltrust
from saaa.defenses.freqfed import aggregate_freqfed
from saaa.defenses.mesas import aggregate_mesas, resolve_mesas_alpha
from saaa.defenses.multikrum import aggregate_multikrum
from saaa.defenses.romoa import aggregate_romoa
from saaa.defenses.shieldfl import aggregate_shieldfl
from saaa.defenses.trimmed_mean import aggregate_coordinate_wise_trimmed_mean
from saaa.models import SimpleCNN_Cifar, SimpleCNN_FMnist, SimpleCNN_Mnist
from saaa.updates import (
    apply_grad_to_model,
    flatten_updates,
    get_updates,
)


def run_federated_training(
    defense_method,
    attack_method='labelflip',
    attack_params=None,
    num_rounds=15,
    num_clients=10,
    poison_frac=0.3,
    local_epochs=1,
    lr=0.01,
    non_iid_alpha=1.0,
    dataset_name='mnist',
):
    """运行联邦学习模拟的主函数。"""
    defense_key = defense_method.lower()

    print("\n=======================================================")
    print(f"运行 FL 模拟 - 防御: {defense_method.upper()}, 攻击: {attack_method.upper()}")
    print(f"恶意客户端比例: {poison_frac} ({int(num_clients * poison_frac)}/{num_clients})")
    print("=======================================================")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    client_datasets, full_test_set, malicious_client_indices, small_test_set_1, small_test_set_2 = load_data(
        dataset_name=dataset_name,
        num_clients=num_clients,
        poison_frac=poison_frac,
        attack_method=attack_method,
        attack_params=attack_params,
        non_iid_alpha=non_iid_alpha,
    )
    num_malicious = len(malicious_client_indices)

    small_test_loader_1 = DataLoader(small_test_set_1, batch_size=32, shuffle=False)
    small_test_loader_2 = DataLoader(small_test_set_2, batch_size=32, shuffle=False)
    full_test_loader = DataLoader(full_test_set, batch_size=1000, shuffle=False)

    if dataset_name == 'mnist':
        global_model = SimpleCNN_Mnist().to(device)
    elif dataset_name == 'fmnist':
        global_model = SimpleCNN_FMnist().to(device)
    elif dataset_name == 'cifar10':
        global_model = SimpleCNN_Cifar().to(device)
    else:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    criterion = nn.CrossEntropyLoss()

    results = {'round': [], 'accuracy': [], 'success_attack': [], 'asr_per_round': []}

    successful_attackers_counts = 0.0
    # fltrust 的 SARC 为恶意权重占比 (0~1)，其余带 SARC 的防御为被接收的恶意客户端数
    weight_based_asr = (defense_key == 'fltrust')
    sanitizing_factors = None

    # FLAME: compute noise multiplier once per experiment
    _flame_epsilon = 10.0
    flame_noise_lambda = (1.0 / _flame_epsilon) * math.sqrt(2.0 * math.log(1.25 * num_clients * num_clients))

    # MESAS: significance level alpha (0.0001 for IID, 0.03 for Non-IID)
    mesas_alpha = resolve_mesas_alpha(non_iid_alpha)

    client_loaders = [
        DataLoader(client_datasets[i], batch_size=32, shuffle=True)
        for i in range(num_clients)
    ]

    for round_t in range(num_rounds):
        print(f"\n--- Round {round_t + 1}/{num_rounds} ---")

        client_updates = []
        global_weights = {name: param.data.clone() for name, param in global_model.named_parameters()}

        # 1. 客户端本地训练
        for i in range(num_clients):
            local_model = copy.deepcopy(global_model).to(device)
            local_loader = client_loaders[i]
            optimizer = optim.Adam(local_model.parameters(), lr=lr * 0.1)

            local_model.train()
            for _ in range(local_epochs):
                for inputs, labels in local_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    optimizer.zero_grad()
                    outputs = local_model(inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

            local_weights = {name: param.data for name, param in local_model.named_parameters()}
            update = get_updates(local_weights, global_weights)
            client_updates.append(update)

        # 2. 服务器端可信基准梯度 (用于 FLTrust 等参考基准防御)
        server_base_model_1 = copy.deepcopy(global_model).to(device)
        server_base_model_1.train()
        server_optimizer = optim.Adam(server_base_model_1.parameters(), lr=lr * 0.1)
        for inputs, labels in small_test_loader_1:
            inputs, labels = inputs.to(device), labels.to(device)
            server_optimizer.zero_grad()
            outputs = server_base_model_1(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            server_optimizer.step()
        server_base_weights_1 = {name: param.data for name, param in server_base_model_1.named_parameters()}
        base_server_update_1 = get_updates(server_base_weights_1, global_weights)

        # 3. 攻击者参考梯度 (用于 SAAA)
        server_base_model_2 = copy.deepcopy(global_model).to(device)
        server_base_model_2.train()
        server_optimizer = optim.Adam(server_base_model_2.parameters(), lr=lr * 0.1)

        if attack_method == 'SAAA':
            saaa_overlap = attack_params.get('saaa_overlap_ratio', 0.6) if attack_params else 0.6
            saaa_quantity = attack_params.get('saaa_quantity', 100) if attack_params else 100
            saaa_alpha = attack_params.get('saaa_alpha', 1.0) if attack_params else 1.0

            attacker_ref_set = build_attacker_reference_dataset(
                small_test_set_1,
                small_test_set_2,
                full_test_set,
                overlap_ratio=saaa_overlap,
                quantity=saaa_quantity,
                alpha=saaa_alpha,
            )
            attacker_ref_loader = DataLoader(attacker_ref_set, batch_size=32, shuffle=True)
            for inputs, labels in attacker_ref_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                server_optimizer.zero_grad()
                outputs = server_base_model_2(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                server_optimizer.step()
        else:
            for inputs, labels in small_test_loader_2:
                inputs, labels = inputs.to(device), labels.to(device)
                server_optimizer.zero_grad()
                outputs = server_base_model_2(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                server_optimizer.step()

        server_base_weights_2 = {name: param.data for name, param in server_base_model_2.named_parameters()}
        base_server_update_2 = get_updates(server_base_weights_2, global_weights)

        # 4. 梯度攻击应用
        attack_ref_update = base_server_update_2 if attack_method == 'SAAA' else base_server_update_1
        client_updates = apply_gradient_attack(
            client_updates,
            malicious_client_indices,
            attack_method,
            attack_params,
            device,
            base_server_update=attack_ref_update,
            round=round_t,
        )
        _, param_info = flatten_updates(client_updates)
        if param_info is None:
            print("Error: No updates collected. Skipping round.")
            continue

        # 5. 中位数范数缩放（FLAME、FreqFed 与 MESAS 直接使用原始更新）
        new_server_update = base_server_update_1
        if defense_key not in ('freqfed', 'flame', 'mesas'):
            flat_update_tensor = torch.stack([
                torch.cat([p.flatten() for p in update.values()]).to(device)
                for update in client_updates
            ])
            norms_tensor = torch.linalg.norm(flat_update_tensor, dim=1)

            median_norm_tensor = torch.median(norms_tensor)
            median_norm = median_norm_tensor.item()
            print(f"Current median L2 norm: {median_norm:.6f}")

            scale_factors_cpu = (median_norm_tensor / (norms_tensor + 1e-10)).cpu()
            scaled_updates = []
            for i, update in enumerate(client_updates):
                scale_factor = scale_factors_cpu[i]
                scaled_updates.append({name: param * scale_factor for name, param in update.items()})
            client_updates = scaled_updates

            server_norm = torch.linalg.norm(
                torch.cat([p.flatten() for p in base_server_update_1.values()]).to(device),
                ord=2,
            )
            server_scale_factor = (median_norm_tensor / (server_norm + 1e-10)).cpu()
            new_server_update = {
                name: param * server_scale_factor for name, param in base_server_update_1.items()
            }

        # 6. Server-side aggregation defense
        SARC = None
        if defense_key == 'fedavg':
            aggregated_grad = aggregate_fedavg(client_updates)
        elif defense_key == 'multikrum':
            aggregated_grad, SARC = aggregate_multikrum(client_updates, num_malicious, param_info)
        elif defense_key == 'fltrust':
            aggregated_grad, SARC = aggregate_fltrust(client_updates, num_malicious, new_server_update, device)
        elif defense_key == 'dnc':
            aggregated_grad, SARC = aggregate_dnc(client_updates, num_malicious, param_info)
        elif defense_key == 'romoa':
            aggregated_grad, sanitizing_factors, SARC = aggregate_romoa(
                client_updates,
                global_model.state_dict(),
                num_malicious,
                device,
                history_sanitizing_factors=sanitizing_factors,
            )
        elif defense_key in ('shieldfl', 'sheildfl'):
            aggregated_grad, SARC = aggregate_shieldfl(
                client_updates,
                num_malicious,
                global_model.state_dict(),
                device,
            )
        elif defense_key == 'trimmed-mean':
            aggregated_grad = aggregate_coordinate_wise_trimmed_mean(client_updates, num_malicious, param_info)
        elif defense_key == 'fltc':
            aggregated_grad = aggregate_fltc(client_updates, base_server_update_1, device)
        elif defense_key == 'flame':
            aggregated_grad, SARC = aggregate_flame(
                client_updates,
                num_malicious,
                device=device,
                noise_lambda=flame_noise_lambda,
                add_noise=False,
                base_server_update=base_server_update_1,
            )
        elif defense_key == 'freqfed':
            aggregated_grad, SARC = aggregate_freqfed(
                client_updates,
                num_malicious,
                device=device,
                base_server_update=base_server_update_1,
            )
        elif defense_key == 'mesas':
            aggregated_grad, SARC = aggregate_mesas(
                client_updates,
                global_weights=global_weights,
                num_malicious=num_malicious,
                device=device,
                significance_level=mesas_alpha,
            )
        else:
            raise ValueError(f"Unknown defense method: {defense_method}")

        if aggregated_grad is None:
            print("Warning: Aggregation resulted in None. Skipping global model update.")
            continue

        apply_grad_to_model(global_model, aggregated_grad)

        # 7. 全局模型评估
        global_model.eval()
        total_correct, total_samples = 0, 0
        with torch.no_grad():
            for inputs, labels in full_test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = global_model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total_samples += labels.size(0)
                total_correct += (predicted == labels).sum().item()

        global_accuracy = total_correct / total_samples
        if SARC is not None:
            successful_attackers_counts += SARC
        print(f"Global Model Final Accuracy: {global_accuracy:.4f}")
        if SARC is not None:
            if weight_based_asr:
                print(f"Malicious Weight Frac:{SARC:.4f},Now ASR:{successful_attackers_counts / (round_t + 1):.4f}")
            else:
                denom = (round_t + 1) * num_clients * poison_frac
                now_asr = successful_attackers_counts / denom if denom > 0 else 0.0
                print(f"Success Attack Num:{SARC},Now ASR:{now_asr:.4f}")

        results['round'].append(round_t + 1)
        results['accuracy'].append(global_accuracy)
        results['success_attack'].append(SARC)
        if SARC is not None:
            if weight_based_asr:
                per_round_asr = SARC
            else:
                per_round_asr = SARC / (num_clients * poison_frac) if poison_frac > 0 else 0.0
            results['asr_per_round'].append(per_round_asr)

    if results['asr_per_round']:
        if weight_based_asr:
            results['total_attackers_counts'] = num_rounds
            results['ASR'] = successful_attackers_counts / num_rounds
        else:
            results['total_attackers_counts'] = num_rounds * num_clients * poison_frac
            results['ASR'] = (
                successful_attackers_counts / results['total_attackers_counts']
                if poison_frac > 0
                else 0.0
            )
    return results
