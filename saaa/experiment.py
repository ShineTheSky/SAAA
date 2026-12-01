"""Run the configured experiments and append results in CSV format."""

import itertools

import numpy as np
import torch

from saaa import config
from saaa.config import (
    ATTACK_METHODS,
    DataSet_Names,
    LEARNING_RATE,
    NON_IID_ALPHAs,
    N_CLIENTS,
    N_ROUNDS,
    P_FRACs,
    SAAA_ALPHAS,
    SAAA_OVERLAP_RATIOS,
    SAAA_QUANTITIES,
    defense_methods,
)
from saaa.training import run_federated_training
from saaa._runtime import SEED


def main():
    attack_params = config.ATTACK_PARAMS.copy()

    for non_iid_a in NON_IID_ALPHAs:
        for p_f in P_FRACs:
            for datasets_name in DataSet_Names:
                for current_attack in ATTACK_METHODS:
                    if current_attack == 'SAAA':
                        saaa_combos = list(itertools.product(
                            SAAA_OVERLAP_RATIOS, SAAA_QUANTITIES, SAAA_ALPHAS
                        ))
                    else:
                        saaa_combos = [None]

                    for saaa_combo in saaa_combos:
                        if saaa_combo is not None:
                            attack_params['saaa_overlap_ratio'] = saaa_combo[0]
                            attack_params['saaa_quantity'] = saaa_combo[1]
                            attack_params['saaa_alpha'] = saaa_combo[2]
                            print(
                                f"\n>>> SAAA 三参数: overlap={saaa_combo[0]}, "
                                f"quantity={saaa_combo[1]}, alpha={saaa_combo[2]}"
                            )

                        print(f"\n>>> 正在开始攻击实验: {current_attack.upper()} <<<")

                        attack_results = {}
                        for method in defense_methods:
                            torch.manual_seed(SEED)
                            np.random.seed(SEED)

                            results = run_federated_training(
                                defense_method=method,
                                attack_method=current_attack,
                                attack_params=attack_params,
                                num_rounds=N_ROUNDS,
                                num_clients=N_CLIENTS,
                                poison_frac=p_f,
                                lr=LEARNING_RATE,
                                non_iid_alpha=non_iid_a,
                                dataset_name=datasets_name,
                            )
                            attack_results[method] = results

                        header_info = [
                            "# Federated Learning Experiment Results",
                            f"# Dataset: {datasets_name}",
                            f"# Attack Method: {current_attack.upper()}",
                            f"# N_CLIENTS: {N_CLIENTS}",
                            f"# P_FRAC (Poison Fraction): {p_f}",
                            f"# N_ROUNDS: {N_ROUNDS}",
                            f"# LEARNING_RATE: {LEARNING_RATE}",
                            f"# NON_IID_ALPHA: {non_iid_a}",
                        ]
                        if current_attack == 'SAAA':
                            header_info.append(
                                f"# SAAA_OVERLAP_RATIO: {attack_params.get('saaa_overlap_ratio', 0.6)}  "
                                f"SAAA_QUANTITY: {attack_params.get('saaa_quantity', 100)}  "
                                f"SAAA_ALPHA: {attack_params.get('saaa_alpha', 1.0)}"
                            )
                        if current_attack in ('SAAA', 'SAAA_FC'):
                            saaa_s_scale = attack_params.get('saaa_sigmoid_scale', 10)
                            saaa_s_shift = attack_params.get('saaa_sigmoid_shift', 0)
                            saaa_j_delta = attack_params.get('saaa_jitter_delta', 'pi/20')
                            header_info.append(
                                f"# SAAA params: sigmoid_scale={saaa_s_scale}, "
                                f"sigmoid_shift={saaa_s_shift}, jitter_delta={saaa_j_delta}"
                            )
                        header_info.append("# -------------------------------------------")

                        csv_lines = []
                        for method in defense_methods:
                            res = attack_results.get(method)
                            if res and res['accuracy']:
                                all_rounds_acc = [f'{acc:.4f}' for acc in res['accuracy']]
                                data_line = method.upper() + "," + ",".join(all_rounds_acc)
                                if res.get('asr_per_round'):
                                    total_attackers = f"{res.get('total_attackers_counts', 0.0):.0f}"
                                    asr_value = f"{res.get('ASR', 0.0):.2f}"
                                    data_line += f",total_attackers_counts: {total_attackers},ASR: {asr_value}"
                                csv_lines.append(data_line)
                                if res.get('asr_per_round'):
                                    all_rounds_asr = [f'{asr:.4f}' for asr in res['asr_per_round']]
                                    csv_lines.append(method.upper() + "_ASR," + ",".join(all_rounds_asr))

                        final_content = "\n".join(header_info) + "\n" + "\n".join(csv_lines) + "\n"

                        output_filename = 'fl_robustness_results.txt'
                        try:
                            with open(output_filename, 'a', encoding='utf-8') as f:
                                f.write(final_content)
                            print(f"\n结果已成功保存到文件: {output_filename}")
                        except Exception as e:
                            print(f"\n保存文件时发生错误: {e}")

                        print("\n=============================================")
                        print("最终 CSV 结果 (所有方法, 轮次准确率, 用,分割):")
                        print("=============================================")
                        print(final_content)


if __name__ == '__main__':
    main()
