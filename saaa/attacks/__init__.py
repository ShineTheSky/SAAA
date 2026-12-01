"""Byzantine poisoning attacks and unified attack dispatcher."""

from saaa.attacks.labelflip import apply_labelflip_attack
from saaa.attacks.lie import apply_lie_attack, calculate_zmax
from saaa.attacks.saaa import (
    apply_layerwise_SAAA_fc_importance_adaptive,
    apply_layerwise_SAAA_importance_adaptive,
)
from saaa.attacks.sine import apply_sine_attack_fc_optimized


def apply_gradient_attack(
    client_updates,
    malicious_client_indices,
    attack_method,
    attack_params,
    device,
    base_server_update=None,
    round=0,
):
    """Dispatch the configured gradient poisoning attack to malicious clients."""
    if not malicious_client_indices or attack_method in ('labelflip', 'none'):
        return client_updates

    attack_params = attack_params or {}
    N = len(client_updates)
    benign_indices = [i for i in range(N) if i not in malicious_client_indices]

    print(f"Applying {attack_method.upper()} Attack to clients {malicious_client_indices}...")

    if attack_method == 'sine':
        return apply_sine_attack_fc_optimized(
            client_updates,
            malicious_client_indices,
            attack_params,
            device,
            top_k=10000,
            base_server_update=base_server_update,
        )

    if attack_method == 'SAAA':
        return apply_layerwise_SAAA_importance_adaptive(
            client_updates,
            malicious_client_indices,
            base_server_update,
            device,
            attack_params=attack_params,
        )

    if attack_method == 'SAAA_FC':
        return apply_layerwise_SAAA_fc_importance_adaptive(
            client_updates,
            malicious_client_indices,
            base_server_update,
            device,
            round_t=round,
            attack_params=attack_params,
        )

    if not benign_indices:
        print("Warning: No benign clients available. Cannot perform replacement attack.")
        return client_updates

    if attack_method == 'minmax':
        from saaa.attacks.minmax import apply_minmax_attack
        return apply_minmax_attack(client_updates, malicious_client_indices, attack_params, device)

    if attack_method == 'minsum':
        from saaa.attacks.minsum import apply_minsum_attack
        return apply_minsum_attack(client_updates, malicious_client_indices, attack_params, device)

    if attack_method == 'lie':
        return apply_lie_attack(client_updates, malicious_client_indices, attack_params, device)

    raise ValueError(f"Unknown attack method: {attack_method}")


__all__ = [
    'apply_gradient_attack',
    'apply_labelflip_attack',
    'apply_lie_attack',
    'calculate_zmax',
]
