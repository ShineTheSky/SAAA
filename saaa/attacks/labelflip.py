"""Label-flipping (LF) data poisoning attack."""


def apply_labelflip_attack(labels, attack_params=None):
    """Return a copy of client labels with source classes remapped to target classes."""
    label_mapping = (attack_params or {}).get('labelflip', {1: 6})
    poisoned_labels = labels.clone()
    for source_label, target_label in label_mapping.items():
        flip_mask = (labels == source_label)
        poisoned_labels[flip_mask] = target_label
    return poisoned_labels
