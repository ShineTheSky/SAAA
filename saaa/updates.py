"""Utilities for representing and applying model updates."""

import torch


def get_updates(new_weights, old_weights):
    """计算模型更新（参数差值：w_new - w_old）"""
    return {name: new_weights[name] - old_weights[name] for name in new_weights}


def apply_grad_to_model(global_model, aggregated_grad):
    """将聚合后的更新应用到全局模型"""
    with torch.no_grad():
        for name, param in global_model.named_parameters():
            param.data += aggregated_grad[name].to(param.device)


def flatten_updates(grad_list):
    """将所有客户端的更新展平为 N x D 的张量，并返回每个层级信息的字典"""
    if not grad_list:
        return None, None

    flat_updates = []
    param_info = {}
    total_dim = 0

    for name, param in grad_list[0].items():
        size = param.numel()
        param_info[name] = {'start': total_dim, 'end': total_dim + size, 'shape': param.shape}
        total_dim += size

    for grad in grad_list:
        flat_vec = torch.cat([g.cpu().flatten() for g in grad.values()])
        flat_updates.append(flat_vec)

    return torch.stack(flat_updates), param_info


def unflatten_update(flat_update, param_info, device='cpu'):
    """将扁平的更新张量恢复为模型参数字典"""
    update = {}
    for name, info in param_info.items():
        start, end, shape = info['start'], info['end'], info['shape']
        update[name] = flat_update[start:end].reshape(shape).to(device)
    return update


def get_distance_matrix(flat_updates):
    """计算所有成对的平方欧氏距离"""
    return torch.cdist(flat_updates, flat_updates, p=2) ** 2
