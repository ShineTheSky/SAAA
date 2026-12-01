"""Dataset loading, client splits, and reference data sampling."""

import random

from torch.utils.data import TensorDataset
from torchvision import datasets
from torchvision import transforms
import numpy as np
import torch

from saaa.attacks.labelflip import apply_labelflip_attack


def load_data(dataset_name='mnist',num_clients=10, poison_frac=0.3, attack_method='labelflip', attack_params=None,non_iid_alpha=1.0):
    """
    加载 CIFAR-10 数据，划分给客户端，并返回客户端数据集和恶意客户端索引列表。
    如果选择了 'labelflip' 攻击，则执行标签翻转。
    """
    if dataset_name.lower() == 'mnist':
        DatasetClass = datasets.MNIST
        # MNIST 均值和标准差
        norm_mean, norm_std = (0.1307,), (0.3081,)
    elif dataset_name.lower() == 'fmnist':
        DatasetClass = datasets.FashionMNIST
        norm_mean, norm_std = (0.5,), (0.5,)
    elif dataset_name.lower() == 'cifar10':
        DatasetClass = datasets.CIFAR10
        norm_mean, norm_std = [0.4914, 0.4822, 0.4465],[0.2470, 0.2435, 0.2616]
    # 归一化参数
    train_transform = transforms.Compose([
        # transforms.RandomCrop(32, padding=4),  # 先填充4像素，再随机裁剪32×32（增强边缘特征）
        # transforms.RandomHorizontalFlip(),  # 50%概率水平翻转
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])

    # 测试集：仅归一化（无增强）
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((norm_mean), (norm_std))
    ])
    train_dataset = DatasetClass('./data', train=True, download=True, transform=train_transform)
    test_dataset = DatasetClass('./data', train=False, transform=test_transform)

    data_size = len(train_dataset)
    num_classes = 10
    # shard_size = data_size // num_clients
    num_malicious = int(num_clients * poison_frac)
    malicious_client_indices = list(range(num_malicious))

    client_datasets = []
    # --- 统一的 Non-IID (Dirichlet) 划分逻辑 ---
    if non_iid_alpha <= 0:
        print("Warning: non_iid_alpha must be > 0. Setting to 1.0 (IID).")
        non_iid_alpha = 1.0

    if non_iid_alpha == 1.0:
        print("Performing IID data split (alpha=1.0).")
        # -------------------- 补充 IID 划分逻辑 --------------------
        # 1. 打乱所有训练数据的索引
        indices = np.arange(data_size)
        np.random.shuffle(indices)
        # 2. 平均分配给每个客户端，使用 list() 转换以便后续统一处理
        # np.array_split 返回的是 array 列表，需要转为普通 list 列表
        client_indices_list = [list(arr) for arr in np.array_split(indices, num_clients)]
        # ---------------------------------------------------------
    else:
        print(f"Performing Non-IID (Dirichlet alpha={non_iid_alpha}) data split.")
        # 提取所有标签和索引
        # 这里的 .targets 在 PyTorch datasets 中通常是一个列表或数组
        labels = np.array(train_dataset.targets)
        indices = np.arange(data_size)

        # 1. 按标签分组索引
        label_to_indices = {i: indices[labels == i] for i in range(num_classes)}

        # 2. 初始化客户端索引列表
        client_indices_list = [[] for _ in range(num_clients)]

        # 3. 为每个标签在客户端之间进行 Dirichlet 划分
        for label, indices_for_label in label_to_indices.items():
            np.random.shuffle(indices_for_label)  # 先打乱每个标签的索引

            # Dirichlet 采样：控制数据偏斜的核心
            # proportions 是一个长度为 num_clients 的向量，和为 1
            proportions = np.random.dirichlet(np.repeat(non_iid_alpha, num_clients))

            # 根据比例计算每个客户端应分配的该标签的数量
            counts = (proportions * len(indices_for_label)).astype(int)

            # 调整以确保总数相等（处理浮点误差）
            diff = len(indices_for_label) - counts.sum()
            if diff != 0:
                change_indices = np.random.choice(num_clients, size=abs(diff), replace=True)
                for idx in change_indices:
                    counts[idx] += 1 if diff > 0 else -1

            # 分配索引给客户端
            current_idx = 0
            for i in range(num_clients):
                client_indices_list[i].extend(indices_for_label[current_idx:current_idx + counts[i]])
                current_idx += counts[i]

        # 4. 最终打乱每个客户端的索引
        for i in range(num_clients):
            random.shuffle(client_indices_list[i])

    # --- 创建客户端数据集和执行攻击 (保持不变) ---
    for i in range(num_clients):
        client_indices = client_indices_list[i]  # 使用 Non-IID/IID 划分后的索引

        # 1. 提取原始数据
        images_i = []
        labels_i = []
        for idx in client_indices:
            img, label = train_dataset[idx]
            images_i.append(img)
            labels_i.append(label)

        labels_i = torch.tensor(labels_i)
        images_i = torch.stack(images_i)

        # 2. Apply label-flipping data poisoning if configured
        if i < num_malicious and attack_method == 'labelflip':
            poisoned_labels = apply_labelflip_attack(labels_i, attack_params)
            client_datasets.append(TensorDataset(images_i, poisoned_labels))
        else:
            # Benign client or gradient-level attack
            client_datasets.append(TensorDataset(images_i, labels_i))

    all_indices = list(range(len(test_dataset)))
    random.shuffle(all_indices)

    n = 200
    indices_1 = all_indices[:n]
    indices_2 = all_indices[n: 2 * n]

    small_test_set_1 = torch.utils.data.Subset(test_dataset, indices_1)
    small_test_set_2 = torch.utils.data.Subset(test_dataset, indices_2)

    return client_datasets, test_dataset, malicious_client_indices, small_test_set_1, small_test_set_2


def build_attacker_reference_dataset(small_test_set_1, small_test_set_2, test_dataset,
                                      overlap_ratio, quantity, alpha):
    """
    构建攻击者参考数据集。

    参数:
        small_test_set_1: 服务器数据 (torch.utils.data.Subset)
        small_test_set_2: 同分布但不同的数据 (torch.utils.data.Subset)
        test_dataset:     完整测试集 (用于获取标签)
        overlap_ratio:    与服务器数据相同的比例 (0~1)
        quantity:         攻击者数据集总样本数
        alpha:            non-iid 参数 (1.0=同分布, 越小标签分布越偏)

    返回:
        torch.utils.data.Subset: 攻击者参考数据集
    """
    n_overlap = min(int(quantity * overlap_ratio), len(small_test_set_1))
    n_non_overlap = min(quantity - n_overlap, len(small_test_set_2))

    all_targets = np.array(test_dataset.targets)
    indices_1 = np.array(small_test_set_1.indices)
    indices_2 = np.array(small_test_set_2.indices)
    labels_1 = all_targets[indices_1]
    labels_2 = all_targets[indices_2]
    num_classes = len(np.unique(all_targets))

    # 确定每类样本的目标比例
    if alpha == 1.0:
        # 同分布：匹配服务器数据 (set_1) 的标签分布
        class_counts = np.bincount(labels_1, minlength=num_classes).astype(float)
    else:
        # non-iid：Dirichlet 分布，alpha 越小分布越偏
        class_counts = np.random.dirichlet([alpha] * num_classes) * len(labels_1)

    props = class_counts / class_counts.sum()

    selected = []
    set1_used = set()
    set2_used = set()

    for c in range(num_classes):
        n_c_overlap = int(n_overlap * props[c])
        n_c_non_overlap = int(n_non_overlap * props[c])

        available_set1 = [idx for idx in indices_1[labels_1 == c] if idx not in set1_used]
        available_set2 = [idx for idx in indices_2[labels_2 == c] if idx not in set2_used]

        n_c_overlap = min(n_c_overlap, len(available_set1))
        n_c_non_overlap = min(n_c_non_overlap, len(available_set2))

        if n_c_overlap > 0:
            picks = np.random.choice(available_set1, n_c_overlap, replace=False).tolist()
            selected.extend(picks)
            set1_used.update(picks)
        if n_c_non_overlap > 0:
            picks = np.random.choice(available_set2, n_c_non_overlap, replace=False).tolist()
            selected.extend(picks)
            set2_used.update(picks)

    print(f"[AttackerRef] overlap_ratio={overlap_ratio}, quantity={quantity}, alpha={alpha}")
    print(f"  Built reference set: {len(selected)} samples "
          f"(from set1: {len(set1_used)}, from set2: {len(set2_used)})")

    return torch.utils.data.Subset(test_dataset, selected)
