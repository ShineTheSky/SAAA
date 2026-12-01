"""CNN models used in the federated learning experiments."""

import torch.nn as nn


class SimpleCNN_Cifar(nn.Module):
    """一个简单的 CNN 模型，适用于 CIFAR-10 分类任务"""

    def __init__(self, bias=True):
        super(SimpleCNN_Cifar, self).__init__()
        # 卷积层
        self.conv1 = nn.Sequential(nn.Conv2d(3, 6, 5, 1, 1, bias=bias),
                                   nn.ReLU(),
                                   nn.Conv2d(6, 16, 5, 1, 1, bias=bias),
                                   nn.ReLU(),
                                   nn.MaxPool2d(2, 2))
        # 全连接层
        self.dense = nn.Sequential(nn.Linear(3136, 1024, bias=bias),
                                   nn.ReLU(),
                                   nn.Dropout(p=0.5),
                                   nn.Linear(1024, 10, bias=bias))

    def forward(self, x):
        x = self.conv1(x)
        x = x.view(-1, 3136)
        x = self.dense(x)
        return x


class SimpleCNN_Mnist(nn.Module):
    def __init__(self, bias=True):
        super(SimpleCNN_Mnist, self).__init__()
        # 修改 1: 输入通道从 3 改为 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 6, 5, 1, 1, bias=bias),  # 28x28 -> 26x26
            nn.ReLU(),
            nn.Conv2d(6, 16, 5, 1, 1, bias=bias),  # 26x26 -> 24x24
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 24x24 -> 12x12
        )

        # 修改 2: 重新计算全连接层输入维度
        # 计算方法: 16通道 * 12 * 12 = 2304
        self.dense = nn.Sequential(
            nn.Linear(2304, 1024, bias=bias),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(1024, 10, bias=bias)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = x.view(x.size(0), -1)  # 动态适配 batch size
        x = self.dense(x)
        return x
class SimpleCNN_FMnist(nn.Module):
    def __init__(self, bias=True):
        super(SimpleCNN_FMnist, self).__init__()
        # 修改 1: 输入通道从 3 改为 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 6, 5, 1, 1, bias=bias),  # 28x28 -> 26x26
            nn.ReLU(),
            nn.Conv2d(6, 16, 5, 1, 1, bias=bias),  # 26x26 -> 24x24
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 24x24 -> 12x12
        )

        # 修改 2: 重新计算全连接层输入维度
        # 计算方法: 16通道 * 12 * 12 = 2304
        self.dense = nn.Sequential(
            nn.Linear(2304, 1024, bias=bias),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(1024, 10, bias=bias)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = x.view(x.size(0), -1)  # 动态适配 batch size
        x = self.dense(x)
        return x
