"""
数据加载模块：下载、预处理和加载MNIST数据集
"""
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from config import PROCESSED_DATA_DIR, TRAIN_CONFIG

class MNISTDataLoader:
    def __init__(self):
        self.transform = transforms.Compose([
            transforms.Pad(2),  # 28x28 -> 32x32
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))  # MNIST标准化参数
        ])

    def load_data(self, download=True):
        """加载MNIST数据集"""
        train_dataset = datasets.MNIST(
            root="..",
            train=True,
            download=download,
            transform=self.transform
        )

        test_dataset = datasets.MNIST(
            root="..",
            train=False,
            download=download,
            transform=self.transform
        )

        # 划分验证集（10%的训练数据）
        train_size = int(0.9 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size]
        )

        # 创建DataLoader
        batch_size = TRAIN_CONFIG["batch_size"]
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader, test_loader

    def show_dataset_info(self, train_loader):
        """显示数据集信息"""
        print(f"训练集批次数量: {len(train_loader)}")
        batch_data, batch_labels = next(iter(train_loader))
        print(f"输入形状: {batch_data.shape}")  # [batch, 1, 32, 32]
        print(f"标签形状: {batch_labels.shape}")  # [batch]
        print(f"类别数量: 10 (0-9)")