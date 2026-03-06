"""
模型训练模块
包含训练循环、验证、测试等功能
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
import time
import json
import os


class EarlyStopping:
    """早停机制"""

    def __init__(
            self,
            patience: int = 10,
            min_delta: float = 0.0,
            verbose: bool = False
    ):
        """
        初始化早停器

        参数:
        - patience: 容忍epoch数
        - min_delta: 最小改进阈值
        - verbose: 是否打印信息
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_state_dict = None

    def __call__(self, val_score: float, model: nn.Module) -> bool:
        """
        检查是否应该早停

        参数:
        - val_score: 验证集分数（越大越好）
        - model: 当前模型

        返回:
        - 是否应该早停
        """
        if self.best_score is None:
            self.best_score = val_score
            self.best_state_dict = model.state_dict().copy()
            return False

        # 检查是否有改进
        if val_score > self.best_score + self.min_delta:
            self.best_score = val_score
            self.counter = 0
            self.best_state_dict = model.state_dict().copy()
            return False
        else:
            self.counter += 1
            if self.verbose:
                print(f'早停计数器: {self.counter}/{self.patience}')

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print('触发早停')
            return self.early_stop


class GNNTrainer:
    """图神经网络训练器"""

    def __init__(
            self,
            model: nn.Module,
            device: torch.device,
            optimizer_config: Dict,
            labels: torch.Tensor = None,  # 新增：所有节点标签
            train_mask: torch.Tensor = None,  # 新增：训练掩码
            criterion: nn.Module = nn.CrossEntropyLoss(),
            scheduler_config: Optional[Dict] = None,
            early_stopping_config: Optional[Dict] = None
    ):
        """
        初始化训练器

        参数:
        - model: 要训练的模型
        - device: 训练设备 (CPU/GPU)
        - optimizer_config: 优化器配置字典
        - criterion: 损失函数
        - scheduler_config: 学习率调度器配置
        - early_stopping_config: 早停配置
        """
        self.model = model.to(device)
        self.device = device
        self.criterion = criterion

        # 优化器
        optimizer_name = optimizer_config.get('name', 'adam').lower()
        lr = optimizer_config.get('lr', 0.01)
        weight_decay = float(optimizer_config.get('weight_decay', 5e-4))

        if optimizer_name == 'adam':
            self.optimizer = optim.Adam(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'sgd':
            self.optimizer = optim.SGD(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                momentum=float(optimizer_config.get('momentum', 0.9))
            )
        else:
            raise ValueError(f"不支持的优化器: {optimizer_name}")

        # 学习率调度器
        self.scheduler = None
        if scheduler_config:
            scheduler_type = scheduler_config.get('type', 'plateau')
            if scheduler_type == 'plateau':
                self.scheduler = ReduceLROnPlateau(
                    self.optimizer,
                    mode='max',
                    factor=scheduler_config.get('factor', 0.5),
                    patience=scheduler_config.get('patience', 10),
                    verbose=scheduler_config.get('verbose', False)
                )

        # 早停机制
        self.early_stopping = None
        if early_stopping_config:
            self.early_stopping = EarlyStopping(
                patience=early_stopping_config.get('patience', 10),
                min_delta=early_stopping_config.get('min_delta', 0.0),
                verbose=early_stopping_config.get('verbose', False)
            )

        # 训练历史记录
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'lr': []
        }

    def train_epoch(
            self,
            features: torch.Tensor,
            adj: torch.Tensor,
            labels: torch.Tensor,
            train_mask: torch.Tensor
    ) -> Tuple[float, float]:
        """
        训练一个epoch

        参数:
        - features: 节点特征
        - adj: 邻接矩阵
        - labels: 节点标签
        - train_mask: 训练节点掩码

        返回:
        - 训练损失, 训练准确率
        """
        self.model.train()

        # 前向传播
        logits = self.model(features, adj)

        # 计算训练损失
        train_loss = self.criterion(logits[train_mask], labels[train_mask])

        # 计算训练准确率
        train_pred = logits[train_mask].max(1)[1]
        train_acc = train_pred.eq(labels[train_mask]).sum().item() / train_mask.sum().item()

        # 反向传播
        self.optimizer.zero_grad()
        train_loss.backward()

        # 梯度裁剪（可选）
        # torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)

        self.optimizer.step()

        return train_loss.item(), train_acc

    @torch.no_grad()
    def evaluate(
            self,
            features: torch.Tensor,
            adj: torch.Tensor,
            labels: torch.Tensor,
            mask: torch.Tensor
    ) -> Tuple[float, float]:
        """
        在指定节点集上评估模型

        参数:
        - features: 节点特征
        - adj: 邻接矩阵
        - labels: 节点标签
        - mask: 评估节点掩码

        返回:
        - 评估损失, 评估准确率
        """
        self.model.eval()

        logits = self.model(features, adj)

        # 计算损失
        loss = self.criterion(logits[mask], labels[mask])

        # 计算准确率
        pred = logits[mask].max(1)[1]
        acc = pred.eq(labels[mask]).sum().item() / mask.sum().item()

        return loss.item(), acc

    def train(
            self,
            features: torch.Tensor,
            adj: torch.Tensor,
            labels: torch.Tensor,
            train_mask: torch.Tensor,
            val_mask: torch.Tensor,
            test_mask: Optional[torch.Tensor] = None,
            epochs: int = 100,
            save_path: Optional[str] = None
    ) -> Dict:
        """
        完整的训练过程

        参数:
        - features: 节点特征
        - adj: 邻接矩阵
        - labels: 节点标签
        - train_mask: 训练节点掩码
        - val_mask: 验证节点掩码
        - test_mask: 测试节点掩码（可选）
        - epochs: 最大训练轮数
        - save_path: 模型保存路径

        返回:
        - 训练结果字典
        """
        print(f"开始训练，共{epochs}个epoch...")
        print(f"训练节点数: {train_mask.sum().item()}")
        print(f"验证节点数: {val_mask.sum().item()}")
        if test_mask is not None:
            print(f"测试节点数: {test_mask.sum().item()}")

        start_time = time.time()
        best_val_acc = 0.0

        for epoch in range(1, epochs + 1):
            # 训练一个epoch
            train_loss, train_acc = self.train_epoch(features, adj, labels, train_mask)

            # 验证
            val_loss, val_acc = self.evaluate(features, adj, labels, val_mask)

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(self.optimizer.param_groups[0]['lr'])

            # 更新学习率调度器
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_acc)
                else:
                    self.scheduler.step()

            # 打印进度
            if epoch % 10 == 0 or epoch == 1:
                print(f'Epoch: {epoch:03d}, '
                      f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, '
                      f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, '
                      f'LR: {self.optimizer.param_groups[0]["lr"]:.6f}')

            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                if save_path:
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'val_acc': val_acc,
                        'val_loss': val_loss,
                    }, save_path)
                    print(f"保存最佳模型到 {save_path}, Val Acc: {val_acc:.4f}")

            # 早停检查
            if self.early_stopping is not None:
                if self.early_stopping(val_acc, self.model):
                    print(f'早停于第{epoch}个epoch')
                    break

        # 训练结束，恢复最佳模型
        if self.early_stopping is not None and self.early_stopping.best_state_dict is not None:
            self.model.load_state_dict(self.early_stopping.best_state_dict)

        # 计算训练总时间
        training_time = time.time() - start_time

        # 最终评估
        final_train_loss, final_train_acc = self.evaluate(features, adj, labels, train_mask)
        final_val_loss, final_val_acc = self.evaluate(features, adj, labels, val_mask)

        result = {
            'best_val_acc': best_val_acc,
            'final_train_acc': final_train_acc,
            'final_val_acc': final_val_acc,
            'training_time': training_time,
            'total_epochs': epoch,
            'history': self.history
        }

        # 测试评估（如果有测试集）
        if test_mask is not None:
            test_loss, test_acc = self.evaluate(features, adj, labels, test_mask)
            result['test_acc'] = test_acc
            result['test_loss'] = test_loss
            print(f'测试结果 - 损失: {test_loss:.4f}, 准确率: {test_acc:.4f}')

        print(f'训练完成，总时间: {training_time:.2f}秒')
        print(f'最佳验证准确率: {best_val_acc:.4f}')

        return result

    def save_history(self, path: str):
        """保存训练历史到文件"""
        with open(path, 'w') as f:
            # 转换numpy数组为列表以便JSON序列化
            history_serializable = {}
            for key, value in self.history.items():
                if isinstance(value, list):
                    history_serializable[key] = [float(v) if isinstance(v, (np.float32, np.float64)) else v
                                                 for v in value]

            json.dump(history_serializable, f, indent=2)

    def load_model(self, path: str):
        """加载训练好的模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])

        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        print(f"从 {path} 加载模型，验证准确率: {checkpoint.get('val_acc', 'N/A')}")