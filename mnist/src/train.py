"""
模型训练模块：训练LeNet-5模型并保存最佳模型
"""
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from pathlib import Path

from data_loader import MNISTDataLoader
from model import LeNet5
from utils import save_checkpoint, plot_training_history
from config import TRAIN_CONFIG, MODEL_SAVE_PATH

class Trainer:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")

        # 初始化模型
        self.model = LeNet5().to(self.device)

        # 损失函数和优化器
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=TRAIN_CONFIG["learning_rate"]
        )

        # 加载数据
        self.data_loader = MNISTDataLoader()
        self.train_loader, self.val_loader, _ = self.data_loader.load_data()

        # 训练历史记录
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": []
        }

    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc="训练中")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            # 前向传播
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # 更新进度条
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{100.*correct/total:.2f}%"
            })

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def validate(self):
        """验证模型"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        val_loss = running_loss / len(self.val_loader)
        val_acc = 100. * correct / total

        return val_loss, val_acc

    def train(self, num_epochs=None):
        """训练主循环"""
        if num_epochs is None:
            num_epochs = TRAIN_CONFIG["num_epochs"]

        best_acc = 0.0

        print(f"开始训练，共{num_epochs}个epoch")
        print("-" * 50)

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")

            # 训练
            train_loss, train_acc = self.train_epoch()

            # 验证
            val_loss, val_acc = self.validate()

            # 记录历史
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            # 打印结果
            print(f"训练集 - 损失: {train_loss:.4f}, 准确率: {train_acc:.2f}%")
            print(f"验证集 - 损失: {val_loss:.4f}, 准确率: {val_acc:.2f}%")

            # 保存最佳模型
            if val_acc > best_acc:
                best_acc = val_acc
                save_checkpoint({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'history': self.history
                }, MODEL_SAVE_PATH)
                print(f"保存最佳模型，准确率: {val_acc:.2f}%")

        print(f"\n训练完成，最佳验证准确率: {best_acc:.2f}%")

        # 绘制训练历史
        plot_training_history(self.history)

        return self.history

def main():
    """训练主函数"""
    trainer = Trainer()
    history = trainer.train()

    # 保存训练历史
    torch.save(history, Path(MODEL_SAVE_PATH.parent) / "training_history.pth")

if __name__ == "__main__":
    main()