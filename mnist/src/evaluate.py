"""
模型评估模块：在测试集上评估模型性能
"""
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import MNISTDataLoader
from model import LeNet5
from config import MODEL_SAVE_PATH, PLOT_DIR


class Evaluator:
    def __init__(self, model_path=MODEL_SAVE_PATH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载模型
        self.model = LeNet5().to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print(f"模型加载成功，验证准确率: {checkpoint['val_acc']:.2f}%")

        # 加载测试数据
        self.data_loader = MNISTDataLoader()
        _, _, self.test_loader = self.data_loader.load_data(download=False)

    def evaluate(self):
        """评估模型性能"""
        all_labels = []
        all_predictions = []
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)

                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()

                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predicted.cpu().numpy())

        test_acc = 100. * test_correct / test_total

        print(f"\n{'=' * 50}")
        print(f"测试集评估结果")
        print(f"{'=' * 50}")
        print(f"测试集大小: {test_total}")
        print(f"正确预测数: {test_correct}")
        print(f"测试准确率: {test_acc:.2f}%")
        print(f"{'=' * 50}")

        # 详细分类报告
        print("\n分类报告:")
        print(classification_report(
            all_labels, all_predictions,
            target_names=[str(i) for i in range(10)]
        ))

        # 混淆矩阵
        self.plot_confusion_matrix(all_labels, all_predictions)

        # 错误样本分析
        self.analyze_errors(all_labels, all_predictions)

        return test_acc

    def plot_confusion_matrix(self, y_true, y_pred):
        """绘制混淆矩阵"""
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=range(10), yticklabels=range(10))
        plt.title('confusion matrix - LeNet-5 on MNIST')
        plt.xlabel('predict label')
        plt.ylabel('auth label')
        plt.tight_layout()
        plt.savefig(PLOT_DIR / "confusion_matrix.png", dpi=300)
        plt.show()

    def analyze_errors(self, y_true, y_pred):
        """分析错误样本"""
        errors = np.where(np.array(y_true) != np.array(y_pred))[0]

        if len(errors) > 0:
            print(f"\n错误样本分析 (共{len(errors)}个错误):")

            # 统计每个类别的错误数
            error_counts = {}
            for true, pred in zip(np.array(y_true)[errors], np.array(y_pred)[errors]):
                key = f"{true}->{pred}"
                error_counts[key] = error_counts.get(key, 0) + 1

            # 显示最常见的错误
            print("\n最常见的错误分类:")
            sorted_errors = sorted(error_counts.items(), key=lambda x: x[1], reverse=True)
            for error, count in sorted_errors[:10]:
                true_label, pred_label = error.split('->')
                print(f"  {true_label}被错误分类为{pred_label}: {count}次")

    def visualize_predictions(self, num_samples=10):
        """可视化预测结果"""
        data_iter = iter(self.test_loader)
        images, labels = next(data_iter)

        images, labels = images.to(self.device), labels.to(self.device)
        outputs = self.model(images)
        _, predictions = outputs.max(1)

        # 选择一些样本展示
        indices = np.random.choice(len(images), min(num_samples, len(images)), replace=False)

        fig, axes = plt.subplots(2, 5, figsize=(12, 6))
        axes = axes.ravel()

        for idx, ax in enumerate(axes):
            if idx < len(indices):
                img_idx = indices[idx]
                image = images[img_idx].cpu().numpy().squeeze()
                true_label = labels[img_idx].item()
                pred_label = predictions[img_idx].item()

                ax.imshow(image, cmap='gray')
                ax.set_title(f"True: {true_label}, Pred: {pred_label}")
                ax.axis('off')

                # 标记错误预测
                if true_label != pred_label:
                    ax.set_title(f"True: {true_label}, Pred: {pred_label}", color='red')

        plt.suptitle('LeNet-5 predict sample (red = error)')
        plt.tight_layout()
        plt.savefig(PLOT_DIR / "prediction_examples.png", dpi=300)
        plt.show()


def main():
    """评估主函数"""
    evaluator = Evaluator()
    test_acc = evaluator.evaluate()
    evaluator.visualize_predictions()

    # 保存评估结果
    with open(PLOT_DIR.parent / "metrics.txt", "w") as f:
        f.write(f"测试准确率: {test_acc:.2f}%\n")
        f.write(f"模型路径: {MODEL_SAVE_PATH}\n")


if __name__ == "__main__":
    main()