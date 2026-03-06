"""
工具函数模块：辅助函数和可视化工具
"""
import torch
import matplotlib.pyplot as plt
from pathlib import Path


def save_checkpoint(state, filename):
    """保存模型检查点"""
    torch.save(state, filename)
    print(f"模型已保存到: {filename}")


def load_checkpoint(filename, model, optimizer=None):
    """加载模型检查点"""
    checkpoint = torch.load(filename)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint


def plot_training_history(history):
    """绘制训练历史图表"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 损失曲线
    axes[0].plot(history['train_loss'], label='training loss')
    axes[0].plot(history['val_loss'], label='validation loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('T & V  Loss')
    axes[0].legend()
    axes[0].grid(True)

    # 准确率曲线
    axes[1].plot(history['train_acc'], label='training accuracy')
    axes[1].plot(history['val_acc'], label='validation accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('T & V  Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(Path(__file__).parent.parent / "results" / "plots" / "training_history.png", dpi=300)
    plt.show()


def visualize_feature_maps(model, image, layer_name="C1"):
    """可视化特征图"""
    from model import LeNet5

    if not isinstance(model, LeNet5):
        raise ValueError("模型必须是LeNet5实例")

    # 获取层输出
    with torch.no_grad():
        layer_outputs = model.get_layer_outputs(image.unsqueeze(0))

    if layer_name not in layer_outputs:
        raise ValueError(f"层名必须是: {list(layer_outputs.keys())}")

    feature_maps = layer_outputs[layer_name].squeeze().cpu().numpy()

    # 绘制特征图
    num_maps = feature_maps.shape[0]
    fig, axes = plt.subplots(1, num_maps, figsize=(15, 3))

    if num_maps == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.imshow(feature_maps[i], cmap='viridis')
        ax.set_title(f'feature map {i + 1}')
        ax.axis('off')

    plt.suptitle(f'{layer_name}layer feature maps')
    plt.tight_layout()
    plt.show()


def count_parameters(model):
    """计算模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    return total_params, trainable_params