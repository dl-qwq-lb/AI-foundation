#!/usr/bin/env python3
"""
训练脚本：专门用于训练GCN模型
"""

import os
import sys
import argparse
from pathlib import Path

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent / 'src'))

from src.utils import get_device, set_random_seed, load_config, save_config
from src.data_loader import CoraDataLoader
from src.models import GCN
from src.trainer import GNNTrainer
from src.visualize import TrainingVisualizer


def train_model(config_path='config.yaml', exp_name=None):
    """训练模型主函数"""
    # 加载配置
    config = load_config(config_path)

    # 获取配置
    exp_config = config.get('experiment', {})
    data_config = config.get('data', {})
    model_config = config.get('model', {})
    training_config = config.get('training', {})
    system_config = config.get('system', {})

    # 设置随机种子
    seed = system_config.get('seed', 42)
    set_random_seed(seed)

    # 获取设备
    device = get_device(system_config.get('device'))

    # 创建实验目录
    from src.utils import create_experiment_dir
    base_dir = exp_config.get('base_dir', 'experiments')
    if exp_name is None:
        exp_name = exp_config.get('name')
    exp_dir, exp_name = create_experiment_dir(base_dir, exp_name)

    print(f"开始训练实验: {exp_name}")
    print(f"实验目录: {exp_dir}")

    # 保存配置
    save_config(config, exp_dir / 'config.yaml')

    # 加载数据
    print("加载数据...")
    data_loader = CoraDataLoader(
        data_dir=data_config.get('data_dir', 'data'),
        use_library=data_config.get('use_library', True),
        random_seed=seed
    )

    data = data_loader.load_data()
    data = data_loader.get_train_val_test_split(data)
    data = data_loader.to(device)

    # 构建模型
    print("构建模型...")
    model = GCN(
        n_features=data['num_features'],
        n_classes=data['num_classes'],
        hidden_dims=model_config.get('hidden_dims', [64]),
        dropout=model_config.get('dropout', 0.5),
        activation=model_config.get('activation', 'relu')
    )

    # 配置训练器
    optimizer_config = training_config.get('optimizer', {
        'name': 'adam',
        'lr': 0.01,
        'weight_decay': 5e-4
    })

    early_stopping_config = training_config.get('early_stopping', {
        'patience': 10,
        'min_delta': 0.0,
        'verbose': True
    })

    trainer = GNNTrainer(
        model=model,
        device=device,
        optimizer_config=optimizer_config,
        early_stopping_config=early_stopping_config
    )

    # 训练模型
    print("开始训练...")
    save_path = exp_dir / 'checkpoints' / 'best_model.pth'
    result = trainer.train(
        features=data['features'],
        adj=data['adj'],
        labels=data['labels'],
        train_mask=data['train_mask'],
        val_mask=data['val_mask'],
        test_mask=data.get('test_mask'),
        epochs=training_config.get('epochs', 200),
        save_path=str(save_path)
    )

    # 保存训练历史
    trainer.save_history(exp_dir / 'results' / 'training_history.json')

    # 可视化训练过程
    visualizer = TrainingVisualizer()
    visualizer.plot_training_history(
        trainer.history,
        save_path=exp_dir / 'results' / 'figures' / 'training_history.png'
    )

    print(f"\n训练完成！")
    print(f"最佳验证准确率: {result['best_val_acc']:.4f}")
    if 'test_acc' in result:
        print(f"测试准确率: {result['test_acc']:.4f}")
    print(f"结果保存在: {exp_dir}")

    return exp_dir, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='训练GCN模型')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='配置文件路径')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='实验名称')

    args = parser.parse_args()

    try:
        train_model(args.config, args.exp_name)
    except Exception as e:
        print(f"训练失败: {e}")
        import traceback

        traceback.print_exc()