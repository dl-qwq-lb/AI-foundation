#!/usr/bin/env python3
"""
测试脚本：专门用于测试训练好的GCN模型
"""

import os
import sys
import argparse
from pathlib import Path

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent / 'src'))

from src.utils import get_device, load_config
from src.data_loader import CoraDataLoader
from src.models import GCN
from src.trainer import GNNTrainer
from src.evaluator import GNNEvaluator


def test_model(model_path, config_path='config.yaml'):
    """测试模型主函数"""
    # 加载配置
    config = load_config(config_path)

    # 获取配置
    data_config = config.get('data', {})
    model_config = config.get('model', {})
    system_config = config.get('system', {})

    # 获取设备
    device = get_device(system_config.get('device'))

    print(f"开始测试模型: {model_path}")
    print(f"使用设备: {device}")

    # 加载数据
    print("加载数据...")
    data_loader = CoraDataLoader(
        data_dir=data_config.get('data_dir', 'data'),
        use_library=data_config.get('use_library', True)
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
        dropout=model_config.get('dropout', 0.5)
    )
    model.to(device)

    # 加载训练好的模型
    print(f"加载模型权重: {model_path}")
    trainer = GNNTrainer(model, device, {'name': 'adam', 'lr': 0.01})
    trainer.load_model(model_path)

    # 创建评估器
    evaluator = GNNEvaluator(
        num_classes=data['num_classes'],
        class_names=[f'Class_{i}' for i in range(data['num_classes'])]
    )

    # 评估各数据集
    masks = {
        'train': data['train_mask'],
        'val': data['val_mask'],
        'test': data['test_mask']
    }

    print("\n评估模型性能...")
    results = evaluator.evaluate_multiple_masks(
        model=model,
        features=data['features'],
        adj=data['adj'],
        labels=data['labels'],
        masks=masks
    )

    # 打印结果
    print("\n" + "=" * 50)
    print("模型评估结果")
    print("=" * 50)

    for set_name, metrics in results.items():
        if metrics:
            print(f"\n{set_name.upper()}集:")
            print(f"  准确率: {metrics['accuracy']:.4f}")
            print(f"  F1分数: {metrics['f1_macro']:.4f}")
            print(f"  精确率: {metrics['precision_macro']:.4f}")
            print(f"  召回率: {metrics['recall_macro']:.4f}")

    # 生成详细报告
    data_info = data_loader.get_data_info()
    report = evaluator.generate_report(
        metrics=results['test'],
        model_info=model_config,
        dataset_info=data_info
    )

    # 保存结果
    import json
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)

    evaluator.save_results(results, 'results')

    print(f"\n评估完成！结果已保存到: {results_dir}")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='测试GCN模型')
    parser.add_argument('model_path', type=str,
                        help='模型文件路径')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='配置文件路径')

    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        print(f"错误：模型文件不存在: {args.model_path}")
        sys.exit(1)

    try:
        test_model(args.model_path, args.config)
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback

        traceback.print_exc()