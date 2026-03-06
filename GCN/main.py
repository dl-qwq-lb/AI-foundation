#!/usr/bin/env python3
"""
主程序入口：完整的GCN实验流程
支持训练、测试、评估和可视化全流程
"""

import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent / 'src'))

from src.utils import (
    get_device, set_random_seed, load_config,
    save_config, create_experiment_dir, setup_logging,
    model_summary
)
from src.data_loader import CoraDataLoader
from src.models import GCN
from src.trainer import GNNTrainer
from src.evaluator import GNNEvaluator
from src.visualize import TrainingVisualizer, EmbeddingVisualizer


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='GCN图卷积神经网络实验')

    # 实验配置
    parser.add_argument('--config', type=str, default='./config.yaml',
                        help='配置文件路径')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='实验名称（如为None则自动生成）')
    parser.add_argument('--mode', type=str, default='all',
                        choices=['all', 'train', 'test', 'visualize'],
                        help='运行模式: all(训练+测试), train, test, visualize')

    # 数据配置
    parser.add_argument('--data_dir', type=str, default='data',
                        help='数据目录')
    parser.add_argument('--use_library', type=bool, default=True,
                        help='是否使用库函数加载数据')

    # 模型配置
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[64],
                        help='隐藏层维度列表')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout比率')
    parser.add_argument('--activation', type=str, default='relu',
                        choices=['relu', 'tanh', 'sigmoid'],
                        help='激活函数')

    # 训练配置
    parser.add_argument('--epochs', type=int, default=200,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='权重衰减')
    parser.add_argument('--patience', type=int, default=10,
                        help='早停耐心值')

    # 系统配置
    parser.add_argument('--device', type=str, default=None,
                        help='计算设备 (cpu, cuda, cuda:0等)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--verbose', action='store_true',
                        help='详细输出模式')

    return parser.parse_args()


def merge_configs(args, config):
    """合并命令行参数和配置文件"""
    # 命令行参数优先级高于配置文件
    merged_config = config.copy()

    # 实验配置
    if args.exp_name is not None:
        merged_config['experiment']['name'] = args.exp_name
    if args.mode != 'all':
        merged_config['experiment']['mode'] = args.mode

    # 数据配置
    if args.data_dir != 'data':
        merged_config['data']['data_dir'] = args.data_dir
    merged_config['data']['use_library'] = args.use_library

    # 模型配置
    if args.hidden_dims != [64]:
        merged_config['model']['hidden_dims'] = args.hidden_dims
    if args.dropout != 0.5:
        merged_config['model']['dropout'] = args.dropout
    if args.activation != 'relu':
        merged_config['model']['activation'] = args.activation

    # 训练配置
    if args.epochs != 200:
        merged_config['training']['epochs'] = args.epochs
    if args.lr != 0.01:
        merged_config['training']['optimizer']['lr'] = args.lr
    if args.weight_decay != 5e-4:
        merged_config['training']['optimizer']['weight_decay'] = args.weight_decay
    if args.patience != 10:
        merged_config['training']['early_stopping']['patience'] = args.patience

    # 系统配置
    if args.device is not None:
        merged_config['system']['device'] = args.device
    if args.seed != 42:
        merged_config['system']['seed'] = args.seed

    return merged_config


def main():
    """主函数"""
    # 解析参数
    args = parse_args()

    # 加载配置文件
    config_path = args.config
    if not os.path.exists(config_path):
        print(f"配置文件不存在: {config_path}")
        print("使用默认配置...")
        config = {}
    else:
        config = load_config(config_path)

    # 合并配置
    config = merge_configs(args, config)

    # 获取实验配置
    exp_config = config.get('experiment', {})
    data_config = config.get('data', {})
    model_config = config.get('model', {})
    training_config = config.get('training', {})
    system_config = config.get('system', {})

    # 设置随机种子
    seed = system_config.get('seed', 42)
    set_random_seed(seed)

    # 获取设备
    device_str = system_config.get('device')
    device = get_device(device_str)

    # 创建实验目录
    base_dir = exp_config.get('base_dir', 'experiments')
    exp_name = exp_config.get('name')
    exp_dir, exp_name = create_experiment_dir(base_dir, exp_name)

    # 设置日志
    logger = setup_logging(
        log_dir=exp_dir / 'logs',
        log_file=f'{exp_name}.log'
    )

    logger.info(f"开始实验: {exp_name}")
    logger.info(f"实验目录: {exp_dir}")
    logger.info(f"设备: {device}")
    logger.info(f"随机种子: {seed}")

    # 保存配置
    save_config(config, exp_dir / 'config.yaml')

    # 加载数据
    logger.info("加载数据...")
    data_loader = CoraDataLoader(
        data_dir=data_config.get('data_dir', 'data'),
        use_library=data_config.get('use_library', True),
        normalize_features=data_config.get('normalize_features', True),
        normalize_adj=data_config.get('normalize_adj', True),
        random_seed=seed
    )

    data = data_loader.load_data()
    data = data_loader.get_train_val_test_split(data)
    data = data_loader.to(device)

    # 获取数据信息
    data_info = data_loader.get_data_info()
    logger.info(f"数据集信息: {data_info}")

    # 构建模型
    logger.info("构建模型...")
    model = GCN(
        n_features=data['num_features'],
        n_classes=data['num_classes'],
        hidden_dims=model_config.get('hidden_dims', [64]),
        dropout=model_config.get('dropout', 0.5),
        activation=model_config.get('activation', 'relu'),
        use_bias=model_config.get('use_bias', True),
        residual=model_config.get('residual', False)
    )

    # 打印模型摘要
    input_shape = (data['num_nodes'], data['num_features'])
    summary = model_summary(model, input_shape)
    logger.info(f"\n{summary}")

    # 保存模型结构
    with open(exp_dir / 'model_summary.txt', 'w') as f:
        f.write(summary)

    # 训练模式
    mode = exp_config.get('mode', 'all')
    if mode in ['all', 'train']:
        logger.info("开始训练...")

        # 配置训练器
        optimizer_config = training_config.get('optimizer', {
            'name': 'adam',
            'lr': 0.01,
            'weight_decay': 5e-4
        })

        scheduler_config = training_config.get('scheduler', None)
        early_stopping_config = training_config.get('early_stopping', {
            'patience': 10,
            'min_delta': 0.0,
            'verbose': True
        })

        trainer = GNNTrainer(
            model=model,
            device=device,
            optimizer_config=optimizer_config,
            criterion=torch.nn.CrossEntropyLoss(),
            scheduler_config=scheduler_config,
            early_stopping_config=early_stopping_config
        )

        # 训练模型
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

        # 绘制训练历史图
        visualizer = TrainingVisualizer()
        visualizer.plot_training_history(
            trainer.history,
            save_path=exp_dir / 'results' / 'figures' / 'training_history.png'
        )

        logger.info(f"训练完成，最佳验证准确率: {result['best_val_acc']:.4f}")

    # 测试模式
    if mode in ['all', 'test']:
        logger.info("开始测试...")

        # 加载最佳模型
        checkpoint_path = exp_dir / 'checkpoints' / 'best_model.pth'
        if not checkpoint_path.exists() and mode == 'test':
            # 如果是单独测试模式，尝试从指定路径加载
            model_path = exp_config.get('model_path', 'checkpoints/best_model.pth')
            checkpoint_path = Path(model_path)

        if checkpoint_path.exists():
            logger.info(f"加载模型: {checkpoint_path}")

            # 重新创建模型
            model = GCN(
                n_features=data['num_features'],
                n_classes=data['num_classes'],
                hidden_dims=model_config.get('hidden_dims', [64]),
                dropout=model_config.get('dropout', 0.5)
            )
            model.to(device)

            # 加载检查点
            trainer = GNNTrainer(model, device, {'name': 'adam', 'lr': 0.01})
            trainer.load_model(str(checkpoint_path))
        elif mode == 'test':
            logger.error(f"模型文件不存在: {checkpoint_path}")
            return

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

        all_results = evaluator.evaluate_multiple_masks(
            model=model,
            features=data['features'],
            adj=data['adj'],
            labels=data['labels'],
            masks=masks
        )

        # 保存评估结果
        evaluator.save_results(
            all_results,
            save_dir=exp_dir / 'results'
        )

        # 生成详细报告
        report = evaluator.generate_report(
            metrics=all_results['test'],
            model_info=model_config,
            dataset_info=data_info,
            save_path=exp_dir / 'results' / 'evaluation_report.txt'
        )

        # 绘制混淆矩阵
        if 'confusion_matrix' in all_results['test']:
            cm = np.array(all_results['test']['confusion_matrix'])
            evaluator.plot_confusion_matrix(
                cm,
                save_path=exp_dir / 'results' / 'figures' / 'confusion_matrix.png',
                title=f'confusion (test accuracy: {all_results["test"]["accuracy"]:.4f})'
            )

        # 绘制分类报告
        evaluator.plot_classification_report(
            all_results['test'],
            save_path=exp_dir / 'results' / 'figures' / 'classification_report.png'
        )

    # 可视化模式
    if mode in ['all', 'visualize']:
        logger.info("生成可视化...")

        # 加载模型
        checkpoint_path = exp_dir / 'checkpoints' / 'best_model.pth'
        if checkpoint_path.exists():
            model = GCN(
                n_features=data['num_features'],
                n_classes=data['num_classes'],
                hidden_dims=model_config.get('hidden_dims', [64])
            )
            model.to(device)

            trainer = GNNTrainer(model, device, {'name': 'adam', 'lr': 0.01})
            trainer.load_model(str(checkpoint_path))

            # 获取节点嵌入
            with torch.no_grad():
                embeddings = model.get_embeddings(
                    data['features'],
                    data['adj'],
                    layer_idx=-1  # 最后一层隐藏层
                ).cpu().numpy()

            labels = data['labels'].cpu().numpy()

            # 可视化嵌入
            embed_viz = EmbeddingVisualizer()

            # t-SNE降维
            reduced_tsne = embed_viz.reduce_dimensions(embeddings, method='tsne')
            embed_viz.plot_embeddings_2d(
                reduced_tsne,
                labels,
                title="GCN node embedding (t-SNE)",
                save_path=exp_dir / 'results' / 'figures' / 'embeddings_tsne.png'
            )

            # PCA降维
            reduced_pca = embed_viz.reduce_dimensions(embeddings, method='pca')
            embed_viz.plot_embeddings_2d(
                reduced_pca,
                labels,
                title="GCN node embedding (PCA)",
                save_path=exp_dir / 'results' / 'figures' / 'embeddings_pca.png'
            )

            logger.info("节点嵌入可视化完成")

    logger.info(f"实验完成！结果保存在: {exp_dir}")
    print(f"\n✅ 实验 '{exp_name}' 已完成！")
    print(f"📁 结果目录: {exp_dir}")
    print(f"📊 查看结果: {exp_dir / 'results'}")


if __name__ == '__main__':
    main()