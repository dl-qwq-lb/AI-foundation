"""
通用工具函数模块
包含设备检测、参数统计、配置管理、路径处理等辅助功能
"""

import os
import sys
import json
import yaml
import random
import numpy as np
import torch
import torch.nn as nn
from typing import Any, Dict, List, Tuple, Optional, Union
from pathlib import Path
import logging
import time
import warnings
from datetime import datetime


def setup_logging(
        log_dir: str = 'logs',
        log_file: str = 'experiment.log',
        console_level: int = logging.INFO,
        file_level: int = logging.DEBUG
) -> logging.Logger:
    """
    设置日志记录

    参数:
    - log_dir: 日志目录
    - log_file: 日志文件名
    - console_level: 控制台日志级别
    - file_level: 文件日志级别

    返回:
    - 配置好的logger对象
    """
    # 创建日志目录
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # 配置日志格式
    log_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 创建logger
    logger = logging.getLogger('GCN_Experiment')
    logger.setLevel(logging.DEBUG)

    # 避免重复添加handler
    if not logger.handlers:
        # 控制台handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(console_level)
        console_handler.setFormatter(log_format)
        logger.addHandler(console_handler)

        # 文件handler
        file_handler = logging.FileHandler(log_path / log_file)
        file_handler.setLevel(file_level)
        file_handler.setFormatter(log_format)
        logger.addHandler(file_handler)

    return logger


def get_device(device: Optional[str] = None) -> torch.device:
    """
    获取可用的计算设备

    参数:
    - device: 指定设备 ('cuda', 'cpu', 'cuda:0'等)

    返回:
    - torch.device对象
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if device.startswith('cuda'):
        if not torch.cuda.is_available():
            warnings.warn("CUDA不可用，将使用CPU")
            device = 'cpu'
        else:
            # 获取CUDA设备信息
            gpu_id = 0
            if ':' in device:
                gpu_id = int(device.split(':')[1])

            if gpu_id >= torch.cuda.device_count():
                warnings.warn(f"GPU {gpu_id} 不存在，使用GPU 0")
                gpu_id = 0

            torch.cuda.set_device(gpu_id)
            device = f'cuda:{gpu_id}'

    device_obj = torch.device(device)

    # 打印设备信息
    if str(device_obj).startswith('cuda'):
        print(f"使用设备: {device_obj}")
        print(f"GPU名称: {torch.cuda.get_device_name(device_obj)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(device_obj).total_memory / 1024 ** 3:.2f} GB")
    else:
        print(f"使用设备: {device_obj}")

    return device_obj


def set_random_seed(seed: int = 42) -> None:
    """
    设置所有随机种子以保证可复现性

    参数:
    - seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 确保CUDA操作确定性（可能影响性能）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"设置随机种子: {seed}")


def count_parameters(model: nn.Module, trainable_only: bool = True) -> Dict[str, Any]:
    """
    统计模型参数数量

    参数:
    - model: PyTorch模型
    - trainable_only: 是否只统计可训练参数

    返回:
    - 参数字典
    """
    total_params = 0
    trainable_params = 0

    for name, param in model.named_parameters():
        params_count = param.numel()
        total_params += params_count
        if param.requires_grad:
            trainable_params += params_count

    result = {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params,
        'total_memory_mb': total_params * 4 / (1024 ** 2),  # 假设float32，4字节
        'trainable_memory_mb': trainable_params * 4 / (1024 ** 2),
    }

    return result


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载配置文件（支持YAML和JSON格式）

    参数:
    - config_path: 配置文件路径

    返回:
    - 配置字典
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        if config_path.suffix in ['.yaml', '.yml']:
            config = yaml.safe_load(f)
        elif config_path.suffix == '.json':
            config = json.load(f)
        else:
            raise ValueError(f"不支持的配置文件格式: {config_path.suffix}")

    return config


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """
    保存配置到文件

    参数:
    - config: 配置字典
    - config_path: 保存路径
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)

    with open(config_path, 'w', encoding='utf-8') as f:
        if config_path.suffix in ['.yaml', '.yml']:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        elif config_path.suffix == '.json':
            json.dump(config, f, indent=2, ensure_ascii=False)
        else:
            # 默认使用JSON格式
            config_path = config_path.with_suffix('.json')
            with open(config_path, 'w', encoding='utf-8') as f2:
                json.dump(config, f2, indent=2, ensure_ascii=False)

    print(f"配置文件已保存到: {config_path}")


def create_experiment_dir(
        base_dir: str = 'experiments',
        experiment_name: Optional[str] = None
) -> Tuple[Path, str]:
    """
    创建实验目录结构

    参数:
    - base_dir: 基础目录
    - experiment_name: 实验名称（如为None则自动生成）

    返回:
    - (实验目录路径, 实验名称)
    """
    if experiment_name is None:
        # 自动生成实验名称: 日期时间 + 随机后缀
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        random_suffix = ''.join(random.choices('abcdefghijklmnopqrstuvwxyz', k=4))
        experiment_name = f"exp_{timestamp}_{random_suffix}"

    exp_dir = Path(base_dir) / experiment_name

    # 创建子目录
    subdirs = ['checkpoints', 'logs', 'results', 'results/figures', 'results/tables']

    for subdir in subdirs:
        (exp_dir / subdir).mkdir(parents=True, exist_ok=True)

    print(f"创建实验目录: {exp_dir}")
    return exp_dir, experiment_name


def model_summary(model: nn.Module, input_shape: Tuple[int, int]) -> str:
    """
    生成模型架构摘要

    参数:
    - model: PyTorch模型
    - input_shape: 输入形状 (节点数, 特征维度)

    返回:
    - 模型摘要字符串
    """
    summary_lines = []
    summary_lines.append("=" * 80)
    summary_lines.append("模型架构摘要")
    summary_lines.append("=" * 80)

    # 模型基本信息
    summary_lines.append(f"模型类型: {model.__class__.__name__}")
    summary_lines.append(f"输入形状: {input_shape}")

    # 参数统计
    param_stats = count_parameters(model)
    summary_lines.append(f"总参数量: {param_stats['total']:,}")
    summary_lines.append(f"可训练参数: {param_stats['trainable']:,}")
    summary_lines.append(f"不可训练参数: {param_stats['non_trainable']:,}")
    summary_lines.append(f"参数内存占用: {param_stats['total_memory_mb']:.2f} MB")

    summary_lines.append("-" * 80)
    summary_lines.append("层详情:")
    summary_lines.append("-" * 80)

    # 各层详情
    for name, module in model.named_children():
        num_params = sum(p.numel() for p in module.parameters())
        trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)

        summary_lines.append(f"{name}:")
        summary_lines.append(f"  类型: {module.__class__.__name__}")
        summary_lines.append(f"  参数量: {num_params:,}")
        summary_lines.append(f"  可训练参数: {trainable_params:,}")

        # 如果有子层，进一步显示
        if hasattr(module, '_modules') and len(module._modules) > 0:
            for child_name, child_module in module.named_children():
                child_params = sum(p.numel() for p in child_module.parameters())
                summary_lines.append(f"    {child_name}: {child_module.__class__.__name__} ({child_params:,} 参数)")

    summary_lines.append("=" * 80)

    return "\n".join(summary_lines)


def save_checkpoint(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, Any],
        filepath: str,
        additional_info: Optional[Dict] = None
) -> None:
    """
    保存模型检查点

    参数:
    - model: 模型
    - optimizer: 优化器
    - epoch: 当前epoch
    - metrics: 评估指标
    - filepath: 保存路径
    - additional_info: 额外信息
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'timestamp': datetime.now().isoformat(),
    }

    if additional_info is not None:
        checkpoint.update(additional_info)

    # 确保目录存在
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    torch.save(checkpoint, filepath)
    print(f"检查点已保存到: {filepath} (epoch {epoch})")


def load_checkpoint(
        filepath: str,
        model: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: Optional[torch.device] = None
) -> Dict[str, Any]:
    """
    加载模型检查点

    参数:
    - filepath: 检查点路径
    - model: 模型（可选，将加载状态）
    - optimizer: 优化器（可选，将加载状态）
    - device: 设备（用于映射张量）

    返回:
    - 检查点字典
    """
    if device is None:
        device = get_device()

    checkpoint = torch.load(filepath, map_location=device)

    if model is not None and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"模型权重已加载 (epoch {checkpoint.get('epoch', 'unknown')})")

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("优化器状态已加载")

    return checkpoint


def timeit(func):
    """
    计时装饰器
    """

    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        elapsed = end_time - start_time

        print(f"函数 {func.__name__} 执行时间: {elapsed:.4f} 秒")

        return result

    return wrapper


def flatten_dict(d: Dict, parent_key: str = '', sep: str = '.') -> Dict:
    """
    展平嵌套字典

    参数:
    - d: 嵌套字典
    - parent_key: 父键前缀
    - sep: 分隔符

    返回:
    - 展平后的字典
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def compute_gradient_norm(model: nn.Module, norm_type: float = 2.0) -> float:
    """
    计算模型梯度的范数

    参数:
    - model: PyTorch模型
    - norm_type: 范数类型（2为L2范数）

    返回:
    - 梯度范数
    """
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(norm_type)
            total_norm += param_norm.item() ** norm_type

    total_norm = total_norm ** (1.0 / norm_type)
    return total_norm


def compute_weight_norm(model: nn.Module, norm_type: float = 2.0) -> Dict[str, float]:
    """
    计算模型权重的范数

    参数:
    - model: PyTorch模型
    - norm_type: 范数类型

    返回:
    - 各层权重范数字典
    """
    norms = {}

    for name, param in model.named_parameters():
        if param.requires_grad and 'weight' in name:
            norm = param.data.norm(norm_type).item()
            norms[name] = norm

    return norms


def get_memory_usage(device: Optional[torch.device] = None) -> Dict[str, float]:
    """
    获取内存使用情况

    参数:
    - device: 设备（如为None则获取所有设备）

    返回:
    - 内存使用字典
    """
    memory_info = {}

    # CPU内存
    import psutil
    process = psutil.Process()
    memory_info['cpu_memory_mb'] = process.memory_info().rss / 1024 ** 2

    # GPU内存（如果可用）
    if torch.cuda.is_available():
        if device is None:
            for i in range(torch.cuda.device_count()):
                memory_allocated = torch.cuda.memory_allocated(i) / 1024 ** 2
                memory_cached = torch.cuda.memory_reserved(i) / 1024 ** 2
                memory_info[f'gpu_{i}_allocated_mb'] = memory_allocated
                memory_info[f'gpu_{i}_cached_mb'] = memory_cached
        else:
            gpu_id = device.index if device.index is not None else 0
            memory_allocated = torch.cuda.memory_allocated(gpu_id) / 1024 ** 2
            memory_cached = torch.cuda.memory_reserved(gpu_id) / 1024 ** 2
            memory_info['gpu_allocated_mb'] = memory_allocated
            memory_info['gpu_cached_mb'] = memory_cached

    return memory_info


def print_memory_usage(device: Optional[torch.device] = None):
    """
    打印内存使用情况
    """
    memory_info = get_memory_usage(device)

    print("内存使用情况:")
    for key, value in memory_info.items():
        print(f"  {key}: {value:.2f} MB")


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    安全的除法运算（避免除以零）

    参数:
    - numerator: 分子
    - denominator: 分母
    - default: 分母为零时的默认值

    返回:
    - 除法结果
    """
    if denominator == 0:
        return default
    return numerator / denominator


def dict_to_table(data_dict: Dict, title: str = "") -> str:
    """
    将字典转换为表格形式的字符串

    参数:
    - data_dict: 字典
    - title: 表格标题

    返回:
    - 表格字符串
    """
    if not data_dict:
        return ""

    # 确定列宽
    max_key_len = max(len(str(k)) for k in data_dict.keys())
    max_val_len = max(len(str(v)) for v in data_dict.values())

    col_width = max(max_key_len, max_val_len) + 2

    # 构建表格
    lines = []
    if title:
        lines.append(title)
        lines.append("=" * (col_width * 2 + 3))

    for key, value in data_dict.items():
        lines.append(f"{str(key):<{col_width}} | {str(value):<{col_width}}")

    return "\n".join(lines)