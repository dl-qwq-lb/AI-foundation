"""
图卷积神经网络模型定义模块
包含GCN层和完整GCN模型的实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple


class GCNLayer(nn.Module):
    """图卷积层实现"""

    def __init__(
            self,
            in_features: int,
            out_features: int,
            bias: bool = True,
            dropout: float = 0.0,
            activation: Optional[str] = 'relu'
    ):
        """
        初始化GCN层

        参数:
        - in_features: 输入特征维度
        - out_features: 输出特征维度
        - bias: 是否使用偏置项
        - dropout: dropout比率
        - activation: 激活函数类型 ('relu', 'tanh', None)
        """
        super(GCNLayer, self).__init__()

        # 线性变换权重矩阵
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))

        # 偏置项
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)

        # Dropout层
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

        # 激活函数
        self.activation = self._get_activation(activation)

        # 初始化参数
        self.reset_parameters()

    def reset_parameters(self):
        """初始化模型参数"""
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _get_activation(self, activation: Optional[str]):
        """获取激活函数"""
        if activation == 'relu':
            return F.relu
        elif activation == 'tanh':
            return torch.tanh
        elif activation is None:
            return lambda x: x
        else:
            raise ValueError(f"不支持的激活函数: {activation}")

    def forward(
            self,
            x: torch.Tensor,
            adj: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播

        参数:
        - x: 节点特征矩阵 [N, in_features]
        - adj: 标准化后的邻接矩阵 [N, N]

        返回:
        - 输出特征矩阵 [N, out_features]
        """
        # 应用dropout
        if self.dropout is not None:
            x = self.dropout(x)

        # 特征转换: XW
        support = torch.mm(x, self.weight)

        # 图卷积: AXW
        output = torch.spmm(adj, support)

        # 添加偏置
        if self.bias is not None:
            output = output + self.bias

        # 应用激活函数
        if self.activation is not None:
            output = self.activation(output)

        return output


class GCN(nn.Module):
    """完整的图卷积神经网络模型"""

    def __init__(
            self,
            n_features: int,
            n_classes: int,
            hidden_dims: List[int] = [64],
            dropout: float = 0.5,
            activation: str = 'relu',
            use_bias: bool = True,
            residual: bool = False
    ):
        """
        初始化GCN模型

        参数:
        - n_features: 输入特征维度
        - n_classes: 类别数
        - hidden_dims: 隐藏层维度列表
        - dropout: dropout比率
        - activation: 激活函数类型
        - use_bias: 是否使用偏置项
        - residual: 是否使用残差连接
        """
        super(GCN, self).__init__()

        self.n_layers = len(hidden_dims) + 1  # 隐藏层 + 输出层
        self.residual = residual
        self.layers = nn.ModuleList()

        # 构建隐藏层
        in_dim = n_features
        for i, out_dim in enumerate(hidden_dims):
            layer = GCNLayer(
                in_features=in_dim,
                out_features=out_dim,
                bias=use_bias,
                dropout=dropout if i < len(hidden_dims) - 1 else 0.0,  # 最后一层隐藏层不用dropout
                activation=activation if i < len(hidden_dims) - 1 else None  # 最后一层不用激活
            )
            self.layers.append(layer)
            in_dim = out_dim

        # 输出层
        self.output_layer = GCNLayer(
            in_features=in_dim,
            out_features=n_classes,
            bias=use_bias,
            dropout=0.0,  # 输出层不用dropout
            activation=None  # 输出层不用激活
        )

    def forward(
            self,
            x: torch.Tensor,
            adj: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播

        参数:
        - x: 节点特征矩阵 [N, n_features]
        - adj: 标准化后的邻接矩阵 [N, N]

        返回:
        - 分类logits [N, n_classes]
        """
        h = x

        # 隐藏层前向传播
        for i, layer in enumerate(self.layers):
            h_next = layer(h, adj)

            # 残差连接（如果启用）
            if self.residual and i > 0 and h.shape == h_next.shape:
                h = h + h_next
            else:
                h = h_next

        # 输出层
        logits = self.output_layer(h, adj)

        return logits

    def get_embeddings(
            self,
            x: torch.Tensor,
            adj: torch.Tensor,
            layer_idx: Optional[int] = -1
    ) -> torch.Tensor:
        """
        获取指定层的节点嵌入

        参数:
        - x: 节点特征矩阵
        - adj: 标准化后的邻接矩阵
        - layer_idx: 层索引 (-1表示最后一层隐藏层)

        返回:
        - 节点嵌入矩阵
        """
        h = x

        # 确定要获取哪一层的嵌入
        target_idx = layer_idx if layer_idx >= 0 else len(self.layers) + layer_idx

        for i, layer in enumerate(self.layers):
            h = layer(h, adj)
            if i == target_idx:
                return h

        # 如果layer_idx超出范围，返回最后得到的h
        return h