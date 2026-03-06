"""
可视化模块
负责训练过程可视化、节点嵌入可视化、结果图表生成等
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union, Any
from pathlib import Path
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx


class TrainingVisualizer:
    """训练过程可视化"""

    def __init__(self, style: str = 'seaborn'):
        """
        初始化可视化器

        参数:
        - style: matplotlib样式
        """
        plt.style.use(style)
        sns.set_palette("husl")

        # 颜色配置
        self.colors = {
            'train': '#1f77b4',
            'val': '#ff7f0e',
            'test': '#2ca02c',
            'loss': '#d62728',
            'accuracy': '#9467bd'
        }

    def plot_training_history(
            self,
            history: Dict[str, List[float]],
            save_path: Optional[str] = None,
            figsize: Tuple[int, int] = (15, 5),
            dpi: int = 150
    ) -> plt.Figure:
        """
        绘制训练历史图表

        参数:
        - history: 训练历史字典
        - save_path: 保存路径（可选）
        - figsize: 图像大小
        - dpi: 图像分辨率

        返回:
        - matplotlib图形对象
        """
        if not history:
            print("训练历史为空")
            return None

        fig, axes = plt.subplots(1, 3, figsize=figsize)

        # 1. 损失曲线
        if 'train_loss' in history and 'val_loss' in history:
            epochs = range(1, len(history['train_loss']) + 1)

            axes[0].plot(epochs, history['train_loss'],
                         label='training loss', color=self.colors['train'], linewidth=2)
            axes[0].plot(epochs, history['val_loss'],
                         label='validate loss', color=self.colors['val'], linewidth=2)

            axes[0].set_xlabel('Epoch', fontsize=12)
            axes[0].set_ylabel('loss', fontsize=12)
            axes[0].set_title('t & v loss', fontsize=14)
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            # 标记最佳点
            if 'val_loss' in history:
                best_epoch = np.argmin(history['val_loss']) + 1
                best_loss = np.min(history['val_loss'])
                axes[0].scatter(best_epoch, best_loss, color='red', s=100,
                                zorder=5, label=f'best v loss\n({best_loss:.4f})')
                axes[0].legend()

        # 2. 准确率曲线
        if 'train_acc' in history and 'val_acc' in history:
            epochs = range(1, len(history['train_acc']) + 1)

            axes[1].plot(epochs, history['train_acc'],
                         label='t accuracy', color=self.colors['train'], linewidth=2)
            axes[1].plot(epochs, history['val_acc'],
                         label='v accuracy', color=self.colors['val'], linewidth=2)

            axes[1].set_xlabel('Epoch', fontsize=12)
            axes[1].set_ylabel('accuracy', fontsize=12)
            axes[1].set_title('t & v accuracy', fontsize=14)
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            # 标记最佳点
            if 'val_acc' in history:
                best_epoch = np.argmax(history['val_acc']) + 1
                best_acc = np.max(history['val_acc'])
                axes[1].scatter(best_epoch, best_acc, color='red', s=100,
                                zorder=5, label=f'best v accuracy\n({best_acc:.4f})')
                axes[1].legend()

        # 3. 学习率曲线
        if 'lr' in history:
            epochs = range(1, len(history['lr']) + 1)

            axes[2].plot(epochs, history['lr'],
                         color=self.colors['accuracy'], linewidth=2)
            axes[2].set_xlabel('Epoch', fontsize=12)
            axes[2].set_ylabel('learning rate', fontsize=12)
            axes[2].set_title('lr trend', fontsize=14)
            axes[2].grid(True, alpha=0.3)
            axes[2].set_yscale('log')

        plt.suptitle('supervision of training', fontsize=16, y=1.02)
        plt.tight_layout()

        # 保存图像
        if save_path:
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
            print(f"训练历史图已保存到: {save_path}")

        return fig

    def plot_metric_comparison(
            self,
            metrics_list: List[Dict[str, float]],
            labels: List[str],
            metric_names: List[str],
            save_path: Optional[str] = None,
            figsize: Tuple[int, int] = (12, 6)
    ) -> plt.Figure:
        """
        绘制多个实验的指标对比图

        参数:
        - metrics_list: 指标字典列表
        - labels: 实验标签列表
        - metric_names: 要比较的指标名称列表
        - save_path: 保存路径（可选）
        - figsize: 图像大小

        返回:
        - matplotlib图形对象
        """
        if len(metrics_list) != len(labels):
            raise ValueError("metrics_list和labels长度必须相同")

        n_metrics = len(metric_names)
        n_experiments = len(labels)

        fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
        if n_metrics == 1:
            axes = [axes]

        x = np.arange(n_experiments)
        bar_width = 0.6

        for idx, metric_name in enumerate(metric_names):
            ax = axes[idx]

            # 收集数据
            values = []
            for metrics in metrics_list:
                if metric_name in metrics:
                    values.append(metrics[metric_name])
                else:
                    values.append(0)  # 缺失值设为0

            # 创建柱状图
            bars = ax.bar(x, values, width=bar_width,
                          color=plt.cm.tab20c(np.linspace(0, 1, n_experiments)),
                          edgecolor='black')

            ax.set_xlabel('experiment', fontsize=12)
            ax.set_ylabel(metric_name, fontsize=12)
            ax.set_title(f'{metric_name}contrast', fontsize=14)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.grid(True, alpha=0.3, axis='y')

            # 在柱子上方添加数值
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                        f'{value:.4f}', ha='center', va='bottom', fontsize=10)

        plt.suptitle('attribute contrast', fontsize=16, y=1.02)
        plt.tight_layout()

        if save_path:
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        return fig


class EmbeddingVisualizer:
    """节点嵌入可视化"""

    def __init__(self, n_components: int = 2):
        """
        初始化嵌入可视化器

        参数:
        - n_components: 降维后的维度（2或3）
        """
        self.n_components = n_components
        self.colormap = plt.cm.tab10

    def reduce_dimensions(
            self,
            embeddings: np.ndarray,
            method: str = 'tsne',
            **kwargs
    ) -> np.ndarray:
        """
        降维

        参数:
        - embeddings: 原始嵌入矩阵 [N, D]
        - method: 降维方法 ('tsne', 'pca', 'umap')
        - **kwargs: 降维算法参数

        返回:
        - 降维后的嵌入 [N, n_components]
        """
        if method.lower() == 'tsne':
            tsne = TSNE(
                n_components=self.n_components,
                random_state=42,
                perplexity=min(30, embeddings.shape[0] - 1),
                **kwargs
            )
            reduced = tsne.fit_transform(embeddings)

        elif method.lower() == 'pca':
            pca = PCA(
                n_components=self.n_components,
                random_state=42,
                **kwargs
            )
            reduced = pca.fit_transform(embeddings)

            # 输出解释方差比
            if self.n_components == 2:
                print(f"PCA解释方差比: {pca.explained_variance_ratio_}")
                print(f"累计解释方差: {pca.explained_variance_ratio_.sum():.4f}")

        elif method.lower() == 'umap':
            try:
                import umap
                reducer = umap.UMAP(
                    n_components=self.n_components,
                    random_state=42,
                    **kwargs
                )
                reduced = reducer.fit_transform(embeddings)
            except ImportError:
                print("UMAP未安装，使用PCA代替")
                reduced = self.reduce_dimensions(embeddings, method='pca', **kwargs)

        else:
            raise ValueError(f"不支持的降维方法: {method}")

        return reduced

    def plot_embeddings_2d(
            self,
            embeddings: np.ndarray,
            labels: np.ndarray,
            title: str = "节点嵌入可视化",
            save_path: Optional[str] = None,
            figsize: Tuple[int, int] = (10, 8),
            alpha: float = 0.7,
            show_legend: bool = True
    ) -> plt.Figure:
        """
        绘制2D嵌入散点图

        参数:
        - embeddings: 2D嵌入矩阵 [N, 2]
        - labels: 节点标签 [N]
        - title: 图标题
        - save_path: 保存路径（可选）
        - figsize: 图像大小
        - alpha: 透明度
        - show_legend: 是否显示图例

        返回:
        - matplotlib图形对象
        """
        unique_labels = np.unique(labels)
        n_classes = len(unique_labels)

        fig, ax = plt.subplots(figsize=figsize)

        # 为每个类别创建散点图
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(
                embeddings[mask, 0], embeddings[mask, 1],
                label=f'type {label}',
                color=self.colormap(i % 10),
                alpha=alpha,
                s=50,
                edgecolors='w',
                linewidth=0.5
            )

        ax.set_xlabel('dim 1', fontsize=12)
        ax.set_ylabel('dim 2', fontsize=12)
        ax.set_title(title, fontsize=16)
        ax.grid(True, alpha=0.3)

        if show_legend:
            ax.legend(title='type', fontsize=10, title_fontsize=12)

        plt.tight_layout()

        if save_path:
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"2D嵌入图已保存到: {save_path}")

        return fig

    def plot_embeddings_3d_interactive(
            self,
            embeddings: np.ndarray,
            labels: np.ndarray,
            title: str = "3D vertex",
            save_path: Optional[str] = None
    ) -> go.Figure:
        """
        创建交互式3D嵌入图（使用Plotly）

        参数:
        - embeddings: 3D嵌入矩阵 [N, 3]
        - labels: 节点标签 [N]
        - title: 图标题
        - save_path: 保存路径（可选）

        返回:
        - Plotly图形对象
        """
        unique_labels = np.unique(labels)

        # 创建数据框
        df = pd.DataFrame({
            'x': embeddings[:, 0],
            'y': embeddings[:, 1],
            'z': embeddings[:, 2],
            'label': labels.astype(str)
        })

        # 创建3D散点图
        fig = px.scatter_3d(
            df, x='x', y='y', z='z',
            color='label',
            title=title,
            opacity=0.7,
            size_max=5,
            color_discrete_sequence=px.colors.qualitative.Set1
        )

        fig.update_traces(
            marker=dict(size=5, line=dict(width=0.5, color='DarkSlateGrey')),
            selector=dict(mode='markers')
        )

        fig.update_layout(
            scene=dict(
                xaxis_title='dim 1',
                yaxis_title='dim 2',
                zaxis_title='dim 3'
            ),
            legend_title='type',
            width=800,
            height=600
        )

        # 保存交互式HTML
        if save_path:
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            fig.write_html(save_path)
            print(f"3D交互式嵌入图已保存到: {save_path}")

        return fig

    def plot_embedding_evolution(
            self,
            embeddings_list: List[np.ndarray],
            labels: np.ndarray,
            layer_names: List[str],
            save_path: Optional[str] = None,
            figsize: Tuple[int, int] = (15, 10)
    ) -> plt.Figure:
        """
        绘制不同层的嵌入演化

        参数:
        - embeddings_list: 各层嵌入列表
        - labels: 节点标签
        - layer_names: 层名称列表
        - save_path: 保存路径（可选）
        - figsize: 图像大小

        返回:
        - matplotlib图形对象
        """
        n_layers = len(embeddings_list)

        # 计算网格布局
        n_cols = min(3, n_layers)
        n_rows = (n_layers + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if n_layers > 1 else [axes]

        unique_labels = np.unique(labels)

        for i, (embeddings, layer_name) in enumerate(zip(embeddings_list, layer_names)):
            ax = axes[i]

            # 降维到2D
            reduced_embeddings = self.reduce_dimensions(embeddings, method='pca')

            # 绘制散点图
            for j, label in enumerate(unique_labels):
                mask = labels == label
                ax.scatter(
                    reduced_embeddings[mask, 0], reduced_embeddings[mask, 1],
                    label=f'类别 {label}' if i == 0 else None,
                    color=self.colormap(j % 10),
                    alpha=0.6,
                    s=30
                )

            ax.set_title(f'{layer_name}', fontsize=14)
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
            ax.grid(True, alpha=0.3)

            # 只在第一个子图显示图例
            if i == 0:
                ax.legend(fontsize=9, loc='upper right')

        # 隐藏多余的子图
        for i in range(n_layers, len(axes)):
            axes[i].set_visible(False)

        plt.suptitle('vertex embedding evolution on different layer', fontsize=16, y=1.02)
        plt.tight_layout()

        if save_path:
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        return fig


class GraphVisualizer:
    """图结构可视化"""

    def __init__(self, max_nodes: int = 500):
        """
        初始化图可视化器

        参数:
        - max_nodes: 最大可视化节点数（避免过大图）
        """
        self.max_nodes = max_nodes

    def plot_graph_structure(
            self,
            adj: np.ndarray,
            labels: Optional[np.ndarray] = None,
            node_features: Optional[np.ndarray] = None,
            title: str = "graph structure visualization",
            save_path: Optional[str] = None,
            figsize: Tuple[int, int] = (12, 10),
            node_size: int = 100
    ) -> plt.Figure:
        """
        绘制图结构

        参数:
        - adj: 邻接矩阵 [N, N]
        - labels: 节点标签（用于着色）
        - node_features: 节点特征（可选）
        - title: 图标题
        - save_path: 保存路径（可选）
        - figsize: 图像大小
        - node_size: 节点大小

        返回:
        - matplotlib图形对象
        """
        # 如果图太大，采样子图
        if adj.shape[0] > self.max_nodes:
            print(f"图太大 ({adj.shape[0]} 个节点)，采样前 {self.max_nodes} 个节点")
            adj = adj[:self.max_nodes, :self.max_nodes]
            if labels is not None:
                labels = labels[:self.max_nodes]
            if node_features is not None:
                node_features = node_features[:self.max_nodes]

        # 创建NetworkX图
        G = nx.from_numpy_array(adj)

        # 创建布局
        pos = nx.spring_layout(G, seed=42)

        # 创建图形
        fig, ax = plt.subplots(figsize=figsize)

        # 绘制边
        nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.5, ax=ax)

        # 绘制节点（根据标签着色）
        if labels is not None:
            unique_labels = np.unique(labels)
            n_classes = len(unique_labels)
            cmap = plt.cm.tab10

            for i, label in enumerate(unique_labels):
                nodes = np.where(labels == label)[0]
                node_color = cmap(i % 10)

                nx.draw_networkx_nodes(
                    G, pos,
                    nodelist=nodes.tolist(),
                    node_color=[node_color] * len(nodes),
                    node_size=node_size,
                    alpha=0.8,
                    ax=ax,
                    label=f'类别 {label}'
                )
        else:
            # 所有节点使用相同颜色
            nx.draw_networkx_nodes(
                G, pos,
                node_color='skyblue',
                node_size=node_size,
                alpha=0.8,
                ax=ax
            )

        # 添加标签
        nx.draw_networkx_labels(G, pos, font_size=8, font_color='black', ax=ax)

        ax.set_title(title, fontsize=16)
        ax.axis('off')

        if labels is not None:
            ax.legend(title='type', fontsize=10, title_fontsize=12)

        # 添加图统计信息
        stats_text = f"vertex num: {G.number_of_nodes()}\nedge num: {G.number_of_edges()}"
        if labels is not None:
            stats_text += f"\ntype num: {len(np.unique(labels))}"

        ax.text(0.02, 0.98, stats_text,
                transform=ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                fontsize=10)

        plt.tight_layout()

        if save_path:
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"图结构图已保存到: {save_path}")

        return fig

    def plot_degree_distribution(
            self,
            adj: np.ndarray,
            save_path: Optional[str] = None,
            figsize: Tuple[int, int] = (10, 6)
    ) -> plt.Figure:
        """
        绘制节点度分布

        参数:
        - adj: 邻接矩阵
        - save_path: 保存路径（可选）
        - figsize: 图像大小

        返回:
        - matplotlib图形对象
        """
        # 计算节点度
        if isinstance(adj, np.ndarray):
            degrees = adj.sum(axis=1)
        else:
            # 假设是稀疏矩阵
            degrees = adj.sum(axis=1).A1

        # 创建图形
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # 1. 直方图
        ax1.hist(degrees, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_xlabel('node degree', fontsize=12)
        ax1.set_ylabel('frequency', fontsize=12)
        ax1.set_title('degree distribution', fontsize=14)
        ax1.grid(True, alpha=0.3)

        # 添加统计信息
        stats_text = f"avg degree: {degrees.mean():.2f}\nmax degree: {degrees.max()}\nmin degree: {degrees.min()}"
        ax1.text(0.95, 0.95, stats_text,
                 transform=ax1.transAxes,
                 verticalalignment='top',
                 horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                 fontsize=10)

        # 2. 对数坐标图（检查幂律分布）
        ax2.hist(degrees, bins=50, alpha=0.7, color='lightcoral', edgecolor='black', log=True)
        ax2.set_xlabel('node degree', fontsize=12)
        ax2.set_ylabel('frequency(log)', fontsize=12)
        ax2.set_title('node degree distribution(log)', fontsize=14)
        ax2.grid(True, alpha=0.3)

        plt.suptitle('analysis of node degree distribution', fontsize=16, y=1.02)
        plt.tight_layout()

        if save_path:
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        return fig


def create_dashboard(
        history: Dict[str, List[float]],
        metrics: Dict[str, Any],
        embeddings: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        save_dir: str = 'results/figures'
) -> None:
    """
    创建完整的实验仪表板

    参数:
    - history: 训练历史
    - metrics: 评估指标
    - embeddings: 节点嵌入（可选）
    - labels: 节点标签（可选）
    - save_dir: 保存目录
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 创建可视化器
    train_viz = TrainingVisualizer()
    embed_viz = EmbeddingVisualizer()

    print("正在创建实验仪表板...")

    # 1. 训练历史图
    train_viz.plot_training_history(
        history,
        save_path=save_dir / 'training_history.png'
    )

    # 2. 如果有关键指标，创建指标总结图
    if metrics:
        # 这里可以根据需要创建特定的指标图
        pass

    # 3. 嵌入可视化（如果提供了嵌入）
    if embeddings is not None and labels is not None:
        # 降维
        reduced_embeddings = embed_viz.reduce_dimensions(embeddings, method='tsne')

        # 2D散点图
        embed_viz.plot_embeddings_2d(
            reduced_embeddings,
            labels,
            title="GCN_node_embedding (t-SNE)",
            save_path=save_dir / 'embeddings_2d.png'
        )

        # 尝试3D可视化（如果维度足够）
        if embeddings.shape[1] >= 3:
            try:
                reduced_3d = embed_viz.reduce_dimensions(embeddings, method='pca', n_components=3)
                embed_viz.plot_embeddings_3d_interactive(
                    reduced_3d,
                    labels,
                    save_path=save_dir / 'embeddings_3d.html'
                )
            except Exception as e:
                print(f"3D可视化失败: {e}")

    print(f"实验仪表板已保存到: {save_dir}")


def export_results_to_latex(
        metrics: Dict[str, Any],
        save_path: str = 'results/tables/results.tex'
) -> None:
    """
    将结果导出为LaTeX表格格式

    参数:
    - metrics: 评估指标
    - save_path: 保存路径
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # 创建LaTeX表格
    latex_content = """\\begin{table}[htbp]
\\centering
\\caption{实验结果}
\\label{tab:results}
\\begin{tabular}{lc}
\\toprule
\\textbf{指标} & \\textbf{值} \\\\
\\midrule
"""

    # 添加指标行
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            if isinstance(value, float):
                formatted_value = f"{value:.4f}"
            else:
                formatted_value = str(value)

            latex_content += f"{key.replace('_', ' ').title()} & {formatted_value} \\\\\n"

    latex_content += """\\bottomrule
\\end{tabular}
\\end{table}
"""

    # 保存文件
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(latex_content)

    print(f"LaTeX表格已保存到: {save_path}")