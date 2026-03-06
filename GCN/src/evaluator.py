import json
from pathlib import Path
from typing import Dict, Any, Optional, List

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)


class GNNEvaluator:
    """图神经网络模型评估器（精简等价版）"""

    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class {i}" for i in range(num_classes)]
        self.results = {}

    # --------------------------------------------------
    # 核心评估
    # --------------------------------------------------
    def evaluate(
        self,
        model: torch.nn.Module,
        features: torch.Tensor,
        adj: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor,
        return_predictions: bool = False,
    ) -> Dict[str, Any]:

        model.eval()
        with torch.no_grad():
            logits = model(features, adj)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            if mask.sum() == 0:
                raise ValueError("评估掩码中没有节点!")

            y_true = labels[mask].cpu().numpy()
            y_pred = preds[mask].cpu().numpy()
            y_prob = probs[mask].cpu().numpy()
            indices = mask.nonzero(as_tuple=True)[0].cpu().numpy()

        metrics = self._compute_metrics(y_true, y_pred, y_prob)
        self.results = metrics

        if return_predictions:
            return {
                "metrics": metrics,
                "predictions": y_pred,
                "probabilities": y_prob,
                "true_labels": y_true,
                "indices": indices,
            }
        return metrics

    # --------------------------------------------------
    # 指标计算
    # --------------------------------------------------
    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:

        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }

        p, r, f1, s = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        metrics.update({
            "precision_per_class": p.tolist(),
            "recall_per_class": r.tolist(),
            "f1_per_class": f1.tolist(),
            "support_per_class": s.tolist(),
            "precision_macro": p.mean(),
            "recall_macro": r.mean(),
            "f1_macro": f1.mean(),
        })

        pw, rw, f1w, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )
        metrics.update({
            "precision_weighted": pw,
            "recall_weighted": rw,
            "f1_weighted": f1w,
        })

        if y_prob is not None and self.num_classes > 1:
            try:
                if self.num_classes == 2:
                    metrics["roc_auc"] = roc_auc_score(y_true, y_prob[:, 1])
                else:
                    metrics["roc_auc_ovr"] = roc_auc_score(
                        y_true, y_prob, multi_class="ovr", average="macro"
                    )
                    metrics["roc_auc_ovo"] = roc_auc_score(
                        y_true, y_prob, multi_class="ovo", average="macro"
                    )
            except Exception:
                metrics["roc_auc"] = None

        metrics["classification_report"] = classification_report(
            y_true, y_pred, target_names=self.class_names
        )

        errors = np.where(y_true != y_pred)[0]
        metrics["error_indices"] = errors.tolist()
        metrics["error_rate"] = len(errors) / len(y_true)

        return metrics

    # --------------------------------------------------
    # 批量评估
    # --------------------------------------------------
    def evaluate_multiple_masks(
        self,
        model: torch.nn.Module,
        features: torch.Tensor,
        adj: torch.Tensor,
        labels: torch.Tensor,
        masks: Dict[str, torch.Tensor],
    ) -> Dict[str, Dict]:

        results = {}
        for name, mask in masks.items():
            try:
                res = self.evaluate(model, features, adj, labels, mask)
                results[name] = res
                print(f"{name}: Acc={res['accuracy']:.4f}, F1={res['f1_macro']:.4f}")
            except Exception as e:
                print(f"{name} 评估失败: {e}")
                results[name] = None
        return results

    def compare_models(
        self,
        models: Dict[str, torch.nn.Module],
        features: torch.Tensor,
        adj: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, Dict]:

        return {
            name: self.evaluate(m, features, adj, labels, mask)
            for name, m in models.items()
        }

    # --------------------------------------------------
    # 可视化
    # --------------------------------------------------
    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        save_path: Optional[str] = None,
        title: str = "Confusion Matrix",
        figsize=(10, 8),
    ):
        plt.figure(figsize=figsize)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=self.class_names,
            yticklabels=self.class_names,
        )
        plt.title(title)
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300)
        plt.show()

    def plot_classification_report(
        self,
        metrics: Dict[str, Any],
        save_path: Optional[str] = None,
        figsize=(12, 6),
    ):
        keys = ["precision_per_class", "recall_per_class", "f1_per_class"]
        if not all(k in metrics for k in keys):
            return

        fig, axes = plt.subplots(1, 3, figsize=figsize)
        titles = ["Precision", "Recall", "F1 Score"]

        for ax, k, t in zip(axes, keys, titles):
            vals = metrics[k]
            ax.bar(range(len(vals)), vals)
            ax.set_title(t)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels(self.class_names, rotation=45, ha="right")
            ax.set_ylim(0, 1.1)

        plt.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300)
        plt.show()

    # --------------------------------------------------
    # 报告 / 保存
    # --------------------------------------------------
    def generate_report(
        self,
        metrics: Dict[str, Any],
        model_info: Optional[Dict] = None,
        dataset_info: Optional[Dict] = None,
        save_path: Optional[str] = None,
    ) -> str:

        lines = ["=" * 60, "图神经网络评估报告", "=" * 60, ""]

        for title, info in [("数据集信息", dataset_info), ("模型信息", model_info)]:
            if info:
                lines += [title, "-" * 40]
                lines += [f"{k}: {v}" for k, v in info.items()]
                lines.append("")

        lines += [
            "总体指标",
            "-" * 40,
            f"Accuracy: {metrics['accuracy']:.4f}",
            f"F1 (Macro): {metrics['f1_macro']:.4f}",
            f"F1 (Weighted): {metrics['f1_weighted']:.4f}",
            f"Error Rate: {metrics['error_rate']:.4f}",
            "",
            metrics["classification_report"],
            "=" * 60,
        ]

        report = "\n".join(lines)

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            Path(save_path).write_text(report, encoding="utf-8")

        print(report)
        return report

    def save_results(self, results: Dict[str, Any], save_dir: str,
                     filename: str = "evaluation_results.json"):
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        path = Path(save_dir) / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._make_serializable(results), f, indent=2, ensure_ascii=False)

    def _make_serializable(self, obj: Any) -> Any:
        if isinstance(obj, (np.ndarray, torch.Tensor)):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._make_serializable(v) for v in obj]
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        return obj
