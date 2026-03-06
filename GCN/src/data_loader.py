import os
import pickle
import numpy as np
import torch
import scipy.sparse as sp

from typing import Dict, Optional
from sklearn.preprocessing import StandardScaler
from torch_geometric.datasets import Planetoid


class CoraDataLoader:
    """Cora 数据集加载与预处理器（精简等价版）"""

    def __init__(
        self,
        data_dir: str = "data/",
        use_library: bool = True,
        normalize_features: bool = True,
        normalize_adj: bool = True,
        add_self_loops: bool = True,
        random_seed: int = 42,
    ):
        self.data_dir = data_dir
        self.use_library = use_library
        self.normalize_features = normalize_features
        self.normalize_adj = normalize_adj
        self.add_self_loops = add_self_loops
        self.random_seed = random_seed

        self.data = None
        self.processed_data = None
        self._set_random_seed()

    # --------------------------------------------------
    # 基础工具
    # --------------------------------------------------
    def _set_random_seed(self):
        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # --------------------------------------------------
    # 数据加载
    # --------------------------------------------------
    def load_from_library(self) -> Dict:
        dataset = Planetoid(
            root=os.path.join(self.data_dir, "raw"),
            name="Cora",
        )
        d = dataset[0]

        return {
            "features": d.x.numpy(),
            "labels": d.y.numpy(),
            "edge_index": d.edge_index.numpy(),
            "train_mask": d.train_mask.numpy(),
            "val_mask": d.val_mask.numpy(),
            "test_mask": d.test_mask.numpy(),
            "num_nodes": d.num_nodes,
            "num_features": d.num_node_features,
            "num_classes": dataset.num_classes,
            "edge_attr": d.edge_attr.numpy() if d.edge_attr is not None else None,
            "name": "Cora",
        }

    def load_from_local(self) -> Dict:
        path = os.path.join(self.data_dir, "Cora", "cora.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Cora 本地数据不存在: {path}")

        data = np.load(path, allow_pickle=True)
        return {
            "features": data["features"],
            "labels": data["labels"],
            "edge_index": data["edge_index"],
            "train_mask": data["train_mask"],
            "val_mask": data["val_mask"],
            "test_mask": data["test_mask"],
            "num_nodes": data["features"].shape[0],
            "num_features": data["features"].shape[1],
            "num_classes": len(np.unique(data["labels"])),
            "name": "Cora",
        }

    # --------------------------------------------------
    # 预处理
    # --------------------------------------------------
    def _normalize_features(self, x: np.ndarray) -> np.ndarray:
        x = StandardScaler().fit_transform(x)
        return np.nan_to_num(x)

    def _normalize_adjacency(self, adj: sp.csr_matrix) -> sp.csr_matrix:
        if self.add_self_loops:
            adj = adj + sp.eye(adj.shape[0])

        deg = np.array(adj.sum(1)).flatten()
        deg[deg == 0] = 1
        d_inv_sqrt = sp.diags(np.power(deg, -0.5))

        return d_inv_sqrt @ adj @ d_inv_sqrt

    def edge_index_to_adjacency(
        self, edge_index: np.ndarray, num_nodes: int
    ) -> sp.csr_matrix:
        adj = sp.csr_matrix(
            (np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])),
            shape=(num_nodes, num_nodes),
        )
        return adj.maximum(adj.T)

    def _sparse_matrix_to_tensor(
        self, mat: sp.csr_matrix
    ) -> torch.Tensor:
        mat = mat.tocoo()
        indices = torch.LongTensor(np.vstack([mat.row, mat.col]))
        values = torch.FloatTensor(mat.data)
        return torch.sparse_coo_tensor(indices, values, mat.shape).coalesce()

    def preprocess(self, data: Dict) -> Dict:
        x = data["features"]
        if self.normalize_features:
            x = self._normalize_features(x)

        adj = self.edge_index_to_adjacency(
            data["edge_index"], data["num_nodes"]
        )
        if self.normalize_adj:
            adj = self._normalize_adjacency(adj)

        processed = {
            "features": torch.FloatTensor(x),
            "adj": self._sparse_matrix_to_tensor(adj),
            "labels": torch.LongTensor(data["labels"]),
            "num_nodes": data["num_nodes"],
            "num_features": data["num_features"],
            "num_classes": data["num_classes"],
            "name": data.get("name", "Cora"),
            "original_adj": adj,
        }

        for k in ("train_mask", "val_mask", "test_mask"):
            if k in data and data[k] is not None:
                processed[k] = torch.BoolTensor(data[k])

        return processed

    # --------------------------------------------------
    # 主入口
    # --------------------------------------------------
    def load_data(self, force_reload: bool = False) -> Dict:
        if self.processed_data is not None and not force_reload:
            return self.processed_data

        path = os.path.join(self.data_dir, "processed", "cora_processed.pkl")
        if os.path.exists(path) and not force_reload:
            with open(path, "rb") as f:
                self.processed_data = pickle.load(f)
            return self.processed_data

        raw = self.load_from_library() if self.use_library else self.load_from_local()
        self.processed_data = self.preprocess(raw)

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.processed_data, f)

        return self.processed_data

    # --------------------------------------------------
    # 数据划分
    # --------------------------------------------------
    def get_train_val_test_split(
        self,
        data: Optional[Dict] = None,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        stratified: bool = True,
    ) -> Dict:
        if data is None:
            data = self.load_data()

        if all(k in data for k in ("train_mask", "val_mask", "test_mask")):
            return data

        labels = data["labels"].numpy()
        n = len(labels)
        idx = np.arange(n)
        np.random.shuffle(idx)

        train = np.zeros(n, bool)
        val = np.zeros(n, bool)
        test = np.zeros(n, bool)

        if stratified:
            for c in np.unique(labels):
                c_idx = idx[labels[idx] == c]
                nt = int(len(c_idx) * train_ratio)
                nv = int(len(c_idx) * val_ratio)
                train[c_idx[:nt]] = True
                val[c_idx[nt:nt + nv]] = True
                test[c_idx[nt + nv:]] = True
        else:
            nt = int(n * train_ratio)
            nv = int(n * val_ratio)
            train[idx[:nt]] = True
            val[idx[nt:nt + nv]] = True
            test[idx[nt + nv:]] = True

        data.update({
            "train_mask": torch.BoolTensor(train),
            "val_mask": torch.BoolTensor(val),
            "test_mask": torch.BoolTensor(test),
        })
        return data

    # --------------------------------------------------
    # 设备 / 统计
    # --------------------------------------------------
    def to(self, device: torch.device) -> Dict:
        if self.processed_data is None:
            self.load_data()

        for k in ("features", "adj", "labels"):
            self.processed_data[k] = self.processed_data[k].to(device)
        return self.processed_data

    def get_data_info(self) -> Dict:
        data = self.load_data()
        adj = data["original_adj"]
        num_edges = adj.count_nonzero() // 2

        labels = data["labels"].numpy()
        u, c = np.unique(labels, return_counts=True)

        return {
            "name": data["name"],
            "num_nodes": data["num_nodes"],
            "num_features": data["num_features"],
            "num_classes": data["num_classes"],
            "num_edges": num_edges,
            "density": (2 * num_edges) /
                       (data["num_nodes"] * (data["num_nodes"] - 1)),
            "label_distribution": dict(zip(u.tolist(), c.tolist())),
        }
