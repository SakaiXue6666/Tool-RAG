import numpy as np
from tqdm import tqdm
import torch
import os
import logging

logger = logging.getLogger(__name__)


class FaissFlatSearcher:
    """
    一个不用 faiss 的替代版，名字仍然叫 FaissFlatSearcher，
    这样你其他代码不用改。

    - 底层用 PyTorch 实现内积检索（IndexFlatIP 的等价物）
    - 支持 GPU（如果 torch.cuda.is_available()）
    """
    # index 内部是 PyTorch Tensor
    def __init__(self, init_reps: np.ndarray, use_gpu: bool = True): 
        """
        init_reps: (N, D) 的 numpy 数组，float32 / float64 都可以
        """
        print(">>> init_reps type:", type(init_reps))
        print(">>> init_reps dtype:", init_reps.dtype)
        print(">>> init_reps shape:", init_reps.shape)
        print(">>> first row (up to 5 dims):", init_reps[0][:5])
        
        # 确保是标准的 numpy array
        init_reps = np.asarray(init_reps, dtype=np.float32) 
            
        if init_reps.ndim != 2:
            raise ValueError(f"init_reps should be 2D array, got shape {init_reps.shape}")

        # 选择设备
        if use_gpu and torch.cuda.is_available() and os.environ.get('CUDA_VISIBLE_DEVICES', '') != '':
            self.device = torch.device("cuda")
            logger.info("Using CUDA for vector index")
        else:
            self.device = torch.device("cpu")
            logger.info("Using CPU for vector index")

        # 保存向量库 (N, D)
        # 用 float32 就够了，跟 faiss 一样
        self.index = torch.from_numpy(init_reps.astype("float32")).to(self.device)
        self.dim = self.index.shape[1]

        logger.info(f"Built Torch index with {self.index.shape[0]} vectors, dim={self.dim}")

    @property
    def ntotal(self):
        """兼容 faiss.Index 的 ntotal 属性"""
        return self.index.shape[0]

    # GPU 迁移 ===================================================
    def move_index_to_gpu(self):
        """
        保留原来接口，但这里是用 PyTorch 移动到 GPU。
        """
        if torch.cuda.is_available() and self.device.type != "cuda" and os.environ.get('CUDA_VISIBLE_DEVICES', '') != '':
            logger.info("Moving index to GPU")
            self.index = self.index.to("cuda")
            self.device = torch.device("cuda")
            logger.info("Successfully moved index to GPU")
        else:
            logger.info("CUDA not available or disabled, staying on current device")

    # 增量添加 ===================================================
    def add(self, p_reps: np.ndarray):
        """
        p_reps: (M, D) 的 numpy 数组
        """
        if p_reps.ndim != 2:
            raise ValueError(f"p_reps should be 2D array, got shape {p_reps.shape}")
        if p_reps.shape[1] != self.dim:
            raise ValueError(f"Dim mismatch: expected {self.dim}, got {p_reps.shape[1]}")

        new_vecs = torch.from_numpy(p_reps.astype("float32")).to(self.device)
        self.index = torch.cat([self.index, new_vecs], dim=0)
        logger.info(f"Added {new_vecs.shape[0]} vectors, total now {self.ntotal}")

    # 检索（单批） ===================================================
    def search(self, q_reps: np.ndarray, k: int):
        """
        q_reps: (B, D) numpy 数组
        返回:
            scores: (B, k) numpy float32
            indices: (B, k) numpy int64
        """
        if q_reps.ndim != 2:
            raise ValueError(f"q_reps should be 2D array, got shape {q_reps.shape}")
        if q_reps.shape[1] != self.dim:
            raise ValueError(f"Dim mismatch: expected {self.dim}, got {q_reps.shape[1]}")

        # 转成 torch，放到 index 同一个 device
        q = torch.from_numpy(q_reps.astype("float32")).to(self.device)  # (B, D)

        # 内积得分： (B, D) @ (D, N) -> (B, N)
        # 等价于 FAISS 的 IndexFlatIP
        scores = torch.matmul(q, self.index.t())  # (B, N)

        # 取 top-k
        # largest=True 表示从大到小（因为是内积相似度）
        top_scores, top_indices = torch.topk(scores, k=k, dim=1, largest=True, sorted=True)

        # 转回 numpy
        return top_scores.cpu().numpy(), top_indices.cpu().numpy()

    # 批量检索 ===================================================
    def batch_search(self, q_reps: np.ndarray, k: int, batch_size: int, quiet: bool = False):
        """
        q_reps: (Nq, D)
        返回:
            all_scores: (Nq, k)
            all_indices: (Nq, k)
        """
        num_query = q_reps.shape[0]
        all_scores = []
        all_indices = []

        for start_idx in tqdm(range(0, num_query, batch_size), disable=quiet):
            end_idx = start_idx + batch_size
            nn_scores, nn_indices = self.search(q_reps[start_idx:end_idx], k)
            all_scores.append(nn_scores)
            all_indices.append(nn_indices)

        all_scores = np.concatenate(all_scores, axis=0)
        all_indices = np.concatenate(all_indices, axis=0)

        return all_scores, all_indices
