import faiss
import numpy as np
from tqdm import tqdm
import torch
import os

import logging

logger = logging.getLogger(__name__)


class FaissFlatSearcher:
    def __init__(self, init_reps: np.ndarray):
        # 空index对象  # init_reps: (N, D)
        index = faiss.IndexFlatIP(init_reps.shape[1])
        # Actually add the initial representations to the index
        # 所有向量加入index
        index.add(init_reps.astype('float32'))
        self.index = index
        # 当前索引中存储的向量总数
        logger.info(f"Built FAISS index with {self.index.ntotal} vectors")

    # GPU 迁移 ===================================================
    def move_index_to_gpu(self):
        """Move index to GPU if available, otherwise stay on CPU"""
        try:
            # Check if CUDA is disabled via environment variable
            if os.environ.get('CUDA_VISIBLE_DEVICES') == '':
                logger.info("CUDA disabled via CUDA_VISIBLE_DEVICES, staying on CPU")
                return

            # Check if GPU functionality is available in FAISS
            if not hasattr(faiss, 'StandardGpuResources'):
                logger.info("GPU functionality not available in FAISS, staying on CPU")
                return

            # Check if CUDA is available
            if not torch.cuda.is_available():
                logger.info("CUDA not available, staying on CPU")
                return

            logger.info("Moving index to GPU(s)")
            res = faiss.StandardGpuResources()
            # 把已有 CPU 索引拷到指定 GPU
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)  # 单卡
            logger.info("Successfully moved index to GPU")

        except Exception as e:
            logger.warning(f"Failed to move index to GPU: {e}")
            logger.info("Continuing with CPU-only search")
            # Continue with CPU index

    # 增量添加 ===================================================
    def add(self, p_reps: np.ndarray):
        self.index.add(p_reps.astype('float32'))

    # 检索（单批） ===================================================
    def search(self, q_reps: np.ndarray, k: int):
        # (n, D) -> (n, k)
        # scores: 每个查询的 top-k 内积分数
        # indices: 对应的向量索引（即当初加入索引时的行号）
        return self.index.search(q_reps.astype('float32'), k)

    # 批量检索 ===================================================
    def batch_search(self, q_reps: np.ndarray, k: int, batch_size: int, quiet: bool = False):
        # q_reps: (Nq, D)
        num_query = q_reps.shape[0]
        all_scores = []
        all_indices = []
        for start_idx in tqdm(range(0, num_query, batch_size), disable=quiet):
            # q_reps_: (B, D)
            # nn_scores: (B, k), nn_indices: (B, k)
            nn_scores, nn_indices = self.search(q_reps[start_idx: start_idx + batch_size], k)
            all_scores.append(nn_scores)
            all_indices.append(nn_indices)
        # (Nq, k)
        all_scores = np.concatenate(all_scores, axis=0)
        all_indices = np.concatenate(all_indices, axis=0)

        return all_scores, all_indices