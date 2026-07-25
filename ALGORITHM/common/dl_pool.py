"""
深度学习样本池模块
定义 DeepLearningPool 类，用于管理深度学习训练样本的存储和采样。
"""
import torch
import numpy as np

class DeepLearningPool(object):
    """深度学习样本池
    
    固定大小的循环缓冲池，支持样本的添加和随机采样。
    当池满时自动覆盖最早的数据。
    
    关键属性:
        size (int): 池的容量
        batch_size (int): 采样批量大小
        x_batch (np.ndarray): 输入数据缓冲区
        y_batch (np.ndarray): 标签数据缓冲区
        current_idx (int): 当前写入位置
        current_size (int): 当前有效数据量
    """
    def __init__(self, pool_size, batch_size) -> None:
        """初始化深度学习样本池
        
        参数:
            pool_size (int): 池的容量
            batch_size (int): 采样批量大小
        """
        super().__init__()
        self.x_batch = None
        self.y_batch = None
        self.size = pool_size
        self.batch_size = batch_size



    def add_and_sample(self, x, y):
        """添加新样本并采样
        
        将新样本添加到池中，同时返回一个随机批次。
        
        参数:
            x: 输入数据
            y: 标签数据
            
        返回:
            tuple: (x_batch, y_batch) 随机采样的小批量数据
        """
        n_sample = x.shape[0]
        assert n_sample > 0
        if self.x_batch is None:
            self.x_batch = np.zeros(shape=(self.size, *x.shape[1:]), dtype=x.dtype)
            self.y_batch = np.zeros(shape=(self.size, *y.shape[1:]), dtype=y.dtype)
            self.current_idx = 0
            self.current_size = 0
        idx = self._get_storage_idx(n_sample)
        self.x_batch[idx] = x
        self.y_batch[idx] = y
        return self._sample()


    def _get_storage_idx(self, inc=None):
        """获取存储索引（循环缓冲区逻辑）
        
        参数:
            inc (int): 需要存储的样本数
            
        返回:
            int or np.ndarray: 存储位置的索引
        """
        inc = inc or 1
        if self.current_idx + inc <= self.size:
            idx = np.arange(self.current_idx, self.current_idx + inc)
            self.current_idx += inc
        elif self.current_idx < self.size:
            overflow = inc - (self.size - self.current_idx)
            idx_a = np.arange(self.current_idx, self.size)
            idx_b = np.arange(0, overflow)
            idx = np.concatenate([idx_a, idx_b])
            self.current_idx = overflow
        else:
            idx = np.arange(0, inc)
            self.current_idx = inc
        self.current_size = min(self.size, self.current_size + inc)
        if inc == 1:
            idx = idx[0]
        return idx

    def _sample(self):
        """从当前有效数据中随机采样
        
        返回:
            tuple: (x_batch, y_batch) 随机采样的批量数据
        """
        idx = np.random.randint(0, self.current_size, self.batch_size)
        return self.x_batch[idx], self.y_batch[idx]


if __name__ == '__main__':
    dlp = DeepLearningPool(10, 7)
    res = dlp.add_and_sample(x=np.random.rand(2,2,3),y=np.array([1,2]))
    print(dlp.y_batch,'res',res[1])
    res = dlp.add_and_sample(x=np.random.rand(4,2,3),y=np.array([3,4,5,6]))
    print(dlp.y_batch,'res',res[1])
    res = dlp.add_and_sample(x=np.random.rand(3,2,3),y=np.array([7,8,9]))
    print(dlp.y_batch,'res',res[1])
    res = dlp.add_and_sample(x=np.random.rand(3,2,3),y=np.array([10,11,12]))
    print(dlp.y_batch,'res',res[1])
    res = dlp.add_and_sample(x=np.random.rand(3,2,3),y=np.array([13,14,15]))
    print(dlp.y_batch,'res',res[1])
    res = dlp.add_and_sample(x=np.random.rand(3,2,3),y=np.array([16,17,18]))
    print(dlp.y_batch,'res',res[1])
    print('end of test')


        
