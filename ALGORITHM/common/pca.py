"""
PCA 降维模块
提供主成分分析（PCA）函数，用于数据降维。
"""
import numpy as np

def pca(samples, target_dim):
    """主成分分析（PCA）降维
    
    使用特征值分解进行 PCA 降维，保留前 target_dim 个主成分。
    
    参数:
        samples (np.ndarray): 输入样本，形状 (n_samples, n_features)
        target_dim (int): 目标降维维度
        
    返回:
        np.ndarray: 降维后的数据，形状 (n_samples, target_dim)
    """
    assert len(samples.shape) == 2
    data = samples - np.mean(samples,axis=0)  # mean at batch dim
    covMat = np.cov(data,rowvar=0)
    fValue,fVector = np.linalg.eig(covMat)
    fValueSort = np.argsort(-fValue)
    fValueTopN = fValueSort[:target_dim]
    fvectormat = fVector[:,fValueTopN]
    down_dim_data = np.dot(data, fvectormat)
    return down_dim_data