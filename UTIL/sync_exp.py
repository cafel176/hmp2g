"""
模块名: sync_exp
用途: 实验同步工具，支持 lead/follow 模式下的实验数据一致性校验。
说明: 在分布式实验场景中，lead 进程记录实验数据的哈希值并持久化到文件，
      follow 进程读取这些哈希值并与本地数据比对，确保不同机器上的实验
      数据完全一致。用于验证多机实验的可复现性。
"""

import torch, time
import pickle, os

from UTIL.colorful import print亮红
from .tensor_ops import __hash__
from UTIL.exp_helper import singleton

@singleton
class SynWorker:
    """
    实验同步工作器（单例）。
    
    支持两种模式：
    - lead 模式：记录每次实验数据的哈希值，持久化到磁盘文件
    - follow 模式：读取 lead 记录的哈希值，与本地数据比对验证一致性
    
    关键属性:
        mod: 工作模式（'lead' 或 'follow'）
        sychronize_internal_hashdict: 内部哈希字典，记录每个 key 的数据哈希列表
        sychronize_internal_cnt: 内部计数器，记录每个 key 被同步的次数
        follow_cnt: follow 模式下的本地计数器
    """
    def __init__(self, mod) -> None:
        """
        初始化同步工作器。
        
        参数:
            mod: 工作模式，'lead' 表示主节点记录哈希，'follow' 表示从节点验证
        """
        self.sychronize_FILE_hashdict = 'TEMP/sychronize_hashdict'  # 哈希存储文件
        self.sychronize_FILE_cnt = 'TEMP/sychronize_cnt'            # 计数存储文件
        self.mod = mod
        self.sychronize_internal_hashdict = {}
        self.sychronize_internal_cnt = {}
        self.follow_cnt = {}
        print亮红('warning, SynWorker init, mod is', mod)
        time.sleep(5)
        if mod == 'follow':
            # follow 模式：从文件加载 lead 记录的哈希和计数
            with open(self.sychronize_FILE_hashdict, 'rb') as f:
                self.sychronize_internal_hashdict = pickle.load(f)
            with open(self.sychronize_FILE_cnt, 'rb') as f:
                self.sychronize_internal_cnt = pickle.load(f)
        else:
            # lead 模式：清除旧记录
            try:
                os.remove(self.sychronize_FILE_hashdict)
                os.remove(self.sychronize_FILE_cnt)
            except: pass

    def dump_sychronize_data(self):
        """将同步数据持久化到文件（仅在 lead 模式下有效）"""
        if self.mod == 'follow':
            return
        with open(self.sychronize_FILE_hashdict, 'wb+') as f:
            pickle.dump(self.sychronize_internal_hashdict, f)
        with open(self.sychronize_FILE_cnt, 'wb+') as f:
            pickle.dump(self.sychronize_internal_cnt, f)

    def sychronize_experiment(self, key, data, reset_when_close=False):
        """
        同步实验数据。
        
        参数:
            key: 数据键名
            data: 需要同步的数据（tensor 或其他可哈希对象）
            reset_when_close: 若为 True 且 follow 模式下发现微小差异，返回 data 用于重置
        """
        if self.mod == 'lead':
            # lead 模式：记录数据的哈希值
            hash_code = __hash__(data)
            if key not in self.sychronize_internal_hashdict:
                self.sychronize_internal_cnt[key] = 0
                self.sychronize_internal_hashdict[key] = [
                    {
                        'hash_code':hash_code,
                        'data': data,
                    }
                    ,
                ]
            else:
                self.sychronize_internal_hashdict[key].append({
                        'hash_code':hash_code,
                        'data': data,
                })
            self.sychronize_internal_cnt[key] += 1

        if self.mod == 'follow':
            # follow 模式：比对本地数据哈希与 lead 记录的哈希
            hash_code = __hash__(data)
            if key not in self.follow_cnt:
                self.follow_cnt[key] = 0

            if hash_code != self.sychronize_internal_hashdict[key][self.follow_cnt[key]]['hash_code']:
                if not (torch.isclose(self.sychronize_internal_hashdict[key][self.follow_cnt[key]]['data'],data).all()) or (not isinstance(data, torch.Tensor)):
                    print('%s: error expected hash: %s, get hash %s, data %s'%(key,
                        self.sychronize_internal_hashdict[key][self.follow_cnt[key]]['hash_code'],
                        hash_code,
                        str(data)
                    ))
                else:
                    print('%s: error expected hash, but very very close (<1e-5)'%key)
                    if reset_when_close:
                        return data
            self.follow_cnt[key] += 1
